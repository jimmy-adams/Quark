# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import importlib
import logging
import re
import textwrap
from contextlib import suppress
from pathlib import Path
from typing import Any

import onnx

import ryzenai_onnx_utils.partitioner as partitioner
import ryzenai_onnx_utils.strategy_builder as strategy_builder
import ryzenai_onnx_utils.utils as utils

from . import SDMode, SDModel

_logger = logging.getLogger(__name__)

SUPPORTED_SD_MODELS = [e.value for e in SDModel]


def infer_model_type(input_model: Path) -> SDModel:
    input_model_str = input_model.as_posix().lower()

    def infer_sd_version(input_model_str: str) -> str:
        vae_dirs = [x.name for x in Path(input_model_str).parent.parent.iterdir()]
        if "transformer" in vae_dirs or "text_encoder_3" in vae_dirs:
            return "sd3"
        elif "unet" in vae_dirs:
            return "sd15"
        else:
            raise ValueError(f"Unable to determine VAE version from input model path {input_model_str}")

    if "flux" in Path(input_model_str).parent.as_posix().lower():
        print("Inferred SD model type as SD_FLUX")
        return SDModel.SD_FLUX
    elif "transformer" in Path(input_model_str).parent.as_posix().lower() or infer_sd_version(input_model_str) == "sd3":
        print("Inferred SD model type as SD_DIT")
        return SDModel.SD_DIT

    elif "unet" in Path(input_model_str).parent.as_posix().lower() or infer_sd_version(input_model_str) == "sd15":
        print("Inferred SD model type as SD_UNET")
        return SDModel.SD_UNET
    elif "vae" in Path(input_model_str).parent.stem:
        vae_version = infer_sd_version(input_model_str)
        if "encoder" in Path(input_model_str).parent.stem:
            if vae_version == "sd3":
                print("Inferred SD model type as SD3_VAE_ENCODER")
                return SDModel.SD3_VAE_ENCODER
            else:
                print("Inferred SD model type as SD15_VAE_ENCODER")
                return SDModel.SD15_VAE_ENCODER
        elif "decoder" in Path(input_model_str).parent.stem:
            if vae_version == "sd3":
                print("Inferred SD model type as SD3_VAE_DECODER")
                return SDModel.SD3_VAE_DECODER
            else:
                print("Inferred SD model type as SD15_VAE_DECODER")
                return SDModel.SD15_VAE_DECODER
    else:
        raise ValueError(
            f"Unable to infer stable diffusion model type from input model path {input_model_str}, please set --model-type explicitly from: {', '.join(SUPPORTED_SD_MODELS[1:])}"
        )


def preprocess_options(model_type: SDModel) -> tuple[str, bool]:
    """
    return optimize_type and save_as_external
    optimize_type: str
    save_as_external: bool
    """
    if model_type == SDModel.SD_UNET:
        return "sd15_unet", True
    if model_type in {
        SDModel.SD15_VAE_ENCODER,
        SDModel.SD15_VAE_DECODER,
        SDModel.SD3_VAE_ENCODER,
        SDModel.SD3_VAE_DECODER,
    }:
        return "vae", False
    if model_type == SDModel.SD_DIT:
        return "mmdit", True
    if model_type == SDModel.SD_FLUX:
        return "flux1", True

    raise ValueError(f"Unexpected SD model type {model_type}")


def default_partition_strategy(model_type: SDModel) -> str:
    if model_type == SDModel.SD_UNET:
        return "sd15_unet_bfp.yaml"
    if model_type in {SDModel.SD15_VAE_ENCODER, SDModel.SD15_VAE_DECODER}:
        return "sd15_vae_decoder.yaml"
    if model_type in {SDModel.SD3_VAE_ENCODER, SDModel.SD3_VAE_DECODER}:
        return "sd3_vae.yaml"
    if model_type == SDModel.SD_DIT:
        return "sd3_mmdit_bfp.yaml"
    if model_type == SDModel.SD_FLUX:
        # Flux DiT graph structure follows the SD3 transformer route today.
        return "sd3_mmdit_bfp.yaml"

    raise ValueError(f"Unexpected SD model type {model_type}")


def _detect_dynamic_dim_params(model_path: Path) -> set[str]:
    try:
        model = onnx.load_model(model_path, load_external_data=False)
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Failed to inspect ONNX dim params for %s: %s", model_path, exc)
        return set()

    dim_params: set[str] = set()
    tensors = [*model.graph.input]
    for tensor in tensors:
        tensor_type = tensor.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_param") and dim.dim_param:
                dim_params.add(dim.dim_param.strip().lower())
    return dim_params


_PRESET_RESOLUTIONS: dict[str, list[tuple[int, int]]] = {
    "5x": [(512, 512), (288, 512), (512, 288), (384, 512), (512, 384)],
    # keep exactly 8 buckets per requested syntax sugar
    "8x": [(512, 512), (1024, 1024), (768, 1024), (1024, 768), (576, 1024), (1024, 576), (512, 768), (768, 512)],
    "20x": [
        (512, 512),
        (640, 640),
        (768, 768),
        (1024, 1024),
        (512, 384),
        (640, 480),
        (768, 576),
        (1024, 768),
        (384, 512),
        (480, 640),
        (576, 768),
        (768, 1024),
        (512, 288),
        (640, 384),
        (768, 448),
        (1024, 576),
        (288, 512),
        (384, 640),
        (448, 768),
        (576, 1024),
    ],
}


def _parse_resolution_pair(token: str) -> tuple[int, int]:
    token = token.strip().lower().replace("*", "x")
    match = re.fullmatch(r"(\d+)\s*x\s*(\d+)", token)
    if not match:
        raise ValueError(f"Invalid resolution token: {token}")
    return int(match.group(1)), int(match.group(2))


def _parse_resolutions_arg(raw: str) -> list[tuple[int, int]]:
    normalized = raw.strip().lower()
    if normalized in _PRESET_RESOLUTIONS:
        return _PRESET_RESOLUTIONS[normalized]

    # custom list syntax: "[512x512, 1024x1024]" or "512x512,1024x1024"
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1].strip()
    if not normalized:
        raise ValueError("--resolutions is empty")
    items = [item.strip() for item in normalized.split(",") if item.strip()]
    return [_parse_resolution_pair(item) for item in items]


_VAE_ENCODERS = frozenset({SDModel.SD15_VAE_ENCODER, SDModel.SD3_VAE_ENCODER})
_VAE_DECODERS = frozenset({SDModel.SD15_VAE_DECODER, SDModel.SD3_VAE_DECODER})
_LATENT_BACKBONES = frozenset({SDModel.SD_UNET, SDModel.SD_DIT, SDModel.SD_FLUX})


def _dim_matches_batch(dim: str) -> bool:
    return "batch" in dim or dim == "b"


def _dim_matches_height(dim: str) -> bool:
    return "height" in dim or dim == "h"


def _dim_matches_width(dim: str) -> bool:
    return "width" in dim or dim == "w"


def _dim_matches_hw_default(dim: str) -> bool:
    return _dim_matches_height(dim) or "_h" in dim or _dim_matches_width(dim) or dim == "w" or "_w" in dim


def _dim_matches_channels(dim: str) -> bool:
    return "channels" in dim or dim == "c"


def _dim_matches_channels_relaxed(dim: str) -> bool:
    return _dim_matches_channels(dim) or "_c" in dim


def _dim_matches_seq_unet(dim: str) -> bool:
    return "sequence" in dim or "seq_len" in dim or "seq_length" in dim


def _dim_matches_seq_mmdit(dim: str) -> bool:
    return _dim_matches_seq_unet(dim) or "max_length" in dim


def _dim_matches_state_dim(dim: str) -> bool:
    return "state_dim" in dim or "latent_dim" in dim


def _unet_latent_hw_downscale(dim: str) -> tuple[str, int] | None:
    """SD_UNET only: ``height_N`` / ``width_N`` → divide latent H/W (after ``//8``) by ``N`` (e.g. ``height_2`` → ``h_lat//2``)."""
    m = re.fullmatch(r"height_(\d+)", dim)
    if m:
        n = int(m.group(1))
        return ("h", n) if n > 0 else None
    m = re.fullmatch(r"width_(\d+)", dim)
    if m:
        n = int(m.group(1))
        return ("w", n) if n > 0 else None
    return None


def _channels_by_model(model_type: SDModel) -> int:
    ch = {
        SDModel.SD_UNET: 4,
        SDModel.SD_DIT: 16,
        SDModel.SD_FLUX: 64,
        SDModel.SD15_VAE_ENCODER: 3,
        SDModel.SD3_VAE_ENCODER: 3,
        SDModel.SD15_VAE_DECODER: 4,
        SDModel.SD3_VAE_DECODER: 16,
    }.get(model_type)
    if ch is None:
        raise ValueError(f"Unexpected SD model type {model_type}")
    return ch


def _spatial_hw(model_type: SDModel, res: tuple[int, int]) -> tuple[int, int]:
    if model_type in _VAE_ENCODERS:
        return res[0], res[1]
    return res[0] // 8, res[1] // 8


def _fixed_value_single_resolution(dim: str, model_type: SDModel, res: tuple[int, int], batch_size: int) -> Any | None:
    if model_type not in _VAE_ENCODERS | _VAE_DECODERS | _LATENT_BACKBONES:
        raise ValueError(f"Unexpected SD model type {model_type}")
    if _dim_matches_batch(dim):
        return batch_size
    h, w = _spatial_hw(model_type, res)
    if model_type == SDModel.SD_UNET:
        down = _unet_latent_hw_downscale(dim)
        if down is not None:
            axis, div = down
            return (h if axis == "h" else w) // div
    if _dim_matches_height(dim):
        return h
    if _dim_matches_width(dim):
        return w
    if _dim_matches_channels(dim):
        return _channels_by_model(model_type)
    if model_type == SDModel.SD_UNET and _dim_matches_seq_unet(dim):
        return 77
    if model_type == SDModel.SD_DIT and _dim_matches_seq_mmdit(dim):
        return 160
    if model_type == SDModel.SD_FLUX and _dim_matches_seq_mmdit(dim):
        return 256
    if model_type in _LATENT_BACKBONES and _dim_matches_state_dim(dim):
        return res[0] // 8 * res[1] // 8 // 4
    return None


def _apply_multi_resolution_dim(fixed_shapes: dict[str, Any], dim: str, model_type: SDModel, batch_size: int) -> None:
    if model_type not in _VAE_ENCODERS | _VAE_DECODERS | _LATENT_BACKBONES:
        raise ValueError(f"Unexpected SD model type {model_type}")
    if _dim_matches_batch(dim):
        fixed_shapes[dim] = batch_size
    elif _dim_matches_height(dim) or _dim_matches_width(dim):
        fixed_shapes[dim] = "x"
    elif _dim_matches_channels(dim):
        fixed_shapes[dim] = _channels_by_model(model_type)
    elif _dim_matches_seq_mmdit(dim):
        if model_type == SDModel.SD_UNET:
            fixed_shapes[dim] = 77
        elif model_type in _LATENT_BACKBONES:
            fixed_shapes[dim] = "x"
    elif _dim_matches_state_dim(dim):
        fixed_shapes[dim] = "x"
    else:
        raise ValueError(f"Unexpected SD model type {model_type}")


def _apply_default_512_dim(fixed_shapes: dict[str, Any], dim: str, model_type: SDModel, batch_size: int) -> None:
    if model_type not in _VAE_ENCODERS | _VAE_DECODERS | _LATENT_BACKBONES:
        raise ValueError(f"Unexpected SD model type {model_type}")
    if _dim_matches_batch(dim):
        fixed_shapes[dim] = batch_size
    elif model_type == SDModel.SD_UNET and (down := _unet_latent_hw_downscale(dim)) is not None:
        _, div = down
        fixed_shapes[dim] = (512 // 8) // div
    elif _dim_matches_hw_default(dim):
        fixed_shapes[dim] = 512 if model_type in _VAE_ENCODERS else 512 // 8
    elif _dim_matches_channels_relaxed(dim):
        fixed_shapes[dim] = _channels_by_model(model_type)
    elif _dim_matches_seq_mmdit(dim) and model_type == SDModel.SD_UNET:
        fixed_shapes[dim] = 77
    elif _dim_matches_seq_mmdit(dim) and model_type == SDModel.SD_DIT:
        fixed_shapes[dim] = 160
    elif _dim_matches_seq_mmdit(dim) and model_type == SDModel.SD_FLUX:
        fixed_shapes[dim] = 256
    elif _dim_matches_state_dim(dim):
        fixed_shapes[dim] = 512 // 8 * 512 // 8 // 4
    else:
        raise ValueError(f"Unexpected SD model type {model_type}")


def _dynamic_shape_entry_value(dim: str, model_type: SDModel, res: tuple[int, int]) -> int | None:
    h_lat, w_lat = res[0] // 8, res[1] // 8
    state_tile = h_lat * w_lat // 4

    if model_type in _VAE_ENCODERS:
        if _dim_matches_batch(dim):
            return 1
        if _dim_matches_height(dim):
            return res[0]
        if _dim_matches_width(dim):
            return res[1]
        if _dim_matches_channels(dim):
            return 3
        return None

    if model_type in _VAE_DECODERS:
        if _dim_matches_batch(dim):
            return 1
        if _dim_matches_height(dim):
            return h_lat
        if _dim_matches_width(dim):
            return w_lat
        if _dim_matches_channels(dim):
            return 4 if model_type == SDModel.SD15_VAE_DECODER else 16
        return None

    if model_type in _LATENT_BACKBONES:
        if model_type == SDModel.SD_UNET:
            down = _unet_latent_hw_downscale(dim)
            if down is not None:
                axis, div = down
                return (h_lat if axis == "h" else w_lat) // div
        if _dim_matches_height(dim):
            return h_lat
        if _dim_matches_width(dim):
            return w_lat
        if _dim_matches_channels(dim):
            if model_type == SDModel.SD_UNET:
                return 4
            elif model_type == SDModel.SD_DIT:
                return 16
            elif model_type == SDModel.SD_FLUX:
                return 64
            else:
                raise ValueError(f"Unexpected SD model type {model_type} when matching channels")
        if _dim_matches_seq_mmdit(dim):
            if model_type == SDModel.SD_UNET:
                return 77
            elif model_type == SDModel.SD_DIT:
                return 160
            elif model_type == SDModel.SD_FLUX:
                return 256
            else:
                raise ValueError(f"Unexpected SD model type {model_type} when matching sequence length")
        if _dim_matches_state_dim(dim):
            return state_tile
        return None

    raise ValueError(f"Unexpected SD model type {model_type}")


def set_fixed_shapes_and_dynamic_shape_list(
    args: Any, model_type: SDModel, detected_dim_params: set[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    has_resolutions = bool(getattr(args, "resolutions", None))
    fixed_shapes_arg = getattr(args, "fixed_shapes", [])
    turbo = bool(getattr(args, "turbo", False))
    batch_size = 1 if turbo or model_type not in _LATENT_BACKBONES else 2
    fixed_shapes: dict[str, Any] = {"graphs": 1}

    attributes_arg = getattr(args, "attributes", [])
    parsed_attrs = utils.parse_runtime_attributes(attributes_arg) if attributes_arg else {}
    dynamic_shape_list_arg = parsed_attrs.get("dynamic_shape_list", [])
    dynamic_shape_list: list[dict[str, Any]] = dynamic_shape_list_arg if dynamic_shape_list_arg else []

    resolutions_flag = has_resolutions
    if dynamic_shape_list_arg and has_resolutions:
        print("both fixed shapes and resolutions are provided, the resolutions are ignored")
        resolutions_flag = False

    # check if all dimensions are static
    all_static: bool = True
    if fixed_shapes_arg:
        for fixed_shape in fixed_shapes_arg:
            key, value = fixed_shape.split("=")
            if key in detected_dim_params:
                fixed_shapes[key] = value
                all_static = all_static and isinstance(value, int)
            else:
                print(f"unused fixed shape for the model_type {model_type}: {key}={value}")
        all_static = all(dim_param in fixed_shapes for dim_param in detected_dim_params)
    else:
        print("no fixed shapes are provided, try to automatically set the fixed shapes")
        all_static = False

    # set the fixed shapes and dynamic shape list
    if resolutions_flag:
        if all_static:
            print("all dimensions are static, the resolution is ignored")
            return fixed_shapes, dynamic_shape_list
        resolutions = _parse_resolutions_arg(args.resolutions)
        if len(resolutions) == 1:
            print("only one resolution is provided, using it to set the fixed shapes")
            resolution = resolutions[0]
            for dim_param in detected_dim_params:
                value = _fixed_value_single_resolution(dim_param, model_type, resolution, batch_size)
                if value is not None:
                    fixed_shapes[dim_param] = value
        else:  # multiple resolutions are provided, set dynamic shape
            print("multiple resolutions are provided, setting dynamic shape")
            for dim_param in detected_dim_params:
                _apply_multi_resolution_dim(fixed_shapes, dim_param, model_type, batch_size)
    elif not resolutions_flag:
        resolutions = [(512, 512)]
        print("no fixed shapes or resolutions are provided, set fixed shape to 512x512 resolutions")
        for dim_param in detected_dim_params:
            _apply_default_512_dim(fixed_shapes, dim_param, model_type, batch_size)
    print(f"fixed shapes: {fixed_shapes}")
    for dim_param in detected_dim_params:
        if dim_param not in fixed_shapes:
            if _dim_matches_batch(dim_param):
                print(f"automatically set the batch size to {batch_size}")
                fixed_shapes[dim_param] = batch_size
                continue
            print(f"the dim_param {dim_param} is not set in the fixed shapes, left it as dynamic")
            fixed_shapes[dim_param] = "x"

    dynamic_dims = [dim_param for dim_param in fixed_shapes if isinstance(fixed_shapes[dim_param], str)]

    for resolution in resolutions:
        dynamic_shape_i = {
            d: v for d in dynamic_dims if (v := _dynamic_shape_entry_value(d, model_type, resolution)) is not None
        }
        if dynamic_shape_i:
            dynamic_shape_list.append(dynamic_shape_i)
    print(f"dynamic shape list: {dynamic_shape_list}")
    return fixed_shapes, dynamic_shape_list


def apply_shape_presets(args: Any, model_type: SDModel) -> None:
    detected_dim_params = _detect_dynamic_dim_params(Path(args.input_model))
    args.fixed_shapes, dynamic_shape_list = set_fixed_shapes_and_dynamic_shape_list(
        args, model_type, detected_dim_params
    )
    if dynamic_shape_list:
        args.attributes = [f"dynamic_shape_list={dynamic_shape_list}"]


class SDModelBase:
    """Base strategy builder for SD (stable diffusion) models. Produces partition strategy YAML."""

    model_type: SDModel | None = None
    op_namespaces = "sd"  # determine by model_type
    default_xclbins = "stx_SD_unified_fastpm_2x4x4"
    _SD_ATTRIBUTE_KEYS = ("domains", "xclbins", "op_namespaces", "model_type", "op_config")

    def __init__(self, args: Any, sd_mode: SDMode):
        self.args = args
        self.sd_mode = sd_mode
        self.base_strategy = self._get_empty_strategy()
        self.pass_builder = strategy_builder.PassBuilder()

    def save(self, output_strategy_path: Path) -> None:
        self._build_passes()
        self._set_attributes()
        self.base_strategy["passes"] = self.pass_builder.finalize()

    @staticmethod
    def _strategy_for_yaml(obj: Any) -> Any:
        """Convert Path and other non-YAML-safe types to str/dict/list so safe_load can read the file."""
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {k: SDModelBase._strategy_for_yaml(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [SDModelBase._strategy_for_yaml(v) for v in obj]
        return obj

    def _build_passes(self) -> None:
        """Build pass list from composition steps. Override in subclasses for model-specific order."""
        self.pass_builder.add_step(self._path("vision_partition"))
        self.pass_builder.add_step(self._path("simplify"))
        self.pass_builder.add_step(self._path("dd_vision"))

    def _set_attributes(self) -> None:
        strategy_path = self._resolve_partition_strategy_path()
        strategy_attributes = self._load_partition_attributes(strategy_path)

        for key in self._SD_ATTRIBUTE_KEYS:
            if key in strategy_attributes:
                self._set_attribute(key, strategy_attributes[key])

        # keep compatibility with future optional CLI overrides
        xclbins_override = getattr(self.args, "xclbins", None)
        if xclbins_override:
            self._set_attribute("xclbins", xclbins_override)
        elif self._get_attribute("xclbins") is None:
            self._set_attribute("xclbins", self.default_xclbins)

        if self._get_attribute("domains") is None:
            self._set_attribute("domains", "com.ryzenai")
        if self._get_attribute("op_namespaces") is None or self._get_attribute("model_type") is None:
            model_type, op_namespace = self._infer_partition_attributes()
            self._set_attribute("model_type", model_type)
            self._set_attribute("op_namespaces", op_namespace)

    def _resolve_partition_strategy_path(self) -> Path:
        explicit_strategy = str(getattr(self.args, "partition_strategy", "") or "").strip()
        if explicit_strategy:
            return Path(explicit_strategy)

        model_type = getattr(self.args, "model_type", SDModel.AUTO)
        if isinstance(model_type, str):
            model_type = SDModel(model_type)
        if model_type == SDModel.AUTO:
            model_type = infer_model_type(Path(self.args.input_model))
        return Path(default_partition_strategy(model_type, Path(self.args.input_model)))

    def _load_partition_attributes(self, strategy_path: Path) -> dict[str, Any]:
        strategy = partitioner._load_strategy(strategy_path)
        attributes = strategy.get("attributes", {})
        if not isinstance(attributes, dict):
            return {}
        return {k: attributes[k] for k in self._SD_ATTRIBUTE_KEYS if k in attributes}

    def _infer_partition_attributes(self) -> tuple[str, str]:
        """
        Infer partition attributes to match strategy yaml defaults:
        - sd15_unet_bfp.yaml      -> SD15_UNET   / sd15
        - sd15_vae_decoder.yaml   -> SD15_DECODER/ sd15
        - sd3_vae.yaml            -> SD30_VAE    / sd3
        - sd3_mmdit_bfp.yaml      -> SD30_MMDIT  / sd3
        """
        strategy = str(getattr(self.args, "partition_strategy", "") or "").lower()
        if "sd15_unet_bfp.yaml" in strategy or "sd15_unet.yaml" in strategy:
            return "SD15_UNET", "sd15"
        if "sd15_vae_decoder.yaml" in strategy:
            return "SD15_DECODER", "sd15"
        if "sd3_vae.yaml" in strategy:
            return "SD30_VAE", "sd3"
        if "sd3_mmdit_bfp.yaml" in strategy or "sd3_mmdit.yaml" in strategy:
            return "SD30_MMDIT", "sd3"

        model_type = str(getattr(self.args, "model_type", "") or "").lower()
        if model_type in {"sd-unet", "sd_unet"}:
            return "SD15_UNET", "sd15"
        if model_type in {"sd15-vae-encoder", "sd15_vae_encoder", "sd15-vae-decoder", "sd15_vae_decoder"}:
            return "SD15_DECODER", "sd15"
        if model_type in {"sd3-vae-encoder", "sd3_vae_encoder", "sd3-vae-decoder", "sd3_vae_decoder"}:
            return "SD30_VAE", "sd3"
        if model_type in {"sd-dit", "sd_dit", "mmdit"}:
            return "SD30_MMDIT", "sd3"
        if model_type in {"flux", "flux1"}:
            # Flux partition currently follows SD3 MMDIT strategy.
            return "SD30_MMDIT", "sd3"

        input_path = str(getattr(self.args, "input_model", "") or "").lower()
        if "vae" in input_path:
            if "sd3" in input_path:
                return "SD30_VAE", "sd3"
            return "SD15_DECODER", "sd15"
        if "mmdit" in input_path or "dit" in input_path or "flux" in input_path:
            return "SD30_MMDIT", "sd3"
        return "SD15_UNET", "sd15"

    def _get_attribute(self, key: str) -> Any:
        return self.base_strategy.setdefault("attributes", {}).get(key)

    def _set_attribute(self, key: str, value: Any) -> None:
        self.base_strategy.setdefault("attributes", {})[key] = value

    @classmethod
    def matches(cls, _input_path: str) -> bool:
        return False

    @staticmethod
    def _get_empty_strategy() -> dict[str, Any]:
        return {"passes": [], "attributes": {}}

    @staticmethod
    def _path(key: str) -> Path:
        return Path(f"composition/sd/{key}.yaml")

    @staticmethod
    def _common_path(key: str) -> Path:
        return Path(f"composition/common/{key}.yaml")


CUSTOM_MODELS: dict[SDModel, type[SDModelBase]] = {}


def register_models() -> None:
    global CUSTOM_MODELS
    file_path = Path(__file__)
    models_dir = file_path.parent / "models"
    if models_dir.exists():
        for path in models_dir.rglob("*.py"):
            if path.stem.startswith("_"):
                continue
            rel = path.relative_to(file_path.parent)
            mod_path = rel.as_posix().replace("/", ".").replace(".py", "")
            importlib.import_module(f"ryzenai_onnx_utils.strategy_builder.sd.{mod_path}")


def _infer_model_type(input_path: Path) -> SDModel | None:
    """Infer SD model type from input path. Returns None if no custom model matches."""
    if not CUSTOM_MODELS:
        return None
    input_path_str = input_path.as_posix().lower()
    for model_type, model_class in CUSTOM_MODELS.items():
        if model_class.matches(input_path_str):
            return model_type
    return None


def _confirm_model_type(model_type: SDModel, force: bool) -> SDModel:
    """Prompt user to confirm or override inferred model type unless force is True."""
    if force:
        return model_type
    available_models = {m.value for m in SDModel if m != SDModel.AUTO}
    prompt = textwrap.dedent(f"""
        Inferring SD model type as {model_type}.
        Available model types are: {", ".join(sorted(available_models))}.
        Press Enter to confirm or specify a different model type: """)
    response = input(prompt).strip().lower()
    if response:
        while response not in available_models:
            response = input("Invalid model type. Please specify one of the available models: ").strip().lower()
        model_type = SDModel(response)
    return model_type


def get_builder(args: Any, sd_mode: SDMode) -> SDModelBase:
    """Return a strategy builder for the given args and mode. Infers model type from args.input_model if AUTO."""
    if not CUSTOM_MODELS:
        register_models()
    model_type: SDModel | None = getattr(args, "model_type", SDModel.AUTO)
    if model_type == SDModel.AUTO:
        inferred = _infer_model_type(Path(args.input_model))
        if inferred is not None:
            model_type = _confirm_model_type(inferred, getattr(args, "force", False))
            with suppress(AttributeError, TypeError):
                args.model_type = model_type
            print("Inferred SD model type as %s", model_type)
        else:
            model_type = None
    if model_type is not None and model_type in CUSTOM_MODELS:
        return CUSTOM_MODELS[model_type](args, sd_mode)
    supported = ", ".join(sorted(m.value for m in CUSTOM_MODELS))
    raise ValueError(
        f"Unsupported or unknown SD model type: {model_type!r}. "
        f"Supported model types are: {supported or 'none registered'}."
    )
