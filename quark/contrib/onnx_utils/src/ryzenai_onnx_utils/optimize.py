# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import argparse
import enum
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import ryzenai_onnx_utils.lora as lora_processor
import ryzenai_onnx_utils.partitioner as partitioner
import ryzenai_onnx_utils.postprocess as postprocesser
import ryzenai_onnx_utils.preprocess as preprocesser
import ryzenai_onnx_utils.strategy_builder as strategy_builder
import ryzenai_onnx_utils.strategy_builder.llm as llm_strategy_builder
import ryzenai_onnx_utils.strategy_builder.sd as sd_strategy_builder
import ryzenai_onnx_utils.strategy_builder.vit as vit_strategy_builder
import ryzenai_onnx_utils.utils

_logger = logging.getLogger(__name__)


CPU_EAGER = "cpu_eager"
GPU_EAGER = "gpu_eager"
NPU_EAGER = "npu_eager"
NPU_FUSION = "npu_fusion"


class Phase(enum.StrEnum):
    # strenum because the value is used in logging messages
    PREFILL = "prefill"
    TOKEN = "token"


# TODO(varunsh): detect when JIT should be auto-disabled


class OptimizeArgs:
    def __init__(self, args: argparse.Namespace):
        self.input_model: Path = args.input_model
        self.output_model: Path = args.output_model
        self.force: bool = args.force
        self.dry_run: bool = args.dry_run
        self.clean: bool = not args.no_clean
        self.save_intermediate_models: bool = getattr(args, "save_intermediate_models", False)

        self.external_data_extension = args.external_data_extension


class LlmArgs(OptimizeArgs):
    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.attributes = ryzenai_onnx_utils.utils.parse_runtime_attributes(args.attributes)
        self.prefill: str = args.prefill
        self.token: str = args.token
        self.priority: strategy_builder.Priority = args.priority
        self.genai_config: llm_strategy_builder.GenaiMode = args.genai_config
        self.genai_config_model: str = args.genai_config_model
        self.include: set[str] = set(args.include)
        self.include_only: set[str] = set(args.include_only)
        self.exclude: set[str] = set(args.exclude)
        self.assume_canonical: bool = args.assume_canonical
        self.jit: bool | None = args.jit
        self.lora: bool | None = args.lora
        self.max_seq_len: int | None = args.max_seq_len
        self.mladf_version: strategy_builder.MladfVersion = args.mladf_version
        self.model_type: llm_strategy_builder.LlmModel = args.model_type
        self.prune_logits: bool | None = args.prune_logits
        self.shared_weights: bool | None = args.shared_weights
        self.dynamic_attention_mask: bool | None = args.dynamic_attention_mask
        self.ctrl_pkt: bool | None = args.ctrl_pkt
        self.prefill_fusion_eager_fallback: bool | None = args.prefill_fusion_eager_fallback
        self.lora_adapter: Path = args.lora_adapter
        self.lora_scaling_factor: float = args.lora_scaling_factor
        self.lora_name: str = args.lora_name

        self._validate()

    def uses_gpu(self) -> bool:
        return self.prefill == GPU_EAGER or self.token == GPU_EAGER

    def uses_npu(self) -> bool:
        return self.prefill in {NPU_EAGER, NPU_FUSION} or self.token in {NPU_EAGER, NPU_FUSION}

    def _validate(self):
        if self.prefill_fusion_eager_fallback is None:
            # disable for LoRA by default but enable otherwise
            self.prefill_fusion_eager_fallback = not self.lora

        if self.lora:
            if self.lora_adapter is None and self.lora_scaling_factor is None and self.lora_name is None:
                _logger.warning(
                    "Skipping LoRA adapter generation since no paths or names were provided via lora options"
                )
            else:
                if self.lora_adapter is None or self.lora_name is None:
                    _logger.error(
                        "Both --lora-adapter and --lora-name must be provided to enable LoRA adapter generation"
                    )
                    sys.exit(1)
                if len(self.lora_adapter) != len(self.lora_name):
                    _logger.error("The number of LoRA adapter paths and names must be the same")
                    sys.exit(1)
                if self.lora_scaling_factor is not None and len(self.lora_adapter) != len(self.lora_scaling_factor):
                    _logger.error("The number of LoRA adapter paths and scaling factors must be the same")
                    sys.exit(1)

                if self.lora_scaling_factor is None:
                    self.lora_scaling_factor = [1.0] * len(self.lora_adapter)

    def __str__(self):
        return (
            f"LlmArgs(input_model={self.input_model}, output_model={self.output_model}, "
            f"prefill={self.prefill}, token={self.token}, priority={self.priority}, "
            f"jit={self.jit}, lora={self.lora})"
        )


class SdArgs(OptimizeArgs):
    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.optimize_subparser: str = getattr(args, "optimize_subparser", "")
        self.model_type: sd_strategy_builder.SDModel = getattr(args, "model_type", sd_strategy_builder.SDModel.AUTO)
        self.partition_strategy: str | None = getattr(args, "partition_strategy", None)
        self.attributes: list[str] = args.attributes or []
        self.fixed_shapes: list[str] = args.fixed_shapes or []
        self.resolutions: str | None = getattr(args, "resolutions", None)
        self.turbo: bool = args.turbo

    def __str__(self):
        return (
            f"SdArgs(input_model={self.input_model}, output_model={self.output_model}, "
            f"model_type={self.model_type}, partition_strategy={self.partition_strategy}, "
            f"attributes={self.attributes}, fixed_shapes={self.fixed_shapes}, "
            f"resolutions={self.resolutions}, turbo={self.turbo})"
        )


class VitArgs(OptimizeArgs):
    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.optimize_subparser: str = getattr(args, "optimize_subparser", "")
        self.height: int = args.height
        self.width: int = args.width
        self.num_patches: int = args.num_patches
        self.model_type: vit_strategy_builder.VitModel = getattr(args, "model_type", vit_strategy_builder.VitModel.AUTO)

    def __str__(self):
        return f"VitArgs(input_model={self.input_model}, output_model={self.output_model})"


# TODO(varunsh): this should be updated to inherit parser arguments from the others somehow
def configure_parser(subparser: argparse._SubParsersAction):
    optimize_parser = subparser.add_parser("optimize")

    optimize_parser.add_argument(
        "--input-model",
        help="Input model path",
        type=Path,
        required=True,
    )

    optimize_parser.add_argument(
        "--output-model",
        help="Output model path",
        type=Path,
        required=True,
    )

    optimize_parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate all models, including temporary models, even if they already exist",
    )

    optimize_parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Keep temporary models / files after execution",
    )

    optimize_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate the optimization process without making any changes and print the commands that would be executed",
    )

    optimize_parser.add_argument(
        "--save-intermediate-models",
        action="store_true",
        help="Insert a save_model pass between every other pass during partition to save intermediate models for debugging",
    )

    optimize_subparsers = optimize_parser.add_subparsers(dest="optimize_subparser")
    llm_parser = optimize_subparsers.add_parser("llm")

    llm_parser.add_argument(
        "--prefill",
        help="Prefill phase execution mode",
        type=str,
        choices=[CPU_EAGER, NPU_EAGER, NPU_FUSION],
        required=True,
    )

    llm_parser.add_argument(
        "--token",
        help="Token phase execution mode",
        type=str,
        choices=[CPU_EAGER, GPU_EAGER, NPU_EAGER, NPU_FUSION],
        required=True,
    )

    llm_parser.add_argument(
        "--model-type",
        help="Type of model to optimize",
        type=llm_strategy_builder.LlmModel,
        default=llm_strategy_builder.LlmModel.AUTO,
        choices=[e.value for e in llm_strategy_builder.LlmModel],
    )

    llm_parser.add_argument(
        "--priority",
        choices=[e.value for e in strategy_builder.Priority],
        default=strategy_builder.Priority.DEFAULT,
        type=strategy_builder.Priority,
        help="Prioritize performance or memory optimizations, where applicable",
    )

    llm_parser.add_argument(
        "--max-seq-len",
        type=int,
        help="Set the maximum sequence length for models using NPU fusion",
    )

    llm_parser.add_argument(
        "--mladf-version",
        type=strategy_builder.MladfVersion,
        choices=[e.value for e in strategy_builder.MladfVersion],
        default=strategy_builder.MladfVersion.AIE2_V2,
        help="Set the mladf_version for the model.",
    )

    llm_parser.add_argument(
        "--include",
        action="extend",
        nargs="+",
        choices=llm_strategy_builder.SUPPORTED_LLM_OPERATORS,
        default=[],
        help="Force include specific operators in the optimization process",
    )

    llm_parser.add_argument(
        "--include-only",
        action="extend",
        nargs="+",
        choices=llm_strategy_builder.SUPPORTED_LLM_OPERATORS,
        default=[],
        help="Include only specific operators in the optimization process",
    )

    llm_parser.add_argument(
        "--exclude",
        action="extend",
        nargs="+",
        choices=llm_strategy_builder.SUPPORTED_LLM_OPERATORS,
        default=[],
        help="Exclude specific operators from the optimization process",
    )

    llm_parser.add_argument(
        "--assume-canonical",
        action="store_true",
        help="Assert the input model is already in canonical form and skip "
        "every pipeline stage whose only job is to get it there. "
        "Currently this enables: (a) skips the ORT ExtendedOpt + "
        "SymbolicShapeInference preprocess pass, (b) auto-forwards "
        "--no-shape-inference to the partition subcommand (bypasses the "
        "onnx.shape_inference.infer_shapes_path call at load time, saving "
        "~400 ms per invocation). Intended for hand-built reference graphs "
        "and pre-cleaned models (test harnesses, custom pipelines). "
        "Production OGA-built model conversion must NOT use this flag; "
        "the skipped steps are exactly what cleans up FP32->FP16 casts, "
        "redundant Identities, Gather transposes, etc. that OGA emits -- "
        "and if those assumptions don't hold the run will fail "
        "unexpectedly (invalid models, runtime shape errors). New "
        "canonical-input shortcuts may be added to this flag in future "
        "without renaming it.",
    )

    llm_parser.add_argument(
        "--genai-config",
        help="GenAI configuration mode: either a standalone custom ops library or RyzenAI EP",
        choices=[e.value for e in llm_strategy_builder.GenaiMode],
        type=llm_strategy_builder.GenaiMode,
        default=llm_strategy_builder.GenaiMode.EP,
    )

    llm_parser.add_argument(
        "--genai-config-model",
        help="If there are multiple models in the GenAI configuration, specify which section to update",
        default="decoder",
    )

    llm_parser.add_argument(
        "--lora-adapter",
        help="Path to the LoRA adapter",
        action="extend",
        nargs="+",
        type=Path,
    )

    llm_parser.add_argument(
        "--lora-scaling-factor",
        help="Scaling factor for LoRA weights",
        action="extend",
        nargs="+",
        type=float,
    )

    llm_parser.add_argument(
        "--lora-name",
        help="Name of the target LoRA adapter",
        action="extend",
        nargs="+",
        type=str,
    )

    llm_parser.add_argument(
        "--jit",
        action=argparse.BooleanOptionalAction,
        help="Enable/disable JIT compilation for NPU and GPU, where applicable",
    )

    llm_parser.add_argument(
        "--lora",
        action=argparse.BooleanOptionalAction,
        help="Enable/disable LoRA, where applicable",
    )

    llm_parser.add_argument(
        "--prune-logits",
        action=argparse.BooleanOptionalAction,
        help="Enable/disable pruning of logits, where applicable",
    )

    llm_parser.add_argument(
        "--shared-weights",
        action=argparse.BooleanOptionalAction,
        help="Enable/disable shared weights, where applicable",
    )

    llm_parser.add_argument(
        "--dynamic-attention-mask",
        action=argparse.BooleanOptionalAction,
        help="Enable/disable dynamic attention mask, where applicable",
    )

    llm_parser.add_argument(
        "--ctrl-pkt",
        action=argparse.BooleanOptionalAction,
        help="Enable/disable control packets, where applicable",
    )

    llm_parser.add_argument(
        "--prefill-fusion-eager-fallback",
        action=argparse.BooleanOptionalAction,
        help="For prefill npu_fusion models, enable/disable fallback to eager execution for unsupported sequence lengths",
    )

    llm_parser.add_argument(
        "--attributes",
        help="Any additional attributes to set for all models, in key=value format",
        action="extend",
        nargs="+",
        type=str,
    )

    vit_parser = optimize_subparsers.add_parser("vit", help="VIT (vision) model optimization")
    vit_parser.add_argument(
        "--model-type",
        help="VIT model type (default: infer from path)",
        type=vit_strategy_builder.VitModel,
        default=vit_strategy_builder.VitModel.AUTO,
        choices=[e.value for e in vit_strategy_builder.VitModel],
    )
    vit_parser.add_argument("--height", type=int, default=0, help="Image height for fixed-shape preprocess")
    vit_parser.add_argument("--width", type=int, default=0, help="Image width for fixed-shape preprocess")
    vit_parser.add_argument(
        "--num-patches", type=int, default=-1, help="Number of patches dimension value (default: -1 for dynamic)"
    )

    sd_parser = optimize_subparsers.add_parser("sd", help="Stable Diffusion model optimization")
    sd_parser.add_argument(
        "--model-type",
        help="Stable Diffusion model type (default: infer from path)",
        type=sd_strategy_builder.SDModel,
        default=sd_strategy_builder.SDModel.AUTO,
        choices=sd_strategy_builder.SUPPORTED_SD_MODELS,
    )
    sd_parser.add_argument(
        "--partition-strategy",
        type=str,
        default=None,
        help="Override partition strategy yaml (e.g. sd15_unet_bfp.yaml)",
    )
    sd_parser.add_argument(
        "--attributes",
        help=(
            "Forward partition attribute overrides to internal partition step, "
            "in key=value format (e.g. dynamic_shape_list='[{\"x\":64}]')"
        ),
        action="extend",
        nargs="+",
        type=str,
    )
    sd_parser.add_argument(
        "--fixed-shapes",
        metavar="KEY=VALUE",
        nargs="+",
        default=[],
        help=(
            "Pass fixed-shape overrides through to preprocess to avoid interactive prompts, "
            "e.g. --fixed-shapes graphs=1 batch=1 channels=4 height=64 width=64"
        ),
    )
    # The following are sugar for dynamic_shape_list injection, if
    sd_parser.add_argument(
        "--resolutions",
        type=str,
        help=(
            "Resolution buckets for SD dynamic shape generation. Supports presets: 5x, 8x, 20; "
            'or a custom list like "[512x512,1024x1024]"'
        ),
    )
    sd_parser.add_argument(
        "--turbo",
        action="store_true",
        help=(
            "Use batch=1 preset for SD UNet/DiT/Flux partition attributes. Default is batch=2. VAE always uses batch=1."
        ),
    )

    return optimize_parser


def _check_output(args: OptimizeArgs, path: Path, prompt: str, force_default: str) -> bool:
    if not path.exists():
        return False

    # no issues if the directory is empty
    if path.is_dir() and not any(path.iterdir()):
        return False

    answer = ""
    if args.force:
        answer = force_default.lower()

    prompt = f"{prompt}. Enter Y to delete, C to continue to reuse existing, N to exit: "
    while answer not in ["y", "n", "c"]:
        answer = input(prompt).lower()

    if answer == "n":
        sys.exit(0)
    elif answer == "y":
        if path.suffix == ".onnx":
            _delete_model(args, path, False)
        elif path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        return False
    _logger.info("Skipping processing for existing file %s", path)
    return True


def check_output_cache(args: OptimizeArgs, cache_path: Path, force_default: str = "y") -> bool:
    prompt = f"Output cache {cache_path} already exists"
    return _check_output(args, cache_path, prompt, force_default)


def check_output_model(args: OptimizeArgs, model_path: Path, force_default: str = "y") -> None:
    prompt = f"Output model {model_path} already exists"
    return _check_output(args, model_path, prompt, force_default)


DEFAULT_DD_CACHE_PREFIX = "cache"


def partition(args: OptimizeArgs, strategy: str):
    if check_output_model(args, args.output_model):
        return

    output_model_name = Path(args.output_model).stem
    output_model_dir = Path(args.output_model).parent

    cmd = [
        "partition",
        args.input_model.as_posix(),
        output_model_dir.as_posix(),
        strategy,
        "--model-name",
        output_model_name,
        "--save-as-external",
    ]
    if args.force:
        cmd.append("--force")
    if args.save_intermediate_models:
        cmd.append("--save-intermediate-models")
    # --assume-canonical callers opt out of ORT ExtendedOpt /
    # SymbolicShapeInference; for canonical inputs we can also skip the onnx
    # shape_inference pass at load time (saves ~400 ms per call on small graphs).
    if getattr(args, "assume_canonical", False):
        cmd.append("--no-shape-inference")
    partition_attributes = getattr(args, "attributes", None)
    if isinstance(partition_attributes, list) and partition_attributes:
        cmd.extend(["--attributes", *partition_attributes])
    if output_model_name.startswith("tmp_"):
        cmd.extend(["--dd-files-path", f"{DEFAULT_DD_CACHE_PREFIX}_{output_model_name}"])
    if args.dry_run:
        print("onnx_utils " + " ".join(cmd))
        return

    parser = partitioner.get_parser()
    new_args = parser.parse_args(cmd)

    _logger.debug("Calling partitioner with args: %s", new_args)
    partitioner.partition_main(new_args)


def preprocess(cmd: list[str], dry_run: bool):
    parser = partitioner.get_parser()

    if dry_run:
        print("onnx_utils " + " ".join(cmd))
        return

    new_args = parser.parse_args(cmd)
    _logger.debug("Calling preprocess with args: %s", new_args)
    preprocesser.main(new_args)


def lora_process(args: LlmArgs, header_path: Path, mode: str):
    parser = partitioner.get_parser()
    for lora_adapter, lora_name, lora_scaling_factor in zip(
        args.lora_adapter, args.lora_name, args.lora_scaling_factor, strict=False
    ):
        cmd = [
            "lora-process",
            "--lora-file",
            lora_adapter.as_posix(),
            "--lora-name",
            lora_name,
            "--scaling-factor",
            str(lora_scaling_factor),
            "--mode",
            mode,
            "--output-dir",
            args.output_model.parent.as_posix(),
        ]
        if mode == "prefill_eager":
            cmd.extend(["--base-model-header", header_path.as_posix()])
        if args.dry_run:
            print("onnx_utils " + " ".join(cmd))
            continue

        new_args = parser.parse_args(cmd)
        _logger.debug("Calling lora_process with args: %s", new_args)
        lora_processor.main(new_args)


def generate_lora_bins(args: LlmArgs, prefill_model: Path, token_model: Path, prefill_mode: str = "prefill_eager"):
    if args.lora and args.lora_adapter:
        _logger.info("Generating LoRA adapters for optimized model")
        prefill_external_data = prefill_model.with_suffix(".pb.bin")
        if prefill_external_data.exists():
            lora_process(args, prefill_external_data, prefill_mode)
        else:
            _logger.warning(
                "Prefill external data file %s does not exist, skipping LoRA generation for prefill",
                prefill_external_data,
            )
        token_external_data = token_model.with_suffix(".pb.bin")
        if token_external_data.exists():
            lora_process(args, token_external_data, "token")
        else:
            _logger.warning(
                "Token external data file %s does not exist, skipping LoRA generation for token", token_external_data
            )


def llm_preprocess_optimize(args: LlmArgs, output_model: Path):
    if check_output_model(args, output_model, "c"):
        return
    _logger.info("Optimizing model %s with ORT first", args.input_model)
    cmd = [
        "preprocess",
        args.input_model.as_posix(),
        output_model.as_posix(),
        "--save-as-external",
        "--fixed-shapes",
        "graphs=1",
        "--optimize",
        "llm",
    ]

    preprocess(cmd, args.dry_run)


def sd_preprocess_optimize(args: SdArgs, output_model: Path, model_type: sd_strategy_builder.SDModel):
    if check_output_model(args, output_model, "c"):
        return
    _logger.info("Preprocessing SD model %s", args.input_model)
    optimize_type, save_as_external = sd_strategy_builder.preprocess_options(model_type)
    cmd = [
        "preprocess",
        args.input_model.as_posix(),
        output_model.as_posix(),
        "--optimize",
        optimize_type,
    ]
    if args.fixed_shapes:
        cmd.extend(["--fixed-shapes"])
        for key, value in args.fixed_shapes.items():
            cmd.extend([f"{key}={value}"])
    if save_as_external:
        cmd.append("--save-as-external")

    preprocess(cmd, args.dry_run)


def llm_preprocess_shapes(
    input_model: Path, output_model: Path, sequence_length: int | None, max_seq_len: int, dry_run: bool
):
    sequence_length = "" if sequence_length is None else str(sequence_length)
    cmd = [
        "preprocess",
        input_model.as_posix(),
        output_model.as_posix(),
        "--save-as-external",
        "--fixed-shapes",
        "graphs=1",
        "batch_size=1",
        f"sequence_length={sequence_length}",
        f"total_sequence_length={max_seq_len}",
        f"past_sequence_length={max_seq_len}",
    ]
    preprocess(cmd, dry_run)


def llm_postprocess(
    reference_model: Path,
    prefill_model: Path,
    token_model: Path,
    output_model: Path,
    attributes: dict[str, Any],
    dry_run: bool,
):
    cmd = [
        "postprocess",
        "combine_llm",
        "--input-path",
        reference_model.as_posix(),
        prefill_model.as_posix(),
        token_model.as_posix(),
        "--output-path",
        output_model.as_posix(),
    ]

    if attributes:
        cmd.extend(["--attribute"])
        for key, value in attributes.items():
            cmd.extend([f"{key}={value}"])

    if dry_run:
        print("onnx_utils " + " ".join(cmd))
        return

    parser = partitioner.get_parser()
    new_args = parser.parse_args(cmd)

    _logger.debug("Calling postprocess with args: %s", new_args)
    postprocesser.main(new_args)


def llm_fusion_preprocess(args: LlmArgs, phase: Phase):
    if check_output_model(args, args.output_model):
        return
    sequence_length = None if phase == Phase.PREFILL else 1
    llm_preprocess_shapes(args.input_model, args.output_model, sequence_length, args.max_seq_len, args.dry_run)


def llm_gpu_eager(args: LlmArgs) -> llm_strategy_builder.LlmModelBase:
    # currently, gpu eager is same as hybrid until the custom ops can better
    # support not having NPU weights
    return llm_hybrid(args)


def llm_hybrid(args: LlmArgs) -> llm_strategy_builder.LlmModelBase:
    output_strategy = args.output_model.parent / f"{args.output_model.stem}_strategy.yaml"
    builder = llm_strategy_builder.get_builder(args, llm_strategy_builder.LlmMode.HYBRID)
    builder.save(output_strategy)
    partition(args, output_strategy.as_posix())
    return builder


def llm_npu_eager(args: LlmArgs) -> llm_strategy_builder.LlmModelBase:
    output_strategy = args.output_model.parent / f"{args.output_model.stem}_strategy.yaml"
    builder = llm_strategy_builder.get_builder(args, llm_strategy_builder.LlmMode.NPU_EAGER)
    builder.save(output_strategy)
    partition(args, output_strategy.as_posix())
    return builder


def _delete_model(args: OptimizeArgs, model: Path, delete_auxilary_files: bool = True):
    if args.dry_run:
        print(f"Delete model {model} and associated files, if they exist")
        return
    ryzenai_onnx_utils.matcher.delete_model(model, args.external_data_extension)
    shutil.rmtree(model.parent / f"{DEFAULT_DD_CACHE_PREFIX}_{model.stem}", ignore_errors=True)
    if delete_auxilary_files:
        (model.parent / f"{model.stem}_strategy.yaml").unlink(missing_ok=True)
        (model.parent / f"{model.stem}_genai_config.json").unlink(missing_ok=True)


def _copytree(src_path: Path, dst_path: Path, dry_run: bool):
    src_path = src_path.as_posix()
    dst_path = dst_path.as_posix()
    if dry_run:
        print(f"Copy from {src_path} to {dst_path}")
        return
    shutil.copytree(src_path, dst_path, dirs_exist_ok=True)


def _copy_cache(src_path: Path, dst_path: Path, dry_run: bool):
    _copytree(src_path, dst_path, dry_run)
    if not dry_run:
        # the metajson files have the cache directory in the file names. If
        # we're copying to a different directory, we need to update those names
        meta_files = dst_path.glob("*.json")
        for meta_file in meta_files:
            with meta_file.open("r") as f:
                content = f.read()
            content = content.replace(src_path.name, dst_path.name)
            content = json.loads(content)
            with meta_file.open("w") as f:
                json.dump(content, f, indent=2)


def _rename_external_data_file(args: LlmArgs, src_model: Path, dst_model: Path):
    if args.dry_run:
        print(f"Rename external data file {src_model.stem} to {dst_model.stem}")
        return
    ryzenai_onnx_utils.matcher.rename_external_data_file(src_model, dst_model)


def _llm_npu_fusion(args: LlmArgs, phase: Phase, strategy: str):
    final_model = args.output_model
    if check_output_model(args, final_model):
        return

    if args.max_seq_len is None:
        # arbitrarily use full fusion as the model type. It doesn't matter to get
        # this value
        builder = llm_strategy_builder.get_builder(args, llm_strategy_builder.LlmMode.FULL_FUSION_PREFILL)
        args.max_seq_len = builder.default_max_seq_len

    label = "dynamic" if phase == Phase.PREFILL else "static"
    _logger.info(f"Preprocessing temporary model with {label} shapes for {phase.value} phase npu fusion")
    output_dir = args.output_model.parent
    prompt_size = "dynamic" if phase == Phase.PREFILL else "1"
    tmp_preprocess_model = output_dir / f"tmp_model_{args.max_seq_len}_prompt_{prompt_size}.onnx"
    args.output_model = tmp_preprocess_model
    llm_fusion_preprocess(args, phase)

    _logger.info("Partitioning temporary model for %s phase npu fusion", phase.value)
    args.input_model = tmp_preprocess_model
    args.output_model = final_model
    partition(args, strategy)

    if args.clean:
        _delete_model(args, tmp_preprocess_model)


def _llm_npu_token_fusion(args: LlmArgs, llm_mode: llm_strategy_builder.LlmMode) -> llm_strategy_builder.LlmModelBase:
    output_strategy = args.output_model.parent / f"{args.output_model.stem}_strategy.yaml"
    builder = llm_strategy_builder.get_builder(args, llm_mode)
    builder.save(output_strategy)
    _llm_npu_fusion(args, Phase.TOKEN, output_strategy.as_posix())
    return builder


def _llm_npu_prefill_fusion(args: LlmArgs, llm_mode: llm_strategy_builder.LlmMode) -> llm_strategy_builder.LlmModelBase:
    output_strategy = args.output_model.parent / f"{args.output_model.stem}_strategy.yaml"
    builder = llm_strategy_builder.get_builder(args, llm_mode)
    builder.save(output_strategy)
    _llm_npu_fusion(args, Phase.PREFILL, output_strategy.as_posix())
    return builder


def llm_token_fusion(args: LlmArgs) -> llm_strategy_builder.GenAiConfig:
    global_output_model = args.output_model
    output_dir = args.output_model.parent

    assert args.input_model.is_absolute()
    assert args.output_model.is_absolute()

    _logger.info("Partitioning model for prefill phase npu eager")
    tmp_prefill_model = output_dir / "tmp_model_npu_eager.onnx"
    args.output_model = tmp_prefill_model
    prefill_builder = llm_npu_eager(args)
    prefill_config = prefill_builder.generate_genai_config(args.output_model.stem)

    tmp_token_model = output_dir / "tmp_model_npu_token_fusion.onnx"
    args.output_model = tmp_token_model
    token_builder = _llm_npu_token_fusion(args, llm_strategy_builder.LlmMode.NPU_TOKEN_FUSION)
    # assume that the external data from the prefill side will be a superset
    token_builder.keep_external_data = False
    token_config = token_builder.generate_genai_config(args.output_model.stem)

    _logger.info("Preparing NPU eager prefill + NPU fusion token model")
    postprocess_attributes = token_builder.postprocess_attributes()
    postprocess_attributes["suffix"] = "_token"
    llm_postprocess(
        tmp_prefill_model, tmp_prefill_model, tmp_token_model, global_output_model, postprocess_attributes, args.dry_run
    )

    output_cache = (
        f"{DEFAULT_DD_CACHE_PREFIX}_{global_output_model.stem}"
        if global_output_model.stem.startswith("tmp_")
        else DEFAULT_DD_CACHE_PREFIX
    )
    _copy_cache(
        output_dir / f"{DEFAULT_DD_CACHE_PREFIX}_{tmp_token_model.stem}", output_dir / output_cache, args.dry_run
    )

    generate_lora_bins(args, tmp_prefill_model, tmp_token_model)

    _rename_external_data_file(args, tmp_prefill_model, global_output_model)
    if args.clean:
        _delete_model(args, tmp_prefill_model)
        _delete_model(args, tmp_token_model)

    prefill_config.merge(token_config)
    prefill_config.set_filename(global_output_model.name)
    prefill_config.set_option("external_data_file", f"{global_output_model.stem}.pb.bin")
    return prefill_config


def llm_prefill_fusion(args: LlmArgs) -> llm_strategy_builder.GenAiConfig:
    global_output_model = args.output_model
    output_dir = args.output_model.parent

    assert args.input_model.is_absolute()
    assert args.output_model.is_absolute()

    _logger.info("Partitioning model for token phase gpu eager")
    tmp_token_model = output_dir / "tmp_model_gpu_eager.onnx"
    args.output_model = tmp_token_model
    token_builder = llm_gpu_eager(args)
    token_config = token_builder.generate_genai_config(args.output_model.stem)

    tmp_prefill_model = output_dir / "tmp_model_npu_prefill_fusion.onnx"
    args.output_model = tmp_prefill_model
    prefill_builder = _llm_npu_prefill_fusion(args, llm_strategy_builder.LlmMode.NPU_PREFILL_FUSION)
    # assume that the external data from the token side will be a superset
    prefill_builder.keep_external_data = False
    prefill_config = prefill_builder.generate_genai_config(args.output_model.stem)

    _logger.info("Preparing NPU fusion prefill + GPU eager token model")
    postprocess_attributes = prefill_builder.postprocess_attributes()
    postprocess_attributes["suffix"] = "_prefill"
    llm_postprocess(
        tmp_token_model, tmp_prefill_model, tmp_token_model, global_output_model, postprocess_attributes, args.dry_run
    )

    generate_lora_bins(args, tmp_prefill_model, tmp_token_model, prefill_mode="prefill_fusion")

    _rename_external_data_file(args, tmp_token_model, global_output_model)
    _copy_cache(
        output_dir / f"{DEFAULT_DD_CACHE_PREFIX}_{tmp_prefill_model.stem}",
        output_dir / DEFAULT_DD_CACHE_PREFIX,
        args.dry_run,
    )
    if args.clean:
        _delete_model(args, tmp_prefill_model)
        _delete_model(args, tmp_token_model)

    prefill_config.merge(token_config)
    prefill_config.set_filename(global_output_model.name)
    prefill_config.set_option("external_data_file", f"{global_output_model.stem}.pb.bin")
    return prefill_config


def llm_full_fusion(args: LlmArgs) -> llm_strategy_builder.GenAiConfig:
    global_input_model = args.input_model
    global_output_model = args.output_model
    output_dir = args.output_model.parent

    assert args.input_model.is_absolute()
    assert args.output_model.is_absolute()

    _logger.info("Partitioning model for reference inputs")
    tmp_reference_model = output_dir / "tmp_model_full_reference.onnx"
    args.output_model = tmp_reference_model
    llm_npu_eager(args)

    tmp_prefill_model = output_dir / "tmp_model_npu_prefill_fusion.onnx"
    args.input_model = global_input_model
    args.output_model = tmp_prefill_model
    prefill_builder = _llm_npu_prefill_fusion(args, llm_strategy_builder.LlmMode.FULL_FUSION_PREFILL)
    # see note below about external data
    prefill_builder.keep_external_data = False
    prefill_config = prefill_builder.generate_genai_config(args.output_model.stem)

    tmp_token_model = output_dir / "tmp_model_npu_full_token_fusion.onnx"
    args.input_model = global_input_model
    args.output_model = tmp_token_model

    # if prefill fusion cannot support all required sequence lengths, fallback
    # to npu eager for larger lengths
    need_backup, _ = prefill_builder.need_prefill_fusion_backup()
    if need_backup:
        token_config = llm_token_fusion(args)

        _rename_external_data_file(args, tmp_token_model, global_output_model)
        token_config.set_option("external_data_file", f"{global_output_model.stem}.pb.bin")
    else:
        token_builder = _llm_npu_token_fusion(args, llm_strategy_builder.LlmMode.FULL_FUSION_TOKEN)
        token_config = token_builder.generate_genai_config(args.output_model.stem)
        # this relies on the assumption that the external data for both prefill and
        # token models are the same. Arbitrarily only keep the token model's
        if token_builder.keep_external_data:
            token_config.set_option("external_data_file", f"{global_output_model.stem}.pb.bin")
            _rename_external_data_file(args, tmp_token_model, global_output_model)

    # for now LoRA has no fallback to eager option so these two models are fine
    generate_lora_bins(args, tmp_prefill_model, tmp_token_model, prefill_mode="prefill_fusion")

    _copy_cache(
        output_dir / f"{DEFAULT_DD_CACHE_PREFIX}_{tmp_prefill_model.stem}",
        output_dir / DEFAULT_DD_CACHE_PREFIX,
        args.dry_run,
    )
    _copy_cache(
        output_dir / f"{DEFAULT_DD_CACHE_PREFIX}_{tmp_token_model.stem}",
        output_dir / DEFAULT_DD_CACHE_PREFIX,
        args.dry_run,
    )

    _logger.info("Preparing NPU fusion prefill + NPU fusion token model")
    postprocess_attributes = prefill_builder.postprocess_attributes()
    postprocess_attributes["suffix"] = "_full"
    llm_postprocess(
        tmp_reference_model,
        tmp_prefill_model,
        tmp_token_model,
        global_output_model,
        postprocess_attributes,
        args.dry_run,
    )

    if args.clean:
        _delete_model(args, tmp_reference_model)
        _delete_model(args, tmp_prefill_model)
        _delete_model(args, tmp_token_model)

    prefill_config.merge(token_config)
    prefill_config.set_filename(global_output_model.name)
    return prefill_config


def _clean_output_dir(args: OptimizeArgs, preprocessed_model: Path | None, output_model: Path):
    if args.clean:
        # preprocessed_model is None when --assume-canonical was used: no temporary
        # preprocess artifact was ever created, so there is nothing to delete and
        # we must NOT touch the caller's original input model.
        if preprocessed_model is not None:
            _delete_model(args, preprocessed_model)
        strategy_file = output_model.parent / f"{output_model.stem}_strategy.yaml"
        output_cache_dir = output_model.parent / DEFAULT_DD_CACHE_PREFIX
        if args.dry_run:
            print(f"Delete strategy file {strategy_file} if it exists")
            print(f"Delete output cache directory {output_cache_dir} if it exists and is empty")
            return
        strategy_file.unlink(missing_ok=True)
        if output_cache_dir.exists() and not any(output_cache_dir.iterdir()):
            output_cache_dir.rmdir()


def llm(args: LlmArgs):
    global_output_model = args.output_model
    if global_output_model.parent == Path.cwd():
        _logger.error("Output model cannot be in the current working directory")
        sys.exit(-1)

    if check_output_model(args, global_output_model):
        return

    if check_output_cache(args, global_output_model.parent / DEFAULT_DD_CACHE_PREFIX):
        return

    global_input_model = args.input_model

    if args.assume_canonical:
        # Fast path for canonical inputs (hand-built reference graphs, pre-cleaned
        # models). Skip the ORT ExtendedOpt + SymbolicShapeInference preprocess
        # step and partition the user's input model directly. optimized_model is
        # None here so _clean_output_dir does not try to delete the input later.
        # See --assume-canonical help text for the full list of shortcuts this
        # enables.
        optimized_model: Path | None = None
        _logger.info("Skipping ORT preprocess step (--assume-canonical); partitioning input model directly")
    else:
        optimized_model = global_output_model.parent / f"optimized_{global_input_model.name}"
        llm_preprocess_optimize(args, optimized_model)
        args.input_model = optimized_model

    builder: llm_strategy_builder.LlmModelBase | None = None
    genai_config: llm_strategy_builder.GenAiConfig | None = None

    if args.prefill == CPU_EAGER:
        _logger.error("CPU eager prefill is not supported yet")
    elif args.prefill == NPU_EAGER:
        if args.token == CPU_EAGER:
            _logger.error("NPU eager prefill + CPU eager token is not supported yet")
        elif args.token == GPU_EAGER:
            _logger.info("Preparing NPU eager prefill + GPU eager token (hybrid) model")
            builder = llm_hybrid(args)
            generate_lora_bins(args, global_output_model, global_output_model)
        elif args.token == NPU_EAGER:
            _logger.info("Preparing NPU eager prefill + NPU eager token (NPU-only eager) model")
            builder = llm_npu_eager(args)
            generate_lora_bins(args, global_output_model, global_output_model)
        elif args.token == NPU_FUSION:
            _logger.info("Preparing NPU eager prefill + NPU fusion token (token fusion) model")
            genai_config = llm_token_fusion(args)
        else:
            raise ValueError(f"Unexpected token phase {args.token} for NPU eager prefill")
    elif args.prefill == NPU_FUSION:
        if args.token == CPU_EAGER:
            _logger.error("NPU fusion prefill + CPU eager token is not supported yet")
        elif args.token == GPU_EAGER:
            genai_config = llm_prefill_fusion(args)
        elif args.token == NPU_EAGER:
            _logger.error("NPU fusion prefill + NPU eager token is not supported yet")
        elif args.token == NPU_FUSION:
            genai_config = llm_full_fusion(args)
        else:
            raise ValueError(f"Unexpected token phase {args.token} for NPU fusion prefill")
    else:
        raise ValueError(f"Unexpected prefill phase {args.prefill}")

    if builder is not None:
        genai_config = builder.generate_genai_config(global_output_model.stem)

    if genai_config is not None:
        genai_config_path = genai_config.save(global_input_model.parent, global_output_model, args.dry_run)
        if not args.dry_run and genai_config_path is not None:
            new_genai_config_path = genai_config_path.with_stem("genai_config")
            new_genai_config_path.unlink(missing_ok=True)
            genai_config_path.rename(new_genai_config_path)

        _logger.info("Optimized LLM model saved to %s", global_output_model)

    _clean_output_dir(args, optimized_model, global_output_model)


def _vit_preprocess_optimize_type(model_type: vit_strategy_builder.VitModel) -> str:
    """Map VitModel to preprocess --optimize value (e.g. phi4_vision, gemma3_vision)."""
    if model_type in {vit_strategy_builder.VitModel.PHI4, vit_strategy_builder.VitModel.GEMMA3}:
        return "llm_vision"
    if model_type == vit_strategy_builder.VitModel.QWEN3:
        return "qwen3_vision"
    raise ValueError(f"Unexpected model type {model_type}")


def vit_preprocess(args: VitArgs, output_model: Path):
    optimize_type = _vit_preprocess_optimize_type(args.model_type)
    fixed_shapes = ["graphs=1"]
    if args.model_type == vit_strategy_builder.VitModel.GEMMA3:
        fixed_shapes.append("num_images=1")
    if args.model_type == vit_strategy_builder.VitModel.QWEN3:
        fixed_shapes.append("num_images=1")
        fixed_shapes.append(f"num_patches={args.num_patches}" if args.num_patches > 0 else "num_patches=")
    else:
        assert args.height > 0 and args.width > 0, (
            f"--height and --width are required for {args.model_type.value} models (got height={args.height}, width={args.width})"
        )
        fixed_shapes.extend([f"height={args.height}", f"width={args.width}"])
    cmd = [
        "preprocess",
        args.input_model.as_posix(),
        output_model.as_posix(),
        "--save-as-external",
        "--fixed-shapes",
        *fixed_shapes,
        "--optimize",
        optimize_type,
    ]
    preprocess(cmd, args.dry_run)


def vit_fusion_preprocess(args: VitArgs):
    if check_output_model(args, args.output_model):
        return
    vit_preprocess(args, args.output_model)


def vit_fusion(args: VitArgs, strategy: str):
    final_model = args.output_model
    if check_output_model(args, final_model):
        return

    _logger.info("Preprocessing temporary model for VIT fusion")
    output_dir = args.output_model.parent
    tmp_preprocess_model = output_dir / f"optimized_vit_{args.input_model.name}"
    args.output_model = tmp_preprocess_model
    vit_fusion_preprocess(args)

    _logger.info("Partitioning temporary model for VIT fusion")
    args.input_model = tmp_preprocess_model
    args.output_model = final_model
    partition(args, strategy)

    _clean_output_dir(args, tmp_preprocess_model, final_model)


def vit_optimize(args: VitArgs):
    global_output_model = args.output_model
    if global_output_model.parent == Path.cwd():
        _logger.error("Output model cannot be in the current working directory")
        sys.exit(-1)

    if check_output_model(args, global_output_model):
        return

    if check_output_cache(args, global_output_model.parent / DEFAULT_DD_CACHE_PREFIX):
        return

    if args.model_type == vit_strategy_builder.VitModel.QWEN3:
        strategy = "qwen3_vision.yaml"
    else:
        output_strategy = args.output_model.parent / f"{args.output_model.stem}_strategy.yaml"
        builder = vit_strategy_builder.get_builder(args, vit_strategy_builder.VitMode.NPU_VISION)
        builder.save(output_strategy)
        strategy = output_strategy.as_posix()

    vit_fusion(args, strategy)
    _logger.info("Optimized VIT model saved to %s", global_output_model)


def sd_optimize(args: SdArgs):
    global_output_model = args.output_model
    if global_output_model.parent == Path.cwd():
        _logger.error("Output model cannot be in the current working directory")
        sys.exit(-1)

    if check_output_model(args, global_output_model):
        return

    if check_output_cache(args, global_output_model.parent / DEFAULT_DD_CACHE_PREFIX):
        return

    model_type = (
        args.model_type
        if args.model_type != sd_strategy_builder.SDModel.AUTO
        else sd_strategy_builder.infer_model_type(args.input_model)
    )
    sd_strategy_builder.apply_shape_presets(args, model_type)
    strategy = args.partition_strategy or sd_strategy_builder.default_partition_strategy(model_type)
    if args.partition_strategy is None and model_type in {
        sd_strategy_builder.SDModel.SD15_VAE_ENCODER,
        sd_strategy_builder.SDModel.SD15_VAE_DECODER,
        sd_strategy_builder.SDModel.SD3_VAE_ENCODER,
        sd_strategy_builder.SDModel.SD3_VAE_DECODER,
    }:
        _logger.info("Auto-selected VAE strategy: %s", strategy)

    output_dir = global_output_model.parent
    tmp_preprocess_model = output_dir / "optimized.onnx"
    sd_preprocess_optimize(args, tmp_preprocess_model, model_type)

    args.input_model = tmp_preprocess_model
    args.output_model = global_output_model
    partition(args, strategy)

    _clean_output_dir(args, tmp_preprocess_model, global_output_model)
    _logger.info("Optimized SD model saved to %s", global_output_model)


def main(args):
    args.input_model = Path(args.input_model).resolve()
    args.output_model = Path(args.output_model).resolve()
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    if args.optimize_subparser == "llm":
        llm_args = LlmArgs(args)
        llm(llm_args)
    elif args.optimize_subparser == "vit":
        vit_args = VitArgs(args)
        vit_optimize(vit_args)
    elif args.optimize_subparser == "sd":
        sd_args = SdArgs(args)
        sd_optimize(sd_args)
    else:
        raise ValueError(f"Unexpected optimize subparser {args.optimize_subparser} passed")
