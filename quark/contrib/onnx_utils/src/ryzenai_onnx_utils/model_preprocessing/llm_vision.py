# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

import onnx
import onnxruntime as rt
from onnxruntime.transformers.onnx_model_vae import VaeOnnxModel

import ryzenai_onnx_utils
import ryzenai_onnx_utils.preprocess
from ryzenai_onnx_utils.passes.phi4.scan_phi4_for_skip_ort import SKIP_ORT_ATTR_NAME
from ryzenai_onnx_utils.preprocess import has_dynamic_inputs


def _model_has_skip_ort_marker(model: onnx.ModelProto) -> bool:
    """True if any node has the marker attribute from the phi4 scan pass."""
    for node in model.graph.node:
        for attr in node.attribute:
            if attr.name == SKIP_ORT_ATTR_NAME:
                return True
    return False


def pre_optimize_passes() -> list[str]:
    return [
        "phi4.scan_phi4_for_skip_ort",
    ]


def finalize() -> list[str]:
    return [
        "gemma3_vision.preprocessing.pad_matmulnbits",
        "phi3_5.scan_dpu_subgraph",
    ]


def optimize(
    input_model_path: Path,
    output_model_path: Path,
    save_as_external: bool,
    size_threshold: int,
    external_data_extension: str,
) -> None:
    # execution_providers = ["DmlExecutionProvider"]
    execution_providers = ["CPUExecutionProvider"]
    session_config = {}

    tmp_model = output_model_path.parent / "tmp_optimize.onnx"

    model = onnx.load_model(input_model_path, load_external_data=True)
    skip_ort = _model_has_skip_ort_marker(model)

    if has_dynamic_inputs(model.graph):
        symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)
    else:
        symbolic_model = model

    if not skip_ort:
        optimized_model = VaeOnnxModel(symbolic_model, num_heads=0, hidden_size=0)
        optimized_model.disable_shape_inference()
        optimized_model.save_model_to_file(str(tmp_model), use_external_data_format=save_as_external)
        optimized_model.get_fused_operator_statistics()

        sess_options = rt.SessionOptions()
        if session_config is not None:
            for key, value in session_config.items():
                sess_options.add_session_config_entry(key, value)
        sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess_options.optimized_model_filepath = str(output_model_path)
        rt.InferenceSession(tmp_model, providers=execution_providers, sess_options=sess_options)
        onnx.shape_inference.infer_shapes_path(output_model_path)
    else:
        stem = output_model_path.stem
        onnx.save_model(
            symbolic_model,
            output_model_path,
            save_as_external_data=save_as_external,
            location=f"{stem}.{external_data_extension}",
            size_threshold=size_threshold,
        )

    if save_as_external and not skip_ort:
        ryzenai_onnx_utils.matcher.convert_to_external(
            output_model_path,
            output_model_path,
            external_data_extension,
            size_threshold,
        )

    stem = output_model_path.stem
    model = onnx.load_model(output_model_path, load_external_data=save_as_external)
    symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)

    if save_as_external:
        location_path = output_model_path.parent / f"{stem}.{external_data_extension}"
        if location_path.exists():
            location_path.unlink()

    onnx.save_model(
        symbolic_model,
        output_model_path,
        save_as_external_data=save_as_external,
        location=f"{stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )
    tmp_model.unlink(missing_ok=True)
    tmp_model.with_suffix(f".{external_data_extension}").unlink(True)
