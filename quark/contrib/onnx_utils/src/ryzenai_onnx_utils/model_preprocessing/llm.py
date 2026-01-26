# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

import onnx
import onnxruntime as rt

import ryzenai_onnx_utils.preprocess


def finalize() -> list[str]:
    return [
        # ORT can break apart Gelu which we want to keep fused
        "sd3.transfer_pow_mul_add_tanh_to_gelu",
        # ORT adds casts around FP16 SILU and mul that we don't want to process
        "hybrid_llm_remove_mul_casts",
        # ORT adds casts around FP16 MatMul that we don't want to process
        "hybrid_llm_remove_matmul_casts",
    ]


def optimize(
    input_model_path: Path,
    output_model_path: Path,
    save_as_external: bool,
    size_threshold: int,
    external_data_extension: str,
) -> None:
    execution_providers = ["CPUExecutionProvider"]
    session_config = {}

    model = onnx.load_model(input_model_path, load_external_data=True)

    tmp_model = output_model_path.parent / "tmp_optimize.onnx"
    tmp_model_2 = output_model_path.parent / "tmp_optimize_2.onnx"

    symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)
    onnx.save_model(
        symbolic_model,
        tmp_model,
        save_as_external_data=save_as_external,
        location=f"{tmp_model.stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )

    sess_options = rt.SessionOptions()
    if session_config is not None:
        for key, value in session_config.items():
            sess_options.add_session_config_entry(key, value)

    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sess_options.optimized_model_filepath = str(tmp_model_2)

    rt.InferenceSession(tmp_model, providers=execution_providers, sess_options=sess_options)

    onnx.shape_inference.infer_shapes_path(tmp_model_2)

    # even though the optimized model is saved to disk above, we need to resave
    # it because that model doesn't respect the external data options.
    extractor = ryzenai_onnx_utils.matcher.load_extractor(tmp_model_2, False)
    ryzenai_onnx_utils.matcher.save_initializers_with_extractor(
        extractor, output_model_path.parent, f"{output_model_path.stem}.{external_data_extension}", True, size_threshold
    )
    ryzenai_onnx_utils.matcher.save_model_without_external_data(extractor.model, output_model_path)

    for x in [tmp_model, tmp_model_2]:
        x.unlink(missing_ok=True)
        x.with_suffix(f".{external_data_extension}").unlink(missing_ok=True)
