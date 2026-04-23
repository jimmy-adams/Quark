# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

import onnx
import onnxruntime as rt

import ryzenai_onnx_utils.preprocess

AUTO_INSERTED_CAST_PREFIX = "InsertedPrecisionFreeCast_"


def pre_optimize_passes() -> list[str]:
    return [
        "rename_local_dims",
        "add_identities",
    ]


def finalize() -> list[str]:
    return [
        "remove_identities",
        # remove FP16 casts added unconditionally by ORT
        {
            "llm.add_fp16_casts": {
                "attributes": {"local_prefix": AUTO_INSERTED_CAST_PREFIX},
            }
        },
        {
            "llm.absorb_transformation_ops": {
                "attributes": {"local_add_attributes": False, "local_prefix": AUTO_INSERTED_CAST_PREFIX},
            }
        },
        "remove_parallel_casts",
        "simplify_casts",
        "remove_dangling_nodes",
        "normalize_constants",
        "normalize_binary_ops",
        # ORT will break apart Gelu which we want to keep fused
        "sd3.transfer_pow_mul_add_tanh_to_gelu",
        "sd3.transfer_mul_add_tanh_to_gelu",
    ]


def optimize(
    input_model_path: Path,
    output_model_path: Path,
    save_as_external: bool,
    size_threshold: int,
    external_data_extension: str,
) -> None:
    model = onnx.load_model(input_model_path, load_external_data=True)
    ryzenai_onnx_utils.matcher.delete_model(input_model_path, external_data_extension)

    symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)
    tmp_model_path = input_model_path.parent / f"{input_model_path.stem}_symbolic.onnx"
    onnx.save_model(
        symbolic_model,
        tmp_model_path,
        save_as_external_data=save_as_external,
        location=f"{tmp_model_path.stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )
    del model

    execution_providers = ["CPUExecutionProvider"]
    session_config = {}
    if save_as_external:
        session_config.update(
            {
                "session.optimized_model_external_initializers_file_name": f"{output_model_path.stem}.{external_data_extension}",
                "session.optimized_model_external_initializers_min_size_in_bytes": str(size_threshold),
                "optimization.disable_specified_optimizers": "EliminateIdentity",
            }
        )

    sess_options = rt.SessionOptions()
    if session_config:
        for key, value in session_config.items():
            sess_options.add_session_config_entry(key, value)

    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sess_options.optimized_model_filepath = str(output_model_path)

    # passing the model as a serialized string as opposed to a path results in
    # a RuntimeError: narrowing_error for some reason with certain models like
    # Llama3.1-8B
    rt.InferenceSession(tmp_model_path, providers=execution_providers, sess_options=sess_options)
    ryzenai_onnx_utils.matcher.delete_model(tmp_model_path, external_data_extension)

    onnx.shape_inference.infer_shapes_path(output_model_path)
