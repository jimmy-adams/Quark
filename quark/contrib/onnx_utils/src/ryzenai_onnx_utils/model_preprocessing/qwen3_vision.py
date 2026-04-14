# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

import onnx
import onnxruntime as rt

import ryzenai_onnx_utils.preprocess


def pre_optimize_passes() -> list[str]:
    """
    Return the list of passes to run before optimize (before symbolic shape inference).

    These passes inline Loop subgraphs, convert Gemm to MatMul+Add (3D),
    merge redundant adjacent Reshapes, and convert 3D Conv to 1x1 Conv2D.

    Returns:
        list[str]: A list of optimization pass names.
    """
    return [
        "qwen3_vision.inline_loops",
        "qwen3_vision.gemm_to_matmul",
        "qwen3_vision.fix_residual_shapes",
        "qwen3_vision.merge_adjacent_reshapes",
        "qwen3_vision.conv3d_to_conv1x1",
    ]


def optimize(
    input_model_path: Path,
    output_model_path: Path,
    save_as_external: bool,
    size_threshold: int,
    external_data_extension: str,
) -> None:
    """
    Optimize an ONNX model with symbolic shape inference and graph optimization.

    This function loads an ONNX model, infers symbolic shapes, and applies extended
    graph optimizations using ONNX Runtime. The optimized model is saved to the
    specified output path.

    Args:
        input_model_path (Path): Path to the input ONNX model file.
        output_model_path (Path): Path where the optimized model will be saved.
        save_as_external (bool): Whether to save model data as external files.
        size_threshold (int): Minimum size in bytes for tensors to be saved externally.
        external_data_extension (str): File extension for external data files.

    Returns:
        None
    """
    model = onnx.load_model(input_model_path, load_external_data=True)

    # inline_loops merges Loop-subgraph opset imports, which can introduce a
    # redundant "ai.onnx":1 alongside the default-domain opset 20.  ORT then
    # validates Cast nodes against opset 1 (expecting STRING "to") instead of
    # opset 20 (INT "to").  Remove the duplicate to fix this.
    default_ver = next((o.version for o in model.opset_import if o.domain == ""), 0)
    if default_ver >= 6:
        dupes = [o for o in model.opset_import if o.domain == "ai.onnx"]
        for d in dupes:
            model.opset_import.remove(d)

    tmp_model = output_model_path.parent / "tmp_optimize.onnx"

    symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)
    onnx.save_model(
        symbolic_model,
        tmp_model,
        save_as_external_data=save_as_external,
        location=f"{tmp_model.stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )

    execution_providers = ["CPUExecutionProvider"]
    session_config = {}
    if save_as_external:
        session_config.update(
            {
                "session.optimized_model_external_initializers_file_name": f"{output_model_path.stem}.{external_data_extension}",
                "session.optimized_model_external_initializers_min_size_in_bytes": str(size_threshold),
            }
        )

    sess_options = rt.SessionOptions()
    if session_config:
        for key, value in session_config.items():
            sess_options.add_session_config_entry(key, value)

    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sess_options.optimized_model_filepath = str(output_model_path)

    rt.InferenceSession(tmp_model, providers=execution_providers, sess_options=sess_options)

    onnx.shape_inference.infer_shapes_path(output_model_path)

    tmp_model.unlink(missing_ok=True)
    tmp_model.with_suffix(f".{external_data_extension}").unlink(missing_ok=True)


def finalize() -> list[str]:
    """
    Return the list of passes to run after optimize (after ORT graph optimization).

    These passes simplify redundant node chains around MHA nodes that were
    inlined from Loop subgraphs, removing unnecessary Unsqueeze/Squeeze/Concat.

    Returns:
        list[str]: A list of finalization pass names.
    """
    return [
        "qwen3_vision.split_qkv_gemm",
        "qwen3_vision.simplify_mha_io",
        "remove_single_output_split",
        "remove_noop_reshape",
        "qwen3_vision.fuse_rope",
        "qwen3_vision.fix_rope_dims",
        "remove_noop_reshape",
        "remove_dangling_nodes",
    ]
