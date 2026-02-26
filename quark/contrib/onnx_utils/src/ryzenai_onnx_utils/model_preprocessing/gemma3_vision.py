# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import os
from pathlib import Path

import onnx
import onnxruntime as rt
from onnxruntime.transformers.fusion_options import FusionOptions

import ryzenai_onnx_utils
import ryzenai_onnx_utils.preprocess
from ryzenai_onnx_utils.preprocess import has_dynamic_inputs


def pre_optimize_passes() -> list[str]:
    return []


def finalize() -> list[str]:
    return [
        "gemma3_vision.preprocessing.pad_matmulnbits",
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
    session_config = {
        # use dummy variable because we don't actually need this for optimizing
        "dd_root": "dd_root",
        "model_name": "DECODER",
    }

    tmp_model = output_model_path.parent / "tmp_optimize.onnx"

    # ONNX default optimizer

    # ONNX Transformer optimizer
    optimization_options = FusionOptions(model_type="vae")
    # layernorm
    optimization_options.enable_skip_layer_norm = False
    optimization_options.enable_bias_skip_layer_norm = False
    # matmul
    optimization_options.enable_qordered_matmul = False
    optimization_options.enable_bias_add = False
    # gelu
    optimization_options.enable_bias_gelu = False
    optimization_options.enable_bias_splitgelu = False
    # groupnorm+silu
    # optimization_options.enable_group_norm = False
    # optimization_options.group_norm_channels_last = False
    optimization_options.enable_skip_group_norm = False
    # conv
    # optimization_options.enable_nhwc_conv = True
    optimization_options.enable_nhwc_conv = False
    # MHA
    optimization_options.enable_attention = True
    optimization_options.use_multi_head_attention = True
    optimization_options.enable_packed_qkv = False
    optimization_options.enable_packed_kv = False
    optimization_options.disable_multi_head_attention_bias = True
    optimization_options.disable_attention_mask()

    model = onnx.load_model(input_model_path, load_external_data=True)

    if has_dynamic_inputs(model.graph):
        symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)
    else:
        symbolic_model = model

    from onnxruntime.transformers.onnx_model_vae import VaeOnnxModel

    optimized_model = VaeOnnxModel(symbolic_model, num_heads=0, hidden_size=0)
    optimized_model.disable_shape_inference()
    optimized_model.optimize(optimization_options)

    # optimized_model.convert_float_to_float16()
    optimized_model.save_model_to_file(str(tmp_model), use_external_data_format=save_as_external)
    optimized_model.get_fused_operator_statistics()

    # ONNX default optimizer
    sess_options = rt.SessionOptions()
    if session_config is not None:
        for key, value in session_config.items():
            sess_options.add_session_config_entry(key, value)

    # Set graph optimization level
    # sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    # avoid matmulnbits add parttern fusion
    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_BASIC

    # To enable model serialization after graph optimization set this
    sess_options.optimized_model_filepath = str(output_model_path)

    rt.InferenceSession(tmp_model, providers=execution_providers, sess_options=sess_options)

    onnx.shape_inference.infer_shapes_path(output_model_path)

    if save_as_external:
        ryzenai_onnx_utils.matcher.convert_to_external(
            output_model_path,
            output_model_path,
            external_data_extension,
            size_threshold,
        )

    stem = output_model_path.stem

    model = onnx.load_model(output_model_path)
    symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)

    if save_as_external:
        location_path = output_model_path.parent / f"{stem}.{external_data_extension}"
        if os.path.exists(location_path):
            Path(location_path).unlink(True)

    onnx.save_model(
        symbolic_model,
        output_model_path,
        save_as_external_data=save_as_external,
        location=f"{stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )

    tmp_model.unlink()
    tmp_model.with_suffix(f".{external_data_extension}").unlink(True)
