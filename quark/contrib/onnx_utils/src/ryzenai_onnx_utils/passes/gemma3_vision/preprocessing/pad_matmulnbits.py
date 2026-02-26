# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass pads the hidden dimension of MLP blocks in Gemma3 to the next multiple of block_size.

The pattern matches: MatMulNBits -> BiasGelu/FastGelu -> MatMulNBits

Modifications:
- OP1 (MatMulNBits): N attribute padded to next multiple of block_size, pad weights B and scales
- OP2 (BiasGelu/FastGelu): pad bias B to padded hidden dimension
- OP3 (MatMulNBits): K attribute updated to padded hidden dimension
"""

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs

# Original and target hidden dimensions


def is_supported_pattern(
    extractor: onnx.utils.Extractor,
    matmul1: onnx.NodeProto,
    bias_gelu: onnx.NodeProto,
    matmul2: onnx.NodeProto,
) -> bool:
    """Check if the pattern matches the expected structure for Gemma3 MLP."""
    # Check block_size consistency between matmul1 and matmul2
    block_size1 = onnx.helper.get_node_attr_value(matmul1, "block_size")
    block_size2 = onnx.helper.get_node_attr_value(matmul2, "block_size")
    if block_size1 != block_size2:
        return False
    # Check OP1: MatMulNBits N attribute
    n_attr = onnx.helper.get_node_attr_value(matmul1, "N")

    # Check OP3: MatMulNBits K attribute
    k_attr = onnx.helper.get_node_attr_value(matmul2, "K")
    # Verify matmul1.N == matmul2.K (hidden dimension consistency)
    if n_attr != k_attr:
        return False

    if len(matmul1.input) > 3:
        return False

    # Verify BiasGelu/FastGelu has 2 inputs (A and B)
    if len(matmul2.input) > 3:
        return False

    # Verify bias shape matches matmul1.N
    bias_shape = ryzenai_onnx_utils.matcher.get_shape(bias_gelu.input[1], extractor)
    return bias_shape == (n_attr,)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    matmul1, bias_gelu, matmul2 = subgraph

    if not is_supported_pattern(extractor, matmul1, bias_gelu, matmul2):
        return subgraph, [], None

    new_initializers: list[onnx.TensorProto] = []

    # Dynamically compute dimensions from matmul1
    original_hidden_dim = onnx.helper.get_node_attr_value(matmul1, "N")
    block_size = onnx.helper.get_node_attr_value(matmul1, "block_size")

    # Calculate target_hidden_dim to be divisible by block_size
    # Round up to the nearest multiple of block_size
    target_hidden_dim = ((original_hidden_dim + block_size - 1) // block_size) * block_size

    pad_size = target_hidden_dim - original_hidden_dim
    if pad_size == 0:
        return subgraph, [], None

    # =========================================================================
    # OP1: First MatMulNBits - Pad weights B and scales, update N attribute
    # =========================================================================

    # Get original weights B: [N, K//block_size, block_size//8] -> pad first dim to [target_N, ...]
    weights_b = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(matmul1.input[1], extractor)
    weights_b_padded = np.pad(
        weights_b,
        ((0, pad_size), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    weights_b_dtype = ryzenai_onnx_utils.matcher.get_dtype(matmul1.input[1], extractor)
    weights_b_tensor = onnx.helper.make_tensor(
        matmul1.input[1],
        weights_b_dtype,
        weights_b_padded.shape,
        weights_b_padded.tobytes(),
        raw=True,
    )
    new_initializers.append(weights_b_tensor)

    # Get original scales: flatten of [N, n_blocks_per_col] -> pad to [target_N, n_blocks_per_col] -> flatten
    scales = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(matmul1.input[2], extractor)
    block_size = onnx.helper.get_node_attr_value(matmul1, "block_size")
    k_attr = onnx.helper.get_node_attr_value(matmul1, "K")
    n_blocks_per_col = (k_attr + block_size - 1) // block_size  # Should be 9

    scales_2d = scales.reshape(original_hidden_dim, n_blocks_per_col)
    scales_2d_padded = np.pad(
        scales_2d,
        ((0, pad_size), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    scales_padded = scales_2d_padded.flatten()
    scales_dtype = ryzenai_onnx_utils.matcher.get_dtype(matmul1.input[2], extractor)
    scales_tensor = onnx.helper.make_tensor(
        matmul1.input[2],
        scales_dtype,
        scales_padded.shape,
        scales_padded.tobytes(),
        raw=True,
    )
    new_initializers.append(scales_tensor)

    # Update N attribute for OP1
    ryzenai_onnx_utils.matcher.set_attribute(matmul1, "N", target_hidden_dim)

    # =========================================================================
    # OP2: BiasGelu/FastGelu - Pad bias from [N] to [target_N]
    # =========================================================================
    bias = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(bias_gelu.input[1], extractor)
    bias_padded = np.pad(
        bias,
        (0, pad_size),
        mode="constant",
        constant_values=0,
    )
    bias_dtype = ryzenai_onnx_utils.matcher.get_dtype(bias_gelu.input[1], extractor)
    bias_tensor = onnx.helper.make_tensor(
        bias_gelu.input[1],
        bias_dtype,
        bias_padded.shape,
        bias_padded.tobytes(),
        raw=True,
    )
    new_initializers.append(bias_tensor)

    # =========================================================================
    # OP3: Second MatMulNBits - Only update K attribute
    # =========================================================================
    ryzenai_onnx_utils.matcher.set_attribute(matmul2, "K", target_hidden_dim)

    tensors_to_clean = [matmul1.input[1], matmul1.input[2], bias_gelu.input[1]]
    for tensor_name in tensors_to_clean:
        if tensor_name in extractor.vimap:
            del extractor.vimap[tensor_name]
        tvi_to_remove = None
        for tvi in extractor.model.graph.value_info:
            if tvi.name == tensor_name:
                tvi_to_remove = tvi
                break
        if tvi_to_remove:
            extractor.model.graph.value_info.remove(tvi_to_remove)
    # return subgraph, new_initializers, None

    new_tvis = []
    old_matmul_shape = list(ryzenai_onnx_utils.matcher.get_shape(matmul1.output[0], extractor))
    new_matmul_shape = list(old_matmul_shape)
    new_matmul_shape[2] = target_hidden_dim
    new_tvis.append(ryzenai_onnx_utils.matcher.build_tvi(matmul1.output[0], extractor, shape=new_matmul_shape))

    old_bias_gelu_shape = list(ryzenai_onnx_utils.matcher.get_shape(bias_gelu.output[0], extractor))
    new_bias_gelu_shape = list(old_bias_gelu_shape)
    new_bias_gelu_shape[2] = target_hidden_dim
    new_tvis.append(ryzenai_onnx_utils.matcher.build_tvi(bias_gelu.output[0], extractor, shape=new_bias_gelu_shape))

    return subgraph, new_initializers, new_tvis


# Pattern: MatMulNBits -> BiasGelu -> MatMulNBits
#          MatMulNBits -> FastGelu -> MatMulNBits
PATTERN = [
    [
        "MatMulNBits([?,?,?], a0)",
        "BiasGelu([a0,?], a1)",
        "MatMulNBits([a1,?,?], ?)",
    ],
    [
        "MatMulNBits([?,?,?], a0)",
        "FastGelu([a0,?], a1)",
        "MatMulNBits([a1,?,?], ?)",
    ],
]

REPLACEMENT = [replacement] * len(PATTERN)
