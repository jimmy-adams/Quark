# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass normalizes MatMulNBits by adding in any optional inputs that the
downstream passes/custom ops expect. In particular, it adds the optional qzeros
argument if it's missing and checks that there's no existing group ID or bias
already.
"""

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def create_empty_bias_tensor(matmul: onnx.NodeProto, extractor: onnx.utils.Extractor) -> onnx.TensorProto:
    n = onnx.helper.get_node_attr_value(matmul, "N")
    dtype = ryzenai_onnx_utils.matcher.get_dtype(matmul.input[0], extractor)
    empty_bias = np.zeros([n], onnx.helper.tensor_dtype_to_np_dtype(dtype))
    empty_bias_tensor = onnx.numpy_helper.from_array(
        empty_bias,
        ryzenai_onnx_utils.matcher.input_name_from_node_name(matmul.name, "bias"),
    )
    return empty_bias_tensor


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    matmul = subgraph[0]
    add = subgraph[1] if len(subgraph) > 1 else None
    input_num = len(matmul.input)
    assert input_num <= 6, f"MatMulNBits {matmul.name} has more than 6 inputs"

    # inputs for matmulnbits
    # A: input tensor, unquantized, T1
    # B: weight quantized packed tensor, T2
    # scales: quantization scale, T1
    # zero points: optional, present with AWQ
    # group idx: optional
    # bias: optional

    def _get_input(idx: int) -> str:
        if idx >= input_num:
            return ""
        return matmul.input[idx]

    def _has_input(idx: int) -> bool:
        return bool(_get_input(idx))

    scales_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[2], extractor)
    qzeros_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[3], extractor) if _has_input(3) else None
    # Desired case: scales and qzeros already 1D, qzeros and bias are present (non-empty names).
    # Note: group_idx may legitimately be empty (unsupported downstream); keep as-is.
    if len(scales_shape) == 1 and _has_input(3) and len(qzeros_shape) == 1 and _has_input(5):
        return subgraph, [], None

    new_inputs = matmul.input[:3]
    new_initializers = []

    if len(scales_shape) != 1:
        # NPU flow assumes 1D scales, so reshape if needed
        scales = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(matmul.input[2], extractor)
        new_scale_name = matmul.input[2] + ".1d"
        new_initializers.append(onnx.numpy_helper.from_array(scales.reshape(-1), new_scale_name))
        new_inputs[2] = new_scale_name

    # Here, MatMulNBits has weights and scales but no qzeros input (symmetric quantization).
    #
    # Downstream NPU flows are simpler when a qzeros tensor is always present, so we synthesize
    # a packed qzeros blob representing the default MatMulNBits zero-point = 2**(bits-1).
    # This increases memory but avoids brittle special-casing later.
    qzeros_name = _get_input(3)
    if not qzeros_name:
        # If input zero_points is stored as uint8_t it has the same
        # packing method as input B. - [N * CeilDiv(n_blocks_per_col * bits, 8)]
        # e.g. for N = 4608, K = 4096, block_size = 128, bits = 4 this gives it size of
        # n_blocks_per_col = (K + block_size - 1) / block_size = 32
        # 4608 * CeilDiv(32 * 4, 8) = 4608 * 16 = 73728

        n = onnx.helper.get_node_attr_value(matmul, "N")
        k = onnx.helper.get_node_attr_value(matmul, "K")
        bits = onnx.helper.get_node_attr_value(matmul, "bits")
        block_size = onnx.helper.get_node_attr_value(matmul, "block_size")

        zero_points_np = ryzenai_onnx_utils.matcher.make_default_packed_qzeros(
            bits=int(bits),
            block_size=int(block_size),
            k=int(k),
            n=int(n),
        )
        if zero_points_np is None:
            raise ValueError(
                f"Failed to create default packed qzeros for MatMulNBits {matmul.name} "
                f"with bits={int(bits)}, block_size={int(block_size)}, k={int(k)}, n={int(n)}"
            )

        zero_points_tensor_name = ryzenai_onnx_utils.matcher.input_name_from_node_name(matmul.name, "qzeros")
        new_inputs.append(zero_points_tensor_name)
        new_initializers.append(
            onnx.helper.make_tensor(
                zero_points_tensor_name,
                onnx.TensorProto.UINT8,
                zero_points_np.shape,
                zero_points_np,
            )
        )
    else:
        if len(qzeros_shape) != 1:
            # NPU flow assumes 1D qzeros (same convention as scales), so reshape if needed
            qzeros = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(qzeros_name, extractor)
            new_qzeros_name = qzeros_name + ".1d"
            new_initializers.append(onnx.numpy_helper.from_array(qzeros.reshape(-1), new_qzeros_name))
            new_inputs.append(new_qzeros_name)
        else:
            new_inputs.append(qzeros_name)

    # here, matmulnbits has zero points but no group_idx. The custom op implementation
    # does not currently support group_idx downstream so this will be removed if
    # the op is changed to the custom domain. For now, just add a placeholder.
    #
    # IMPORTANT: If the original node already has a group_idx input, preserve it.
    # Dropping it changes the input ordering and can also accidentally drop a valid bias
    # input in the 6-input form.
    group_idx_name = _get_input(4)
    new_inputs.append(group_idx_name)

    new_nodes = []

    new_outputs = matmul.output
    keep_add = False

    without_bias = False
    skip_empty_bias = params.get_bool_attr("skip_empty_matmulnbits_bias", False)
    bias_name = _get_input(5)
    if bias_name:
        # Bias already present. We may still see a following Add (residual/pos-embed),
        # so keep it as-is.
        new_inputs.append(bias_name)
        if add is not None:
            keep_add = True
    elif add is not None:
        # Bias missing/empty, but there's an Add after. If it adds an initializer
        # constant, treat it as bias and fuse; otherwise, keep the Add.
        is_init0 = ryzenai_onnx_utils.matcher.is_initializer(add.input[0], extractor)
        is_init1 = ryzenai_onnx_utils.matcher.is_initializer(add.input[1], extractor)
        if is_init0 and not is_init1:
            # Canonicalize so an initializer bias is on input[1].
            add.input[0], add.input[1] = add.input[1], add.input[0]
            is_init1 = True

        if is_init1:
            new_inputs.append(add.input[1])
            new_outputs = add.output
        else:
            empty_bias_tensor = create_empty_bias_tensor(matmul, extractor)
            new_inputs.append(empty_bias_tensor.name)
            new_initializers.append(empty_bias_tensor)
            keep_add = True
            without_bias = True
    else:
        empty_bias_tensor = create_empty_bias_tensor(matmul, extractor)
        new_inputs.append(empty_bias_tensor.name)
        new_initializers.append(empty_bias_tensor)
        without_bias = True

    new_node_name = matmul.name
    # Find indices of "layers" and "MatMulNBits" in the node name
    layers_index = matmul.name.find("layers")
    matmulnbits_index = matmul.name.find("MatMul")
    if layers_index != -1 and matmulnbits_index != -1:
        new_node_name = new_node_name[layers_index : matmulnbits_index - 1].replace("/", ".")

    new_node = onnx.helper.make_node(
        "MatMulNBits",
        inputs=new_inputs,
        outputs=new_outputs,
        name=new_node_name,
        domain=matmul.domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(matmul, new_node)
    if skip_empty_bias:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "without_bias", without_bias)
    new_nodes.append(new_node)

    if keep_add:
        assert add is not None
        new_nodes.append(add)

    return new_nodes, new_initializers, None


PATTERN = [
    ["MatMulNBits([?,?,?,?], [a0])", "Add([a0,?], ?)"],
    ["MatMulNBits([?,?,?,?], [a0])", "Add([?,a0], ?)"],
    ["MatMulNBits([?,?,?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
