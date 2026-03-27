# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces SSMLP and SSGMLP subgraphs with their respective custom ops.
"""

import ml_dtypes
import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def get_before_cast_outputs(ssln_1: onnx.NodeProto) -> list[str]:
    new_outputs = [ssln_1.output[0]]
    if len(ssln_1.output) == 4:
        new_outputs.append(ssln_1.output[3])
    return new_outputs


def process_ssmlp(
    subgraph: list[onnx.NodeProto], extractor: onnx.utils.Extractor
) -> tuple[list[str], list[str], onnx.NodeProto, onnx.NodeProto, onnx.NodeProto, onnx.NodeProto]:
    ssln_0 = subgraph[0]
    gate_proj = subgraph[1]
    up_proj = subgraph[4]
    down_proj = subgraph[6]
    ssln_1 = subgraph[7]

    assert len(gate_proj.input) == 6
    assert len(up_proj.input) == 6
    assert len(down_proj.input) == 6

    assert len(ssln_0.output) == 4
    # the last SSLN has a single output
    assert len(ssln_1.output) in [1, 4]

    epsilon = onnx.helper.get_node_attr_value(ssln_0, "epsilon")
    epsilon_2 = onnx.helper.get_node_attr_value(ssln_1, "epsilon")
    assert epsilon == epsilon_2

    check_biases(gate_proj, up_proj, down_proj, extractor)

    before_cast_inputs = [
        *ssln_0.input,
        # matmul initializer
        *gate_proj.input[1:4],
        *up_proj.input[1:4],
        *down_proj.input[1:4],
        # last ssln initializer
        ssln_1.input[2],
    ]
    before_cast_outputs = get_before_cast_outputs(ssln_1)

    return (
        before_cast_inputs,
        before_cast_outputs,
        gate_proj,
        up_proj,
        down_proj,
        ssln_0,
    )


def process_ssgmlp(
    subgraph: list[onnx.NodeProto], extractor: onnx.utils.Extractor
) -> tuple[list[str], list[str], onnx.NodeProto, onnx.NodeProto, onnx.NodeProto, onnx.NodeProto]:
    ssln_0 = subgraph[0]
    gate_proj = subgraph[1]
    up_proj = subgraph[2]
    down_proj = subgraph[5]
    sln_1 = subgraph[6]
    ssln_1 = subgraph[7]
    last_node = subgraph[-1]
    assert len(gate_proj.input) == 6
    assert len(up_proj.input) == 6
    assert len(down_proj.input) == 6

    assert len(ssln_0.input) == 3

    assert len(ssln_0.output) == 4
    # the last SSLN has a single output
    assert len(ssln_1.output) in [1, 4]

    epsilon_1 = onnx.helper.get_node_attr_value(ssln_0, "epsilon")
    epsilon_2 = onnx.helper.get_node_attr_value(sln_1, "epsilon")
    epsilon_3 = onnx.helper.get_node_attr_value(ssln_1, "epsilon")
    assert epsilon_1 == epsilon_2 == epsilon_3

    check_biases(gate_proj, up_proj, down_proj, extractor)

    before_cast_inputs = [
        *ssln_0.input,
        # matmul initializer
        *gate_proj.input[1:4],
        *up_proj.input[1:4],
        *down_proj.input[1:4],
        # last ssln initializer
        ssln_1.input[2],
        sln_1.input[1],
    ]

    before_cast_outputs = get_before_cast_outputs(ssln_1)
    before_cast_outputs[0] = last_node.output[0]

    return (
        before_cast_inputs,
        before_cast_outputs,
        gate_proj,
        up_proj,
        down_proj,
        ssln_0,
    )


def check_biases(
    gate_proj: onnx.NodeProto,
    up_proj: onnx.NodeProto,
    down_proj: onnx.NodeProto,
    extractor: onnx.utils.Extractor,
) -> None:
    # current SSMLP/SSGMLP custom ops requires no biases
    gate_bias = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(gate_proj.input[5], extractor)
    assert not gate_bias.any()
    up_bias = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(up_proj.input[5], extractor)
    assert not up_bias.any()
    down_bias = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(down_proj.input[5], extractor)
    assert not down_bias.any()


def add_casts(
    before_cast_inputs: list[str],
    before_cast_outputs: list[str],
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    epsilon_value: float | None = None,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto], list[str], list[str], list[onnx.TensorProto]]:
    new_nodes = []
    new_tvis = []
    initializers: list[onnx.TensorProto] = []

    pre_cast_0, pre_tvi_0 = cast.add_cast_dtype_to_bfloat16_auto(before_cast_inputs[0], pass_id, domain, extractor)
    # this is used to match and remove casts in hybrid_llm_add_cast_attributes
    pre_cast_0[0].name += ".hybrid_llm_0"
    new_nodes.extend(pre_cast_0)
    new_tvis.extend(pre_tvi_0)

    pre_cast_1, pre_tvi_1 = cast.add_cast_dtype_to_bfloat16_auto(before_cast_inputs[1], pass_id, domain, extractor)
    pre_cast_1[0].name += ".hybrid_llm_0"
    new_nodes.extend(pre_cast_1)
    new_tvis.extend(pre_tvi_1)

    post_cast_0, post_tvi_0 = cast.add_cast_bfloat16_to_dtype_auto(before_cast_outputs[0], pass_id, domain, extractor)
    post_cast_0[0].name += ".hybrid_llm_1"
    new_nodes.extend(post_cast_0)
    new_tvis.extend(post_tvi_0)

    # epsilon
    epsilon_name = f"{pass_id}_epsilon"

    epsilon_tensor = onnx.helper.make_tensor(
        name=epsilon_name,
        data_type=onnx.TensorProto.BFLOAT16,
        dims=[1],
        vals=np.array([epsilon_value], dtype=ml_dtypes.bfloat16).tolist(),
    )
    initializers.append(epsilon_tensor)
    new_tvis.append(
        onnx.helper.make_tensor_value_info(
            epsilon_name,
            onnx.TensorProto.BFLOAT16,
            [1],
        )
    )

    norm_0_fp32 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(before_cast_inputs[2], extractor).astype(
        np.float32
    )
    norm_0_bf16 = norm_0_fp32.astype(ml_dtypes.bfloat16)
    norm_0 = onnx.helper.make_tensor(
        name=before_cast_inputs[2] + ".bf16",
        data_type=onnx.TensorProto.BFLOAT16,
        dims=norm_0_bf16.shape,
        vals=norm_0_bf16.flatten().tolist(),
    )
    initializers.append(norm_0)

    if len(before_cast_outputs) > 1:
        post_cast_1, post_tvi_1 = cast.add_cast_bfloat16_to_dtype_auto(
            before_cast_outputs[1], pass_id, domain, extractor
        )
        post_cast_1[0].name += ".hybrid_llm_1"
        new_tvis.extend(post_tvi_1)
        new_nodes.extend(post_cast_1)

    new_inputs = [
        pre_cast_0[0].output[0],
        pre_cast_1[0].output[0],
        epsilon_name,
        norm_0.name,
    ]
    new_outputs = []
    if len(before_cast_outputs) > 1:
        new_outputs.append(post_cast_1[0].input[0])
    else:
        # in this case, add a dummy output for fusion compatibility
        new_outputs.append(before_cast_outputs[0] + ".dummy")
        output_0_shape = ryzenai_onnx_utils.matcher.get_shape(post_cast_0[0].output[0], extractor)
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                before_cast_outputs[0] + ".dummy", onnx.TensorProto.BFLOAT16, output_0_shape
            )
        )
    new_outputs.append(post_cast_0[0].input[0])
    return new_nodes, new_tvis, new_inputs, new_outputs, initializers


def convert_matmul_tensors(matmul: onnx.NodeProto, extractor: onnx.utils.Extractor) -> list[onnx.TensorProto]:
    weights = ryzenai_onnx_utils.matcher.get_initializer(matmul.input[1], extractor, False)

    scales_np = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(matmul.input[2], extractor)
    scales_np = scales_np.astype(np.float32)
    scales = onnx.numpy_helper.from_array(scales_np, matmul.input[2] + ".f")

    zp = ryzenai_onnx_utils.matcher.get_initializer(matmul.input[3], extractor, False)

    bias_np = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(matmul.input[5], extractor)
    bias_np = bias_np.astype(np.float32)
    bias = onnx.numpy_helper.from_array(bias_np, matmul.input[5] + ".f")

    return [bias, scales, weights, zp]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    is_ssmlp = subgraph[3].op_type != "Gelu"
    op_type = "SSMLP"

    if is_ssmlp:
        (
            before_cast_inputs,
            before_cast_outputs,
            gate_proj,
            up_proj,
            down_proj,
            ssln_0,
        ) = process_ssmlp(subgraph, extractor)
        node_name = f"ssmlp_{pass_id}"
    else:
        (
            before_cast_inputs,
            before_cast_outputs,
            gate_proj,
            up_proj,
            down_proj,
            ssln_0,
        ) = process_ssgmlp(subgraph, extractor)
        node_name = f"ssgmlp_{pass_id}"
    domain = params.get_domain(op_type)

    new_initializers = []

    gate_tensors = convert_matmul_tensors(gate_proj, extractor)
    gate_inputs = [x.name for x in gate_tensors]

    up_tensors = convert_matmul_tensors(up_proj, extractor)
    up_inputs = [x.name for x in up_tensors]

    down_tensors = convert_matmul_tensors(down_proj, extractor)
    down_inputs = [x.name for x in down_tensors]

    epsilon_value = onnx.helper.get_node_attr_value(ssln_0, "epsilon")
    new_nodes, new_tvis, new_inputs, new_outputs, new_initializers = add_casts(
        before_cast_inputs, before_cast_outputs, pass_id, domain, extractor, epsilon_value=epsilon_value
    )

    new_initializers.extend(gate_tensors)
    new_initializers.extend(up_tensors)
    new_initializers.extend(down_tensors)

    new_inputs.extend(gate_inputs)
    new_inputs.extend(up_inputs)
    new_inputs.extend(down_inputs)

    norm_1_fp32 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(before_cast_inputs[12], extractor).astype(
        np.float32
    )
    norm_1_bf16 = norm_1_fp32.astype(ml_dtypes.bfloat16)
    norm_1 = onnx.helper.make_tensor(
        name=before_cast_inputs[12] + ".bf16",
        data_type=onnx.TensorProto.BFLOAT16,
        dims=norm_1_bf16.shape,
        vals=norm_1_bf16.flatten().tolist(),
    )
    new_initializers.append(norm_1)
    new_inputs.append(norm_1.name)

    if not is_ssmlp:
        norm_0_fp32 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(before_cast_inputs[13], extractor).astype(
            np.float32
        )
        norm_0_bf16 = norm_0_fp32.astype(ml_dtypes.bfloat16)
        norm_0 = onnx.helper.make_tensor(
            name=before_cast_inputs[13] + ".bf16",
            data_type=onnx.TensorProto.BFLOAT16,
            dims=norm_0_bf16.shape,
            vals=norm_0_bf16.flatten().tolist(),
        )
        new_initializers.append(norm_0)
        new_inputs.append(norm_0.name)
    new_node = onnx.helper.make_node(op_type, inputs=new_inputs, outputs=new_outputs, name=node_name, domain=domain)

    epsilon = onnx.helper.get_node_attr_value(ssln_0, "epsilon")
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "epsilon", epsilon)

    for attr in gate_proj.attribute:
        attr.name = f"gate_{attr.name}"
    ryzenai_onnx_utils.matcher.copy_attributes(gate_proj, new_node)

    for attr in up_proj.attribute:
        attr.name = f"up_{attr.name}"
    ryzenai_onnx_utils.matcher.copy_attributes(up_proj, new_node)

    for attr in down_proj.attribute:
        attr.name = f"down_{attr.name}"
    ryzenai_onnx_utils.matcher.copy_attributes(down_proj, new_node)

    if not is_ssmlp:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "activation_type", "gelu")
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "post_feedforward_layernorm", True)
    else:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "activation_type", "silu")

    K = onnx.helper.get_node_attr_value(new_node, "up_K")
    N = onnx.helper.get_node_attr_value(new_node, "up_N")
    output_shape = list(ryzenai_onnx_utils.matcher.get_shape(gate_proj.input[0], extractor))
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "input_shape", [output_shape[1], K, N])
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "group_size", 128)
    ryzenai_onnx_utils.matcher.add_attribute(
        new_node,
        "in_dtypes",
        [
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "bfloat16",
            "float",
            "float",
            "uint8",
            "uint8",
            "float",
            "float",
            "uint8",
            "uint8",
            "float",
            "float",
            "uint8",
            "uint8",
            "bfloat16",
        ],
    )
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "out_dtypes", ["bfloat16", "bfloat16"])
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "op_version", "aie4_v1")

    new_nodes.append(new_node)

    return new_nodes, new_initializers, new_tvis


PATTERN = [
    SubPass(
        "SSMLP",
        [
            "SkipSimplifiedLayerNormalization([?,?,?], [a0,?,?,a1])",
            "MatMulNBits([a0,?,?,?], [a2])",
            "Sigmoid(a2, a3)",
            "Mul([a2,a3], a4)",
            "MatMulNBits([a0,?,?,?], [a5])",
            "Mul([a4,a5], a6)",
            "MatMulNBits([a6,?,?,?], [a7])",
            "SkipSimplifiedLayerNormalization([a1,a7,?], [?,?,?,?])",
        ],
    ),
    SubPass(
        "SSGMLP",
        [
            "SkipSimplifiedLayerNormalization([?,?,?],[a5,?,?,a7])",
            "MatMulNBits([a5,?,?,?],a11)",
            "MatMulNBits([a5,?,?,?],a15)",
            "Gelu(a11,a16)",
            "Mul([a16,a15],a17)",
            "MatMulNBits([a17,?,?,?],a21)",
            "SimplifiedLayerNormalization([a21,?],a23)",
            "SkipSimplifiedLayerNormalization([a7,a23,?],[?,?,?,?])",
        ],
    ),
]
REPLACEMENT = replacement
