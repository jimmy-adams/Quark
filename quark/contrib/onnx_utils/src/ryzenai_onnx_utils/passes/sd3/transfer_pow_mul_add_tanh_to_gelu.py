# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.


import math

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def is_supported_pattern(extractor, pow, mul, add, tanh) -> bool:
    try:
        pow_dynamic_idx, pow_const_idx = ryzenai_onnx_utils.matcher.get_commutative_initializer_indices(pow, extractor)
    except ValueError:
        return False
    exp = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(pow.input[pow_const_idx], extractor)

    if exp.item() != 3:
        return False

    mul2, mul3, mul4, mul5 = mul
    mul_inputs = [x.input for x in mul]
    add_inputs = [x.input for x in add]
    if any(len(x) != 2 for x in mul_inputs):
        return False
    if any(len(x) != 2 for x in add_inputs):
        return False

    if not (pow.input[pow_dynamic_idx] in mul4.input and pow.input[pow_dynamic_idx] in add[0].input):
        return False

    try:
        _, mul2_const_idx = ryzenai_onnx_utils.matcher.get_commutative_initializer_indices(mul2, extractor)
    except ValueError:
        return False
    mul2_value = ryzenai_onnx_utils.matcher.get_initializer_or_const(mul2.input[mul2_const_idx], extractor)
    try:
        _, mul3_const_idx = ryzenai_onnx_utils.matcher.get_commutative_initializer_indices(mul3, extractor)
    except ValueError:
        return False
    mul3_value = ryzenai_onnx_utils.matcher.get_initializer_or_const(mul3.input[mul3_const_idx], extractor)
    try:
        _, add1_const_idx = ryzenai_onnx_utils.matcher.get_commutative_initializer_indices(add[1], extractor)
    except ValueError:
        return False
    add1_value = ryzenai_onnx_utils.matcher.get_initializer_or_const(add[1].input[add1_const_idx], extractor)

    # because of commutativity, the const value could be in either mul, depending on the graph.
    try:
        _, mul4_const_idx = ryzenai_onnx_utils.matcher.get_commutative_initializer_indices(mul4, extractor)
        mul_const = mul4.input[mul4_const_idx]
    except ValueError:
        mul_const = None

    if mul_const is None:
        _, mul5_const_idx = ryzenai_onnx_utils.matcher.get_commutative_initializer_indices(mul5, extractor)
        mul_const = mul5.input[mul5_const_idx]
    mul5_value = ryzenai_onnx_utils.matcher.get_initializer_or_const(mul_const, extractor)

    # https://pytorch.org/docs/stable/generated/torch.nn.GELU.html
    # GELU(x) when the approxiamate argument is tanh, Gelu is estimated with
    # GELU(x) = 0.5x * (1 + Tanh(sqrt(2./pi * (x + 0.044715 * x^3))))
    return not (
        math.fabs(mul2_value - 0.0447) > 3e-3
        # check if the const is either equal to sqrt(2/pi) or 2/pi, either could
        # be true depending on the pattern
        or not (math.fabs(mul3_value - math.sqrt(2.0 / math.pi)) > 3e-3 and math.fabs(mul3_value - (2.0 / math.pi)))
        or add1_value != 1
        or math.fabs(mul5_value - 0.5) > 1e-5
    )


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    if len(subgraph) == 8:
        (pow0, mul2, add0, mul3, tanh, add1, mul4, mul5) = subgraph
    else:
        (pow0, mul2, add0, _sqrt, mul3, tanh, add1, mul4, mul5) = subgraph
    if not is_supported_pattern(extractor, pow0, [mul2, mul3, mul4, mul5], [add0, add1], tanh):
        return subgraph, [], None
    # create gelu node
    name_prefix = tanh.name if tanh.name else "Gelu"
    gelu_node = onnx.helper.make_node(
        "Gelu",
        inputs=[pow0.input[0]],
        outputs=mul5.output,
        name=name_prefix + f"_{pass_id}",
        domain="com.microsoft",
    )
    ryzenai_onnx_utils.matcher.set_attribute(gelu_node, "approximate", "tanh")

    return [gelu_node], [], []


PATTERN = [
    SubPass(
        "Add",
        [
            "Pow([?,?], b0)",
            "Mul([b0,?], b1)",
            "Add([?,b1],b2)",
            "Mul([?,b2], b3)",
            "Tanh([b3], b4)",
            "Add([?,b4],b5)",
            "Mul([?,b5],b6)",
            "Mul([?,b6],?)",
        ],
    ),
    SubPass(
        "Sum",
        [
            "Pow([?,?], b0)",
            "Mul([?,b0], b1)",
            "Sum([?,b1],b2)",
            "Sqrt(?, a1)",
            "Mul([a1,b2], b3)",
            "Tanh([b3], b4)",
            "Sum([?,b4],b5)",
            "Mul([?,?],a2)",
            "Mul([a2,b5],?)",
        ],
    ),
]
REPLACEMENT = [replacement] * 2
