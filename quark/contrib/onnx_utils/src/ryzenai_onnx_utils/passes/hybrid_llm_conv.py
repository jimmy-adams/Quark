# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces the CPU Conv operator with a custom operator version.
"""

import onnx
from onnx import onnx_ml_pb2 as onnx_pb

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.hybrid_llm
from ryzenai_onnx_utils.typing import PassOutputArgs


def swap_shape_dims(extractor: onnx.utils.Extractor, name: str, i: int, j: int):
    tvi = ryzenai_onnx_utils.matcher.get_tvi(name, extractor)
    shape = tvi.type.tensor_type.shape
    dims = shape.dim

    if max(i, j) >= len(dims):
        raise IndexError(f"Rank {len(dims)} < requested dims {i},{j}")

    di = onnx_pb.TensorShapeProto.Dimension()
    dj = onnx_pb.TensorShapeProto.Dimension()
    di.CopyFrom(dims[i])
    dj.CopyFrom(dims[j])

    dims[i].CopyFrom(dj)
    dims[j].CopyFrom(di)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    transpose1, split, mul1, concat, slice1, conv, slice2, mul2, transpose2 = subgraph

    # drop transposes
    split.input[0] = transpose1.input[0]
    mul2.output[0] = transpose2.output[0]

    # fix split
    ryzenai_onnx_utils.matcher.set_attribute(
        split, "axis", int(ryzenai_onnx_utils.matcher.get_attribute(split, "axis")) + 1
    )
    swap_shape_dims(extractor, split.output[0], 1, 2)
    swap_shape_dims(extractor, split.output[1], 1, 2)
    swap_shape_dims(extractor, split.output[2], 1, 2)

    # fix mul1
    swap_shape_dims(extractor, mul1.output[0], 1, 2)

    # fix concat
    ryzenai_onnx_utils.matcher.set_attribute(
        concat, "axis", int(ryzenai_onnx_utils.matcher.get_attribute(split, "axis")) - 1
    )
    swap_shape_dims(extractor, concat.input[0], 1, 2)
    swap_shape_dims(extractor, concat.output[0], 1, 2)

    # fix slice1
    const_one_node, const_one_tvi = ryzenai_onnx_utils.matcher.get_integer_const_by_value(1, extractor)
    slice1.input[3] = "const_1"
    swap_shape_dims(extractor, slice1.output[0], 1, 2)

    # add conv+slice
    new_conv = onnx.helper.make_node(
        "Conv",
        inputs=conv.input,
        outputs=slice2.output,
        name=conv.name + f"_{pass_id}",
        domain=params.get_domain(conv.op_type),
    )
    ryzenai_onnx_utils.matcher.copy_attributes(conv, new_conv)

    return (
        [n for n in [split, mul1, concat, slice1, new_conv, mul2, const_one_node] if n],
        [],
        [t for t in [const_one_tvi] if t],
    )


REPLACEMENT = replacement
PATTERN = [
    "Transpose(?, transpose_out)",
    "Split([transpose_out, ?], [split_out0, split_out1, split_out2])",
    "Mul([split_out0, split_out2], mul1_out)",
    "Concat([?, mul1_out], concat_out)",
    "Slice([concat_out, ?, ?, ?], ?)",
    "Conv([concat_out, ?], conv_out)",
    "Slice([conv_out, ?, ?, ?], slice2_out)",
    "Mul([split_out1, slice2_out], mul2_out)",
    "Transpose(mul2_out, ?)",
]
