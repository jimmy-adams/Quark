# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.


from functools import reduce
from operator import mul
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    find_initializers_by_nodes,
    get_attribute,
    get_dtype,
    get_initializer_as_numpy,
    get_shape,
    get_shapes,
    has_multiple_successors,
)
from ryzenai_onnx_utils.partitioner import get_dynamic_shape_candidate
from ryzenai_onnx_utils.passes.sd3.whitebox_checker import (
    WhiteboxBasePass,
    register_whitebox_pass,
)
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype,
    add_cast_dtype_to_bfloat16,
)
from ryzenai_onnx_utils.typing import PassOutputArgs


@register_whitebox_pass("SDMulAdd")
class SDMulAddPass(WhiteboxBasePass):
    whitebox_flow_op_type: str = "MulAdd"

    @staticmethod
    def is_supported_shape(op_namespace: str, check_shapes: dict[str, Any]) -> bool:
        supported_shapes = {
            "sd3": {
                # mmdit 512
                ((2, 1024, 1536), (2, 1, 1536), (2, 1024, 1536)),
                ((2, 1024, 1536), (2, 1, 1536), (2, 1, 1536)),
                # mmdit 1024
                ((2, 4096, 1536), (2, 1, 1536), (2, 1, 1536)),
                ((2, 4096, 1536), (2, 1, 1536), (2, 4096, 1536)),
            },
        }
        a_shape = tuple(check_shapes["input_shape"][0])
        b_shape = tuple(check_shapes["input_shape"][1])
        c_shape = tuple(check_shapes["input_shape"][2])
        return (a_shape, b_shape, c_shape) in supported_shapes[op_namespace]

    @staticmethod
    def get_input_output_shapes(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> dict[str, Any]:
        shape_lists: dict[str, Any] = {
            "input_shape": [
                get_attribute(node, "a_shape"),
                get_attribute(node, "b_shape"),
                get_attribute(node, "c_shape"),
            ],
            "output_shape": [
                get_attribute(node, "d_shape"),
            ],
        }
        return shape_lists


def get_mul_add_slice_inputs(
    mul_node: onnx.NodeProto, add_node: onnx.NodeProto, extractor: onnx.utils.Extractor, attributes: dict[str, Any]
) -> list[str] | None:
    mul_input, mul_init = (
        (mul_node.input[0], mul_node.input[1])
        if ryzenai_onnx_utils.matcher.is_initializer(mul_node.input[1], extractor)
        else (mul_node.input[1], mul_node.input[0])
    )

    add_input, add_init = (
        (add_node.input[0], add_node.input[1])
        if ryzenai_onnx_utils.matcher.is_initializer(add_node.input[1], extractor)
        else (add_node.input[1], add_node.input[0])
    )

    mul_out = mul_node.output[0]
    if mul_out != add_input:
        return None

    return [mul_input, mul_init, add_init]


def get_mul_add_slice_outputs(
    slice_nodes: list[onnx.NodeProto], extractor: onnx.utils.Extractor, attributes: dict[str, Any]
) -> list[str] | None:
    input_shapes = [get_shape(slice_node.input[0], extractor) for slice_node in slice_nodes]
    output_shapes = [get_shape(slice_node.output[0], extractor) for slice_node in slice_nodes]
    starts = [get_initializer_as_numpy(slice_node.input[1], extractor)[0] for slice_node in slice_nodes]
    ends = [get_initializer_as_numpy(slice_node.input[2], extractor)[0] for slice_node in slice_nodes]
    axes = [get_initializer_as_numpy(slice_node.input[3], extractor)[0] for slice_node in slice_nodes]
    output_names = [slice_node.output[0] for slice_node in slice_nodes]

    if (
        not all(input_shape == input_shapes[0] for input_shape in input_shapes)
        or not all(output_shape == output_shapes[0] for output_shape in output_shapes)
        or not all(axe == axes[0] for axe in axes)
        or not all(sorted(starts)[i] == i for i in range(input_shapes[0][axes[0]]))
        or not all(sorted(ends)[i] == i + 1 for i in range(input_shapes[0][axes[0]]))
    ):
        return None
    return output_names


def is_supported_pattern_with_slice(
    mul_node: onnx.NodeProto,
    add_node: onnx.NodeProto,
    slice_nodes: list[onnx.NodeProto],
    op_namespace: str,
    extractor: onnx.utils.Extractor,
    attributes: dict[str, Any],
) -> bool:
    if len(mul_node.input) != 2 or len(add_node.input) != 2:
        return False
    if has_multiple_successors(mul_node.output[0], extractor.graph):
        return False

    mul_init = find_initializers_by_nodes(extractor, mul_node, False)
    add_init = find_initializers_by_nodes(extractor, add_node, False)
    if not len(mul_init) or not len(add_init):
        return False

    inputs = get_mul_add_slice_inputs(mul_node, add_node, extractor, attributes)
    outputs = get_mul_add_slice_outputs(slice_nodes, extractor, attributes)
    if inputs is None or outputs is None:
        return False

    return True


def reorder_slice_nodes(
    slice_nodes: list[onnx.NodeProto], extractor: onnx.utils.Extractor
) -> list[onnx.NodeProto] | None:
    starts = [get_initializer_as_numpy(slice_node.input[1], extractor)[0] for slice_node in slice_nodes]
    ends = [get_initializer_as_numpy(slice_node.input[2], extractor)[0] for slice_node in slice_nodes]
    sorted_pairs_by_start = sorted(zip(starts, slice_nodes, strict=False), key=lambda x: x[0])
    sorted_pairs_by_ends = sorted(zip(ends, slice_nodes, strict=False), key=lambda x: x[0])
    sorted_by_start = [pair[1] for pair in sorted_pairs_by_start]
    sorted_by_end = [pair[1] for pair in sorted_pairs_by_ends]
    assert sorted_by_start == sorted_by_end, "Reordered Slice nodes should be solid"
    return sorted_by_start


def float_to_bfloat16(x: npt.NDArray[np.float32]) -> npt.NDArray[np.uint16]:
    val = np.frombuffer(np.float32(x).tobytes(), dtype=np.uint32).reshape(x.shape)
    bfloat16_values = (val >> 16).astype(np.uint16)
    return bfloat16_values


def transform_constants_from_fp32_to_bfloat16(
    input_names: list[str],
    new_tvis: list[onnx.ValueInfoProto],
    new_inits: list[onnx.TensorProto],
    pass_id: str,
    extractor: onnx.utils.Extractor,
):
    for idx, input_name in enumerate(input_names):
        if (
            ryzenai_onnx_utils.matcher.is_initializer(input_name, extractor)
            and ryzenai_onnx_utils.matcher.get_dtype(input_name, extractor) == onnx.TensorProto.FLOAT
        ):
            new_input_name = input_name + f".bf16.{pass_id}"
            input_names[idx] = new_input_name  # update input_names list

            init_data = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(input_name, extractor)
            new_init_data = float_to_bfloat16(init_data)

            new_init_dtype = onnx.TensorProto.BFLOAT16
            new_init_shape = ryzenai_onnx_utils.matcher.get_shape(input_name, extractor)
            new_init_tvi = onnx.helper.make_tensor_value_info(new_input_name, new_init_dtype, new_init_shape)
            new_init_tensor = onnx.helper.make_tensor(
                new_input_name, new_init_dtype, new_init_shape, new_init_data.tobytes(), True
            )
            new_tvis.append(new_init_tvi)
            new_inits.append(new_init_tensor)


def get_mul_add_inputs(
    mul_node: onnx.NodeProto, add_node: onnx.NodeProto, extractor: onnx.utils.Extractor, attributes: dict[str, Any]
) -> list[str] | None:
    mul_out = mul_node.output[0]
    add_inputs = add_node.input
    if mul_out not in add_inputs:
        return None

    residual = add_inputs[0] if add_inputs[1] == mul_out else add_inputs[1]

    mul_input_shapes = get_shapes(mul_node.input, extractor)
    candidates = get_dynamic_shape_candidate(mul_input_shapes, attributes)
    # the larger product first
    sorted_input_shapes = sorted(candidates[0], key=lambda x: reduce(mul, x), reverse=True)
    if candidates[0] != sorted_input_shapes:
        mul_node.input[0], mul_node.input[1] = mul_node.input[1], mul_node.input[0]

    return [mul_node.input[0], mul_node.input[1], residual]


def is_supported_pattern(
    mul_node: onnx.NodeProto,
    add_node: onnx.NodeProto,
    op_namespace: str,
    extractor: onnx.utils.Extractor,
    attributes: dict[str, Any],
) -> bool:
    if len(mul_node.input) != 2 or len(add_node.input) != 2:
        return False
    if has_multiple_successors(mul_node.output[0], extractor.graph):
        return False
    add_init = find_initializers_by_nodes(extractor, add_node, False)
    if len(add_init):
        return False

    inputs = get_mul_add_inputs(mul_node, add_node, extractor, attributes)
    if inputs is None:
        return False

    try:
        input_shapes = tuple(get_shape(name, extractor) for name in inputs)
    except Exception:
        return False

    # filter 'muladd' in sequence.
    # - dynamic model: max_length in input_shape
    # - static model(Hardcoded):
    #   1. input_shapes: ((2, 160, 1536), (2, 1, 1536), (2, 160, 1536))
    #   2. input_shapes: ((2, 160, 1536), (2, 1, 1536), (2, 1, 1536))
    # ruff: noqa: SIM103
    if any(
        (isinstance(x, str) and ("max_length" in x)) for input_shape in input_shapes for x in input_shape
    ) or input_shapes[0] == (2, 160, 1536):
        return False

    return True


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # TODO: This optimization is currently disabled for dynamic shape models.
    if "dynamic_shape_list" in params.attributes and params.attributes["dynamic_shape_list"]:
        return subgraph, [], None

    domain = params.get_domain("SDMulAdd")
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    mul_node, add_node = subgraph[:2]

    if len(subgraph) > 2:
        assert len(subgraph) == 8, "Only mul_add with 6 slices is currently supported"
        slice_nodes = subgraph[2:]
        if not is_supported_pattern_with_slice(
            mul_node, add_node, slice_nodes, op_namespace, extractor, params.attributes
        ):
            return subgraph, [], None
        slice_nodes = reorder_slice_nodes(slice_nodes, extractor)
        input_names = get_mul_add_slice_inputs(mul_node, add_node, extractor, params.attributes)
        output_names = get_mul_add_slice_outputs(slice_nodes, extractor, params.attributes)
        assert input_names is not None, "Input names should not be None"
        assert output_names is not None, "Output names should not be None"
        input_shapes = [get_shape(name, extractor) for name in input_names]
        output_shapes = [get_shape(name, extractor) for name in output_names]
    else:
        if not is_supported_pattern(mul_node, add_node, op_namespace, extractor, params.attributes):
            return subgraph, [], None
        input_names = get_mul_add_inputs(mul_node, add_node, extractor, params.attributes)
        output_names = [add_node.output[0]]
        assert input_names is not None, "Input names should not be None"
        input_shapes = [get_shape(name, extractor) for name in input_names]
        output_shapes = [get_shape(add_node.output[0], extractor)]

    new_tvis = []
    new_inits = []
    new_nodes = []
    new_inputs = []

    transform_constants_from_fp32_to_bfloat16(input_names, new_tvis, new_inits, pass_id, extractor)
    new_inits_dtype = {new_init.name: new_init.data_type for new_init in new_inits}

    for input_name, input_shape in zip(input_names, input_shapes, strict=True):
        if input_name in [tvi.name for tvi in extractor.model.graph.value_info]:
            input_dtype = get_dtype(input_name, extractor)
        elif input_name in new_inits_dtype:
            input_dtype = new_inits_dtype[input_name]
        else:
            raise AssertionError(f"The value_info {input_name} is not found.")

        if input_dtype != onnx.TensorProto.BFLOAT16:
            pre_cast_output = input_name + f".out{pass_id}"
            pre_cast, pre_cast_tvi = add_cast_dtype_to_bfloat16(
                input_name,
                pre_cast_output,
                input_shape,
                domain,
                input_dtype,
            )
            new_tvis.extend(pre_cast_tvi)
            new_nodes.extend(pre_cast)
            new_inputs.append(pre_cast_output)
        else:
            new_inputs.append(input_name)

    sd_output_names = [output_name + f".out{pass_id}" for output_name in output_names]
    sd_mul_add_node = onnx.helper.make_node(
        "SDMulAdd",
        inputs=new_inputs,
        outputs=sd_output_names,
        domain=domain,
        name=mul_node.name + f"_{pass_id}",
    )

    for attr_name, shape in zip(
        ["a_shape", "b_shape", "c_shape", "d_shape"],
        input_shapes + [output_shapes[0]],
        strict=True,
    ):
        add_attribute(sd_mul_add_node, attr_name, shape)

    add_attribute(sd_mul_add_node, "in_dtypes", ["bfloat16", "bfloat16", "bfloat16"])
    add_attribute(sd_mul_add_node, "out_dtypes", ["bfloat16"])
    if len(subgraph) > 2:
        assert len(subgraph) == 8
        axes = get_initializer_as_numpy(slice_nodes[0].input[3], extractor)[0]
        steps = get_initializer_as_numpy(slice_nodes[0].input[4], extractor)[0] if len(slice_nodes[0].input) > 4 else 1
        add_attribute(sd_mul_add_node, "ofm_slice", True)
        add_attribute(sd_mul_add_node, "ofm_slice_axes", axes)
        add_attribute(sd_mul_add_node, "ofm_slice_steps", steps)
    new_nodes.append(sd_mul_add_node)

    for output_name, output_shape, sd_output_name in zip(output_names, output_shapes, sd_output_names, strict=True):
        post_cast, post_cast_tvi = add_cast_bfloat16_to_dtype(
            sd_output_name,
            output_name,
            output_shape,
            domain,
            get_dtype(output_name, extractor),
        )
        new_tvis.extend(post_cast_tvi)
        new_nodes.extend(post_cast)

    return new_nodes, new_inits, new_tvis


PATTERN = [
    [
        "Mul([?,?], b0)",
        "Add([b0,?], b1)",
        "Slice([b1,?], ?)",
        "Slice([b1,?], ?)",
        "Slice([b1,?], ?)",
        "Slice([b1,?], ?)",
        "Slice([b1,?], ?)",
        "Slice([b1,?], ?)",
    ],
    ["Mul([?,?], b0)", "Add([?,b0], ?)"],
    ["Mul([?,?], b0)", "Add([b0,?], ?)"],
]

REPLACEMENT = [replacement] * len(PATTERN)
