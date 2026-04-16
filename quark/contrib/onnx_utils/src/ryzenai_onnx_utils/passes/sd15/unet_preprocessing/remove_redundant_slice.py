# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_redundant_slice(concat, slice0, slice1, extractor):
    if any(
        node.op_type != "Slice"
        for node in ryzenai_onnx_utils.matcher.find_nodes_by_input(concat.output[0], extractor.graph)
    ):
        return False
    concat_in_shapes = ryzenai_onnx_utils.matcher.get_shapes(concat.input, extractor)
    concat_out_shape = ryzenai_onnx_utils.matcher.get_shape(concat.output[0], extractor)
    concat_axis = onnx.helper.get_node_attr_value(concat, "axis")
    concat_axis = concat_axis if concat_axis >= 0 else concat_axis + len(concat_out_shape)
    starts0 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice0.input[1], extractor)
    ends0 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice0.input[2], extractor).copy()
    axes0 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice0.input[3], extractor)
    steps0 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice0.input[4], extractor)
    starts1 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice1.input[1], extractor)
    ends1 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice1.input[2], extractor).copy()
    axes1 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice1.input[3], extractor)
    steps1 = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice1.input[4], extractor)
    if steps0 != steps1 or set(steps0) != {1}:
        return (None, None)
    if axes0 != axes1 or len(axes0) != 1 or axes0 != concat_axis:
        return (None, None)
    ends0 = np.clip(ends0, 0, concat_out_shape[concat_axis])
    ends1 = np.clip(ends1, 0, concat_out_shape[concat_axis])
    concat_windows = []
    cur_start = 0
    for in_shape in concat_in_shapes:
        concat_windows.append((cur_start, cur_start + in_shape[concat_axis]))
        cur_start += in_shape[concat_axis]
    if (*starts0, *ends0) not in concat_windows or (
        *starts1,
        *ends1,
    ) not in concat_windows:
        return (None, None)
    return (
        concat_windows.index((*starts0, *ends0)),
        concat_windows.index((*starts1, ends1)),
    )


def is_single_redundant_slice(slice, extractor):
    """Check if a Slice operation is redundant by slicing the entire input tensor.

    Args:
        slice: ONNX Slice node to check.
        extractor: ONNX model extractor for accessing graph information.

    Returns:
        bool: True if the slice operation is redundant (slices the entire input), False otherwise.
    """
    if not ryzenai_onnx_utils.matcher.is_initializer(slice.input[1], extractor):
        return False
    slice_start = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice.input[1], extractor)
    if not ryzenai_onnx_utils.matcher.is_initializer(slice.input[2], extractor):
        return False
    slice_end = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice.input[2], extractor)
    if len(slice.input) > 3:
        if not ryzenai_onnx_utils.matcher.is_initializer(slice.input[3], extractor):
            return False
        slice_axis = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice.input[3], extractor)
    else:
        slice_axis = [1]
    if len(slice.input) > 4:
        if not ryzenai_onnx_utils.matcher.is_initializer(slice.input[4], extractor):
            return False
        slice_step = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slice.input[4], extractor)
    else:
        slice_step = [1]
    slice_input_shape = ryzenai_onnx_utils.matcher.get_shape(slice.input[0], extractor)
    slice_end = np.clip(slice_end, 0, slice_input_shape[slice_axis[0]])
    return not (
        slice_start != [0]
        or slice_end != [slice_input_shape[slice_axis[0]]]
        or slice_step != [1]
        or len(slice_step) != 1
    )


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    if len(subgraph) == 3:
        (concat, slice0, slice1) = subgraph
    else:
        concat = None
        slice0 = subgraph[0]
        slice1 = subgraph[0]
    if concat is not None:
        concat_index = is_redundant_slice(concat, slice0, slice1, extractor)
        if concat_index == (None, None):
            return subgraph, [], None
        slice0_fanouts = ryzenai_onnx_utils.matcher.find_nodes_by_input(slice0.output[0], extractor.graph)
        slice1_fanouts = ryzenai_onnx_utils.matcher.find_nodes_by_input(slice1.output[0], extractor.graph)
        for slice0_fanout in slice0_fanouts:
            for i, inp in enumerate(slice0_fanout.input):
                if slice0.output[0] == inp:
                    slice0_fanout.input[i] = concat.input[concat_index[0]]
        for slice1_fanout in slice1_fanouts:
            for i, inp in enumerate(slice1_fanout.input):
                if slice1.output[0] == inp:
                    slice1_fanout.input[i] = concat.input[concat_index[1]]
    else:
        if not is_single_redundant_slice(slice0, extractor):
            return subgraph, [], None
        slice_fanouts = ryzenai_onnx_utils.matcher.find_nodes_by_input(slice0.output[0], extractor.graph)
        for slice_fanout in slice_fanouts:
            for i, inp in enumerate(slice_fanout.input):
                if slice0.output[0] == inp:
                    slice_fanout.input[i] = slice0.input[0]
    return None, [], None


PATTERN = [
    [
        "Concat([?,?], b0)",
        "Slice([b0], b1)",
        "Slice([b0], b2)",
    ],
    ["Slice([?], b0)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
