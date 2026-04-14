# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Replace single-output-position Conv3d with 1×1 Conv2d.

The patch embedding Conv3d has kernel_size == stride == input spatial dims
([2, 16, 16]), so each input patch produces exactly one output pixel.
This makes it mathematically equivalent to a 1×1 convolution:

    Reshape [N,1536] → [N,3,2,16,16]
    Conv3d  [N,3,2,16,16] @ W[1024,3,2,16,16] → [N,1024,1,1,1]
    Reshape [N,1024,1,1,1] → [N,1024]

becomes:

    Reshape [N,1536] → [N,1536,1,1]
    Conv2d  [N,1536,1,1] @ W[1024,1536,1,1] → [N,1024,1,1]  (kernel=1×1, stride=1)
    Reshape [N,1024,1,1] → [N,1024]

Weight is reshaped from [1024,3,2,16,16] to [1024,1536,1,1] (flatten input
dims, add 1×1 spatial).
"""

from __future__ import annotations

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.transform.reshape import add_reshape
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Replace Reshape+Conv3d+Reshape with Reshape+Conv2d(1x1)+Reshape."""
    pre_reshape = subgraph[0]
    conv = subgraph[1]
    post_reshape = subgraph[2]

    # Validate: weight must be 5D (3D conv)
    weight_name = conv.input[1]
    if not ryzenai_onnx_utils.matcher.is_initializer(weight_name, extractor):
        return subgraph, [], None

    weight_shape = ryzenai_onnx_utils.matcher.get_shape(weight_name, extractor)
    if len(weight_shape) != 5:
        return subgraph, [], None

    # Validate: kernel_shape == strides (single-output-position conv)
    kernel_shape = None
    strides = None
    for attr in conv.attribute:
        if attr.name == "kernel_shape":
            kernel_shape = list(attr.ints)
        elif attr.name == "strides":
            strides = list(attr.ints)

    if kernel_shape is None:
        kernel_shape = list(weight_shape[2:])

    if strides is None or kernel_shape != strides:
        return subgraph, [], None

    flat_input = pre_reshape.input[0]
    final_output = post_reshape.output[0]
    has_bias = len(conv.input) >= 3 and conv.input[2] != ""

    initializers: list[onnx.TensorProto] = []
    tvis: list[onnx.ValueInfoProto] = []
    new_nodes: list[onnx.NodeProto] = []

    # ── Transform weight: [out_ch, in_ch, kD, kH, kW] → [out_ch, in_features, 1, 1] ──
    weight_np = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(weight_name, extractor)
    out_channels = weight_np.shape[0]
    in_features = int(np.prod(weight_np.shape[1:]))
    weight_4d = weight_np.reshape(out_channels, in_features, 1, 1).copy()

    weight_4d_name = weight_name + f"_{pass_id}"
    weight_4d_dtype = ryzenai_onnx_utils.matcher.get_dtype(weight_name, extractor)
    weight_4d_tvi = onnx.helper.make_tensor_value_info(weight_4d_name, weight_4d_dtype, list(weight_4d.shape))
    weight_4d_tensor = onnx.helper.make_tensor(
        weight_4d_name, weight_4d_dtype, list(weight_4d.shape), weight_4d.tobytes(), True
    )
    initializers.append(weight_4d_tensor)
    tvis.append(weight_4d_tvi)

    # ── Input reshape: [N, 1536] → [N, 1536, 1, 1] ──
    input_dtype = ryzenai_onnx_utils.matcher.get_dtype(flat_input, extractor)
    input_shape_2d = list(ryzenai_onnx_utils.matcher.get_shape(flat_input, extractor))
    input_shape_4d = input_shape_2d + [1, 1]

    in_reshape, in_reshape_tvis, in_reshape_tensor = add_reshape(
        flat_input,
        flat_input + f"_{pass_id}_4dshape",
        flat_input + f"_{pass_id}_4d",
        input_dtype,
        input_shape_2d,
        input_shape_4d,
        name=conv.name + f"_{pass_id}_in_reshape",
    )
    new_nodes.append(in_reshape)
    tvis.extend(in_reshape_tvis)
    initializers.append(in_reshape_tensor)

    # ── Conv2d 1×1: [N, 1536, 1, 1] → [N, 1024, 1, 1] ──
    conv_out_name = conv.output[0] + f"_{pass_id}_conv1x1"
    conv_inputs = [in_reshape.output[0], weight_4d_name]
    if has_bias:
        conv_inputs.append(conv.input[2])

    conv_node = onnx.helper.make_node(
        "Conv",
        inputs=conv_inputs,
        outputs=[conv_out_name],
        name=conv.name,
        kernel_shape=[1, 1],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
        group=1,
    )
    new_nodes.append(conv_node)

    # ── Output reshape: [N, 1024, 1, 1] → [N, 1024] ──
    conv_out_dtype = ryzenai_onnx_utils.matcher.get_dtype(conv.output[0], extractor)
    conv_out_shape_4d = [input_shape_2d[0], out_channels, 1, 1]
    conv_out_shape_2d = [input_shape_2d[0], out_channels]

    out_reshape, out_reshape_tvis, out_reshape_tensor = add_reshape(
        conv_out_name,
        final_output + f"_{pass_id}_2dshape",
        final_output,
        conv_out_dtype,
        conv_out_shape_4d,
        conv_out_shape_2d,
        name=conv.name + f"_{pass_id}_out_reshape",
    )
    new_nodes.append(out_reshape)
    tvis.extend(out_reshape_tvis)
    initializers.append(out_reshape_tensor)

    return new_nodes, initializers, tvis


PATTERN = ["Reshape(?, b0)", "Conv(b0, b1)", "Reshape(b1, ?)"]
REPLACEMENT = replacement
