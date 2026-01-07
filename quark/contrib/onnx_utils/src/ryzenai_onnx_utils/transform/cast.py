# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import numpy as np
import onnx

from ryzenai_onnx_utils.matcher import add_attribute, get_attribute, get_dtype, get_shape
from ryzenai_onnx_utils.passes.sd3.whitebox_checker import (
    WhiteboxBasePass,
    register_whitebox_pass,
)
from ryzenai_onnx_utils.typing import DtypeType, PassOutputArgs, ShapeType, is_static_shape
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor

from .transpose import add_transpose


def _add_cast(
    input_name: str,
    output_name: str,
    shape: ShapeType,
    domain: str,
    operator: str,
    from_type: DtypeType,
    to_type: DtypeType,
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    input_tvi = onnx.helper.make_tensor_value_info(input_name, from_type, shape)
    output_tvi = onnx.helper.make_tensor_value_info(output_name, to_type, shape)
    name = f"{input_name}_{output_name}"

    node = onnx.helper.make_node(
        operator,
        inputs=[input_name],
        outputs=[output_name],
        name=name,
        to=to_type,
        domain=domain,
    )
    return node, [input_tvi, output_tvi]


def float_to_bfloat16(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    return _add_cast(
        input_name,
        output_name,
        shape,
        domain,
        "CastAvx",
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.BFLOAT16,
    )


def bfloat16_to_float(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    return _add_cast(
        input_name,
        output_name,
        shape,
        domain,
        "CastAvx",
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT,
    )


def float_to_float16(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    return _add_cast(
        input_name,
        output_name,
        shape,
        domain,
        "Cast",
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
    )


def float16_to_float(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    return _add_cast(
        input_name,
        output_name,
        shape,
        domain,
        "Cast",
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.FLOAT,
    )


def float16_to_bfloat16(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    return _add_cast(
        input_name,
        output_name,
        shape,
        domain,
        "CastAvx",
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.BFLOAT16,
    )


def bfloat16_to_float16(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    return _add_cast(
        input_name,
        output_name,
        shape,
        domain,
        "CastAvx",
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT16,
    )


def add_cast_to_bf16(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    pre_cast, pre_cast_tvi = float_to_bfloat16(input_name, output_name, shape, domain)
    return [pre_cast], pre_cast_tvi


def add_cast_dtype_to_bfloat16(
    input_name: str, output_name: str, shape: ShapeType, domain: str, from_type: DtypeType
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    if from_type == onnx.TensorProto.FLOAT:
        pre_cast, pre_cast_tvi = float_to_bfloat16(input_name, output_name, shape, domain)
    elif from_type == onnx.TensorProto.FLOAT16:
        pre_cast, pre_cast_tvi = float16_to_bfloat16(input_name, output_name, shape, domain)
    else:
        pre_cast, pre_cast_tvi = _add_cast(
            input_name,
            output_name,
            shape,
            "",
            "Cast",
            from_type,
            onnx.TensorProto.BFLOAT16,
        )
    return [pre_cast], pre_cast_tvi


def add_cast_dtype_to_bfloat16_auto(
    name: str,
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    shape: ShapeType | None = None,
    dtype: DtypeType | None = None,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    if shape is None:
        shape = get_shape(name, extractor)
    if dtype is None:
        dtype = get_dtype(name, extractor)

    assert dtype is not None

    return add_cast_dtype_to_bfloat16(name, name + f".out{pass_id}", shape, domain, dtype)


def add_cast_bfloat16_to_dtype_auto(
    name: str,
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    shape: ShapeType | None = None,
    dtype: DtypeType | None = None,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    if shape is None:
        shape = get_shape(name, extractor)
    if dtype is None:
        dtype = get_dtype(name, extractor)
    return add_cast_bfloat16_to_dtype(name + f".out{pass_id}", name, shape, domain, dtype)


def add_cast_to_float(
    input_name: str, output_name: str, shape: ShapeType, domain: str
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    post_cast, post_cast_tvi = bfloat16_to_float(input_name, output_name, shape, domain)
    return [post_cast], post_cast_tvi


def add_cast_bfloat16_to_dtype(
    input_name: str, output_name: str, shape: ShapeType, domain: str, to_type: DtypeType
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    if to_type == onnx.TensorProto.FLOAT:
        post_cast, post_cast_tvi = bfloat16_to_float(input_name, output_name, shape, domain)
    elif to_type == onnx.TensorProto.FLOAT16:
        post_cast, post_cast_tvi = bfloat16_to_float16(input_name, output_name, shape, domain)
    else:
        post_cast, post_cast_tvi = _add_cast(
            input_name,
            output_name,
            shape,
            "",
            "Cast",
            onnx.TensorProto.BFLOAT16,
            to_type,
        )
    return [post_cast], post_cast_tvi


def add_redundant_casts(
    direction: int, input_name: str, output_name: str, via_type: DtypeType, extractor: onnx.utils.Extractor
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    name = input_name if direction == 0 else output_name
    shape = get_shape(name, extractor)
    dtype = get_dtype(name, extractor)

    new_nodes = []
    intermediate_net = input_name + ".inter"
    first_cast, new_tvis = _add_cast(
        input_name,
        intermediate_net,
        shape,
        "",
        "Cast",
        dtype,
        via_type,
    )
    new_nodes.append(first_cast)

    second_cast, second_cast_tvis = _add_cast(
        intermediate_net,
        output_name,
        shape,
        "",
        "Cast",
        via_type,
        dtype,
    )
    new_nodes.append(second_cast)
    new_tvis.extend(second_cast_tvis)
    return new_nodes, new_tvis


def add_redundant_input_casts(
    input_name: str, via_type: DtypeType, extractor: onnx.utils.Extractor
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    return add_redundant_casts(0, input_name, input_name + ".out", via_type, extractor)


def add_redundant_output_casts(
    output_name: str, via_type: DtypeType, extractor: onnx.utils.Extractor
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    return add_redundant_casts(1, output_name + ".in", output_name, via_type, extractor)


def add_cast_to_float_and_add_silu(
    input_name: str, output_name: str, shape: ShapeType, index: int, channels_last: int, domain: str
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    silu_output = input_name + ".silu"
    input_tvi = onnx.helper.make_tensor_value_info(input_name, onnx.TensorProto.BFLOAT16, shape)
    output_tvi = onnx.helper.make_tensor_value_info(silu_output, onnx.TensorProto.BFLOAT16, shape)

    node = onnx.helper.make_node(
        "SILU_noqdq",
        inputs=[input_name],
        outputs=[silu_output],
        name=f"SILU_noqdq_{index}",
    )
    silu_tvi = [input_tvi, output_tvi]
    tvis = silu_tvi
    if channels_last == 0:
        n = shape[1]
        m = shape[2]
        k = shape[3]
        transpose_output_in = silu_output + f".out{index}"
        transpose_in, transpose_tvi_in = add_transpose(
            f"Transpose_{index}",
            silu_output,
            transpose_output_in,
            onnx.TensorProto.BFLOAT16,
            [1, m, k, n],
            [1, n, m, k],
            [0, 3, 1, 2],
        )
        post_cast, post_cast_tvi = bfloat16_to_float(transpose_output_in, output_name, shape, domain)
        tvis.extend(transpose_tvi_in)
        tvis.extend(post_cast_tvi)
        return [post_cast, node, transpose_in], tvis
    else:
        post_cast, post_cast_tvi = bfloat16_to_float(silu_output, output_name, shape, domain)
        tvis.extend(post_cast_tvi)
    return [post_cast, node], tvis


def add_cast_to_float_and_add_bfp_silu(
    input_name: str, output_name: str, shape: ShapeType, index: int, channels_last: int, domain: str
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    silu_output = input_name + ".silu_bfp"
    input_tvi = onnx.helper.make_tensor_value_info(input_name, onnx.TensorProto.BFLOAT16, shape)
    assert is_static_shape(shape)
    bfp_out_size = int(math.prod(shape) / 8 * 9)
    output_tvi = onnx.helper.make_tensor_value_info(silu_output, onnx.TensorProto.UINT8, [1, bfp_out_size])

    node = onnx.helper.make_node(
        "SILU_noqdq",
        inputs=[input_name],
        outputs=[silu_output],
        name=f"SILU_noqdq_{index}_bfp",
        bfp16_tensors=[silu_output],
        bfp16_shape_0=shape,
    )
    silu_tvi = [input_tvi, output_tvi]
    tvis = silu_tvi

    bfp_to_bf_input_tvi = onnx.helper.make_tensor_value_info(silu_output, onnx.TensorProto.UINT8, [1, bfp_out_size])
    bfp_to_bf_output = silu_output + f".out{index}_silu_bfp_bf"
    bfp_to_bf_output_tvi = onnx.helper.make_tensor_value_info(bfp_to_bf_output, onnx.TensorProto.BFLOAT16, shape)
    bfp_to_bf_tvi_v = [bfp_to_bf_input_tvi, bfp_to_bf_output_tvi]
    tvis.extend(bfp_to_bf_tvi_v)

    # Dummy node which will be removed in scope of simplify_bfps
    bfp_to_bf_node = onnx.helper.make_node(
        "BFP16_to_BF16",
        inputs=[silu_output],
        outputs=[bfp_to_bf_output],
        domain=domain,
        name=f"bfp16_to_bf16_{index}_silu",
        bfp16_tensors=[silu_output],
        bfp16_shape_0=shape,
    )

    if channels_last == 0:
        n = shape[1]
        m = shape[2]
        k = shape[3]
        transpose_output_in = silu_output + f".out{index}_silu"
        transpose_in, transpose_tvi_in = add_transpose(
            f"Transpose_{index}_silu",
            bfp_to_bf_output,
            transpose_output_in,
            onnx.TensorProto.BFLOAT16,
            [1, m, k, n],
            [1, n, m, k],
            [0, 3, 1, 2],
        )
        post_cast, post_cast_tvi = bfloat16_to_float(transpose_output_in, output_name, shape, domain)
        tvis.extend(transpose_tvi_in)
        tvis.extend(post_cast_tvi)
        return [post_cast, node, bfp_to_bf_node, transpose_in], tvis
    else:
        post_cast, post_cast_tvi = bfloat16_to_float(bfp_to_bf_output, output_name, shape, domain)
        tvis.extend(post_cast_tvi)
    return [post_cast, node, bfp_to_bf_node], tvis


@register_whitebox_pass("SDCastBf2Bfp")
class SDCastBf2BfpPass(WhiteboxBasePass):
    whitebox_flow_op_type = "Cast"
    force_whitelist = False

    @staticmethod
    def is_supported_shape(op_namespace: str, check_shapes: dict[str, Any]) -> bool:
        supported_shapes = {
            "sd15": {
                (2, 8, 8, 1280),
                (2, 8, 8, 2560),
                (2, 8, 4096, 40),
                (2, 8, 1024, 80),
                (2, 16, 16, 1280),
                (2, 16, 16, 2560),
                (2, 32, 32, 640),
                (2, 8, 256, 160),
                (2, 64, 64, 320),
                (2, 4096, 320),
                (2, 1, 1, 320),
                (2, 1024, 640),
                (2, 256, 1280),
                (2, 1, 1, 1280),
                (2, 64, 1280),
                (2, 4096, 1280),
                (2, 32, 32, 320),
                (2, 1024, 2560),
                (2, 16, 16, 640),
                (2, 256, 5120),
                (2, 64, 5120),
                (2, 16, 16, 1920),
                (2, 32, 32, 1280),
                (2, 32, 32, 960),
                (2, 32, 32, 1920),
                (2, 64, 64, 640),
                (2, 64, 64, 960),
            },
            "sd3": {
                # bs1
                (1, 160, 4096),
                (1, 160, 1536),
                (1, 64, 64, 16),
                (1, 128, 128, 16),
                (1, 1184, 1536),
                (1, 4256, 1536),
                (1, 160, 6144),
                (1, 1024, 1536),
                (1, 4096, 1536),
                (1, 1024, 6144),
                (1, 4096, 6144),
                (1, 160, 1536),
                # bs2
                (2, 160, 4096),
                (2, 160, 1536),
                (2, 64, 64, 16),
                (2, 128, 128, 16),
                (2, 1184, 1536),
                (2, 4256, 1536),
                (2, 160, 6144),
                (2, 1024, 1536),
                (2, 4096, 1536),
                (2, 1024, 6144),
                (2, 4096, 6144),
            },
        }
        input_shape = tuple(check_shapes["input_shape"][0])

        return input_shape in supported_shapes[op_namespace]

    @staticmethod
    def get_input_output_shapes(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> dict[str, Any]:
        shape_lists = {
            "input_shape": [
                get_attribute(node, "input_shape"),
            ],
            "output_shape": [
                get_attribute(node, "output_shape"),
            ],
        }
        return shape_lists


@register_whitebox_pass("SDCastBfp2Bf")
class SDCastBfp2BfPass(WhiteboxBasePass):
    whitebox_flow_op_type = "Cast"
    force_whitelist = False

    @staticmethod
    def is_supported_shape(op_namespace: str, check_shapes: dict[str, Any]) -> bool:
        supported_shapes = {
            "sd15": {
                (2, 4096, 320),
                (2, 64, 64, 320),
                (2, 1024, 640),
                (2, 32, 32, 640),
                (2, 256, 1280),
                (2, 16, 16, 1280),
                (2, 64, 1280),
                (2, 8, 8, 1280),
                (2, 8, 4096, 40),
                (2, 8, 1024, 80),
                (2, 8, 256, 160),
                (2, 8, 64, 160),
                (2, 4096, 1280),
                (2, 32, 32, 320),
                (2, 1024, 2560),
                (2, 16, 16, 640),
                (2, 256, 5120),
                (2, 64, 5120),
                (2, 8, 8, 2560),
                (2, 16, 16, 2560),
                (2, 16, 16, 1920),
                (2, 32, 32, 1280),
                (2, 32, 32, 1920),
                (2, 32, 32, 960),
                (2, 64, 64, 640),
                (2, 64, 64, 960),
            },
            "sd3": {
                # bs1
                (1, 160, 1536),
                (1, 1024, 1536),
                (1, 4096, 1536),
                (1, 1024, 6144),
                (1, 4096, 6144),
                (1, 160, 6144),
                (1, 24, 1184, 64),
                (1, 24, 4256, 64),
                (1, 24, 1024, 64),
                (1, 24, 4096, 64),
                # bs2
                (2, 160, 1536),
                (2, 1024, 1536),
                (2, 4096, 1536),
                (2, 160, 6144),
                (2, 1024, 6144),
                (2, 4096, 6144),
                (2, 24, 1184, 64),
                (2, 24, 4256, 64),
                (2, 24, 1024, 64),
                (2, 24, 4096, 64),
                (2, 32, 32, 2, 2, 16),
            },
        }
        input_shape = tuple(check_shapes["input_shape"][0])
        return input_shape in supported_shapes[op_namespace]

    @staticmethod
    def get_input_output_shapes(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> dict[str, Any]:
        shape_lists = {
            "input_shape": [
                get_attribute(node, "input_shape"),
            ],
            "output_shape": [
                get_attribute(node, "output_shape"),
            ],
        }
        return shape_lists


def add_sd_cast_bf16_to_bfp(
    input_name: str,
    output_name: str,
    shape: ShapeType,
    domain: str,
) -> PassOutputArgs:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    tvis: list[onnx.ValueInfoProto] = []

    cast_bfp_wts = f"{input_name}_bfp.wts"
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    inits.append(cast_wts_init)
    cast_bfp_wts_tvi = onnx.helper.make_tensor_value_info(cast_bfp_wts, onnx.TensorProto.BFLOAT16, [64])
    tvis.append(cast_bfp_wts_tvi)
    bfp_output_tvi = onnx.helper.make_tensor_value_info(output_name, onnx.TensorProto.UINT8, shape)
    tvis.append(bfp_output_tvi)
    node = onnx.helper.make_node(
        "SDCastBf2Bfp",
        inputs=[input_name, cast_bfp_wts],
        outputs=[output_name],
        domain=domain,
        name=f"{input_name}_SDCastBf2Bfp_{output_name}",
    )
    add_attribute(node, "input_shape", shape)
    add_attribute(node, "output_shape", shape)
    add_attribute(node, "in_dtypes", ["bfloat16"])
    add_attribute(node, "out_dtypes", ["bfp16ebs8"])
    nodes.append(node)
    return nodes, inits, tvis


def add_sd_cast_bfp_to_bf16(
    input_name: str,
    output_name: str,
    shape: ShapeType,
    domain: str,
) -> PassOutputArgs:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    tvis: list[onnx.ValueInfoProto] = []

    cast_bfp_wts = f"{input_name}_bfp.wts"
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    inits.append(cast_wts_init)
    cast_bfp_wts_tvi = onnx.helper.make_tensor_value_info(cast_bfp_wts, onnx.TensorProto.BFLOAT16, [64])
    tvis.append(cast_bfp_wts_tvi)

    bf16_output_tvi = onnx.helper.make_tensor_value_info(output_name, onnx.TensorProto.BFLOAT16, shape)
    tvis.append(bf16_output_tvi)
    node = onnx.helper.make_node(
        "SDCastBfp2Bf",
        inputs=[input_name, cast_bfp_wts],
        outputs=[output_name],
        domain=domain,
        name=f"{input_name}_SDCastBfp2Bf_{output_name}",
    )
    add_attribute(node, "input_shape", shape)
    add_attribute(node, "output_shape", shape)
    add_attribute(node, "in_dtypes", ["bfp16ebs8"])
    add_attribute(node, "out_dtypes", ["bfloat16"])
    nodes.append(node)
    return nodes, inits, tvis
