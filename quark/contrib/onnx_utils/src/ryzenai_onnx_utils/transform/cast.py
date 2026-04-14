# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import math

import onnx

from ryzenai_onnx_utils.matcher import get_dtype, get_shape
from ryzenai_onnx_utils.typing import DtypeType, ShapeType, is_static_shape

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
        "CastAvx",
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
        "CastAvx",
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


def eager_hybrid_precast_suffix() -> str:
    """Name suffix appended to FP16→BF16 cast nodes by this module.

    ``hybrid_llm_add_cast_attributes`` identifies pre-cast nodes by this suffix
    to fold them into the adjacent compute op's ``hybrid_llm_cast_input`` attribute.
    """
    return ".hybrid_llm_0"


def eager_hybrid_postcast_suffix() -> str:
    """Name suffix appended to BF16→FP16 cast nodes by this module.

    ``hybrid_llm_add_cast_attributes`` identifies post-cast nodes by this suffix
    to fold them into the adjacent compute op's ``hybrid_llm_cast_output`` attribute.
    """
    return ".hybrid_llm_1"


def is_eager_hybrid_precast(node: onnx.NodeProto) -> bool:
    """Return True if *node* was inserted as a FP16→BF16 pre-cast by this module."""
    return node.name.endswith(eager_hybrid_precast_suffix())


def is_eager_hybrid_postcast(node: onnx.NodeProto) -> bool:
    """Return True if *node* was inserted as a BF16→FP16 post-cast by this module."""
    return node.name.endswith(eager_hybrid_postcast_suffix())


def is_eager_hybrid_cast(node: onnx.NodeProto) -> bool:
    """Return True if *node* was inserted as either a pre- or post-cast by this module."""
    return is_eager_hybrid_precast(node) or is_eager_hybrid_postcast(node)


def add_pre_casts_to_bf16(
    input_names: str | list[str],
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    eager_hybrid: bool,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    """Insert FP16→BF16 casts before each name in *input_names*, returning (nodes, tvis)."""
    all_pre_cast_nodes: list[onnx.NodeProto] = []
    all_pre_tvis: list[onnx.ValueInfoProto] = []
    if isinstance(input_names, str):
        input_names = [input_names]
    for input_name in input_names:
        if not input_name:
            continue
        pre_cast_nodes, pre_tvis = add_cast_dtype_to_bfloat16_auto(input_name, pass_id, domain, extractor)
        if eager_hybrid:
            pre_cast_nodes[0].name += eager_hybrid_precast_suffix()
        all_pre_cast_nodes.extend(pre_cast_nodes)
        all_pre_tvis.extend(pre_tvis)
    return all_pre_cast_nodes, all_pre_tvis


def add_post_casts_from_bf16(
    output_names: str | list[str],
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    eager_hybrid: bool,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    """Insert BF16→FP16 casts after each name in *output_names*, returning (nodes, tvis)."""
    all_post_cast_nodes: list[onnx.NodeProto] = []
    all_post_tvis: list[onnx.ValueInfoProto] = []
    if isinstance(output_names, str):
        output_names = [output_names]
    for output_name in output_names:
        if not output_name:
            continue
        post_cast_nodes, post_tvis = add_cast_bfloat16_to_dtype_auto(output_name, pass_id, domain, extractor)
        if eager_hybrid:
            post_cast_nodes[0].name += eager_hybrid_postcast_suffix()
        all_post_cast_nodes.extend(post_cast_nodes)
        all_post_tvis.extend(post_tvis)
    return all_post_cast_nodes, all_post_tvis


def add_casts_to_from_bf16(
    node: onnx.NodeProto,
    cast_in_idxs: list[int],
    cast_out_idxs: list[int],
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    eager_hybrid: bool,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto], dict[str, str], dict[int, str]]:
    """Build pre- and post-cast nodes for the given input/output index lists.

    Returns ``(cast_nodes, tvis, pre_cast_wire, post_cast_wire)`` where:

    * ``pre_cast_wire`` maps original input name → BF16 wire name (for building new_inputs).
    * ``post_cast_wire`` maps output index → BF16 intermediate wire name (for building new_outputs).

    Duplicate input names share one cast node.  Out-of-bounds output indices are skipped.
    """
    cast_nodes: list[onnx.NodeProto] = []
    tvis: list[onnx.ValueInfoProto] = []

    # Map from original input name → intermediate wire name.
    # Populated lazily so duplicate input names share one cast node.
    pre_cast_wire: dict[str, str] = {}

    for idx in cast_in_idxs:
        if idx >= len(node.input):
            continue
        input_name = node.input[idx]
        if not input_name or input_name in pre_cast_wire:
            # Already cast — reuse the existing wire, emit no duplicate node.
            continue
        pre_cast_nodes, pre_tvi = add_pre_casts_to_bf16(input_name, pass_id, domain, extractor, eager_hybrid)
        cast_nodes.extend(pre_cast_nodes)
        tvis.extend(pre_tvi)
        pre_cast_wire[input_name] = pre_cast_nodes[0].output[0]

    # Map from output index → intermediate wire name produced by the new node
    # (i.e. the input to the post-cast node).
    post_cast_wire: dict[int, str] = {}

    for idx in cast_out_idxs:
        if idx >= len(node.output):
            # Optional output not present in this node — skip silently.
            continue
        output_name = node.output[idx]
        if not output_name:
            continue
        post_cast_nodes, post_tvi = add_post_casts_from_bf16(output_name, pass_id, domain, extractor, eager_hybrid)
        cast_nodes.extend(post_cast_nodes)
        tvis.extend(post_tvi)
        # The intermediate wire is the input of the post-cast node — read it
        # directly so this stays in sync without string coupling.
        post_cast_wire[idx] = post_cast_nodes[0].input[0]

    return cast_nodes, tvis, pre_cast_wire, post_cast_wire
