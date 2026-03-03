# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass reverses the absorption of transformation operations (Cast, Reshape, Transpose)
by reading the attributes added by hybrid_llm_absorb_transformation_ops and recreating
the original transformation nodes. This is useful when we need to restore the explicit
transformations for backend processing or debugging.
"""

import enum

import numpy as np
import onnx

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

from .hybrid_llm_absorb_transformation_ops import update_operator_dtypes


class TransformationOperation(enum.Enum):
    CAST = 0
    RESHAPE = 1
    TRANSPOSE = 2


def unabsorb_cast(
    node: onnx.NodeProto,
    index: int,
    dtype: int,
    extractor: onnx.utils.Extractor,
    is_input: bool,
    transformation_counter: dict,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    """
    Create a Cast node from absorbed attributes.
    Returns the cast node and new TVI objects for the created edges.
    """
    new_nodes = []
    new_tvis = []

    if is_input:
        new_inputs = [node.input[index]]
        new_outputs = [f"{node.name}.unabsorbed_cast_input_{index}"]
        label = "input"
        to_dtype = dtype

        # Create TVI for the new edge between cast and the node
        output_shape = ryzenai_onnx_utils.matcher.get_shape(node.input[index], extractor)
        new_tvis.append(
            ryzenai_onnx_utils.matcher.build_tvi(
                node.input[index], extractor, name=new_outputs[0], dtype=dtype, shape=output_shape
            )
        )

        new_nodes.extend(update_operator_dtypes(node, to_dtype, extractor))
    else:
        new_inputs = [f"{node.name}.unabsorbed_cast_output_{index}"]
        new_outputs = [node.output[index]]
        label = "output"
        original_dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[0], extractor)
        to_dtype = dtype

        # Create TVI for the new edge between the node and cast
        output_shape = ryzenai_onnx_utils.matcher.get_shape(node.output[index], extractor)
        new_tvis.append(
            ryzenai_onnx_utils.matcher.build_tvi(
                node.output[index], extractor, name=new_inputs[0], dtype=original_dtype, shape=output_shape
            )
        )

    cast_node = onnx.helper.make_node(
        "Cast",
        inputs=new_inputs,
        outputs=new_outputs,
        name=f"{node.name}.unabsorbed_cast_{label}_{index}_{transformation_counter['cast']}",
        to=to_dtype,
    )
    new_nodes.append(cast_node)

    if is_input:
        node.input[index] = new_outputs[0]
    else:
        node.output[index] = new_inputs[0]

    transformation_counter["cast"] += 1
    return new_nodes, new_tvis


def unabsorb_reshape(
    node: onnx.NodeProto,
    index: int,
    shape: list,
    new_shape: list,
    extractor: onnx.utils.Extractor,
    is_input: bool,
    transformation_counter: dict,
) -> tuple[onnx.NodeProto, onnx.TensorProto, list[onnx.ValueInfoProto]]:
    """
    Create a Reshape node from absorbed attributes.
    Returns the reshape node, the shape initializer, and new TVI objects for the created edges.
    """
    shape_array = np.array(shape, dtype=np.int64)
    new_tvis = []

    if is_input:
        new_inputs_data = [node.input[index]]
        new_outputs = [f"{node.name}.unabsorbed_reshape_input_{index}"]
        label = "input"
        original_shape = ryzenai_onnx_utils.matcher.get_shape(node.input[index], extractor)
        for idx in range(len(new_shape)):
            if idx < len(original_shape) and new_shape[idx] == 0:
                new_shape[idx] = original_shape[idx]

        # Create TVI for the new edge between reshape and the node
        input_dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[index], extractor)
        new_tvis.append(
            ryzenai_onnx_utils.matcher.build_tvi(
                node.input[index], extractor, name=new_outputs[0], dtype=input_dtype, shape=new_shape
            )
        )
    else:
        new_inputs_data = [f"{node.name}.unabsorbed_reshape_output_{index}"]
        new_outputs = [node.output[index]]
        label = "output"

        original_shape = ryzenai_onnx_utils.matcher.get_shape(node.output[index], extractor)
        for idx in range(len(new_shape)):
            if idx < len(original_shape) and new_shape[idx] == 0:
                new_shape[idx] = original_shape[idx]

        new_tvis.append(
            ryzenai_onnx_utils.matcher.build_tvi(
                node.output[index], extractor, name=new_inputs_data[0], shape=new_shape
            )
        )

    shape_name = f"{node.name}.unabsorbed_reshape_shape_{label}_{index}_{transformation_counter['reshape']}"

    reshape_node = onnx.helper.make_node(
        "Reshape",
        inputs=[new_inputs_data[0], shape_name],
        outputs=new_outputs,
        name=f"{node.name}.unabsorbed_reshape_{label}_{index}_{transformation_counter['reshape']}",
    )

    if is_input:
        node.input[index] = new_outputs[0]
    else:
        node.output[index] = new_inputs_data[0]

    # Create shape initializer
    shape_initializer = onnx.numpy_helper.from_array(shape_array, shape_name)

    transformation_counter["reshape"] += 1
    return reshape_node, shape_initializer, new_tvis


def unabsorb_transpose(
    node: onnx.NodeProto,
    index: int,
    perm: list,
    extractor: onnx.utils.Extractor,
    is_input: bool,
    transformation_counter: dict,
) -> tuple[onnx.NodeProto, list[onnx.ValueInfoProto]]:
    """
    Create a Transpose node from absorbed attributes.
    Returns the transpose node and new TVI objects for the created edges.
    """
    new_tvis = []

    if is_input:
        new_inputs = [node.input[index]]
        new_outputs = [f"{node.name}.unabsorbed_transpose_input_{index}"]
        label = "input"

        # Create TVI for the new edge between transpose and the node
        input_shape = ryzenai_onnx_utils.matcher.get_shape(node.input[index], extractor)
        input_dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[index], extractor)
        # Apply permutation to shape
        transposed_shape = [input_shape[p] for p in perm]
        new_tvis.append(
            ryzenai_onnx_utils.matcher.build_tvi(
                node.input[index], extractor, name=new_outputs[0], dtype=input_dtype, shape=transposed_shape
            )
        )
    else:
        new_inputs = [f"{node.name}.unabsorbed_transpose_output_{index}"]
        new_outputs = [node.output[index]]
        label = "output"

        # Create TVI for the new edge between the node and transpose
        output_shape = ryzenai_onnx_utils.matcher.get_shape(node.output[index], extractor)
        output_dtype = ryzenai_onnx_utils.matcher.get_dtype(node.output[index], extractor)
        # For output transpose, we need the shape before transpose (inverse permutation)
        inverse_perm = [0] * len(perm)
        for i, p in enumerate(perm):
            inverse_perm[p] = i
        original_shape = [output_shape[p] for p in inverse_perm]
        new_tvis.append(
            ryzenai_onnx_utils.matcher.build_tvi(
                node.output[index], extractor, name=new_inputs[0], dtype=output_dtype, shape=original_shape
            )
        )

    transpose_node = onnx.helper.make_node(
        "Transpose",
        inputs=new_inputs,
        outputs=new_outputs,
        name=f"{node.name}.unabsorbed_transpose_{label}_{index}_{transformation_counter['transpose']}",
        perm=perm,
    )

    if is_input:
        node.input[index] = new_outputs[0]
    else:
        node.output[index] = new_inputs[0]

    transformation_counter["transpose"] += 1
    return transpose_node, new_tvis


def unflatten_list(flattened: list, dims: list) -> list[list]:
    """
    Unflatten a list using dimension information.

    Args:
        flattened: The flattened list
        dims: List of dimensions for each sub-list

    Returns:
        List of lists reconstructed from the flattened version
    """
    result = []
    offset = 0
    for dim in dims:
        normalized = [x.decode() if isinstance(x, bytes) else x for x in flattened[offset : offset + dim]]
        result.append(normalized)
        offset += dim
    return result


def process_transformations(
    node: onnx.NodeProto,
    extractor: onnx.utils.Extractor,
    is_input: bool,
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """
    Process all absorbed transformations for a node (input or output side).
    Returns lists of new nodes and initializers.
    """
    prefix = "input" if is_input else "output"

    # Check if node has absorbed transformations
    order_attr = f"ryzenai_absorb_{prefix}_order"
    if not ryzenai_onnx_utils.matcher.has_attribute(node, order_attr):
        return [], []

    orders = ryzenai_onnx_utils.matcher.get_attribute(node, order_attr)

    new_nodes = []
    new_initializers = []
    transformation_counter = {"cast": 0, "reshape": 0, "transpose": 0}

    for order_value in reversed(orders):
        new_tvis = []
        transformation_type = TransformationOperation(order_value)

        if transformation_type == TransformationOperation.CAST:
            indices_attr = f"ryzenai_absorb_{prefix}_cast_indices"
            dtypes_attr = f"ryzenai_absorb_{prefix}_cast_dtypes"

            indices = ryzenai_onnx_utils.matcher.get_attribute(node, indices_attr)
            dtypes = ryzenai_onnx_utils.matcher.get_attribute(node, dtypes_attr)

            i = transformation_counter["cast"]
            cast_nodes, cast_tvis = unabsorb_cast(
                node, indices[i], dtypes[i], extractor, is_input, transformation_counter
            )
            new_nodes.extend(cast_nodes)
            new_tvis.extend(cast_tvis)

        elif transformation_type == TransformationOperation.RESHAPE:
            indices_attr = f"ryzenai_absorb_{prefix}_reshape_indices"
            shapes_attr = f"ryzenai_absorb_{prefix}_reshape_shapes"
            dims_attr = f"ryzenai_absorb_{prefix}_reshape_shapes_dims"
            new_shapes_attr = f"ryzenai_absorb_{prefix}_reshape_new_shapes"
            new_shape_dims_attr = f"ryzenai_absorb_{prefix}_reshape_new_shapes_dim"

            indices = ryzenai_onnx_utils.matcher.get_attribute(node, indices_attr)
            shapes_flat = ryzenai_onnx_utils.matcher.get_attribute(node, shapes_attr)
            dims = ryzenai_onnx_utils.matcher.get_attribute(node, dims_attr)
            new_shapes_flat = ryzenai_onnx_utils.matcher.get_attribute(node, new_shapes_attr)
            new_shape_dims = ryzenai_onnx_utils.matcher.get_attribute(node, new_shape_dims_attr)

            shapes = unflatten_list(shapes_flat, dims)
            new_shapes = unflatten_list(new_shapes_flat, new_shape_dims)

            i = transformation_counter["reshape"]
            reshape_node, shape_init, reshape_tvis = unabsorb_reshape(
                node, indices[i], shapes[i], new_shapes[i], extractor, is_input, transformation_counter
            )
            new_nodes.append(reshape_node)
            new_initializers.append(shape_init)
            new_tvis.extend(reshape_tvis)

        elif transformation_type == TransformationOperation.TRANSPOSE:
            indices_attr = f"ryzenai_absorb_{prefix}_transpose_indices"
            perms_attr = f"ryzenai_absorb_{prefix}_transpose_perms"
            dims_attr = f"ryzenai_absorb_{prefix}_transpose_dims"

            indices = ryzenai_onnx_utils.matcher.get_attribute(node, indices_attr)
            perms_flat = ryzenai_onnx_utils.matcher.get_attribute(node, perms_attr)
            dims = ryzenai_onnx_utils.matcher.get_attribute(node, dims_attr)

            perms = unflatten_list(perms_flat, dims)

            i = transformation_counter["transpose"]
            transpose_node, transpose_tvis = unabsorb_transpose(
                node, indices[i], perms[i], extractor, is_input, transformation_counter
            )
            new_nodes.append(transpose_node)
            new_tvis.extend(transpose_tvis)
        ryzenai_onnx_utils.matcher.replace_tvis(new_tvis, extractor)

    delete_attributes(node, prefix)

    return new_nodes, new_initializers


def delete_attributes(node: onnx.NodeProto, prefix: str) -> None:
    attrs_to_remove: set[str] = set()
    for attr in node.attribute:
        if attr.name.startswith(f"ryzenai_absorb_{prefix}"):
            attrs_to_remove.add(attr.name)

    for attr_name in attrs_to_remove:
        ryzenai_onnx_utils.matcher.delete_attribute(node, attr_name)


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """
    Global pass that iterates through all nodes and recreates absorbed transformation ops
    based on the attributes added by hybrid_llm_absorb_transformation_ops.
    """
    all_new_nodes = []

    for node in extractor.graph.node:
        if node.domain == params.get_domain(node.op_type):
            continue

        input_nodes, input_inits = process_transformations(node, extractor, is_input=True)
        all_new_nodes.extend(input_nodes)
        for init in input_inits:
            extractor.wmap[init.name] = init

        output_nodes, output_inits = process_transformations(node, extractor, is_input=False)
        all_new_nodes.extend(output_nodes)
        for init in output_inits:
            extractor.wmap[init.name] = init

    # Add all new nodes to the graph
    extractor.graph.node.extend(all_new_nodes)


PATTERN: PatternType = []
REPLACEMENT = replacement
