# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass absorbs transformation operations (like Cast, Reshape and Transpose)
into the operators with attributes marking the transformations. This allows us
to simplify processing the graph in later passes. In some cases, these operators
are anyway ignored by the backend but the attributes allow that information to
be preserved if it's needed.
"""

import enum

import onnx

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

from . import op_indices


class TransformationOperation(enum.Enum):
    CAST = 0
    RESHAPE = 1
    TRANSPOSE = 2


def delete_attributes(node: onnx.NodeProto, prefix: str) -> None:
    attrs_to_remove: set[str] = set()
    for attr in node.attribute:
        if attr.name.startswith(f"ryzenai_absorb_{prefix}"):
            attrs_to_remove.add(attr.name)

    for attr_name in attrs_to_remove:
        ryzenai_onnx_utils.matcher.delete_attribute(node, attr_name)


def can_absorb_transformation(node: onnx.NodeProto, transform_type: TransformationOperation) -> bool:
    """
    Check if a node is on the supported operators list and can absorb transformation operations.
    """
    if transform_type == TransformationOperation.CAST:
        return (
            node.op_type in op_indices.INPUT_INDICES_ABSORB_CASTS
            or node.op_type in op_indices.OUTPUT_INDICES_ABSORB_CASTS
        )
    elif transform_type == TransformationOperation.RESHAPE:
        return (
            node.op_type in op_indices.INPUT_INDICES_ABSORB_RESHAPES
            or node.op_type in op_indices.OUTPUT_INDICES_ABSORB_RESHAPES
        )
    elif transform_type == TransformationOperation.TRANSPOSE:
        return (
            node.op_type in op_indices.INPUT_INDICES_ABSORB_TRANSPOSES
            or node.op_type in op_indices.OUTPUT_INDICES_ABSORB_TRANSPOSES
        )
    return False


def is_absorbable_index(
    node: onnx.NodeProto, index: int, index_label: str, is_input: bool, transform_type: TransformationOperation
) -> bool:
    # prevent absorbing multiple instances of the same transformation on the same index
    index_attr = ryzenai_onnx_utils.matcher.get_attribute(node, index_label, [])
    if index in index_attr:
        return False
    if is_input:
        if transform_type == TransformationOperation.CAST:
            return index in op_indices.INPUT_INDICES_ABSORB_CASTS.get(node.op_type, [])
        elif transform_type == TransformationOperation.RESHAPE:
            return index in op_indices.INPUT_INDICES_ABSORB_RESHAPES.get(node.op_type, [])
        elif transform_type == TransformationOperation.TRANSPOSE:
            return index in op_indices.INPUT_INDICES_ABSORB_TRANSPOSES.get(node.op_type, [])
        return False
    if transform_type == TransformationOperation.CAST:
        return index in op_indices.OUTPUT_INDICES_ABSORB_CASTS.get(node.op_type, [])
    elif transform_type == TransformationOperation.RESHAPE:
        return index in op_indices.OUTPUT_INDICES_ABSORB_RESHAPES.get(node.op_type, [])
    elif transform_type == TransformationOperation.TRANSPOSE:
        return index in op_indices.OUTPUT_INDICES_ABSORB_TRANSPOSES.get(node.op_type, [])
    return False


def absorb_cast(
    cast_node: onnx.NodeProto,
    node: onnx.NodeProto,
    extractor: onnx.utils.Extractor,
    is_input: bool,
) -> tuple[bool, onnx.TensorProto.DataType]:
    """
    Absorb a Cast operation into its parent/child node by adding attributes.
    Returns True if absorption was successful.
    """
    from_dtype = ryzenai_onnx_utils.matcher.get_dtype(cast_node.input[0], extractor)
    to_dtype = ryzenai_onnx_utils.matcher.get_attribute(cast_node, "to")

    if is_input:
        indices = ryzenai_onnx_utils.matcher.find_indices_of_input(cast_node.output[0], node)
        index_label = "ryzenai_absorb_input_cast_indices"
        dtype_label = "ryzenai_absorb_input_cast_dtypes"
        order_label = "ryzenai_absorb_input_order"
    else:
        indices = [ryzenai_onnx_utils.matcher.find_index_of_output(cast_node.input[0], node)]
        index_label = "ryzenai_absorb_output_cast_indices"
        dtype_label = "ryzenai_absorb_output_cast_dtypes"
        order_label = "ryzenai_absorb_output_order"

    absorbed = False
    for idx in indices:
        if not is_absorbable_index(node, idx, index_label, is_input, TransformationOperation.CAST):
            continue
        absorbed = True
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, index_label, idx)
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, dtype_label, to_dtype)
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, order_label, TransformationOperation.CAST.value)

        if is_input:
            node.input[idx] = cast_node.input[0]
        else:
            node.output[idx] = cast_node.output[0]

    return absorbed, from_dtype


def update_input_dtype(
    node: onnx.NodeProto, idx: int, new_dtype: onnx.TensorProto.DataType, extractor: onnx.utils.Extractor
) -> list[onnx.NodeProto]:
    new_nodes = []
    name = node.input[idx]
    dtype = ryzenai_onnx_utils.matcher.get_dtype(name, extractor)
    if dtype == new_dtype:
        return new_nodes

    if ryzenai_onnx_utils.matcher.is_initializer_or_const(name, extractor):
        const_tensor = ryzenai_onnx_utils.matcher.get_initializer_or_const(name, extractor)
        new_tensor = onnx.numpy_helper.from_array(
            const_tensor.astype(onnx.helper.tensor_dtype_to_np_dtype(new_dtype)), name=name
        )
        extractor.wmap[name] = new_tensor
    else:
        new_name = name + "_casted"
        node.input[idx] = new_name
        if new_name in extractor.vimap:
            return new_nodes
        new_cast = onnx.helper.make_node(
            "Cast", inputs=[name], outputs=[new_name], to=new_dtype, name=node.name + f"_cast_{idx}"
        )
        new_tvi = ryzenai_onnx_utils.matcher.build_tvi(name, extractor, name=new_name, dtype=new_dtype)
        ryzenai_onnx_utils.matcher.replace_tvis([new_tvi], extractor)
        new_nodes.append(new_cast)
    return new_nodes


def update_operator_dtypes(
    node: onnx.NodeProto, from_dtype: onnx.TensorProto.DataType, extractor: onnx.utils.Extractor
) -> list[onnx.NodeProto]:
    new_nodes = []
    if node.op_type == "RotaryEmbedding":
        new_nodes.extend(update_input_dtype(node, 2, from_dtype, extractor))
        new_nodes.extend(update_input_dtype(node, 3, from_dtype, extractor))
    elif node.op_type == "SimplifiedLayerNormalization":
        new_nodes.extend(update_input_dtype(node, 1, from_dtype, extractor))
    elif node.op_type == "SkipSimplifiedLayerNormalization":
        new_nodes.extend(update_input_dtype(node, 2, from_dtype, extractor))
    return new_nodes


def absorb_reshape(
    reshape_node: onnx.NodeProto,
    node: onnx.NodeProto,
    extractor: onnx.utils.Extractor,
    is_input: bool,
) -> bool:
    """
    Absorb a Reshape operation into its parent or child node by adding attributes.
    Returns True if absorption was successful.
    """
    if len(reshape_node.input) < 2:
        return False

    shape_input = reshape_node.input[1]
    if not ryzenai_onnx_utils.matcher.is_initializer_or_const(shape_input, extractor):
        return False
    shape_data = ryzenai_onnx_utils.matcher.get_initializer_or_const(shape_input, extractor).tolist()

    if is_input:
        indices = ryzenai_onnx_utils.matcher.find_indices_of_input(reshape_node.output[0], node)
        index_label = "ryzenai_absorb_input_reshape_indices"
        shape_label = "ryzenai_absorb_input_reshape_shapes"
        dim_label = "ryzenai_absorb_input_reshape_shapes_dims"
        new_shape_label = "ryzenai_absorb_input_reshape_new_shapes"
        new_shape_dim_label = "ryzenai_absorb_input_reshape_new_shapes_dim"
        new_shape_data = ryzenai_onnx_utils.matcher.get_shape(reshape_node.output[0], extractor)
        order_label = "ryzenai_absorb_input_order"
    else:
        indices = [ryzenai_onnx_utils.matcher.find_index_of_output(reshape_node.input[0], node)]
        index_label = "ryzenai_absorb_output_reshape_indices"
        shape_label = "ryzenai_absorb_output_reshape_shapes"
        dim_label = "ryzenai_absorb_output_reshape_shapes_dims"
        new_shape_label = "ryzenai_absorb_output_reshape_new_shapes"
        new_shape_dim_label = "ryzenai_absorb_output_reshape_new_shapes_dim"
        new_shape_data = ryzenai_onnx_utils.matcher.get_shape(reshape_node.input[0], extractor)
        order_label = "ryzenai_absorb_output_order"

    absorbed = False
    for idx in indices:
        if not is_absorbable_index(node, idx, index_label, is_input, TransformationOperation.RESHAPE):
            continue
        absorbed = True
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, index_label, idx)
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, shape_label, shape_data)
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, dim_label, len(shape_data))
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, new_shape_label, new_shape_data)
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, new_shape_dim_label, len(new_shape_data))
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, order_label, TransformationOperation.RESHAPE.value)

        if is_input:
            node.input[idx] = reshape_node.input[0]
        else:
            node.output[idx] = reshape_node.output[0]

    return absorbed


def absorb_transpose(
    transpose_node: onnx.NodeProto,
    node: onnx.NodeProto,
    extractor: onnx.utils.Extractor,
    is_input: bool,
) -> bool:
    """
    Absorb a Transpose operation into its parent or child node by adding attributes.
    Returns True if absorption was successful.
    """
    perm = ryzenai_onnx_utils.matcher.get_attribute(transpose_node, "perm", default_value=None)
    if perm is None:
        # if there's no perm attribute, the default is to reverse the dimensions
        shape = ryzenai_onnx_utils.matcher.get_shape(transpose_node.input[0], extractor)
        perm = list(reversed(range(len(shape))))

    if is_input:
        indices = ryzenai_onnx_utils.matcher.find_indices_of_input(transpose_node.output[0], node)
        index_label = "ryzenai_absorb_input_transpose_indices"
        perm_label = "ryzenai_absorb_input_transpose_perms"
        dim_label = "ryzenai_absorb_input_transpose_dims"
        order_label = "ryzenai_absorb_input_order"
    else:
        indices = [ryzenai_onnx_utils.matcher.find_index_of_output(transpose_node.input[0], node)]
        index_label = "ryzenai_absorb_output_transpose_indices"
        perm_label = "ryzenai_absorb_output_transpose_perms"
        dim_label = "ryzenai_absorb_output_transpose_dims"
        order_label = "ryzenai_absorb_output_order"

    absorbed = False
    for idx in indices:
        if not is_absorbable_index(node, idx, index_label, is_input, TransformationOperation.TRANSPOSE):
            continue
        absorbed = True
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, index_label, idx)
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, perm_label, list(perm))
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, dim_label, len(perm))
        ryzenai_onnx_utils.matcher.append_value_in_attribute(node, order_label, TransformationOperation.TRANSPOSE.value)
        if is_input:
            node.input[idx] = transpose_node.input[0]
        else:
            node.output[idx] = transpose_node.output[0]

    return absorbed


def absorb(
    node: onnx.NodeProto,
    nodes: list[onnx.NodeProto],
    is_input: bool,
    nodes_to_remove_set: set[str],
    extractor: onnx.utils.Extractor,
):
    absorbed = False
    nodes_to_add = []
    for child_node in nodes:
        if child_node.name in nodes_to_remove_set:
            continue

        if node.op_type == "Cast":
            if not can_absorb_transformation(child_node, TransformationOperation.CAST):
                continue
            absorbed, from_dtype = absorb_cast(node, child_node, extractor, is_input)
            # if a cast got absorbed, we may also need to update other inputs
            if absorbed and is_input:
                new_nodes = update_operator_dtypes(child_node, from_dtype, extractor)
                nodes_to_add.extend(new_nodes)
        elif node.op_type == "Reshape":
            if not can_absorb_transformation(child_node, TransformationOperation.RESHAPE):
                continue
            absorbed = absorb_reshape(node, child_node, extractor, is_input)
        elif node.op_type == "Transpose":
            if not can_absorb_transformation(child_node, TransformationOperation.TRANSPOSE):
                continue
            absorbed = absorb_transpose(node, child_node, extractor, is_input)

    return absorbed, nodes_to_add


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """
    Global pass that iterates through all nodes and absorbs transformation ops
    (Cast, Reshape, Transpose) into whitelisted child operators.
    """
    changed = True

    prefix = params.attributes.get("local_prefix", "")
    add_attributes = params.attributes.get("local_add_attributes", True)

    # we need to ensure the graph is topologically sorted before absorbing casts
    # to make sure we go through the nodes in the right order for absorption.
    ryzenai_onnx_utils.matcher.graph_topological_sort(extractor, True)

    while changed:
        changed = False
        nodes_to_remove: list[int] = []
        nodes_to_remove_set: set[str] = set()
        nodes_to_add: list[onnx.NodeProto] = []
        for node_idx, node in enumerate(extractor.graph.node):
            if node.op_type not in ["Cast", "Reshape", "Transpose"]:
                continue

            if prefix and not node.name.startswith(prefix):
                continue

            # Try to absorb into child nodes (input transformation)
            child_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(node.output[0], extractor.graph)
            parent_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_output(node.input[0], extractor.graph)

            # try to absorb into child nodes first and if that fails, absorb into parent nodes.
            # if the parent node has an attribute marking absorption from input already, then
            # switch the priority and try absorbing into parent nodes first.
            prioritize_input = True
            for parent_node in parent_nodes:
                if ryzenai_onnx_utils.matcher.has_attribute(
                    parent_node, "ryzenai_absorb_input_order"
                ) and not ryzenai_onnx_utils.matcher.has_attribute(parent_node, "ryzenai_absorb_output_order"):
                    prioritize_input = False
            first_nodes = child_nodes if prioritize_input else parent_nodes
            second_nodes = parent_nodes if prioritize_input else child_nodes

            absorbed, new_nodes = absorb(node, first_nodes, prioritize_input, nodes_to_remove_set, extractor)
            nodes_to_add.extend(new_nodes)

            if not absorbed:
                absorbed, new_nodes = absorb(node, second_nodes, not prioritize_input, nodes_to_remove_set, extractor)
                nodes_to_add.extend(new_nodes)
                absorbed_input = not prioritize_input and absorbed
            else:
                absorbed_input = prioritize_input

            keep_original = False
            if absorbed_input:
                # if we absorbed into the input, we may have child nodes where it wasn't absorbed
                # if so, we have to keep the original transform op around.
                for child_node in child_nodes:
                    for input_name in child_node.input:
                        if input_name == node.output[0] and child_node.name not in nodes_to_remove_set:
                            keep_original = True

            if absorbed and not keep_original:
                changed = True
                nodes_to_remove.append(node_idx)
                nodes_to_remove_set.add(node.name)

        for idx in reversed(nodes_to_remove):
            del extractor.graph.node[idx]
        extractor.graph.node.extend(nodes_to_add)

    # we need the attributes to be added in the pass so we can correctly fuse operators but if
    # they're not needed, we can remove them at the end.
    if not add_attributes:
        for node in extractor.graph.node:
            for prefix in {"input", "output"}:
                delete_attributes(node, prefix)


PATTERN: PatternType = []
REPLACEMENT = replacement
