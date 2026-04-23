# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Tests for the expand_broadcast_elwise pass.

The pass walks Mul and Add nodes and inserts Expand before those whose inputs
share the same rank but where one has a concrete 1 in a position the other does
not.  Only one-sided mismatches are handled; two-way broadcasting and rank
mismatches are left unchanged.

The Expand shape is a static int64 initializer — no Shape node is emitted.
Expand nodes are deduplicated: the same (input_to_expand, shape_source) pair
reuses a single Expand across all consumers.
"""

import logging
from pathlib import Path

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import pytest

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.partitioner


@pytest.fixture(autouse=True)
def hide_ryzenai_logs(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, "ryzenai_onnx_utils"):
        yield


def run_pass(model: onnx.ModelProto, tmp_path: Path) -> onnx.ModelProto:
    """Run expand_broadcast_elwise on model and return the result."""
    extractor = ryzenai_onnx_utils.matcher.get_extractor(model)
    params = ryzenai_onnx_utils.ReplaceParams({}, Path(), Path(), tmp_path)
    new_model, _ = ryzenai_onnx_utils.partitioner.partition(
        extractor,
        ["llm.expand_broadcast_elwise"],
        params,
        {},
    )
    return new_model


def _nodes_by_type(model: onnx.ModelProto, op_type: str) -> list[onnx.NodeProto]:
    return [n for n in model.graph.node if n.op_type == op_type]


def _initializer_values(model: onnx.ModelProto, name: str) -> np.ndarray:
    for init in model.graph.initializer:
        if init.name == name:
            return onnx.numpy_helper.to_array(init)
    raise KeyError(name)


def test_mul_one_sided_broadcast_inserts_expand(tmp_path: Path) -> None:
    """Mul([1,S,512] x [1,S,1]) → one Expand on second input; Mul rewired; no Shape node."""
    mul = onnx.helper.make_node("Mul", inputs=["x", "y"], outputs=["z"], name="mul")
    graph = onnx.helper.make_graph(
        nodes=[mul],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, "S", 1]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [1, "S", 512])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])

    new_model = run_pass(model, tmp_path)

    assert not _nodes_by_type(new_model, "Shape"), "no Shape node — shape is a static constant"
    expand_nodes = _nodes_by_type(new_model, "Expand")
    mul_nodes = _nodes_by_type(new_model, "Mul")

    assert len(expand_nodes) == 1, "expected one Expand node"
    assert len(mul_nodes) == 1, "Mul must be preserved"
    # Expand reads from the narrow input (y)
    assert expand_nodes[0].input[0] == "y"
    # Shape constant: broadcast-neutral [1,1,512] — only the expansion dim is concrete
    shape_const = _initializer_values(new_model, expand_nodes[0].input[1])
    assert list(shape_const) == [1, 1, 512]
    # Mul is rewired to the Expand output
    assert mul_nodes[0].input[1] == expand_nodes[0].output[0]


def test_add_one_sided_broadcast_inserts_expand(tmp_path: Path) -> None:
    """Add([1,S,512] + [1,S,1]) → one Expand on second input; Add rewired; no Shape node."""
    add = onnx.helper.make_node("Add", inputs=["x", "y"], outputs=["z"], name="add")
    graph = onnx.helper.make_graph(
        nodes=[add],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, "S", 1]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [1, "S", 512])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])

    new_model = run_pass(model, tmp_path)

    assert not _nodes_by_type(new_model, "Shape"), "no Shape node — shape is a static constant"
    expand_nodes = _nodes_by_type(new_model, "Expand")
    add_nodes = _nodes_by_type(new_model, "Add")

    assert len(expand_nodes) == 1, "expected one Expand node"
    assert len(add_nodes) == 1, "Add must be preserved"
    assert expand_nodes[0].input[0] == "y"
    shape_const = _initializer_values(new_model, expand_nodes[0].input[1])
    assert list(shape_const) == [1, 1, 512]
    assert add_nodes[0].input[1] == expand_nodes[0].output[0]


def test_shared_input_reuses_single_expand(tmp_path: Path) -> None:
    """[1,S,1] feeding two Mul nodes → one Expand; both Muls rewired to the same output."""
    mul1 = onnx.helper.make_node("Mul", inputs=["x", "y"], outputs=["z1"], name="mul1")
    mul2 = onnx.helper.make_node("Mul", inputs=["x", "y"], outputs=["z2"], name="mul2")
    add_out = onnx.helper.make_node("Add", inputs=["z1", "z2"], outputs=["out"], name="add_out")
    graph = onnx.helper.make_graph(
        nodes=[mul1, mul2, add_out],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, "S", 1]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, "S", 512])],
        value_info=[
            onnx.helper.make_tensor_value_info("z1", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("z2", onnx.TensorProto.FLOAT16, [1, "S", 512]),
        ],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])

    new_model = run_pass(model, tmp_path)

    assert not _nodes_by_type(new_model, "Shape"), "no Shape node — shape is a static constant"
    expand_nodes = _nodes_by_type(new_model, "Expand")
    mul_nodes = _nodes_by_type(new_model, "Mul")

    assert len(expand_nodes) == 1, "only one Expand node for the shared pair"
    assert len(mul_nodes) == 2, "both Mul nodes preserved"
    expand_out = expand_nodes[0].output[0]
    for m in mul_nodes:
        assert m.input[1] == expand_out, "both Muls rewired to the same Expand output"


def test_equal_shapes_is_noop(tmp_path: Path) -> None:
    """Mul with identical shapes → no Expand inserted."""
    mul = onnx.helper.make_node("Mul", inputs=["x", "y"], outputs=["z"], name="mul")
    graph = onnx.helper.make_graph(
        nodes=[mul],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, "S", 512]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [1, "S", 512])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    original_node_count = len(model.graph.node)

    new_model = run_pass(model, tmp_path)

    assert len(new_model.graph.node) == original_node_count
    assert not _nodes_by_type(new_model, "Shape")
    assert not _nodes_by_type(new_model, "Expand")


def test_rank_mismatch_is_noop(tmp_path: Path) -> None:
    """Mul([1,S,512] x [512]) — rank mismatch, no nodes inserted."""
    matmul = onnx.helper.make_node("MatMul", inputs=["x", "w"], outputs=["xw"], name="mm")
    mul = onnx.helper.make_node("Mul", inputs=["xw", "s"], outputs=["z"], name="mul")
    graph = onnx.helper.make_graph(
        nodes=[matmul, mul],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("w", onnx.TensorProto.FLOAT16, [512, 512]),
            onnx.helper.make_tensor_value_info("s", onnx.TensorProto.FLOAT16, [512]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [1, "S", 512])],
        value_info=[
            onnx.helper.make_tensor_value_info("xw", onnx.TensorProto.FLOAT16, [1, "S", 512]),
        ],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])

    new_model = run_pass(model, tmp_path)

    assert not _nodes_by_type(new_model, "Shape")
    assert not _nodes_by_type(new_model, "Expand")


def test_two_way_broadcast_is_noop(tmp_path: Path) -> None:
    """Mul([1,4,1] x [1,1,512]) — two-way broadcast, no nodes inserted."""
    mul = onnx.helper.make_node("Mul", inputs=["x", "y"], outputs=["z"], name="mul")
    graph = onnx.helper.make_graph(
        nodes=[mul],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 4, 1]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, 1, 512]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [1, 4, 512])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])

    new_model = run_pass(model, tmp_path)

    assert not _nodes_by_type(new_model, "Shape")
    assert not _nodes_by_type(new_model, "Expand")


def test_symbolic_dim_with_concrete_one_is_noop(tmp_path: Path) -> None:
    """Mul([1,"S",512] x [8,1,512]) — shape source (x) has concrete 1 where
    input-to-expand (y) has symbolic "S"; the pass must leave the graph unchanged."""
    # x[0]=1 and y[0]=8  →  x needs expanding (a_needs_expand=True).
    # x[1]="S" (symbolic) and y[1]=1  →  y has a concrete 1 where x is symbolic
    # (b_has_one_at_symbolic_a=True), so _find_expand_index returns None.
    mul = onnx.helper.make_node("Mul", inputs=["x", "y"], outputs=["z"], name="mul")
    graph = onnx.helper.make_graph(
        nodes=[mul],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, "S", 512]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [8, 1, 512]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [8, "S", 512])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    original_node_count = len(model.graph.node)

    new_model = run_pass(model, tmp_path)

    assert len(new_model.graph.node) == original_node_count
    assert not _nodes_by_type(new_model, "Shape")
    assert not _nodes_by_type(new_model, "Expand")
