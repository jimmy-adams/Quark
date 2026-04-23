# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Tests for the rename_local_dims pass.

The pass walks each node in the graph and renames any dim_param on a node's
output that:
  - matches a symbolic dim declared on a graph input, AND
  - is not present on any of the node's inputs.

Slice nodes are exempt. Renamed dims get the form __local_{original}_{counter}.
"""

import logging
from pathlib import Path

import numpy as np
import onnx
import onnx.helper
import pytest

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.partitioner


@pytest.fixture(autouse=True)
def hide_ryzenai_logs(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, "ryzenai_onnx_utils"):
        yield


def run_pass(model: onnx.ModelProto, tmp_path: Path) -> onnx.ModelProto:
    """Run rename_local_dims on model and return the result."""
    extractor = ryzenai_onnx_utils.matcher.get_extractor(model)
    params = ryzenai_onnx_utils.ReplaceParams({}, Path(), Path(), tmp_path)
    new_model, _ = ryzenai_onnx_utils.partitioner.partition(
        extractor,
        ["rename_local_dims"],
        params,
        {},
    )
    return new_model


def _dim_params(model: onnx.ModelProto) -> dict[str, list[str | int]]:
    """
    Return {value_name: [dim0, dim1, ...]} for all graph.value_info entries,
    where each dim is the int dim_value or the str dim_param.
    """
    result = {}
    for vi in model.graph.value_info:
        dims = []
        for dim in vi.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(dim.dim_value)
            elif dim.HasField("dim_param"):
                dims.append(dim.dim_param)
            else:
                dims.append(None)
        result[vi.name] = dims
    return result


def test_noop_when_no_symbolic_io_dims(tmp_path: Path) -> None:
    """Pass is a no-op when all I/O dims are integers — nothing to check."""
    add = onnx.helper.make_node("Add", inputs=["x", "y"], outputs=["mid"], name="add")
    relu = onnx.helper.make_node("Relu", inputs=["mid"], outputs=["out"], name="relu")
    vi_mid = onnx.helper.make_tensor_value_info("mid", onnx.TensorProto.FLOAT, [4, 128])

    graph = onnx.helper.make_graph(
        nodes=[add, relu],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4, 128]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [4, 128]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [4, 128])],
        value_info=[vi_mid],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    assert _dim_params(new_model) == {"mid": [4, 128]}


def test_legitimate_dim_preserved(tmp_path: Path) -> None:
    """An intermediate value that flows from a symbolic input keeps its dim_param."""
    # Graph: x["batch"] -> Relu -> z["batch"] -> output["batch"]
    relu = onnx.helper.make_node("Relu", inputs=["x"], outputs=["z"], name="relu")
    vi_z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, ["batch", 128])

    graph = onnx.helper.make_graph(
        nodes=[relu],
        name="g",
        inputs=[onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 128])],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, ["batch", 128])],
        value_info=[vi_z],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)
    # "batch" is legitimately propagated — must not be renamed
    assert dims["z"][0] == "batch"


def test_spurious_dim_renamed(tmp_path: Path) -> None:
    """
    A dangling intermediate value whose dim_param matches a global I/O dim
    but has no data-flow connection to any I/O tensor carrying that dim gets renamed.

    Graph:
      x[batch, 128] -> Relu -> z[batch, 128] -> Identity -> out[batch, 128]
      const_val is produced by a Constant node but consumed by nothing.
      Its "batch" annotation is spurious — it has no path to/from any I/O
      tensor that declares "batch".
    """
    const_node = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["const_val"],
        name="const",
        value=onnx.numpy_helper.from_array(np.zeros((4, 128), dtype="float32"), name="const_val"),
    )
    relu = onnx.helper.make_node("Relu", inputs=["x"], outputs=["z"], name="relu")
    identity = onnx.helper.make_node("Identity", inputs=["z"], outputs=["out"], name="identity")

    vi_const = onnx.helper.make_tensor_value_info("const_val", onnx.TensorProto.FLOAT, ["batch", 128])
    vi_z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, ["batch", 128])

    graph = onnx.helper.make_graph(
        nodes=[const_node, relu, identity],
        name="g",
        inputs=[onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 128])],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, ["batch", 128])],
        value_info=[vi_const, vi_z],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)

    # const_val has no path to/from any I/O tensor with "batch" — renamed
    assert dims["const_val"][0] != "batch"
    assert dims["const_val"][0].startswith("__local_batch_")
    assert dims["const_val"][1] == 128

    # z is reachable from x[batch] (forward) and from out[batch] (backward) — preserved
    assert dims["z"][0] == "batch"
    assert dims["z"][1] == 128


def test_reshape_output_dim_renamed(tmp_path: Path) -> None:
    """
    A Reshape output annotated with a dim from a graph input is renamed when no
    node input carries that dim.

    Graph:
      mask[batch, 128] (graph input, carries "batch")
      x[4, 128] -> Reshape(shape=[-1, 128]) -> z[batch, 128] -> Identity -> out[4, 128]

    Reshape's inputs are x (no "batch") and shape (no "batch"). z's "batch" is not
    propagated from any input → renamed.
    """
    shape_init = onnx.numpy_helper.from_array(np.array([-1, 128], dtype="int64"), name="shape")
    reshape = onnx.helper.make_node("Reshape", inputs=["x", "shape"], outputs=["z"], name="reshape")
    identity = onnx.helper.make_node("Identity", inputs=["z"], outputs=["out"], name="identity")
    vi_z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, ["batch", 128])

    graph = onnx.helper.make_graph(
        nodes=[reshape, identity],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4, 128]),
            # mask is a graph input carrying "batch" — makes "batch" a global dim
            onnx.helper.make_tensor_value_info("mask", onnx.TensorProto.FLOAT, ["batch", 128]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [4, 128])],
        initializer=[shape_init],
        value_info=[vi_z],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)
    # Reshape inputs (x, shape) carry no "batch" → z's annotation is spurious → renamed
    assert dims["z"][0] != "batch"
    assert dims["z"][0].startswith("__local_batch_")
    assert dims["z"][1] == 128


def test_multiple_global_dims_independent(tmp_path: Path) -> None:
    """
    Two different global dim_params are handled independently.

    Graph:
      x[batch, seq] -> Relu -> z[batch, seq] -> output[batch, seq]
      Constant() -> detached[batch, seq]   (no inputs — both dims spurious)
    """
    relu = onnx.helper.make_node("Relu", inputs=["x"], outputs=["z"], name="relu")
    const_node = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["detached"],
        name="const",
        value=onnx.numpy_helper.from_array(np.zeros((4, 8), dtype="float32"), name="detached"),
    )
    vi_z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, ["batch", "seq"])
    vi_detached = onnx.helper.make_tensor_value_info("detached", onnx.TensorProto.FLOAT, ["batch", "seq"])

    graph = onnx.helper.make_graph(
        nodes=[relu, const_node],
        name="g",
        inputs=[onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", "seq"])],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, ["batch", "seq"])],
        value_info=[vi_z, vi_detached],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)

    # z is produced by Relu(x), where x carries both dims — both preserved
    assert dims["z"][0] == "batch"
    assert dims["z"][1] == "seq"

    # detached is produced by Constant (no inputs) — both dims renamed
    assert dims["detached"][0].startswith("__local_batch_")
    assert dims["detached"][1].startswith("__local_seq_")


def test_renamed_dims_are_unique(tmp_path: Path) -> None:
    """Counter ensures renamed dims get unique names even across multiple renames."""
    const1 = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c1"],
        name="c1",
        value=onnx.numpy_helper.from_array(np.zeros((4, 128), dtype="float32"), name="c1"),
    )
    const2 = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["c2"],
        name="c2",
        value=onnx.numpy_helper.from_array(np.zeros((4, 128), dtype="float32"), name="c2"),
    )
    add = onnx.helper.make_node("Add", inputs=["x", "x"], outputs=["z"], name="add")

    vi_c1 = onnx.helper.make_tensor_value_info("c1", onnx.TensorProto.FLOAT, ["batch", 128])
    vi_c2 = onnx.helper.make_tensor_value_info("c2", onnx.TensorProto.FLOAT, ["batch", 128])
    vi_z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, ["batch", 128])

    graph = onnx.helper.make_graph(
        nodes=[const1, const2, add],
        name="g",
        inputs=[onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 128])],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, ["batch", 128])],
        value_info=[vi_c1, vi_c2, vi_z],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)

    renamed = {dims["c1"][0], dims["c2"][0]}
    # Both renamed and distinct from each other
    assert len(renamed) == 2
    for name in renamed:
        assert name.startswith("__local_batch_")

    # z is reachable from x (x -> add -> z) and must keep its "batch" dim
    assert dims["z"][0] == "batch"


def test_concat_spurious_dim_not_propagated(tmp_path: Path) -> None:
    """
    Regression test for LFM2-1.2B: a Concat output annotated with total_seq is
    spurious because neither of its inputs (past, mm_out) carry that dim.

    Graph:
      mask [1, total_seq] -> MatMul(weight [4,4]) -> mm_out [1, 4]
      past [1, 3]
      Concat([past, mm_out], axis=1) -> concat_out  (value_info: [1, total_seq])
      Identity(concat_out) -> out [1, 7]             (graph output, integer shape)

    Concat's inputs carry no total_seq dim → concat_out[1] is renamed.
    """
    weight_init = onnx.numpy_helper.from_array(np.zeros((4, 4), dtype=np.float32), name="weight")

    matmul = onnx.helper.make_node("MatMul", inputs=["mask", "weight"], outputs=["mm_out"], name="matmul")
    concat = onnx.helper.make_node("Concat", inputs=["past", "mm_out"], outputs=["concat_out"], name="concat", axis=1)
    identity = onnx.helper.make_node("Identity", inputs=["concat_out"], outputs=["out"], name="identity")

    vi_mm_out = onnx.helper.make_tensor_value_info("mm_out", onnx.TensorProto.FLOAT, [1, 4])
    vi_concat_out = onnx.helper.make_tensor_value_info("concat_out", onnx.TensorProto.FLOAT, [1, "total_seq"])

    graph = onnx.helper.make_graph(
        nodes=[matmul, concat, identity],
        name="g",
        inputs=[
            onnx.helper.make_tensor_value_info("mask", onnx.TensorProto.FLOAT, [1, "total_seq"]),
            onnx.helper.make_tensor_value_info("past", onnx.TensorProto.FLOAT, [1, 3]),
        ],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 7])],
        initializer=[weight_init],
        value_info=[vi_mm_out, vi_concat_out],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)

    # concat_out axis 1 is the Concat axis — not inherited from any single input;
    # MatMul blocks total_seq from propagating through — must be renamed.
    assert dims["concat_out"][0] == 1
    assert dims["concat_out"][1] != "total_seq"
    assert dims["concat_out"][1].startswith("__local_total_seq_")
    # mm_out has no symbolic dim — unchanged
    assert dims["mm_out"] == [1, 4]


def test_transpose_dim_preserved(tmp_path: Path) -> None:
    """
    Transpose output carries a global dim that is present on its input — preserved.

    x [batch, 128] -> Transpose(perm=[1, 0]) -> z [128, batch] -> out [128, batch]
    Transpose's input x carries "batch", so z's "batch" annotation is not spurious.
    """
    transpose = onnx.helper.make_node("Transpose", inputs=["x"], outputs=["z"], name="tp", perm=[1, 0])
    identity = onnx.helper.make_node("Identity", inputs=["z"], outputs=["out"], name="id")
    vi_z = onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [128, "batch"])

    graph = onnx.helper.make_graph(
        nodes=[transpose, identity],
        name="g",
        inputs=[onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 128])],
        outputs=[onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [128, "batch"])],
        value_info=[vi_z],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 14)])

    new_model = run_pass(model, tmp_path)
    dims = _dim_params(new_model)
    # x carries "batch" -> Transpose input has "batch" -> z's annotation is preserved
    assert dims["z"] == [128, "batch"]
