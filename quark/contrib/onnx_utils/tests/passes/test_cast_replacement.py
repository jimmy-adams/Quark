# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Unit tests for make_bf16_cast_wrapped_node in passes/llm/cast_replacement.py.

Behaviour under test:
- Pre-cast (FP16->BF16) nodes are inserted for indices from
  INPUT_INDICES_BF16_CASTS by op_type.
- Post-cast (BF16->FP16) nodes are inserted for indices from
  OUTPUT_INDICES_BF16_CASTS, bounds-checked against the actual output count.
- Duplicate input names share one cast node (deduplication).
- eager_hybrid=False omits the .hybrid_llm_* suffix on cast node names.
- input_select restricts which input indices are forwarded to the new node.
- Unknown op type (not in any index dict, e.g. Gemm) produces no cast nodes.
"""

import logging

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import pytest

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes.llm.cast_replacement import make_bf16_cast_wrapped_node


@pytest.fixture(autouse=True)
def hide_ryzenai_logs(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, "ryzenai_onnx_utils"):
        yield


def _make_extractor(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto] | None = None,
) -> onnx.utils.Extractor:
    """Build a minimal single-graph model and return an extractor over it."""
    graph = onnx.helper.make_graph(nodes, "test", inputs, outputs, initializer=initializers or [])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    return ryzenai_onnx_utils.matcher.get_extractor(model)


def test_pre_and_post_casts_inserted_for_known_op():
    """MatMulNBits (in INPUT_INDICES and OUTPUT_INDICES) gets one pre- and one post-cast."""
    node = onnx.helper.make_node(
        "MatMulNBits",
        inputs=["act", "w", "s", "zp"],
        outputs=["out"],
        name="mm",
        K=128,
        N=256,
        bits=4,
        block_size=128,
    )
    act_vi = onnx.helper.make_tensor_value_info("act", onnx.TensorProto.FLOAT16, [1, 1, 128])
    out_vi = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, 1, 256])
    extractor = _make_extractor([node], [act_vi], [out_vi])

    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(node, "MatMulNBits", "p", "com.ryzenai", extractor)

    # Two cast nodes: one pre (FP16->BF16) and one post (BF16->FP16).
    assert len(cast_nodes) == 2
    pre_cast = cast_nodes[0]
    post_cast = cast_nodes[1]
    # Pre-cast consumes the original input and its output feeds the new node.
    assert pre_cast.input[0] == "act"
    assert pre_cast.name.endswith(".hybrid_llm_0")
    assert new_node.input[0] == pre_cast.output[0]
    # Post-cast produces the original output name; the new node feeds it.
    assert post_cast.output[0] == "out"
    assert post_cast.name.endswith(".hybrid_llm_1")
    assert new_node.output[0] == post_cast.input[0]
    # Dtype direction: pre-cast must go FP16->BF16, post-cast must go BF16->FP16.
    pre_to = next(a.i for a in pre_cast.attribute if a.name == "to")
    post_to = next(a.i for a in post_cast.attribute if a.name == "to")
    assert pre_to == onnx.TensorProto.BFLOAT16  # 16
    assert post_to == onnx.TensorProto.FLOAT16  # 10
    # New node metadata.
    assert new_node.op_type == "MatMulNBits"
    assert new_node.domain == "com.ryzenai"


def test_unknown_op_type_produces_no_casts():
    """Gemm (not in any index dict) results in an empty cast_nodes list."""
    node = onnx.helper.make_node("Gemm", inputs=["a", "b"], outputs=["out"], name="gemm")
    a_vi = onnx.helper.make_tensor_value_info("a", onnx.TensorProto.FLOAT16, [1, 128, 128])
    b_vi = onnx.helper.make_tensor_value_info("b", onnx.TensorProto.FLOAT16, [128, 256])
    out_vi = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, 128, 256])
    extractor = _make_extractor([node], [a_vi, b_vi], [out_vi])

    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(node, "Gemm", "p", "com.ryzenai", extractor)

    assert cast_nodes == []
    assert tvis == []
    assert list(new_node.input) == ["a", "b"]
    assert list(new_node.output) == ["out"]
    assert new_node.domain == "com.ryzenai"


def test_duplicate_input_reuses_single_cast():
    """SkipSimplifiedLayerNormalization with input[0]==input[1] emits only one pre-cast node."""
    gamma = onnx.numpy_helper.from_array(np.ones(128, dtype=np.float32), name="gamma")
    node = onnx.helper.make_node(
        "SkipSimplifiedLayerNormalization",
        inputs=["x", "x", "gamma"],  # input[0] == input[1]
        outputs=["out", "", "", "skip_out"],
        name="sslrn",
        epsilon=1e-5,
        domain="com.microsoft",
    )
    x_vi = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 1, 128])
    out_vi = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, 1, 128])
    skip_out_vi = onnx.helper.make_tensor_value_info("skip_out", onnx.TensorProto.FLOAT16, [1, 1, 128])
    extractor = _make_extractor([node], [x_vi], [out_vi, skip_out_vi], initializers=[gamma])

    new_node, cast_nodes, _ = make_bf16_cast_wrapped_node(
        node, "SkipSimplifiedLayerNormalizationBf", "p", "com.ryzenai", extractor
    )

    # Only one unique pre-cast node for "x" even though it appears at indices 0 and 1.
    pre_casts = [n for n in cast_nodes if n.input[0] == "x"]
    assert len(pre_casts) == 1
    # Both input positions in the new node point to the same cast wire.
    assert new_node.input[0] == new_node.input[1]


def test_optional_output_bounds_checked():
    """output[3] is skipped when node has fewer than 4 outputs; no IndexError raised."""
    gamma = onnx.numpy_helper.from_array(np.ones(128, dtype=np.float32), name="gamma")
    node = onnx.helper.make_node(
        "SkipSimplifiedLayerNormalization",
        inputs=["x", "skip", "gamma"],
        outputs=["out"],  # no output[3]
        name="sslrn",
        epsilon=1e-5,
        domain="com.microsoft",
    )
    x_vi = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 1, 128])
    skip_vi = onnx.helper.make_tensor_value_info("skip", onnx.TensorProto.FLOAT16, [1, 1, 128])
    out_vi = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, 1, 128])
    extractor = _make_extractor([node], [x_vi, skip_vi], [out_vi], initializers=[gamma])

    new_node, cast_nodes, _ = make_bf16_cast_wrapped_node(
        node, "SkipSimplifiedLayerNormalizationBf", "p", "com.ryzenai", extractor
    )

    # Should not raise; new_node has exactly one output (no output[3] cast inserted).
    assert len(new_node.output) == 1
    # Both in-bounds input cast indices (0 and 1) must still emit pre-cast nodes.
    pre_casts = [n for n in cast_nodes if n.input[0] in ("x", "skip")]
    assert len(pre_casts) == 2
    # The in-bounds output (index 0) must still have a post-cast node producing "out".
    post_casts = [n for n in cast_nodes if n.output[0] == "out"]
    assert len(post_casts) == 1


def test_label_casts_false_omits_suffix():
    """eager_hybrid=False means no .hybrid_llm_* suffix on any cast node name."""
    node = onnx.helper.make_node(
        "MatMulNBits",
        inputs=["act", "w", "s", "zp"],
        outputs=["out"],
        name="mm",
        K=128,
        N=256,
        bits=4,
        block_size=128,
    )
    act_vi = onnx.helper.make_tensor_value_info("act", onnx.TensorProto.FLOAT16, [1, 1, 128])
    out_vi = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, 1, 256])
    extractor = _make_extractor([node], [act_vi], [out_vi])

    _, cast_nodes, _ = make_bf16_cast_wrapped_node(
        node, "MatMulNBits", "p", "com.ryzenai", extractor, eager_hybrid=False
    )

    for cast_node in cast_nodes:
        assert ".hybrid_llm_" not in cast_node.name


def test_input_select_drops_unselected_indices():
    """input_select=[0,1,2,3,5] drops index 4 (g_idx) from the new node's inputs."""
    node = onnx.helper.make_node(
        "MatMulNBits",
        inputs=["act", "w", "s", "zp", "g", "bias"],
        outputs=["out"],
        name="mm",
        K=128,
        N=256,
        bits=4,
        block_size=128,
    )
    act_vi = onnx.helper.make_tensor_value_info("act", onnx.TensorProto.FLOAT16, [1, 1, 128])
    out_vi = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT16, [1, 1, 256])
    extractor = _make_extractor([node], [act_vi], [out_vi])

    new_node, cast_nodes, _ = make_bf16_cast_wrapped_node(
        node, "MatMulNBits", "p", "com.ryzenai", extractor, input_select=[0, 1, 2, 3, 5]
    )

    # 5 inputs in new_node (g_idx at original index 4 dropped).
    assert len(new_node.input) == 5
    assert new_node.input[0] == cast_nodes[0].output[0]  # cast wire for "act"
    assert new_node.input[1] == "w"
    assert new_node.input[2] == "s"
    assert new_node.input[3] == "zp"
    assert new_node.input[4] == "bias"  # original index 5, now at index 4
    # One pre-cast (input[0]) and one post-cast (output[0]) for MatMulNBits.
    assert len(cast_nodes) == 2
