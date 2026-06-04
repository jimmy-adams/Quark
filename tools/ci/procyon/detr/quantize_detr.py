"""
Quantize the DETR (ResNet-50) ONNX model using AMD Quark API.

Replicates the full Olive pipeline from olive_ryzen_config.json (olive_ryzen.sh):

  Step 1  onnx_simply           – ONNX simplification via onnxsim
  Step 2  store_ori_model       – save simplified model for the uint16 pass
  Step 3  remove_const_op       – convert Constant ops to graph initializers
  Step 4  onnxruntime_optimize  – ORT basic graph optimisation
                                   (disabling ConstantSharing / MatMulScale* fusions)
  Step 5  split_model           – split at /model/Transpose → trunk + tail
  Step 6  xint8_quantization    – QuarkQuantization (Int8/xint8) on trunk
                                   activation: Int8, symmetric, MinMSE, PowerOf2, per-tensor
                                   weight    : Int8, symmetric, MinMax,  Float32,  per-tensor
                                   algorithm : CLE (cle_steps=6)
  Step 7  uint16_quantization   – QuarkQuantization (UInt16/au16w8) on full ori model
                                   activation: UInt16, asymmetric, Percentile, Float32, per-tensor
                                   weight    : Int8,   symmetric,  MinMax,     Float32,  per-tensor
                                   algorithm : CLE (cle_steps=6)
  Step 8  uint16_split_model    – split uint16 model → keep only uint16 tail
  Step 9  merge_model           – merge xint8 trunk + uint16 tail → final model

All custom Olive pass logic (split, merge, simplify, const-op removal, ORT optimize)
is embedded directly here using only onnx / onnxruntime / onnxsim — no Olive needed.

Usage:
    python quantize_detr.py \\
        --input_model  detr_resnet50_fp32.onnx \\
        --output_model output/ryzen_model/detr_resnet50_xint8_au16w8.onnx \\
        --calib_data   ../../calibration_dataset/detr \\
        --calib_size   200
"""

import argparse
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper
from onnxruntime.quantization import QuantType
from onnxruntime.quantization.calibrate import CalibrationDataReader
from onnxsim import simplify as onnxsim_simplify

from quark.onnx import (
    CalibMethod,
    CLEConfig,
    Int8,
    Int8Spec,
    ModelQuantizer,
    QConfig,
    QLayerConfig,
    QTensorConfig,
    QuantGranularity,
    ScaleType,
    UInt16,
    UInt16Spec,
)

# ---------------------------------------------------------------------------
# Graph utility helpers  (shared by split / merge)
# ---------------------------------------------------------------------------


def _remove_unused_initializers(graph: onnx.GraphProto) -> None:
    used = {inp for node in graph.node for inp in node.input}
    used.update(o.name for o in graph.output)
    unused = [init for init in graph.initializer if init.name not in used]
    for u in unused:
        graph.initializer.remove(u)


def _sync_opsets(target: onnx.ModelProto, *sources: onnx.ModelProto) -> None:
    target.opset_import.clear()
    seen = set()
    for src in sources:
        for opset in src.opset_import:
            key = (opset.domain, opset.version)
            if key not in seen:
                target.opset_import.append(helper.make_operatorsetid(opset.domain, opset.version))
                seen.add(key)


# ---------------------------------------------------------------------------
# Step 1 – onnx_simply  (AMDProcyon2ONNXSIM)
# ---------------------------------------------------------------------------


def onnx_simplify(model: onnx.ModelProto) -> onnx.ModelProto:
    simplified, ok = onnxsim_simplify(model)
    assert ok, "onnxsim: simplified model failed validation"
    return simplified


# ---------------------------------------------------------------------------
# Step 3 – remove_const_op  (AMDProcyon2RemoveConstOp)
# ---------------------------------------------------------------------------


def constant_to_initializer(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace every Constant node with a graph initializer."""
    graph = model.graph
    new_inits, remove_nodes = [], []

    for node in graph.node:
        if node.op_type != "Constant":
            continue
        value_attr = next((a for a in node.attribute if a.name == "value"), None)
        if value_attr is None:
            continue
        tensor = value_attr.t
        tensor.name = node.output[0]
        new_inits.append(tensor)
        remove_nodes.append(node)

    for node in remove_nodes:
        graph.node.remove(node)

    init_dict = {init.name: init for init in graph.initializer}
    for init in new_inits:
        init_dict[init.name] = init
    graph.initializer.clear()
    graph.initializer.extend(init_dict.values())

    # Remove any graph inputs that are now covered by the new initializers
    new_init_names = {i.name for i in new_inits}
    for tensor_input in list(graph.input):
        if tensor_input.name in new_init_names:
            graph.input.remove(tensor_input)

    return model


# ---------------------------------------------------------------------------
# Step 4 – onnxruntime_optimize  (AMDProcyon2ONNXRuntimeOptimize)
# ---------------------------------------------------------------------------


def onnxruntime_optimize(input_path: str, output_path: str) -> None:
    """Run ORT basic graph optimisation, skipping fusions that interfere with Quark."""
    sess_opt = ort.SessionOptions()
    sess_opt.optimized_model_filepath = output_path
    sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    ort.InferenceSession(
        input_path,
        sess_opt,
        providers=["CPUExecutionProvider"],
        disabled_optimizers=["ConstantSharing", "MatMulScaleFusion", "MatMulAddFusion"],
    )


# ---------------------------------------------------------------------------
# Step 5 / 8 – split_model  (AMDProcyon2DetrSplitModel)
# ---------------------------------------------------------------------------


def _reachable_nodes(graph: onnx.GraphProto, tensor_name: str):
    """Return (nodes, tensor_names) reachable *backwards* from tensor_name."""
    reachable = {tensor_name}
    nodes = []
    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if node in nodes:
                continue
            if any(out in reachable for out in node.output):
                nodes.append(node)
                reachable.update(node.input)
                changed = True
    return nodes, reachable


def split_model(
    model_path: str,
    split_node_name: str,
) -> tuple[onnx.ModelProto, onnx.ModelProto]:
    """
    Split the model at the output of *split_node_name*.

    Returns (trunk_model, tail_model) where trunk outputs the split tensor
    and tail takes it as its single input.
    """
    model = onnx.load(model_path)
    graph = model.graph

    split_tensor = None
    for node in graph.node:
        if node.name == split_node_name:
            split_tensor = node.output[0]
            break
    if split_tensor is None:
        raise ValueError(f"Node '{split_node_name}' not found in model graph.")

    nodes_A, _ = _reachable_nodes(graph, split_tensor)

    trunk = helper.make_model(
        helper.make_graph(
            nodes_A,
            name="trunk",
            inputs=graph.input,
            outputs=[helper.make_tensor_value_info(split_tensor, onnx.TensorProto.FLOAT, None)],
            initializer=list(graph.initializer),
        )
    )
    _remove_unused_initializers(trunk.graph)
    _sync_opsets(trunk, model)
    trunk.ir_version = model.ir_version

    nodes_B = [n for n in graph.node if n not in nodes_A]
    tail = helper.make_model(
        helper.make_graph(
            nodes_B,
            name="tail",
            inputs=[helper.make_tensor_value_info(split_tensor, onnx.TensorProto.FLOAT, None)],
            outputs=list(graph.output),
            initializer=list(graph.initializer),
        )
    )
    _remove_unused_initializers(tail.graph)
    _sync_opsets(tail, model)
    tail.ir_version = model.ir_version

    return trunk, tail


# ---------------------------------------------------------------------------
# Step 9 – merge_model  (AMDProcyon2DetrMergeModel)
# ---------------------------------------------------------------------------


def merge_models(
    trunk_path: str,
    tail_path: str,
) -> onnx.ModelProto:
    """Concatenate trunk and tail into a single ONNX graph."""
    A = onnx.load(trunk_path)
    B = onnx.load(tail_path)

    merged_nodes = list(A.graph.node) + list(B.graph.node)

    init_dict = {init.name: init for init in A.graph.initializer}
    for init in B.graph.initializer:
        if init.name not in init_dict:
            init_dict[init.name] = init

    merged_graph = helper.make_graph(
        merged_nodes,
        name="merged",
        inputs=list(A.graph.input),
        outputs=list(B.graph.output),
        initializer=list(init_dict.values()),
    )
    merged = helper.make_model(merged_graph)
    _sync_opsets(merged, A, B)
    merged.ir_version = max(A.ir_version, B.ir_version)
    _remove_unused_initializers(merged.graph)
    return merged


# ---------------------------------------------------------------------------
# Calibration data reader  (mirrors user_script.py)
# ---------------------------------------------------------------------------


def get_model_input_name(model_path: str) -> str:
    """Return the first non-initializer graph-input tensor name from an ONNX model."""
    model = onnx.load(model_path)
    init_names = {i.name for i in model.graph.initializer}
    for inp in model.graph.input:
        if inp.name not in init_names:
            return inp.name
    return model.graph.input[0].name


def preprocess_input(img: np.ndarray, transpose: bool) -> np.ndarray:
    """Resize to 800×800, BGR→RGB, ImageNet normalisation."""
    img = cv2.resize(img, (800, 800))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mean_vec = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    stddev_vec = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    if transpose:
        img = np.transpose(img, axes=[2, 0, 1])
        norm = np.zeros(img.shape, dtype=np.float32)
        for c in range(img.shape[0]):
            norm[c] = (img[c] / 255.0 - mean_vec[c]) / stddev_vec[c]
    else:
        norm = np.zeros(img.shape, dtype=np.float32)
        for c in range(img.shape[2]):
            norm[:, :, c] = (img[:, :, c] / 255.0 - mean_vec[c]) / stddev_vec[c]
    return norm


class DetrDataReader(CalibrationDataReader):
    """
    Wraps a directory of calibration images.
    get_next() → {input_name: (1, C, 800, 800)}  (transpose=True per config).
    """

    def __init__(
        self,
        data_dir: str,
        input_name: str = "input",
        calib_size: int | None = None,
        transpose: bool = True,
    ):
        self.input_name = input_name
        self._transpose = transpose
        files = [
            os.path.join(data_dir, f)
            for f in sorted(os.listdir(data_dir))
            if os.path.isfile(os.path.join(data_dir, f)) and cv2.haveImageReader(os.path.join(data_dir, f))
        ]
        self._files = files[:calib_size] if calib_size else files
        self._index = 0

    def __len__(self) -> int:
        return len(self._files)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._files):
            return None
        img = cv2.imread(self._files[self._index])
        self._index += 1
        img = preprocess_input(img, transpose=self._transpose)
        return {self.input_name: np.expand_dims(img, axis=0)}

    def rewind(self) -> None:
        self._index = 0


# ---------------------------------------------------------------------------
# Quantization configs
# ---------------------------------------------------------------------------

# Per-tensor overrides for the uint16 pass (from olive_ryzen_config.json)
_TENSOR_QUANT_OVERRIDES = {
    "onnx::MatMul_4617": [{"axis": 0}],
    "model.encoder.layers.0.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4616": [{"axis": 0}],
    "model.encoder.layers.0.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4628": [{"axis": 0}],
    "model.encoder.layers.0.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4660": [{"axis": 0}],
    "model.encoder.layers.0.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4661": [{"axis": 1}],
    "model.encoder.layers.0.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4662": [{"axis": 1}],
    "model.encoder.layers.0.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_4664": [{"axis": 0}],
    "model.encoder.layers.1.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4663": [{"axis": 0}],
    "model.encoder.layers.1.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4675": [{"axis": 0}],
    "model.encoder.layers.1.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4707": [{"axis": 0}],
    "model.encoder.layers.1.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4708": [{"axis": 1}],
    "model.encoder.layers.1.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4709": [{"axis": 1}],
    "model.encoder.layers.1.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_4711": [{"axis": 0}],
    "model.encoder.layers.2.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4710": [{"axis": 0}],
    "model.encoder.layers.2.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4722": [{"axis": 0}],
    "model.encoder.layers.2.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4754": [{"axis": 0}],
    "model.encoder.layers.2.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4755": [{"axis": 1}],
    "model.encoder.layers.2.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4756": [{"axis": 1}],
    "model.encoder.layers.2.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_4758": [{"axis": 0}],
    "model.encoder.layers.3.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4757": [{"axis": 0}],
    "model.encoder.layers.3.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4769": [{"axis": 0}],
    "model.encoder.layers.3.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4801": [{"axis": 0}],
    "model.encoder.layers.3.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4802": [{"axis": 1}],
    "model.encoder.layers.3.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4803": [{"axis": 1}],
    "model.encoder.layers.3.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_4805": [{"axis": 0}],
    "model.encoder.layers.4.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4804": [{"axis": 0}],
    "model.encoder.layers.4.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4816": [{"axis": 0}],
    "model.encoder.layers.4.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4848": [{"axis": 0}],
    "model.encoder.layers.4.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4849": [{"axis": 1}],
    "model.encoder.layers.4.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4850": [{"axis": 1}],
    "model.encoder.layers.4.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_4852": [{"axis": 0}],
    "model.encoder.layers.5.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4851": [{"axis": 0}],
    "model.encoder.layers.5.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4863": [{"axis": 0}],
    "model.encoder.layers.5.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4895": [{"axis": 0}],
    "model.encoder.layers.5.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4896": [{"axis": 1}],
    "model.encoder.layers.5.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4897": [{"axis": 1}],
    "model.encoder.layers.5.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_5386": [{"axis": 0}],
    "model.decoder.layers.5.encoder_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5299": [{"axis": 0}],
    "model.decoder.layers.4.encoder_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5212": [{"axis": 0}],
    "model.decoder.layers.3.encoder_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5125": [{"axis": 0}],
    "model.decoder.layers.2.encoder_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5038": [{"axis": 0}],
    "model.decoder.layers.1.encoder_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4951": [{"axis": 0}],
    "model.decoder.layers.0.encoder_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4962": [{"axis": 0}],
    "model.decoder.layers.0.encoder_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4994": [{"axis": 0}],
    "model.decoder.layers.0.encoder_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4995": [{"axis": 1}],
    "model.decoder.layers.0.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_4996": [{"axis": 1}],
    "model.decoder.layers.0.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_4998": [{"axis": 0}],
    "model.decoder.layers.1.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_4997": [{"axis": 0}],
    "model.decoder.layers.1.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5009": [{"axis": 0}],
    "model.decoder.layers.1.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5036": [{"axis": 0}],
    "model.decoder.layers.1.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5037": [{"axis": 0}],
    "model.decoder.layers.1.encoder_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5049": [{"axis": 0}],
    "model.decoder.layers.1.encoder_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5081": [{"axis": 0}],
    "model.decoder.layers.1.encoder_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5082": [{"axis": 1}],
    "model.decoder.layers.1.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_5083": [{"axis": 1}],
    "model.decoder.layers.1.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_5085": [{"axis": 0}],
    "model.decoder.layers.2.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5084": [{"axis": 0}],
    "model.decoder.layers.2.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5096": [{"axis": 0}],
    "model.decoder.layers.2.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5123": [{"axis": 0}],
    "model.decoder.layers.2.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5124": [{"axis": 0}],
    "model.decoder.layers.2.encoder_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5136": [{"axis": 0}],
    "model.decoder.layers.2.encoder_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5168": [{"axis": 0}],
    "model.decoder.layers.2.encoder_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5169": [{"axis": 1}],
    "model.decoder.layers.2.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_5170": [{"axis": 1}],
    "model.decoder.layers.2.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_5172": [{"axis": 0}],
    "model.decoder.layers.3.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5171": [{"axis": 0}],
    "model.decoder.layers.3.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5183": [{"axis": 0}],
    "model.decoder.layers.3.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5210": [{"axis": 0}],
    "model.decoder.layers.3.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5211": [{"axis": 0}],
    "model.decoder.layers.3.encoder_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5223": [{"axis": 0}],
    "model.decoder.layers.3.encoder_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5255": [{"axis": 0}],
    "model.decoder.layers.3.encoder_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5256": [{"axis": 1}],
    "model.decoder.layers.3.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_5257": [{"axis": 1}],
    "model.decoder.layers.3.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_5259": [{"axis": 0}],
    "model.decoder.layers.4.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5258": [{"axis": 0}],
    "model.decoder.layers.4.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5270": [{"axis": 0}],
    "model.decoder.layers.4.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5297": [{"axis": 0}],
    "model.decoder.layers.4.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5298": [{"axis": 0}],
    "model.decoder.layers.4.encoder_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5310": [{"axis": 0}],
    "model.decoder.layers.4.encoder_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5342": [{"axis": 0}],
    "model.decoder.layers.4.encoder_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5343": [{"axis": 1}],
    "model.decoder.layers.4.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_5344": [{"axis": 1}],
    "model.decoder.layers.4.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_5346": [{"axis": 0}],
    "model.decoder.layers.5.self_attn.k_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5345": [{"axis": 0}],
    "model.decoder.layers.5.self_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5357": [{"axis": 0}],
    "model.decoder.layers.5.self_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5384": [{"axis": 0}],
    "model.decoder.layers.5.self_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5385": [{"axis": 0}],
    "model.decoder.layers.5.encoder_attn.q_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5397": [{"axis": 0}],
    "model.decoder.layers.5.encoder_attn.v_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5429": [{"axis": 0}],
    "model.decoder.layers.5.encoder_attn.out_proj.bias": [{"axis": 0}],
    "onnx::MatMul_5430": [{"axis": 1}],
    "model.decoder.layers.5.fc1.bias": [{"axis": 0}],
    "onnx::MatMul_5431": [{"axis": 1}],
    "model.decoder.layers.5.fc2.bias": [{"axis": 0}],
    "onnx::MatMul_5432": [{"axis": 1}],
    "class_labels_classifier.bias": [{"axis": 0}],
    "onnx::MatMul_5433": [{"axis": 1}],
    "bbox_predictor.layers.0.bias": [{"axis": 0}],
    "onnx::MatMul_5434": [{"axis": 1}],
    "bbox_predictor.layers.1.bias": [{"axis": 0}],
    "onnx::MatMul_5435": [{"axis": 1}],
    "bbox_predictor.layers.2.bias": [{"axis": 0}],
    # Tensor that must stay in UInt16 (was MixedPrecisionTensor in the Olive config).
    # Specified here directly with the correct QuantType object to avoid the legacy
    # MixedPrecisionTensor mapper injecting a plain string as quant_type.
    "/model/decoder/layers.0/encoder_attn/Reshape_3_output_0": [{"quant_type": QuantType.QUInt16}],
}


def build_xint8_config() -> QConfig:
    """
    Translates 'xint8_quantization' from olive_ryzen_config.json.

    global_config:
      activation – Int8, symmetric, MinMSE, PowerOf2 scale, per-tensor
                   (MinMSEModePof2Scale="MostCommon" implies PowerOf2)
      weight     – Int8, symmetric, MinMax, Float32 scale, per-tensor
    algo_config  : CLE (cle_steps=6)
    extra_options: CalibWorkerNum=1, SimplifyModel=False, EnableNPUCnn=True,
                   ConvertNCHWToNHWC=True, MinMSEModePof2Scale="MostCommon",
                   ExecutionProviders=["CPUExecutionProvider"], Int32Bias=False
    """
    activation_spec = Int8Spec(
        symmetric=True,
        scale_type=ScaleType.PowerOf2,
        calibration_method=CalibMethod.MinMSE,
        quant_granularity=QuantGranularity.Tensor,
        data_type=Int8,
    )
    weight_spec = QTensorConfig(
        symmetric=True,
        scale_type=ScaleType.Float32,
        calibration_method=CalibMethod.MinMax,
        quant_granularity=QuantGranularity.Tensor,
        data_type=Int8,
    )
    return QConfig(
        global_config=QLayerConfig(activation=activation_spec, weight=weight_spec),
        exclude=["/model/Transpose"],
        algo_config=[CLEConfig(cle_steps=6)],
        extra_options={
            "CalibWorkerNum": 1,
            "SimplifyModel": False,
            "EnableNPUCnn": True,
            "ConvertNCHWToNHWC": True,
            "MinMSEModePof2Scale": "MostCommon",
            "ExecutionProviders": ["CPUExecutionProvider"],
            "Int32Bias": False,
        },
    )


def build_uint16_config() -> QConfig:
    """
    Translates 'uint16_quantization' from olive_ryzen_config.json.

    global_config:
      activation – UInt16, asymmetric, Percentile, Float32 scale, per-tensor
      weight     – Int8, symmetric, MinMax, Float32 scale, per-tensor
    algo_config  : CLE (cle_steps=6)
    extra_options: SimplifyModel=False, AdjustBiasScale=False,
                   ConvertNCHWToNHWC=True, Percentile=99.999,
                   ExecutionProviders=["CPUExecutionProvider"], OptimizeModel=True,
                   TensorQuantOverrides={...}, MixedPrecisionTensor={...}
    """
    activation_spec = UInt16Spec(
        symmetric=False,
        scale_type=ScaleType.Float32,
        calibration_method=CalibMethod.Percentile,
        quant_granularity=QuantGranularity.Tensor,
        data_type=UInt16,
    )
    weight_spec = QTensorConfig(
        symmetric=True,
        scale_type=ScaleType.Float32,
        calibration_method=CalibMethod.MinMax,
        quant_granularity=QuantGranularity.Tensor,
        data_type=Int8,
    )
    return QConfig(
        global_config=QLayerConfig(activation=activation_spec, weight=weight_spec),
        exclude=["/model/Transpose"],
        algo_config=[CLEConfig(cle_steps=6)],
        extra_options={
            "SimplifyModel": False,
            "AdjustBiasScale": False,
            "ConvertNCHWToNHWC": True,
            "Percentile": 99.999,
            "ExecutionProviders": ["CPUExecutionProvider"],
            "OptimizeModel": True,
            "TensorQuantOverrides": _TENSOR_QUANT_OVERRIDES,
        },
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    W = args.work_dir
    os.makedirs(W, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_model)), exist_ok=True)

    SPLIT_NODE = "/model/Transpose"

    # ------------------------------------------------------------------
    # Steps 1-2: simplify + store ori
    # ------------------------------------------------------------------
    print("[1/9] ONNX simplification (onnxsim)...")
    ori_model = onnx.load(args.input_model)
    sim_model = onnx_simplify(ori_model)

    # Save simplified model as "ori" — this is what the uint16 pass quantizes
    ori_path = os.path.join(W, "detr_resnet50_fp32_ori.onnx")
    onnx.save(sim_model, ori_path)
    print(f"[2/9] Saved ori (simplified) model -> {ori_path}")

    # ------------------------------------------------------------------
    # Steps 3-4: remove Constant ops + ORT optimise
    # ------------------------------------------------------------------
    print("[3/9] Converting Constant ops to initializers...")
    no_const = constant_to_initializer(sim_model)

    tmp_no_const_path = os.path.join(W, "detr_resnet50_fp32_no_const.onnx")
    onnx.save(no_const, tmp_no_const_path)

    print("[4/9] OnnxRuntime basic graph optimisation...")
    opt_path = os.path.join(W, "detr_resnet50_fp32_ort_opt.onnx")
    onnxruntime_optimize(tmp_no_const_path, opt_path)

    # ------------------------------------------------------------------
    # Step 5: split ORT-optimised model → trunk + tail
    # ------------------------------------------------------------------
    print(f"[5/9] Splitting model at '{SPLIT_NODE}'...")
    trunk_path = os.path.join(W, "detr_resnet50_fp32_trunk.onnx")
    tail_path = os.path.join(W, "detr_resnet50_fp32_tail.onnx")
    trunk, tail = split_model(opt_path, SPLIT_NODE)
    onnx.save(trunk, trunk_path)
    onnx.save(tail, tail_path)
    print(f"       trunk -> {trunk_path}")
    print(f"       tail  -> {tail_path}")

    # Auto-detect the model's actual input tensor name from the trunk model.
    # The trunk preserves the original graph inputs, so reading it is reliable.
    if args.input_name:
        input_name = args.input_name
    else:
        input_name = get_model_input_name(trunk_path)
    print(f"       calibration input name: '{input_name}'")

    # ------------------------------------------------------------------
    # Step 6: xint8 quantisation of the trunk
    # ------------------------------------------------------------------
    print("[6/9] xint8 (Int8/CLE) quantisation of trunk...")
    xint8_trunk_path = os.path.join(W, "detr_resnet50_trunk_xint8.onnx")

    data_reader = DetrDataReader(
        data_dir=args.calib_data,
        input_name=input_name,
        calib_size=args.calib_size if args.calib_size > 0 else None,
        transpose=True,
    )
    print(f"       {len(data_reader)} calibration images from '{args.calib_data}'")

    xint8_cfg = build_xint8_config()
    ModelQuantizer(xint8_cfg).quantize_model(
        model_input=trunk_path,
        model_output=xint8_trunk_path,
        calibration_data_reader=data_reader,
    )
    if not os.path.exists(xint8_trunk_path):
        raise RuntimeError(
            f"xint8 quantization did not produce '{xint8_trunk_path}'. Check QUARK-ERROR messages above."
        )
    print(f"       xint8 trunk saved -> {xint8_trunk_path}")

    # ------------------------------------------------------------------
    # Step 7: uint16 quantisation of the full ori (simplified) model
    # ------------------------------------------------------------------
    print("[7/9] UInt16 (au16w8/CLE) quantisation of full ori model...")
    uint16_path = os.path.join(W, "detr_resnet50_uint16.onnx")

    data_reader.rewind()
    u16_cfg = build_uint16_config()
    ModelQuantizer(u16_cfg).quantize_model(
        model_input=ori_path,
        model_output=uint16_path,
        calibration_data_reader=data_reader,
    )
    if not os.path.exists(uint16_path):
        raise RuntimeError(f"uint16 quantization did not produce '{uint16_path}'. Check QUARK-ERROR messages above.")
    print(f"       uint16 model saved -> {uint16_path}")

    # ------------------------------------------------------------------
    # Step 8: split uint16 model → keep only the tail
    # ------------------------------------------------------------------
    print(f"[8/9] Splitting uint16 model at '{SPLIT_NODE}' (keep tail)...")
    uint16_tail_path = os.path.join(W, "detr_resnet50_uint16_tail.onnx")
    _, uint16_tail = split_model(uint16_path, SPLIT_NODE)
    onnx.save(uint16_tail, uint16_tail_path)
    print(f"       uint16 tail saved -> {uint16_tail_path}")

    # ------------------------------------------------------------------
    # Step 9: merge xint8 trunk + uint16 tail → final model
    # ------------------------------------------------------------------
    print("[9/9] Merging xint8 trunk + uint16 tail...")
    merged = merge_models(xint8_trunk_path, uint16_tail_path)
    onnx.save(merged, args.output_model)
    print(f"\n[INFO] Final model saved -> '{args.output_model}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize DETR with Quark — replicates the full olive_ryzen_config.json pipeline (9 steps)"
    )
    parser.add_argument(
        "--input_model",
        default="detr_resnet50_fp32.onnx",
        help="Path to the input FP32 ONNX model.",
    )
    parser.add_argument(
        "--output_model",
        default="output/ryzen_model/detr_resnet50_xint8_au16w8.onnx",
        help="Path for the final quantized model (xint8 trunk + au16w8 tail).",
    )
    parser.add_argument(
        "--calib_data",
        default="../../calibration_dataset/detr",
        help="Directory containing calibration images (800×800 COCO-style).",
    )
    parser.add_argument(
        "--input_name",
        default="",
        help="ONNX model input tensor name. If empty (default), the name is auto-detected from the model.",
    )
    parser.add_argument(
        "--calib_size",
        type=int,
        default=0,
        help="Maximum calibration images to use (0 = all).",
    )
    parser.add_argument(
        "--work_dir",
        default="tmp_quantize_detr",
        help="Directory for intermediate models and artefacts.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
