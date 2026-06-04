"""
Quantize the SAM2 image decoder ONNX model using the AMD Quark ONNX API.

The Quark quantization configuration is hard-coded in this script to match the
decoder settings previously defined in `olive_ryzen_decoder_config.json`.
Before quantization, the script rewrites eligible Conv nodes to MatMul/Gemm
form, then runs Quark static quantization using calibration data generated like
`olive_ryzen_decoder_data_script.py`.

Usage:
    python quantize_sam2_decoder.py \
        --input_model sam2_image_decoder_fp32.onnx \
        --output_model output/sam2_decoder_ryzen/sam2_image_decoder_au8w8.onnx \
        --calib_data ../../calibration_dataset/sam2
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.onnx import (
    AdaRoundConfig,
    CalibMethod,
    CLEConfig,
    Int8Spec,
    ModelQuantizer,
    QConfig,
    QLayerConfig,
    QuantGranularity,
    SmoothQuantConfig,
    UInt8Spec,
)

SCRIPT_DIR = Path(__file__).resolve().parent


_ORDERED_CALIB_FILES = [
    "126.png",
    "0.png",
    "9.png",
    "38.png",
    "3.png",
    "75.png",
    "13.png",
    "183.png",
    "152.png",
    "52.png",
    "5.png",
    "63.png",
    "148.png",
    "164.png",
    "35.png",
    "196.png",
    "178.png",
    "137.png",
    "105.png",
    "147.png",
    "77.png",
    "132.png",
    "32.png",
    "130.png",
    "111.png",
    "155.png",
    "12.png",
    "88.png",
    "158.png",
    "4.png",
    "171.png",
    "21.png",
    "185.png",
    "34.png",
    "66.png",
    "54.png",
    "108.png",
    "109.png",
    "187.png",
    "101.png",
    "184.png",
    "151.png",
    "112.png",
    "41.png",
    "124.png",
    "27.png",
    "25.png",
    "107.png",
    "61.png",
    "56.png",
    "119.png",
    "97.png",
    "69.png",
    "20.png",
    "94.png",
    "11.png",
    "1.png",
    "114.png",
    "29.png",
    "154.png",
    "18.png",
    "64.png",
    "181.png",
    "135.png",
    "189.png",
    "194.png",
    "24.png",
    "133.png",
    "70.png",
    "145.png",
    "55.png",
    "68.png",
    "136.png",
    "128.png",
    "169.png",
    "6.png",
    "157.png",
    "197.png",
    "191.png",
    "23.png",
    "2.png",
    "176.png",
    "50.png",
    "162.png",
    "161.png",
    "192.png",
    "84.png",
    "81.png",
    "140.png",
    "19.png",
    "116.png",
    "62.png",
    "100.png",
    "160.png",
    "186.png",
    "115.png",
    "87.png",
    "85.png",
    "122.png",
]

_DEFAULT_INPUT_MODEL = "sam2_image_decoder_fp32.onnx"
_DEFAULT_REWRITTEN_MODEL = "sam2_image_decoder_fp32_conv_to_gemm.onnx"
_DEFAULT_OUTPUT_DIR = "output/sam2_decoder_ryzen"
_DEFAULT_CALIB_DATA = "../../calibration_dataset/sam2"
_DEFAULT_TRANSPOSE = True
_DEFAULT_EXCLUDE_NODES = [
    "/Concat_1",
    "/Unsqueeze_6",
    "/Expand_8",
    "/Equal_6",
    "/Equal_8",
    "/Equal_9",
    "/Equal_10",
    "/Equal_11",
    "/ScatterND",
    "/ScatterND_1",
    "/Resize",
    "/Add",
    "/Concat",
    "/Gather",
    "/Div",
    "/Reshape",
    "/ScatterND",
    "/Gather_2",
    "/Div_1",
    "/Reshape_1",
    "/ScatterND_1",
    "/Mul_6",
]
_DEFAULT_EXTRA_OPTIONS = {
    "CalibWorkerNum": 1,
    "PercentileCandidates": [99.99, 99.999, 99.9999],
    "ConvertNCHWToNHWC": True,
    "EnableNPUCnn": False,
    "Percentile": 99.999,
    "ExecutionProviders": ["CPUExecutionProvider"],
}


def _resolve_path(base_dir: Path, path_str: str | None) -> Path | None:
    if path_str is None:
        return None
    if isinstance(path_str, str) and not path_str.strip():
        return None
    path = Path(path_str)
    return path if path.is_absolute() else (base_dir / path).resolve()


def topological_sort_and_update_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph
    name_to_node = {node.name: node for node in graph.node}
    in_degree = {node.name: 0 for node in graph.node}
    dependents: dict[str, list[str]] = defaultdict(list)

    output_to_node = {}
    for node in graph.node:
        for out in node.output:
            output_to_node[out] = node.name

    for node in graph.node:
        for inp in node.input:
            if inp in output_to_node:
                pred_node_name = output_to_node[inp]
                dependents[pred_node_name].append(node.name)
                in_degree[node.name] += 1

    queue = deque([name for name, degree in in_degree.items() if degree == 0])
    sorted_nodes = []
    while queue:
        node_name = queue.popleft()
        node = name_to_node[node_name]
        sorted_nodes.append(node)
        for dep in dependents[node_name]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(sorted_nodes) != len(graph.node):
        raise RuntimeError("Graph has a cycle.")

    graph.ClearField("node")
    graph.node.extend(sorted_nodes)
    return model


def _remove_unused_initializers(graph: onnx.GraphProto) -> None:
    used_tensors = set()
    for node in graph.node:
        used_tensors.update(node.input)
    for out in graph.output:
        used_tensors.add(out.name)

    unused = [init for init in graph.initializer if init.name not in used_tensors]
    for init in unused:
        print(f"Removing unused initializer: {init.name}")
        graph.initializer.remove(init)


def _get_attr_ints(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == onnx.AttributeProto.INTS:
                return list(attr.ints)
            if attr.type == onnx.AttributeProto.INT:
                return [int(attr.i)]
    return default


def _find_initializer_array(model: onnx.ModelProto, name: str) -> np.ndarray | None:
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None


def _get_vi_shape(model: onnx.ModelProto, tensor_name: str) -> list[int] | None:
    def _dims(value_info: onnx.ValueInfoProto) -> list[int] | None:
        if not value_info.type or not value_info.type.tensor_type or not value_info.type.tensor_type.shape:
            return None
        dims = []
        for dim in value_info.type.tensor_type.shape.dim:
            if dim.dim_value:
                dims.append(int(dim.dim_value))
            else:
                return None
        return dims

    for value_info in list(model.graph.value_info) + list(model.graph.output) + list(model.graph.input):
        if value_info.name == tensor_name:
            return _dims(value_info)
    return None


def _eligible_conv(node: onnx.NodeProto) -> bool:
    if node.op_type != "Conv":
        return False
    kernel = _get_attr_ints(node, "kernel_shape")
    stride = _get_attr_ints(node, "strides")
    pads = _get_attr_ints(node, "pads", [0, 0, 0, 0])
    dilations = _get_attr_ints(node, "dilations", [1, 1])
    groups_attr = _get_attr_ints(node, "group", 1)
    if kernel is None or stride is None:
        return False
    if kernel != stride or kernel[0] <= 1:
        return False
    if pads != [0, 0, 0, 0]:
        return False
    if dilations != [1, 1]:
        return False
    groups = groups_attr[0] if isinstance(groups_attr, list) else groups_attr
    return groups == 1


def _rewrite_conv_to_matmul(
    node: onnx.NodeProto, model: onnx.ModelProto
) -> tuple[bool, list[onnx.NodeProto] | None, list[onnx.TensorProto] | None, str | None]:
    if not _eligible_conv(node):
        return False, None, None, None

    if len(node.input) < 2:
        return False, None, None, "missing weight input"
    weight = _find_initializer_array(model, node.input[1])
    if weight is None:
        return False, None, None, "weight not initializer"

    has_bias = len(node.input) >= 3
    bias = _find_initializer_array(model, node.input[2]) if has_bias else None
    if has_bias and bias is None:
        return False, None, None, "bias not initializer"

    kernel = _get_attr_ints(node, "kernel_shape")[0]
    cout, cin, kh, kw = weight.shape
    if kh != kernel or kw != kernel:
        return False, None, None, "weight kernel mismatch"

    input_name = node.input[0]
    output_name = node.output[0]
    prefix = node.name or output_name

    nhwc_shape = None
    out_shape_vi = _get_vi_shape(model, output_name)
    if out_shape_vi and len(out_shape_vi) == 4:
        n_s, cout_s, hk_s, wk_s = out_shape_vi
        nhwc_shape = np.array([n_s, hk_s, wk_s, cout_s], dtype=np.int64)
    else:
        in_shape_vi = _get_vi_shape(model, input_name)
        if in_shape_vi and len(in_shape_vi) == 4:
            n_i, _cin_i, h_i, w_i = in_shape_vi
            if h_i % kernel == 0 and w_i % kernel == 0:
                nhwc_shape = np.array([n_i, h_i // kernel, w_i // kernel, cout], dtype=np.int64)
    if nhwc_shape is None:
        return False, None, None, "dynamic shape; skipping"

    space_depth_dims = _get_vi_shape(model, input_name)
    if space_depth_dims is None or len(space_depth_dims) != 4:
        return False, None, None, "missing static input shape"

    s2d_i_n, s2d_i_c, s2d_i_h, s2d_i_w = space_depth_dims
    block = kernel
    space_depth_inits = []

    reshape1_shape_name = prefix + "_s2d_reshape1_shape"
    reshape1_shape = [s2d_i_n, s2d_i_c, s2d_i_h // block, block, s2d_i_w // block, block]
    space_depth_inits.append(numpy_helper.from_array(np.array(reshape1_shape, dtype=np.int64), reshape1_shape_name))
    reshape1_out = prefix + "_s2d_reshape1_out"
    s2d_reshape1 = helper.make_node(
        "Reshape",
        inputs=[input_name, reshape1_shape_name],
        outputs=[reshape1_out],
        name=prefix + "_s2d_reshape1",
    )

    transpose_out = prefix + "_s2d_transpose_out"
    s2d_transpose = helper.make_node(
        "Transpose",
        inputs=[reshape1_out],
        outputs=[transpose_out],
        perm=[0, 3, 5, 1, 2, 4],
        name=prefix + "_s2d_transpose",
    )

    reshape2_shape_name = prefix + "_s2d_reshape2_shape"
    reshape2_shape = [s2d_i_n, s2d_i_c * block * block, s2d_i_h // block, s2d_i_w // block]
    space_depth_inits.append(numpy_helper.from_array(np.array(reshape2_shape, dtype=np.int64), reshape2_shape_name))
    s2d_reshape2 = helper.make_node(
        "Reshape",
        inputs=[transpose_out, reshape2_shape_name],
        outputs=[prefix + "_SpaceToDepth"],
        name=prefix + "_s2d_reshape2",
    )

    to_nhwc = helper.make_node(
        "Transpose",
        inputs=[prefix + "_SpaceToDepth"],
        outputs=[prefix + "_SpaceToDepth_T"],
        name=prefix + "_SpaceToDepth_transpose",
        perm=[0, 2, 3, 1],
    )

    flat_shape = numpy_helper.from_array(
        np.array([-1, kernel * kernel * cin], dtype=np.int64), prefix + "_flatten_shape"
    )
    flatten = helper.make_node(
        "Reshape",
        inputs=[prefix + "_SpaceToDepth_T", prefix + "_flatten_shape"],
        outputs=[prefix + "_flatten"],
        name=prefix + "_flatten",
    )

    weight_flat = weight.transpose(2, 3, 1, 0).reshape(kernel * kernel * cin, cout).astype(np.float32)
    weight_init = numpy_helper.from_array(weight_flat, prefix + "_matmul_weight")
    matmul = helper.make_node(
        "MatMul",
        inputs=[prefix + "_flatten", prefix + "_matmul_weight"],
        outputs=[prefix + "_MatMul"],
        name=prefix + "_MatMul",
    )

    matmul_out = prefix + "_MatMul"
    initializers = [flat_shape, weight_init]
    nodes = [s2d_reshape1, s2d_transpose, s2d_reshape2, to_nhwc, flatten, matmul]

    if has_bias:
        bias_init = numpy_helper.from_array(bias.astype(np.float32), prefix + "_matmul_bias")
        add = helper.make_node(
            "Add",
            inputs=[prefix + "_MatMul", prefix + "_matmul_bias"],
            outputs=[prefix + "_AddBias"],
            name=prefix + "_AddBias",
        )
        matmul_out = prefix + "_AddBias"
        initializers.append(bias_init)
        nodes.append(add)

    to_nchw = helper.make_node(
        "Transpose",
        inputs=[matmul_out],
        outputs=[prefix + "_s2d_transpose_reshape_out"],
        name=prefix + "_s2d_transpose_reshape_out",
        perm=[1, 0],
    )
    nchw_shape = np.array([nhwc_shape[0], nhwc_shape[3], nhwc_shape[1], nhwc_shape[2]], dtype=np.int64)
    out_shape = numpy_helper.from_array(nchw_shape, prefix + "_s2d_reshape_out_shape")
    reshape_out = helper.make_node(
        "Reshape",
        inputs=[prefix + "_s2d_transpose_reshape_out", prefix + "_s2d_reshape_out_shape"],
        outputs=[output_name],
        name=prefix + "_s2d_reshape_out",
    )
    nodes.extend([reshape_out, to_nchw])
    initializers.append(out_shape)
    initializers.extend(space_depth_inits)
    return True, nodes, initializers, None


def rewrite_model(input_path: str) -> onnx.ModelProto:
    print("Loading:", input_path)
    model = onnx.load(input_path)
    try:
        model = shape_inference.infer_shapes(model)
        print("[INFO] Shape inference completed.")
    except Exception as exc:
        print("[WARN] Shape inference failed:", exc)

    new_nodes = []
    new_initializers = []
    rewritten = 0
    skipped = 0

    for node in model.graph.node:
        ok, nodes, initializers, reason = _rewrite_conv_to_matmul(node, model)
        if ok:
            rewritten += 1
            new_nodes.extend(nodes or [])
            new_initializers.extend(initializers or [])
        else:
            if reason:
                print(f"[SKIP] {node.name}: {reason}")
            if node.op_type == "Conv":
                skipped += 1
            new_nodes.append(node)

    model.graph.ClearField("node")
    model.graph.node.extend(new_nodes)
    model.graph.initializer.extend(new_initializers)
    _remove_unused_initializers(model.graph)

    print("Rewritten Conv nodes:", rewritten)
    print("Conv nodes skipped:", skipped)
    return model


def _resize_with_pad(
    image: np.ndarray,
    new_shape: tuple[int, int],
    padding_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    original_shape = (image.shape[1], image.shape[0])
    ratio = float(max(new_shape)) / max(original_shape)
    new_size = tuple(int(x * ratio) for x in original_shape)
    image = cv2.resize(image, new_size)
    delta_w = new_shape[0] - new_size[0]
    delta_h = new_shape[1] - new_size[1]
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    return cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=padding_color,
    )


def _preprocess_image(img: np.ndarray, transpose: bool) -> np.ndarray:
    img = _resize_with_pad(img, (1024, 1024))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mean_vec = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    stddev_vec = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    if transpose:
        img = np.transpose(img, axes=[2, 0, 1])
        norm_img = np.zeros(img.shape, dtype=np.float32)
        for i in range(img.shape[0]):
            norm_img[i, :, :] = (img[i, :, :] / 255.0 - mean_vec[i]) / stddev_vec[i]
    else:
        norm_img = np.zeros(img.shape, dtype=np.float32)
        for i in range(img.shape[2]):
            norm_img[:, :, i] = (img[:, :, i] / 255.0 - mean_vec[i]) / stddev_vec[i]

    return norm_img


def _ordered_calibration_images(data_dir: Path) -> list[Path]:
    ordered = [
        data_dir / name
        for name in _ORDERED_CALIB_FILES
        if (data_dir / name).is_file() and cv2.haveImageReader(str(data_dir / name))
    ]
    if ordered:
        return ordered

    return [
        data_dir / name
        for name in sorted(os.listdir(data_dir))
        if (data_dir / name).is_file() and cv2.haveImageReader(str(data_dir / name))
    ]


class Sam2DecoderDataReader(CalibrationDataReader):
    """Calibration reader that mirrors olive_ryzen_decoder_data_script.py."""

    def __init__(
        self,
        data_dir: Path,
        encoder_model_path: Path,
        decoder_model_path: Path,
        transpose: bool = True,
        calib_size: int | None = None,
    ) -> None:
        self._transpose = transpose
        self._files = _ordered_calibration_images(data_dir)
        if not self._files:
            raise FileNotFoundError(f"No calibration images found in '{data_dir}'.")

        boxes_path = os.environ.get("PROCYON_SAM2_BOXES_NPY", "../../../accuracy_tests/datasets/sam2.1/test_bbs.npy")
        self._boxes = np.load(boxes_path)

        if calib_size:
            limit = min(calib_size, len(self._files), len(self._boxes))
            self._files = self._files[:limit]
            self._boxes = self._boxes[:limit]
        else:
            limit = min(len(self._files), len(self._boxes))
            self._files = self._files[:limit]
            self._boxes = self._boxes[:limit]

        session_options = ort.SessionOptions()
        self._encoder_session = ort.InferenceSession(str(encoder_model_path), sess_options=session_options)
        self._encoder_input_name = self._encoder_session.get_inputs()[0].name

        decoder_model = onnx.load(str(decoder_model_path))
        self._decoder_inputs = [value.name for value in decoder_model.graph.input]
        self._required_inputs = {
            "image_embeddings",
            "high_res_features1",
            "high_res_features2",
            "point_coords",
            "point_labels",
            "mask_input",
            "has_mask_input",
        }
        missing = self._required_inputs - set(self._decoder_inputs)
        if missing:
            raise ValueError(
                f"Decoder model inputs do not match the expected calibration feed. Missing: {sorted(missing)}"
            )

        self._index = 0

    def __len__(self) -> int:
        return len(self._files)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._files):
            return None

        image = cv2.imread(str(self._files[self._index]))
        if image is None:
            raise RuntimeError(f"Failed to read calibration image '{self._files[self._index]}'.")

        preprocessed = _preprocess_image(image, transpose=self._transpose)
        encoder_input = np.expand_dims(preprocessed, axis=0)
        image_embedding, high_res_features1, high_res_features2 = self._encoder_session.run(
            None, {self._encoder_input_name: encoder_input}
        )

        input_box = np.asarray(self._boxes[self._index], dtype=np.float32)
        self._index += 1

        input_point = np.array([[0.0, 0.0]], dtype=np.float32)
        input_label = np.array([-1], dtype=np.float32)
        box_coords = input_box.reshape(2, 2)
        box_labels = np.array([2, 3], dtype=np.float32)

        onnx_coord = np.concatenate([input_point, input_point, input_point, box_coords], axis=0)[None, :, :]
        onnx_label = np.concatenate([input_label, input_label, input_label, box_labels], axis=0)[None, :]

        coords = np.copy(onnx_coord)
        coords[..., 0] = coords[..., 0] / 1024.0
        coords[..., 1] = coords[..., 1] / 1024.0
        coords = coords * 1024.0

        ort_inputs = {
            "image_embeddings": image_embedding,
            "high_res_features1": high_res_features1,
            "high_res_features2": high_res_features2,
            "point_coords": coords.astype(np.float32),
            "point_labels": onnx_label.astype(np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.zeros(1, dtype=np.float32),
        }
        return {name: ort_inputs[name] for name in self._decoder_inputs if name in ort_inputs}

    def rewind(self) -> None:
        self._index = 0


def build_decoder_qconfig() -> QConfig:
    return QConfig(
        global_config=QLayerConfig(
            activation=UInt8Spec(
                symmetric=False,
                calibration_method=CalibMethod.LayerwisePercentile,
                quant_granularity=QuantGranularity.Tensor,
            ),
            weight=Int8Spec(
                symmetric=True,
                calibration_method=CalibMethod.MinMax,
                quant_granularity=QuantGranularity.Tensor,
            ),
        ),
        exclude=list(_DEFAULT_EXCLUDE_NODES),
        algo_config=[
            CLEConfig(cle_steps=6),
            SmoothQuantConfig(alpha=0.5),
            AdaRoundConfig(
                data_size=1000,
                batch_size=4,
                num_iterations=1000,
                learning_rate=0.1,
                optim_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
                infer_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
                early_stop=True,
            ),
        ],
        extra_options=dict(_DEFAULT_EXTRA_OPTIONS),
    )


def _default_quantized_name(input_model_path: Path) -> str:
    stem = input_model_path.stem
    if stem.endswith("_fp32"):
        stem = stem[:-5]
    return f"{stem}_au8w8.onnx"


def run_pipeline(args: argparse.Namespace) -> None:
    input_model = _resolve_path(SCRIPT_DIR, args.input_model) or (SCRIPT_DIR / _DEFAULT_INPUT_MODEL)
    output_dir = _resolve_path(SCRIPT_DIR, args.output_dir) or (SCRIPT_DIR / _DEFAULT_OUTPUT_DIR)
    output_model = _resolve_path(SCRIPT_DIR, args.output_model)
    if output_model is None:
        output_model = output_dir / _default_quantized_name(input_model)
    rewritten_model = _resolve_path(SCRIPT_DIR, args.rewritten_model) or input_model.with_name(_DEFAULT_REWRITTEN_MODEL)
    calib_data = _resolve_path(SCRIPT_DIR, args.calib_data) or (SCRIPT_DIR / _DEFAULT_CALIB_DATA).resolve()
    encoder_model = _resolve_path(SCRIPT_DIR, args.encoder_model) or (SCRIPT_DIR / "sam2_image_encoder_fp32.onnx")
    transpose = _DEFAULT_TRANSPOSE if args.transpose is None else args.transpose

    output_dir.mkdir(parents=True, exist_ok=True)
    rewritten_model.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Input decoder model: '{input_model}'")
    print(f"[INFO] Output directory: '{output_dir}'")
    print(f"[INFO] Final output model: '{output_model}'")
    print(f"[INFO] Encoder model for calibration: '{encoder_model}'")
    print(f"[INFO] Calibration data: '{calib_data}'")

    print(f"[STEP 1/3] Conv->Gemm rewrite -> '{rewritten_model.name}'")
    rewritten = rewrite_model(str(input_model))
    rewritten = topological_sort_and_update_graph(rewritten)
    onnx.save(rewritten, str(rewritten_model))

    print("[STEP 2/3] Building calibration reader")
    data_reader = Sam2DecoderDataReader(
        data_dir=calib_data,
        encoder_model_path=encoder_model,
        decoder_model_path=rewritten_model,
        transpose=transpose,
        calib_size=args.calib_size if args.calib_size > 0 else None,
    )
    print(f"[INFO] {len(data_reader)} calibration samples from '{calib_data}'")

    print("[STEP 3/3] Running Quark quantization")
    qconfig = build_decoder_qconfig()
    ModelQuantizer(qconfig).quantize_model(
        model_input=str(rewritten_model),
        model_output=str(output_model),
        calibration_data_reader=data_reader,
    )

    if not output_model.exists():
        raise RuntimeError(f"Quantization did not produce '{output_model}'. Check QUARK-ERROR messages above.")
    print(f"[INFO] Done. Quantized decoder saved to '{output_model}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize the SAM2 image decoder with Quark using a hard-coded decoder config."
    )
    parser.add_argument("--input_model", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--output_model", default="")
    parser.add_argument("--rewritten_model", default="")
    parser.add_argument("--encoder_model", default="")
    parser.add_argument("--calib_data", default="")
    parser.add_argument("--calib_size", type=int, default=0, help="Max calibration samples (0 = all).")
    parser.add_argument(
        "--transpose",
        dest="transpose",
        action="store_true",
        default=None,
        help="Force encoder preprocessing to transpose HWC->CHW.",
    )
    parser.add_argument(
        "--no-transpose",
        dest="transpose",
        action="store_false",
        help="Disable encoder preprocessing transpose.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
