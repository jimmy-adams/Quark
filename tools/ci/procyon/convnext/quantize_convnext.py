"""
Quantize the ConvNeXt ONNX model using AMD Quark API.

Replicates the full Olive pipeline from olive_ryzen_config.json:

  Pass 1 – fuse_conv_mul  (AMDProcyon2ConvnextFuseConvMul)
    Folds the pattern  [scalar-Mul ->] MatMul(W) -> Add(b) -> Transpose -> Mul(A)
    into a single      MatMul(W') -> Add(b') -> Transpose
    absorbing the pre-/post-Mul constants into the MatMul weights and bias.
    Equivalent to the inline Olive pass in olive_ryzen/ryzen_passes/convnext/fuse_conv_mul.py.

  Pass 2 – QuarkQuantization
    - Activation : Int8, symmetric, Percentile (99.999%), Float32 scale, per-tensor
    - Weight     : Int8, symmetric, MinMax,     Float32 scale, per-tensor
    - Algorithms : CLE (cle_steps=6), AdaRound (data_size=1000, batch_size=8,
                   num_iterations=1000, learning_rate=0.1, early_stop=True)
    - Extra opts : Percentile=99.999, ConvertNCHWToNHWC=True,
                   ExecutionProviders=["CPUExecutionProvider"]

Usage:
    python quantize_convnext.py \\
        --input_model  convnext_fp32.onnx \\
        --output_model output/ryzen_model/convnext_quantized.onnx \\
        --calib_data   ../../calibration_dataset/convnext \\
        --calib_size   200

    # Skip the fusion step if you already have a pre-fused model:
    python quantize_convnext.py \\
        --input_model  convnext_conv_mul_fuse_fp32.onnx \\
        --output_model output/ryzen_model/convnext_quantized.onnx \\
        --calib_data   ../../calibration_dataset/convnext \\
        --skip_fusion
"""

import argparse
import os

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.onnx import (
    AdaRoundConfig,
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
)

# ---------------------------------------------------------------------------
# Fuse-Conv-Mul graph transformation
# Mirrors AMDProcyon2ConvnextFuseConvMul from
#   olive_ryzen/ryzen_passes/convnext/fuse_conv_mul.py
# Only the pure onnx/numpy core is reproduced here; no Olive dependency needed.
# ---------------------------------------------------------------------------


def _find_node_by_output(nodes, output_name):
    for n in nodes:
        if output_name in n.output:
            return n
    return None


def _is_scalar(arr):
    return np.asarray(arr).size == 1


def _squeeze_to_vector(arr, target_len=None):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        if target_len is None or arr.shape[0] == target_len:
            return arr
        return None
    non1 = [d for d in arr.shape if d != 1]
    if len(non1) == 1:
        squeezed = arr.reshape(non1[0])
        if target_len is None or squeezed.shape[0] == target_len:
            return squeezed
    return None


def fold_pattern_in_graph(model: onnx.ModelProto) -> bool:
    """
    Iterate over all Transpose nodes and fold the surrounding pattern:

        [scalar-Mul(B0) ->] MatMul(W) -> Add(b) -> Transpose -> per-channel-Mul(A)

    into:

        MatMul(W') -> Add(b') -> Transpose

    where  W' = W * (B0 * A)   and   b' = b * A  (broadcast over channel dim).

    Returns True if at least one pattern was folded.
    """
    graph = model.graph

    # Index Constant nodes: output_name -> numpy array
    const_vals = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    const_vals[node.output[0]] = numpy_helper.to_array(attr.t)

    name_to_init = {init.name: init for init in graph.initializer}

    def get_arr(name):
        if name in name_to_init:
            return numpy_helper.to_array(name_to_init[name])
        if name in const_vals:
            return np.asarray(const_vals[name])
        return None

    nodes = graph.node[:]
    changed = False

    for transpose_node in list(nodes):
        if transpose_node.op_type != "Transpose":
            continue

        t_in = transpose_node.input[0]
        t_out = transpose_node.output[0]

        # ---- upstream Add ----
        add_node = _find_node_by_output(nodes, t_in)
        if add_node is None or add_node.op_type != "Add" or len(add_node.input) != 2:
            continue

        bias_name, matmul_out_name = None, None
        for inp in add_node.input:
            if inp in name_to_init or inp in const_vals:
                bias_name = inp
            else:
                matmul_out_name = inp
        if bias_name is None or matmul_out_name is None:
            continue

        # ---- upstream MatMul ----
        matmul_node = _find_node_by_output(nodes, matmul_out_name)
        if matmul_node is None or matmul_node.op_type != "MatMul" or len(matmul_node.input) != 2:
            continue

        weight_name, data_name = None, None
        for inp in matmul_node.input:
            if inp in name_to_init or inp in const_vals:
                weight_name = inp
            else:
                data_name = inp
        if weight_name is None or data_name is None:
            continue

        # ---- optional pre-scalar Mul feeding MatMul ----
        pre_mul_scalar_name = None
        data_node = _find_node_by_output(nodes, data_name)
        if data_node is not None and data_node.op_type == "Mul":
            scalar_inp, other_inp = None, None
            for inp in data_node.input:
                arr = get_arr(inp)
                if arr is not None and _is_scalar(arr):
                    scalar_inp = inp
                else:
                    other_inp = inp
            if scalar_inp is not None and other_inp is not None:
                pre_mul_scalar_name = scalar_inp
                data_name = other_inp
            else:
                continue  # Mul present but not scalar-multiply pattern

        # ---- downstream per-channel Mul after Transpose ----
        post_mul_node = None
        for n in nodes:
            if t_out in n.input and n.op_type == "Mul":
                post_mul_node = n
                break
        if post_mul_node is None:
            continue

        post_mul_const_name, post_mul_other = None, None
        for inp in post_mul_node.input:
            if inp in name_to_init or inp in const_vals:
                post_mul_const_name = inp
            else:
                post_mul_other = inp
        if post_mul_const_name is None or post_mul_other != t_out:
            continue

        # ---- retrieve arrays ----
        W = get_arr(weight_name)
        b = get_arr(bias_name)
        A = get_arr(post_mul_const_name)
        B0_arr = get_arr(pre_mul_scalar_name) if pre_mul_scalar_name else np.array(1.0, dtype=np.float32)

        if any(x is None for x in (W, b, A)):
            continue
        if W.ndim != 2:
            continue

        _, m_dim = W.shape
        b_vec = _squeeze_to_vector(b, m_dim)
        A_vec = _squeeze_to_vector(A, m_dim)
        if b_vec is None or A_vec is None:
            continue
        if not _is_scalar(B0_arr):
            continue

        # ---- compute folded constants ----
        B0 = float(np.asarray(B0_arr).reshape(-1)[0])
        scale = (B0 * A_vec).astype(W.dtype)
        W_folded = W * scale[None, :]
        b_folded = (A_vec * b_vec).astype(b_vec.dtype)

        # ---- unique initializer names ----
        def unique_name(base, _existing=name_to_init):
            name, idx = base + "_folded", 0
            while name in _existing:
                idx += 1
                name = f"{base}_folded_{idx}"
            return name

        new_W_name = unique_name(weight_name)
        new_b_name = unique_name(bias_name)
        graph.initializer.extend(
            [
                numpy_helper.from_array(W_folded, new_W_name),
                numpy_helper.from_array(b_folded, new_b_name),
            ]
        )
        name_to_init[new_W_name] = graph.initializer[-2]
        name_to_init[new_b_name] = graph.initializer[-1]

        # ---- build replacement MatMul + Add ----
        new_mm_out = matmul_node.output[0] + "_folded"
        new_add_out = add_node.output[0] + "_folded"

        new_matmul = helper.make_node(
            "MatMul",
            inputs=[data_name, new_W_name],
            outputs=[new_mm_out],
            name=(matmul_node.name or "MatMul") + "_folded",
        )
        new_add = helper.make_node(
            "Add",
            inputs=[new_mm_out, new_b_name],
            outputs=[new_add_out],
            name=(add_node.name or "Add") + "_folded",
        )

        # Insert before the Transpose node
        insert_pos = next(
            (i for i, n in enumerate(graph.node) if t_out in n.output),
            len(graph.node),
        )
        graph.node.insert(insert_pos, new_matmul)
        graph.node.insert(insert_pos + 1, new_add)

        # Reconnect Transpose to use new_add_out
        for n in graph.node:
            if t_out in n.output:
                for i, inp in enumerate(n.input):
                    if inp == add_node.output[0]:
                        n.input[i] = new_add_out
                break

        # Rewire downstream consumers of post_mul output -> transpose output
        post_mul_outputs = set(post_mul_node.output)
        for consumer in graph.node:
            for i, inp in enumerate(consumer.input):
                if inp in post_mul_outputs:
                    consumer.input[i] = t_out
        for g_out in graph.output:
            if g_out.name in post_mul_outputs:
                g_out.name = t_out

        # Remove old nodes
        old_outputs = set()
        for old in (matmul_node, add_node, post_mul_node, data_node if pre_mul_scalar_name else None):
            if old is None:
                continue
            old_outputs.update(old.output)

        new_nodes = [n for n in graph.node if not any(o in old_outputs for o in n.output)]
        graph.ClearField("node")
        graph.node.extend(new_nodes)

        nodes = graph.node[:]
        name_to_init = {init.name: init for init in graph.initializer}

        changed = True
        print(
            f"[FUSE] Folded pattern at Transpose '{t_out}': {weight_name} -> {new_W_name}, {bias_name} -> {new_b_name}"
        )

    return changed


def apply_fuse_conv_mul(input_path: str, output_path: str) -> bool:
    """
    Load *input_path*, apply fuse_conv_mul, run shape inference, save to
    *output_path*.  Returns True if any pattern was folded.
    """
    model = onnx.load(input_path)
    changed = fold_pattern_in_graph(model)
    if changed:
        model = onnx.shape_inference.infer_shapes(model)
        onnx.save(model, output_path)
    return changed


# ---------------------------------------------------------------------------
# Calibration dataset  (mirrors my_script.py)
# ---------------------------------------------------------------------------


def preprocess_input(img: np.ndarray, transpose: bool) -> np.ndarray:
    """Resize, colour-convert and normalise a single BGR image."""
    img = cv2.resize(img, (224, 224))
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


class ConvNeXtDataReader(CalibrationDataReader):
    """
    Wraps a directory of calibration images as a Quark CalibrationDataReader.

    Each call to get_next() returns {input_name: (1, C, H, W)} matching the
    load_dataset_config.transpose: true setting in olive_ryzen_config.json.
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
            if cv2.haveImageReader(os.path.join(data_dir, f))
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
# Quantization config
# ---------------------------------------------------------------------------


def build_quant_config() -> QConfig:
    """
    Translates the 'quantization' pass in olive_ryzen_config.json into a
    Quark QConfig object.

    global_config:
      activation – Int8, symmetric, Percentile, Float32 scale, per-tensor
      weight     – Int8, symmetric, MinMax,      Float32 scale, per-tensor
    algo_config:
      CLE      – cle_steps=6
      AdaRound – data_size=1000, batch_size=8, num_iterations=1000,
                 learning_rate=0.1, optim_device="cpu", infer_device="cpu",
                 early_stop=True
    extra_options:
      Percentile=99.999, ConvertNCHWToNHWC=True,
      ExecutionProviders=["CPUExecutionProvider"]
    """

    # Activation: Int8Spec defaults already match all required fields
    activation_spec = Int8Spec(
        symmetric=True,
        scale_type=ScaleType.Float32,
        calibration_method=CalibMethod.Percentile,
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

    cle_cfg = CLEConfig(cle_steps=6)

    adaround_cfg = AdaRoundConfig(
        data_size=1000,
        batch_size=8,
        num_iterations=1000,
        learning_rate=0.1,
        optim_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
        infer_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
        early_stop=True,
    )

    return QConfig(
        global_config=QLayerConfig(
            activation=activation_spec,
            weight=weight_spec,
        ),
        exclude=[],
        algo_config=[cle_cfg, adaround_cfg],
        # extra_options from olive_ryzen_config.json
        Percentile=99.999,
        CalibWorkerNum=1,
        ConvertNCHWToNHWC=True,
        ExecutionProviders=["CPUExecutionProvider"],
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    out_dir = os.path.dirname(os.path.abspath(args.output_model))
    os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: fuse_conv_mul graph transformation
    # Corresponds to the 'fuse_conv_mul' pass (AMDProcyon2ConvnextFuseConvMul)
    # in olive_ryzen_config.json, which runs before QuarkQuantization.
    # ------------------------------------------------------------------
    if args.skip_fusion:
        model_to_quantize = args.input_model
        print("[INFO] Skipping fuse_conv_mul transformation (--skip_fusion).")
    else:
        fused_path = os.path.join(out_dir, "convnext_conv_mul_fuse_fp32.onnx")
        print(f"[INFO] Applying fuse_conv_mul transformation -> '{fused_path}'")
        changed = apply_fuse_conv_mul(args.input_model, fused_path)
        if changed:
            print(f"[INFO] Fusion complete; intermediate model saved to '{fused_path}'.")
            model_to_quantize = fused_path
        else:
            print("[INFO] No fusable patterns found; quantizing original model directly.")
            model_to_quantize = args.input_model

    # ------------------------------------------------------------------
    # Step 2: calibration data reader
    # ------------------------------------------------------------------
    data_reader = ConvNeXtDataReader(
        data_dir=args.calib_data,
        input_name=args.input_name,
        calib_size=args.calib_size if args.calib_size > 0 else None,
        transpose=True,  # matches load_dataset_config.transpose: true
    )
    print(f"[INFO] Loaded {len(data_reader)} calibration images from '{args.calib_data}'.")

    # ------------------------------------------------------------------
    # Step 3: QuarkQuantization pass
    # ------------------------------------------------------------------
    quant_config = build_quant_config()
    print(f"[INFO] Quantization config:\n{quant_config.to_dict()}")

    quantizer = ModelQuantizer(quant_config)
    quantizer.quantize_model(
        model_input=model_to_quantize,
        model_output=args.output_model,
        calibration_data_reader=data_reader,
    )
    print(f"[INFO] Quantized model saved to '{args.output_model}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize ConvNeXt with Quark — replicates the full "
        "olive_ryzen_config.json pipeline (fuse_conv_mul + QuarkQuantization)"
    )
    parser.add_argument(
        "--input_model",
        default="convnext_fp32.onnx",
        help="Path to the input FP32 ONNX model (convnext_fp32.onnx).",
    )
    parser.add_argument(
        "--output_model",
        default="output/ryzen_model/convnext_quantized.onnx",
        help="Path to save the quantized ONNX model.",
    )
    parser.add_argument(
        "--calib_data",
        default="../../calibration_dataset/convnext",
        help="Directory containing calibration images.",
    )
    parser.add_argument(
        "--input_name",
        default="input",
        help="ONNX model input tensor name.",
    )
    parser.add_argument(
        "--calib_size",
        type=int,
        default=0,
        help="Maximum number of calibration images to use (0 = use all).",
    )
    parser.add_argument(
        "--skip_fusion",
        action="store_true",
        default=False,
        help="Skip the fuse_conv_mul graph transformation. Use when --input_model "
        "is already a pre-fused model (convnext_conv_mul_fuse_fp32.onnx).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
