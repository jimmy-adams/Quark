"""
Quantize the ESRGAN ONNX model using AMD Quark API.

This script replicates the quantization configuration defined in
olive_ryzen_config.json for the AMD Ryzen AI (NPU) target:

  - Activation : UInt8, symmetric, MinMSE, PowerOf2 scale, per-tensor
  - Weight     : Int8,  symmetric, MinMSE, PowerOf2 scale, per-tensor
  - Algorithms : CLE (cle_steps=6), AdaRound (data_size=1000, num_iterations=1000)
  - Extra opts : EnableNPUCnn, ConvertNCHWToNHWC, RemoveQDQMulAdd, etc.

Usage:
    python quantize_esrgan.py \
        --input_model  esrgan_fp32.onnx \
        --output_model output/ryzen_model/esrgan_quantized.onnx \
        --calib_data   ../../calibration_dataset/esrgan \
        --calib_size   200
"""

import argparse
import os

import cv2
import numpy as np
from onnxruntime.quantization.calibrate import CalibrationDataReader
from torch.utils.data import Dataset

from quark.onnx import (
    AdaRoundConfig,
    CalibMethod,
    CLEConfig,
    Int8,
    ModelQuantizer,
    QConfig,
    QLayerConfig,
    QTensorConfig,
    QuantGranularity,
    ScaleType,
    UInt8,
    UInt8Spec,
)

# ---------------------------------------------------------------------------
# Calibration dataset  (mirrors olive_ryzen_data_scritps.py)
# ---------------------------------------------------------------------------

# Ordered file list from olive_ryzen_data_scritps.py – keeps calibration
# consistent with the original Olive-based workflow.
_CALIB_FILES = [
    "162.png",
    "42.png",
    "51.png",
    "110.png",
    "18.png",
    "50.png",
    "161.png",
    "91.png",
    "158.png",
    "16.png",
    "180.png",
    "40.png",
    "63.png",
    "13.png",
    "48.png",
    "129.png",
    "12.png",
    "152.png",
    "17.png",
    "174.png",
    "197.png",
    "19.png",
    "172.png",
    "103.png",
    "45.png",
    "36.png",
    "60.png",
    "176.png",
    "10.png",
    "181.png",
    "8.png",
    "153.png",
    "109.png",
    "169.png",
    "65.png",
    "78.png",
    "33.png",
    "160.png",
    "47.png",
    "22.png",
    "186.png",
    "26.png",
    "102.png",
    "184.png",
    "118.png",
    "80.png",
    "0.png",
    "34.png",
    "147.png",
    "143.png",
    "124.png",
    "111.png",
    "94.png",
    "134.png",
    "120.png",
    "106.png",
    "130.png",
    "137.png",
    "64.png",
    "183.png",
    "99.png",
    "157.png",
    "154.png",
    "49.png",
    "58.png",
    "165.png",
    "62.png",
    "182.png",
    "82.png",
    "155.png",
    "122.png",
    "131.png",
    "55.png",
    "32.png",
    "23.png",
    "117.png",
    "112.png",
    "3.png",
    "52.png",
    "189.png",
    "70.png",
    "44.png",
    "170.png",
    "105.png",
    "166.png",
    "56.png",
    "20.png",
    "66.png",
    "69.png",
    "142.png",
    "7.png",
    "79.png",
    "95.png",
    "192.png",
    "115.png",
    "148.png",
    "38.png",
    "73.png",
    "11.png",
    "125.png",
]


def center_crop(img, dim):
    """Returns center cropped image (verbatim from olive_ryzen_data_scritps.py)."""
    width, height = img.shape[1], img.shape[0]
    crop_width = dim[0] if dim[0] < img.shape[1] else img.shape[1]
    crop_height = dim[1] if dim[1] < img.shape[0] else img.shape[0]
    mid_x, mid_y = int(width / 2), int(height / 2)
    cw2, ch2 = int(crop_width / 2), int(crop_height / 2)
    return img[mid_y - ch2 : mid_y + ch2, mid_x - cw2 : mid_x + cw2]


def preprocess_input(img, transpose):
    """Preprocess a single image (verbatim from olive_ryzen_data_scritps.py)."""
    img = center_crop(img, (250, 250))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.array(img).astype("float32")
    if transpose:
        img = np.transpose(img, axes=[2, 0, 1])
    return img


class MyDataset(Dataset):
    """Image dataset (verbatim from olive_ryzen_data_scritps.py, minus Olive registry)."""

    def __init__(self, dataset_path, transpose=False, calib_sz=200):
        self._transpose = transpose
        self._files = []
        self.sz = calib_sz
        for name in _CALIB_FILES:
            file = os.path.join(dataset_path, name)
            if cv2.haveImageReader(file):
                self._files.append(file)

    def __len__(self):
        return min(len(self._files), self.sz)

    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError("Index out of dataset size")
        image = cv2.imread(self._files[index])
        image = preprocess_input(image, transpose=self._transpose)
        return {"input": image}, np.array([0])


class EsrganDataReader(CalibrationDataReader):
    """
    Wraps MyDataset as a Quark/OnnxRuntime CalibrationDataReader.

    Each call to get_next() returns one sample as {input_name: (1, C, H, W)}.
    """

    def __init__(
        self,
        data_dir: str,
        input_name: str = "input",
        calib_size: int = 200,
        transpose: bool = True,
    ):
        self.input_name = input_name
        self._dataset = MyDataset(data_dir, transpose=transpose, calib_sz=calib_size)
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._dataset):
            return None
        sample, _ = self._dataset[self._index]
        self._index += 1
        # add batch dimension: (C, H, W) -> (1, C, H, W)
        return {self.input_name: np.expand_dims(sample["input"], axis=0)}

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
      activation – UInt8, symmetric, MinMSE, PowerOf2 scale, per-tensor
      weight     – Int8,  symmetric, MinMSE, PowerOf2 scale, per-tensor
    algo_config:
      CLE  – cle_steps=6
      AdaRound – data_size=1000, batch_size=4, num_iterations=1000,
                 learning_rate=0.1, optim_device="cpu", infer_device="cpu",
                 early_stop=True
    extra_options:
      CalibWorkerNum=1, EnableNPUCnn, ConvertNCHWToNHWC,
      ExecutionProviders, RemoveQDQMulAdd, Int32Bias=False
    """

    # --- Activation spec: UInt8, symmetric, MinMSE, PowerOf2, per-tensor ---
    activation_spec = UInt8Spec(
        symmetric=True,
        scale_type=ScaleType.PowerOf2,
        calibration_method=CalibMethod.MinMSE,
        quant_granularity=QuantGranularity.Tensor,
        data_type=UInt8,
    )

    # --- Weight spec: Int8, symmetric, MinMSE, PowerOf2, per-tensor ---
    weight_spec = QTensorConfig(
        symmetric=True,
        scale_type=ScaleType.PowerOf2,
        calibration_method=CalibMethod.MinMSE,
        quant_granularity=QuantGranularity.Tensor,
        data_type=Int8,
    )

    # --- Algorithm configs (matches algo_config array in olive_ryzen_config.json) ---
    cle_cfg = CLEConfig(cle_steps=6)

    adaround_cfg = AdaRoundConfig(
        data_size=200,  # 1000
        batch_size=4,
        num_iterations=500,  # 1000
        learning_rate=0.1,
        optim_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
        infer_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
        early_stop=True,
    )

    # --- QConfig with extra_options from olive_ryzen_config.json ---
    quant_config = QConfig(
        global_config=QLayerConfig(
            activation=activation_spec,
            weight=weight_spec,
        ),
        exclude=[],
        algo_config=[cle_cfg, adaround_cfg],
        # extra_options
        CalibWorkerNum=1,
        EnableNPUCnn=True,
        ConvertNCHWToNHWC=True,
        ExecutionProviders=["CPUExecutionProvider"],
        RemoveQDQMulAdd=True,
        Int32Bias=False,
    )

    return quant_config


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.output_model)), exist_ok=True)

    # Build calibration data reader
    data_reader = EsrganDataReader(
        data_dir=args.calib_data,
        input_name=args.input_name,
        calib_size=args.calib_size,
        transpose=True,  # matches load_dataset_config.transpose: true
    )
    print(f"[INFO] Loaded {len(data_reader._dataset)} calibration samples from '{args.calib_data}'.")

    # Build quantization config
    quant_config = build_quant_config()
    print(f"[INFO] Quantization config:\n{quant_config.to_dict()}")

    # Run quantization
    quantizer = ModelQuantizer(quant_config)
    quantizer.quantize_model(
        model_input=args.input_model,
        model_output=args.output_model,
        calibration_data_reader=data_reader,
    )
    print(f"[INFO] Quantized model saved to '{args.output_model}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize ESRGAN with Quark (AMD Ryzen AI / NPU target)")
    parser.add_argument(
        "--input_model",
        default="esrgan_fp32.onnx",
        help="Path to the input FP32 ONNX model.",
    )
    parser.add_argument(
        "--output_model",
        default="output/ryzen_model/esrgan_quantized.onnx",
        help="Path to save the quantized ONNX model.",
    )
    parser.add_argument(
        "--calib_data",
        default="../../calibration_dataset/esrgan",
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
        default=200,
        help="Maximum number of calibration images to use.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
