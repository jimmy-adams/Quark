"""
Quantize the BLIP image encoder ONNX model using AMD Quark API.

This script replicates the QuarkQuantization pass in encoder_olive_ryzen_config.json:

  - Activation : UInt16, asymmetric, Percentile (99.9999%), Float32 scale, per-tensor
  - Weight     : Int8,   symmetric,  MinMax,      Float32 scale, per-channel
  - Algorithms : CLE (cle_steps=6)
  - Extra opts : CalibWorkerNum=1, Percentile=99.9999

NOTE: The Olive pipeline applies two graph-transformation passes (conv_to_gemm,
transpose_reshape_fuse) *before* quantization, which change the model's input
layout from CHW to HWC.  When quantizing the raw blip_image_encoder_fp32.onnx
directly, pass --transpose to feed CHW images (standard PyTorch layout); omit it
to match the HWC layout used in the Olive calibration script after graph transforms.

Usage:
    python quantize_blip_encoder.py \\
        --input_model  blip_image_encoder_fp32.onnx \\
        --output_model output/encoder_ryzen_model/blip_image_encoder_au16w8.onnx \\
        --calib_data   ../../calibration_dataset/blip \\
        [--transpose]
"""

import argparse
import os

import cv2
import numpy as np
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.onnx import (
    CalibMethod,
    CLEConfig,
    Int8,
    ModelQuantizer,
    QConfig,
    QLayerConfig,
    QTensorConfig,
    QuantGranularity,
    ScaleType,
    UInt16Spec,
)

# ---------------------------------------------------------------------------
# Image pre-processing  (mirrors encoder_script.py)
# ---------------------------------------------------------------------------


def preprocess_input(img: np.ndarray, transpose: bool) -> np.ndarray:
    """Resize, colour-convert and normalise a single BGR image."""
    img = cv2.resize(img, (384, 384))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    if transpose:
        # CHW layout  (standard PyTorch / raw encoder model)
        img = np.transpose(img, axes=[2, 0, 1])
        norm = np.zeros(img.shape, dtype=np.float32)
        for c in range(img.shape[0]):
            norm[c] = (img[c] / 255.0 - mean[c]) / std[c]
    else:
        # HWC layout  (used after Olive conv_to_gemm + transpose_reshape_fuse)
        norm = np.zeros(img.shape, dtype=np.float32)
        for c in range(img.shape[2]):
            norm[:, :, c] = (img[:, :, c] / 255.0 - mean[c]) / std[c]

    return norm


# ---------------------------------------------------------------------------
# Calibration data reader
# ---------------------------------------------------------------------------


class BlipEncoderDataReader(CalibrationDataReader):
    """
    Wraps a directory of calibration images as a Quark CalibrationDataReader
    for the BLIP image encoder.

    Each call to get_next() returns one sample as {"pixel_values": (1, H, W, C)}
    (HWC layout, matching the Olive encoder calibration script) or
    {"pixel_values": (1, C, H, W)} when --transpose is set.
    """

    def __init__(
        self,
        data_dir: str,
        transpose: bool = False,
        calib_size: int | None = None,
    ):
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
        # add batch dimension
        return {"pixel_values": np.expand_dims(img, axis=0)}

    def rewind(self) -> None:
        self._index = 0


# ---------------------------------------------------------------------------
# Quantization config
# ---------------------------------------------------------------------------


def build_quant_config() -> QConfig:
    """
    Translates the 'quantization' pass in encoder_olive_ryzen_config.json into
    a Quark QConfig object.

    global_config:
      activation – UInt16, asymmetric (symmetric=False), Percentile, per-tensor
      weight     – Int8,   symmetric,                    MinMax,     per-channel
    algo_config:
      CLE with cle_steps=6
    extra_options:
      CalibWorkerNum=1, Percentile=99.9999
    """

    # UInt16Spec defaults already match: symmetric=False, Percentile, Tensor, Float32 scale
    activation_spec = UInt16Spec()

    weight_spec = QTensorConfig(
        symmetric=True,
        scale_type=ScaleType.Float32,
        calibration_method=CalibMethod.MinMax,
        quant_granularity=QuantGranularity.Channel,
        data_type=Int8,
    )

    cle_cfg = CLEConfig(cle_steps=6)

    quant_config = QConfig(
        global_config=QLayerConfig(
            activation=activation_spec,
            weight=weight_spec,
        ),
        exclude=[],
        algo_config=[cle_cfg],
        # extra_options from olive_ryzen_config.json
        extra_options={
            "CalibWorkerNum": 1,
            "Percentile": 99.9999,
        },
    )

    return quant_config


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.output_model)), exist_ok=True)

    data_reader = BlipEncoderDataReader(
        data_dir=args.calib_data,
        transpose=args.transpose,
        calib_size=args.calib_size if args.calib_size > 0 else None,
    )
    print(f"[INFO] Loaded {len(data_reader)} calibration images from '{args.calib_data}'.")
    print(f"[INFO] Image layout: {'CHW (transpose=True)' if args.transpose else 'HWC (transpose=False)'}")

    quant_config = build_quant_config()
    print(f"[INFO] Quantization config:\n{quant_config.to_dict()}")

    quantizer = ModelQuantizer(quant_config)
    quantizer.quantize_model(
        model_input=args.input_model,
        model_output=args.output_model,
        calibration_data_reader=data_reader,
    )
    print(f"[INFO] Quantized encoder saved to '{args.output_model}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize the BLIP image encoder with Quark (AMD Ryzen AI / NPU target)"
    )
    parser.add_argument(
        "--input_model",
        default="blip_image_encoder_fp32.onnx",
        help="Path to the input FP32 encoder ONNX model.",
    )
    parser.add_argument(
        "--output_model",
        default="output/encoder_ryzen_model/blip_image_encoder_au16w8.onnx",
        help="Path to save the quantized encoder ONNX model.",
    )
    parser.add_argument(
        "--calib_data",
        default="../../calibration_dataset/blip",
        help="Directory containing calibration images.",
    )
    parser.add_argument(
        "--calib_size",
        type=int,
        default=0,
        help="Maximum number of calibration images (0 = use all).",
    )
    parser.add_argument(
        "--transpose",
        action="store_true",
        default=False,
        help=(
            "Feed images in CHW layout (standard PyTorch format). "
            "Omit to use HWC layout as in the Olive calibration script "
            "(after conv_to_gemm + transpose_reshape_fuse graph transforms)."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
