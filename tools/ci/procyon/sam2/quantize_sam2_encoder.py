"""
Quantize the SAM2 image encoder ONNX model using AMD Quark API.

Replicates olive_ryzen_encoder_config.json:

  Step 1  quantization  – QuarkQuantization (UInt8/au8w8) on the full model
                          activation : UInt8, asymmetric, LayerwisePercentile,
                                       Float32 scale, per-tensor
                          weight     : Int8,  symmetric,  MinMax,
                                       Float32 scale, per-tensor
                          algorithms : CLE (cle_steps=6)
                                       SmoothQuant (alpha=0.5)
                                       AdaRound (data_size=1000, batch_size=4,
                                                 num_iterations=1000, lr=0.1,
                                                 early_stop=True)
                          exclude    : ["input_transpose"]
                          extra_opts : CalibWorkerNum=1
                                       PercentileCandidates=[88,90,...,99.9999]
                                       ConvertNCHWToNHWC=True
                                       EnableNPUCnn=False
                                       Percentile=99.999
                                       ExecutionProviders=["CPUExecutionProvider"]

Usage:
    python quantize_sam2_encoder.py \\
        --input_model  sam2_image_encoder_fp32.onnx \\
        --output_model output/sam2_encoder_ryzen/sam2_image_encoder_au8w8.onnx \\
        --calib_data   ../../calibration_dataset/sam2
"""

import argparse
import os

import cv2
import numpy as np
import onnx
from onnxruntime.quantization.calibrate import CalibrationDataReader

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
    SmoothQuantConfig,
    UInt8,
    UInt8Spec,
)

# ---------------------------------------------------------------------------
# Calibration image preprocessing  (mirrors olive_ryzen_encoder_data_script.py)
# ---------------------------------------------------------------------------


def _resize_with_pad(
    image: np.ndarray,
    new_shape: tuple[int, int],
    padding_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Resize maintaining aspect ratio, then pad to new_shape (W, H)."""
    orig = (image.shape[1], image.shape[0])
    ratio = float(max(new_shape)) / max(orig)
    new_size = tuple(int(x * ratio) for x in orig)
    image = cv2.resize(image, new_size)
    dw = new_shape[0] - new_size[0]
    dh = new_shape[1] - new_size[1]
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=padding_color)


def _preprocess(img: np.ndarray, transpose: bool = True) -> np.ndarray:
    """Resize+pad to 1024×1024, BGR→RGB, ImageNet normalisation."""
    img = _resize_with_pad(img, (1024, 1024))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    stddev = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    if transpose:
        img = np.transpose(img, [2, 0, 1])
        norm = np.zeros(img.shape, dtype=np.float32)
        for c in range(img.shape[0]):
            norm[c] = (img[c] / 255.0 - mean[c]) / stddev[c]
    else:
        norm = np.zeros(img.shape, dtype=np.float32)
        for c in range(img.shape[2]):
            norm[:, :, c] = (img[:, :, c] / 255.0 - mean[c]) / stddev[c]
    return norm


# Ordered calibration filenames matching the original data script
_CALIB_FILES = [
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


class Sam2EncoderDataReader(CalibrationDataReader):
    """
    Wraps a calibration image directory for the SAM2 encoder.

    get_next() → {input_name: (1, 3, 1024, 1024)} (CHW, transpose=True).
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
            os.path.join(data_dir, n)
            for n in _CALIB_FILES
            if os.path.isfile(os.path.join(data_dir, n)) and cv2.haveImageReader(os.path.join(data_dir, n))
        ]
        if not files:  # fall back to all images in the directory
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
        return {self.input_name: np.expand_dims(_preprocess(img, self._transpose), 0)}

    def rewind(self) -> None:
        self._index = 0


# ---------------------------------------------------------------------------
# Quantization config
# ---------------------------------------------------------------------------


def build_encoder_config() -> QConfig:
    """
    Translates the 'quantization' pass from olive_ryzen_encoder_config.json.

    global_config:
      activation – UInt8, asymmetric, LayerwisePercentile, Float32, per-tensor
      weight     – Int8,  symmetric,  MinMax,              Float32, per-tensor
    algo_config  : CLE(cle_steps=6) → SmoothQuant(alpha=0.5) →
                   AdaRound(data_size=1000, batch_size=4, num_iterations=1000,
                            lr=0.1, optim_device="cpu", infer_device="cpu",
                            early_stop=True)
    exclude      : ["input_transpose"]
    extra_options: CalibWorkerNum=1,
                   PercentileCandidates=[88,90,92,94,96,98,99,99.9,99.99,
                                         99.999,99.9999],
                   ConvertNCHWToNHWC=True, EnableNPUCnn=False,
                   Percentile=99.999,
                   ExecutionProviders=["CPUExecutionProvider"]
    """
    activation_spec = UInt8Spec(
        symmetric=False,
        scale_type=ScaleType.Float32,
        calibration_method=CalibMethod.LayerwisePercentile,
        quant_granularity=QuantGranularity.Tensor,
        data_type=UInt8,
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
        exclude=["input_transpose"],
        algo_config=[
            CLEConfig(cle_steps=6),
            SmoothQuantConfig(alpha=0.5),
            AdaRoundConfig(
                data_size=100,  # default 1000
                batch_size=4,
                num_iterations=500,  # default 1000
                learning_rate=0.1,
                optim_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
                infer_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
                early_stop=True,
            ),
        ],
        extra_options={
            "CalibWorkerNum": 1,
            "PercentileCandidates": [
                88.0,
                90.0,
                92.0,
                94.0,
                96.0,
                98.0,
                99.0,
                99.9,
                99.99,
                99.999,
                99.9999,
            ],
            "ConvertNCHWToNHWC": True,
            "EnableNPUCnn": False,
            "Percentile": 99.999,
            "ExecutionProviders": ["CPUExecutionProvider"],
            "TmpDir": "./encoder_quark_tmp",
        },
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _get_first_input_name(model_path: str) -> str:
    m = onnx.load(model_path)
    init_names = {i.name for i in m.graph.initializer}
    for inp in m.graph.input:
        if inp.name not in init_names:
            return inp.name
    return m.graph.input[0].name


def main(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.output_model)), exist_ok=True)

    input_name = args.input_name or _get_first_input_name(args.input_model)
    print(f"[INFO] Encoder input tensor name: '{input_name}'")

    data_reader = Sam2EncoderDataReader(
        data_dir=args.calib_data,
        input_name=input_name,
        calib_size=args.calib_size if args.calib_size > 0 else None,
        transpose=True,
    )
    print(f"[INFO] {len(data_reader)} calibration images from '{args.calib_data}'")

    cfg = build_encoder_config()
    print(f"[INFO] Quantizing '{args.input_model}' → '{args.output_model}'")
    ModelQuantizer(cfg).quantize_model(
        model_input=args.input_model,
        model_output=args.output_model,
        calibration_data_reader=data_reader,
    )

    if not os.path.exists(args.output_model):
        raise RuntimeError(f"Quantization did not produce '{args.output_model}'. Check QUARK-ERROR messages above.")
    print(f"[INFO] Done. Quantized encoder saved to '{args.output_model}'")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Quantize SAM2 image encoder with Quark (replicates olive_ryzen_encoder_config.json)"
    )
    p.add_argument("--input_model", default="sam2_image_encoder_fp32.onnx")
    p.add_argument("--output_model", default="output/sam2_encoder_ryzen/sam2_image_encoder_au8w8.onnx")
    p.add_argument(
        "--calib_data", default="../../calibration_dataset/sam2", help="Directory containing calibration images."
    )
    p.add_argument("--input_name", default="", help="Encoder input tensor name (auto-detected if empty).")
    p.add_argument("--calib_size", type=int, default=0, help="Max calibration images (0 = all).")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
