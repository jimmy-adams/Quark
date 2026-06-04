"""
Quantize the BLIP text decoder ONNX model using AMD Quark API.

This script replicates the QuarkQuantization pass in decoder_olive_ryzen_config.json:

  - Activation : UInt16, asymmetric, Percentile (99.9999%), Float32 scale, per-tensor
  - Weight     : Int8,   symmetric,  MinMax,      Float32 scale, per-channel
  - Algorithms : CLE (cle_steps=6) followed by AdaRound
                   data_size=1000, batch_size=2, num_iterations=1000,
                   learning_rate=0.1, optim_device=cpu, infer_device=cpu,
                   early_stop=True
  - Extra opts : Percentile=99.9999

The decoder takes four inputs derived from running the image encoder:
  input_ids              (int32,   [seq_len])
  attention_mask         (int32,   [seq_len])
  encoder_hidden_states  (float32, [img_seq_len, hidden_dim])
  encoder_attention_mask (int32,   [img_seq_len])

The calibration data reader loads images from disk, runs the FP32 encoder
model to produce encoder_hidden_states, then constructs the full decoder
input dict for each calibration sample.

Usage:
    python quantize_blip_decoder.py \\
        --input_model   blip_text_decoder_fp32.onnx \\
        --encoder_model blip_image_encoder_fp32.onnx \\
        --output_model  output/decoder_ryzen_model/blip_text_decoder_au16w8.onnx \\
        --calib_data    ../../calibration_dataset/blip
"""

import argparse
import os

import cv2
import numpy as np
import onnxruntime as ort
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
    UInt16Spec,
)

# Decoder sequence length used in decoder_script.py
_SEQUENCE_LENGTH = 30


# ---------------------------------------------------------------------------
# Image pre-processing  (mirrors decoder_script.py, transpose=True → CHW)
# ---------------------------------------------------------------------------


def preprocess_input(img: np.ndarray) -> np.ndarray:
    """Resize, colour-convert and normalise a single BGR image to CHW float32."""
    img = cv2.resize(img, (384, 384))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # transpose=True: CHW layout (matches load_dataset_config.transpose: true)
    img = np.transpose(img, axes=[2, 0, 1])
    norm = np.zeros(img.shape, dtype=np.float32)
    for c in range(img.shape[0]):
        norm[c] = (img[c] / 255.0 - mean[c]) / std[c]

    return norm


# ---------------------------------------------------------------------------
# Calibration data reader
# ---------------------------------------------------------------------------


class BlipDecoderDataReader(CalibrationDataReader):
    """
    Calibration data reader for the BLIP text decoder.

    For each calibration image:
      1. Pre-process to CHW float32.
      2. Run the FP32 encoder to obtain encoder_hidden_states.
      3. Construct zero-initialised input_ids / attention_mask tensors.
      4. Return the full decoder input dict.

    This mirrors the behaviour of decoder_script.py used in the Olive workflow.

    Each call to get_next() returns:
        {
            "input_ids":              int32  [1, seq_len],
            "attention_mask":         int32  [1, seq_len],
            "encoder_hidden_states":  float32 [1, img_seq_len, hidden_dim],
            "encoder_attention_mask": int32  [1, img_seq_len],
        }
    """

    def __init__(
        self,
        data_dir: str,
        encoder_model_path: str,
        calib_size: int | None = None,
        seq_len: int = _SEQUENCE_LENGTH,
    ):
        self._seq_len = seq_len

        # Build sorted file list (same order every run for reproducibility)
        files = [
            os.path.join(data_dir, f)
            for f in sorted(os.listdir(data_dir))
            if cv2.haveImageReader(os.path.join(data_dir, f))
        ]
        self._files = files[:calib_size] if calib_size else files
        self._index = 0

        print(f"[INFO] Loading encoder model for calibration: '{encoder_model_path}'")
        self._encoder_sess = ort.InferenceSession(encoder_model_path)
        self._encoder_input_name = self._encoder_sess.get_inputs()[0].name
        self._encoder_output_name = self._encoder_sess.get_outputs()[0].name

    def __len__(self) -> int:
        return len(self._files)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._files):
            return None

        img = cv2.imread(self._files[self._index])
        self._index += 1

        # --- run encoder ---
        img_chw = preprocess_input(img)
        encoder_input = np.expand_dims(img_chw, axis=0)  # (1, C, H, W)
        encoder_output = self._encoder_sess.run(
            [self._encoder_output_name],
            {self._encoder_input_name: encoder_input},
        )[0]  # (1, img_seq_len, hidden_dim)

        # --- build decoder inputs ---
        img_seq_len = encoder_output.shape[1]
        encoder_hidden_states = encoder_output  # (1, img_seq_len, hidden_dim)
        encoder_attention_mask = np.ones((1, img_seq_len), dtype=np.int32)  # (1, img_seq_len)
        input_ids = np.zeros((1, self._seq_len), dtype=np.int32)  # (1, seq_len)
        attention_mask = np.ones((1, self._seq_len), dtype=np.int32)  # (1, seq_len)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_attention_mask": encoder_attention_mask,
        }

    def rewind(self) -> None:
        # AdaRound calls rewind() before its optimisation pass.
        self._index = 0


# ---------------------------------------------------------------------------
# Quantization config
# ---------------------------------------------------------------------------


def build_quant_config() -> QConfig:
    """
    Translates the 'quantization' pass in decoder_olive_ryzen_config.json into
    a Quark QConfig object.

    global_config:
      activation – UInt16, asymmetric (symmetric=False), Percentile, per-tensor
      weight     – Int8,   symmetric,                    MinMax,     per-channel
    algo_config:
      1. CLE (cle_steps=6)
      2. AdaRound (data_size=1000, batch_size=2, num_iterations=1000,
                   learning_rate=0.1, optim_device=cpu, infer_device=cpu,
                   early_stop=True)
    extra_options:
      Percentile=99.9999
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

    adaround_cfg = AdaRoundConfig(
        data_size=1000,
        batch_size=2,
        num_iterations=1000,
        learning_rate=0.1,
        optim_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
        infer_device="cuda:0",  # "cuda:0" for GPU acceleration, default is "cpu"
        early_stop=True,
    )

    quant_config = QConfig(
        global_config=QLayerConfig(
            activation=activation_spec,
            weight=weight_spec,
        ),
        exclude=[],
        algo_config=[cle_cfg, adaround_cfg],
        # extra_options from olive_ryzen_config.json
        extra_options={
            "Percentile": 99.9999,
            "CalibWorkerNum": 1,
        },
    )

    return quant_config


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.output_model)), exist_ok=True)

    data_reader = BlipDecoderDataReader(
        data_dir=args.calib_data,
        encoder_model_path=args.encoder_model,
        calib_size=args.calib_size if args.calib_size > 0 else None,
        seq_len=args.seq_len,
    )
    print(f"[INFO] Loaded {len(data_reader)} calibration images from '{args.calib_data}'.")

    quant_config = build_quant_config()
    print(f"[INFO] Quantization config:\n{quant_config.to_dict()}")

    quantizer = ModelQuantizer(quant_config)
    quantizer.quantize_model(
        model_input=args.input_model,
        model_output=args.output_model,
        calibration_data_reader=data_reader,
    )
    print(f"[INFO] Quantized decoder saved to '{args.output_model}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize the BLIP text decoder with Quark (AMD Ryzen AI / NPU target)"
    )
    parser.add_argument(
        "--input_model",
        default="blip_text_decoder_fp32.onnx",
        help="Path to the input FP32 decoder ONNX model.",
    )
    parser.add_argument(
        "--encoder_model",
        default="blip_image_encoder_fp32.onnx",
        help="Path to the FP32 encoder ONNX model (used to generate calibration hidden states).",
    )
    parser.add_argument(
        "--output_model",
        default="output/decoder_ryzen_model/blip_text_decoder_au16w8.onnx",
        help="Path to save the quantized decoder ONNX model.",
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
        "--seq_len",
        type=int,
        default=_SEQUENCE_LENGTH,
        help="Decoder input sequence length for input_ids / attention_mask.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
