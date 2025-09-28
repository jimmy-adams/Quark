#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from typing import Any, Union

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.onnx.operators.custom_ops import get_library_path
from quark.onnx.utils.model_utils import create_infer_session_for_onnx_model
from quark.shares.utils.log import ScreenLogger, log_errors

logger = ScreenLogger(__name__)


def calculate_cos(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    arr1 = x.astype(np.float32).flatten()
    arr2 = y.astype(np.float32).flatten()
    dot_product = np.dot(arr1, arr2)
    norm_arr1 = np.linalg.norm(arr1)
    norm_arr2 = np.linalg.norm(arr2)
    cos_sim = dot_product / (norm_arr1 * norm_arr2)
    cos_sim = np.array(cos_sim)
    assert isinstance(cos_sim, np.ndarray)
    return cos_sim


def calculate_l2_distance(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    l2_distance = np.linalg.norm(x.astype(np.float32) - y.astype(np.float32))
    l2_distance = np.array(l2_distance)
    assert isinstance(l2_distance, np.ndarray)
    return l2_distance


def calculate_psnr(reference_image: np.ndarray[Any, Any], noisy_image: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    reference_image = reference_image.astype(np.float32)
    mse = np.mean((reference_image - noisy_image) ** 2)
    if mse == np.array(0):
        mse = mse + np.array(1e-10)
    max_pixel_value: np.ndarray[Any, Any] = np.max(reference_image)  # type: ignore
    if max_pixel_value <= np.array(0):
        max_pixel_value = np.array(1e-10)
    psnr = 20 * np.log10(max_pixel_value) - 10 * np.log10(mse)
    psnr = np.array(psnr)
    assert isinstance(psnr, np.ndarray)
    return psnr


def eval_metrics(
    float_model: Union[str, Path, onnx.ModelProto],
    quant_model: Union[str, Path, onnx.ModelProto],
    eval_data_reader: CalibrationDataReader,
    execution_providers: list[str] | None = ["CPUExecutionProvider"],
    use_external_data_format: bool = False,
) -> None:
    metric_values_l2 = []
    metric_values_cos = []

    sess_options = ort.SessionOptions()
    sess_options.register_custom_ops_library(get_library_path())
    float_sess = create_infer_session_for_onnx_model(
        float_model, sess_options, providers=execution_providers, use_external_data_format=use_external_data_format
    )
    quant_sess = create_infer_session_for_onnx_model(
        quant_model, sess_options, providers=execution_providers, use_external_data_format=use_external_data_format
    )

    while True:
        inputs = eval_data_reader.get_next()
        if not inputs:
            break
        float_output = float_sess.run([], inputs)[0]
        quant_output = quant_sess.run([], inputs)[0]
        metric_values_cos.append(calculate_cos(float_output, quant_output))
        metric_values_l2.append(calculate_l2_distance(float_output, quant_output))

    logger.info("Quantization Metrics (float vs quantized):")
    logger.info(f"Mean Cosine Similarity: {np.mean(metric_values_cos)}")
    logger.info(f"Min Cosine Similarity: {np.min(metric_values_cos)}")
    logger.info(f"Mean L2 Distance: {np.mean(metric_values_l2)}")
    logger.info(f"Max L2 Distance: {np.max(metric_values_l2)}")

    return None
