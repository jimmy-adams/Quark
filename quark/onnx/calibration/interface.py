#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Union, Optional, Sequence

import onnx

from onnxruntime.quantization.calibrate import TensorsData, CalibrationDataReader, CalibrationMethod
from onnxruntime.quantization.quant_utils import QuantType

from .methods import LayerWiseMethod, PowerOfTwoMethod
from .calibrators import create_calibrator_float_scale, create_calibrator_power_of_two
from .data_readers import CachedDataReader

from quark.onnx.quant_utils import create_tmp_dir
from quark.shares.utils.log import ScreenLogger, log_errors

logger = ScreenLogger(__name__)

extra_options_keys_mapping = [
    ("CalibDataSize", "data_size"),
    ("CalibTensorRangeSymmetric", "symmetric"),
    ("CalibMovingAverage", "moving_average"),
    ("CalibMovingAverageConstant", "averaging_constant"),
    ("NumBins", "num_bins"),
    ("NumQuantizedBins", "num_quantized_bins"),
    ("Percentile", "percentile"),
    ("Scenario", "scenario"),
    ("LWPMetric", "lwp_metric"),
    ("ActivationBitWidth", "activation_bitwidth"),
    ("PercentileCandidates", "percentile_candidates"),
    ("MinMSEModePof2Scale", "minmse_mode"),
    ("CalibOptimizeMem", "optimize_mem"),
    ("CalibWorkerNum", "worker_num"),
]


@log_errors
def run_calibration(
        model_input: Union[str, Path, onnx.ModelProto],
        data_reader: CalibrationDataReader,
        op_types_to_calibrate: Optional[Sequence[str]] = None,
        activation_type: QuantType = QuantType.QInt8,
        calibrate_method: Union[CalibrationMethod, LayerWiseMethod, PowerOfTwoMethod] = CalibrationMethod.MinMax,
        use_external_data_format: bool = False,
        execution_providers: Union[List[str], None] = ['CPUExecutionProvider'],
        quantized_tensor_type: Dict[Any, Any] = {},
        extra_options: Dict[str, Any] = {},  # noqa: B006
) -> TensorsData:
    """ This is an interface function used for calibration """

    # Mapping calibration extra options from the generic dict
    calib_extra_options = {
        key: extra_options.get(name)
        for (name, key) in extra_options_keys_mapping if name in extra_options
    }

    calib_data_size = calib_extra_options.get('data_size', None)
    calib_data_reader = data_reader if calib_data_size is None else CachedDataReader(data_reader, calib_data_size)

    logger.info(f"Start running calibration using {calibrate_method} with options {calib_extra_options} ...")

    with create_tmp_dir("quark_onnx.calib.") as quant_tmp_dir:
        if isinstance(calibrate_method, PowerOfTwoMethod):
            calibrator = create_calibrator_power_of_two(
                model_input,
                op_types_to_calibrate,
                augmented_model_path=Path(quant_tmp_dir).joinpath("augmented_model.onnx").as_posix(),
                activation_type=activation_type,
                calibrate_method=calibrate_method,
                use_external_data_format=use_external_data_format,
                execution_providers=execution_providers,
                quantized_tensor_type=quantized_tensor_type,
                extra_options=calib_extra_options,
            )
        else:
            calibrator = create_calibrator_float_scale(
                model_input,
                op_types_to_calibrate,
                augmented_model_path=Path(quant_tmp_dir).joinpath("augmented_model.onnx").as_posix(),
                calibrate_method=calibrate_method,
                use_external_data_format=use_external_data_format,
                execution_providers=execution_providers,
                extra_options=calib_extra_options,
            )
        logger.info("Data collection in progress. Runtime will depend on your model size and calibration data size.")
        start_time = time.perf_counter()

        calibrator.collect_data(calib_data_reader)
        tensors_range = calibrator.compute_data()
        del calibrator

        end_time = time.perf_counter()
        calib_time = end_time - start_time
        logger.info(f"The calibration has been finished. It took {calib_time:.1f}s to complete.")

        return tensors_range


@log_errors
def fake_calibration(model_input: Union[str, Path, onnx.ModelProto]) -> TensorsData:
    """ A calibration function that produces fake tensor range of [0,1],
        intended for scenarios that don't need actual calibration, such as
        block FP quantization, to accelerate the entire process.
    """

    def _get_fake_tensor_range(model: onnx.ModelProto) -> Dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
        fake_tensor_range = {}
        for node in model.graph.node:
            for input_ in node.input:
                fake_tensor_range[input_] = (np.array([0.0]).astype(np.float32), np.array([1.0]).astype(np.float32))
            for output_ in node.output:
                fake_tensor_range[output_] = (np.array([0.0]).astype(np.float32), np.array([1.0]).astype(np.float32))
        return fake_tensor_range

    model = model_input if isinstance(model_input, onnx.ModelProto) else onnx.load(model_input)
    fake_tensor_range = _get_fake_tensor_range(model)
    tensors_range = TensorsData(CalibrationMethod.MinMax, fake_tensor_range)

    return tensors_range
