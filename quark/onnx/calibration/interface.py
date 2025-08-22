#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import onnx
import onnxruntime
from onnxruntime.quantization.calibrate import CalibrationDataReader, CalibrationMethod, TensorsData
from onnxruntime.quantization.quant_utils import QuantType

from quark.onnx.quant_utils import create_tmp_dir, get_memory_usage
from quark.shares.utils.log import ScreenLogger, log_errors

from .calibrators import create_calibrator_float_scale, create_calibrator_power_of_two
from .data_readers import CachedDataReader
from .methods import LayerWiseMethod, PowerOfTwoMethod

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


def calling_calibrator(
    model_input: Union[str, Path, onnx.ModelProto],
    calib_data_reader: CachedDataReader,
    op_types_to_calibrate: Sequence[str] | None = None,
    activation_type: QuantType = QuantType.QInt8,
    calibrate_method: Union[CalibrationMethod, LayerWiseMethod, PowerOfTwoMethod] = CalibrationMethod.MinMax,
    use_external_data_format: bool = False,
    execution_providers: Union[list[str], None] = ["CPUExecutionProvider"],
    quantized_tensor_type: dict[Any, Any] = {},
    calib_extra_options: dict[str, Any] = {},
) -> TensorsData:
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
        logger.info(
            f"Data collection of {calibrate_method} in progress. Runtime will depend on your model and data size."
        )

        calibrator.collect_data(calib_data_reader)
        tensors_range = calibrator.compute_data()
        del calibrator

        return tensors_range


@log_errors
def run_calibration(
    model_input: Union[str, Path, onnx.ModelProto],
    data_reader: CalibrationDataReader,
    op_types_to_calibrate: Sequence[str] | None = None,
    activation_type: QuantType = QuantType.QInt8,
    calibrate_method: Union[CalibrationMethod, LayerWiseMethod, PowerOfTwoMethod] = CalibrationMethod.MinMax,
    use_external_data_format: bool = False,
    execution_providers: Union[list[str], None] = ["CPUExecutionProvider"],
    quantized_tensor_type: dict[Any, Any] = {},
    extra_options: dict[str, Any] = {},
) -> TensorsData:
    """This is an interface function used for calibration"""

    # Mapping calibration extra options from the generic dict
    calib_extra_options = {
        key: extra_options.get(name) for (name, key) in extra_options_keys_mapping if name in extra_options
    }

    calib_data_size = calib_extra_options.get("data_size")
    calib_data_reader = CachedDataReader(data_reader, calib_data_size)

    logger.info(
        f"Start running calibration on {len(calib_data_reader)} samples with extra options {calib_extra_options}..."
    )
    start_time = time.perf_counter()

    tensors_range: TensorsData | None = None
    try:
        tensors_range = calling_calibrator(
            model_input,
            calib_data_reader,
            op_types_to_calibrate,
            activation_type,
            calibrate_method,
            use_external_data_format,
            execution_providers,
            quantized_tensor_type,
            calib_extra_options,
        )

    except OSError as e:
        logger.error(f"Encountered an error (commonly due to insufficient disk space for the temporary directory): {e}")

        if calibrate_method == PowerOfTwoMethod.MinMSE and calib_extra_options.get("optimize_mem", True):
            logger.warning("Will automatically set the 'CalibOptimizeMem' to False and retry.")
            calib_extra_options["optimize_mem"] = False
            tensors_range = calling_calibrator(
                model_input,
                calib_data_reader,
                op_types_to_calibrate,
                activation_type,
                calibrate_method,
                use_external_data_format,
                execution_providers,
                quantized_tensor_type,
                calib_extra_options,
            )
        else:
            logger.warning(
                "Please provide another temporary directory with sufficient disk space via the option 'TmpDir'."
            )

    except (MemoryError, RuntimeError) as e:
        logger.error(f"Encountered an error (commonly due to host OOM while caching data): {e}")

        if calibrate_method == PowerOfTwoMethod.MinMSE:
            logger.warning(
                "Will automatically set the 'calibrate_method' to NonOverflow with minimal resource requirement and retry."
            )
            tensors_range = calling_calibrator(
                model_input,
                calib_data_reader,
                op_types_to_calibrate,
                activation_type,
                PowerOfTwoMethod.NonOverflow,
                use_external_data_format,
                execution_providers,
                quantized_tensor_type,
                calib_extra_options,
            )
        elif calibrate_method in (
            CalibrationMethod.Percentile,
            CalibrationMethod.Entropy,
            LayerWiseMethod.LayerWisePercentile,
        ):
            logger.warning(
                "Will automatically set the 'calibrate_method' to MinMax with minimal resource requirement and retry."
            )
            tensors_range = calling_calibrator(
                model_input,
                calib_data_reader,
                op_types_to_calibrate,
                activation_type,
                CalibrationMethod.MinMax,
                use_external_data_format,
                execution_providers,
                quantized_tensor_type,
                calib_extra_options,
            )
        else:
            logger.warning("Please reduce the size of calibration dataset via the option 'CalibDataSize'.")

    except onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException as e:
        logger.error(f"Encountered an error (commonly occurs when initializing an inference session): {e}")

        if isinstance(execution_providers, list) and "CPUExecutionProvider" not in execution_providers:
            logger.warning("Will automatically set the executiion provider to CPU and retry.")
            tensors_range = calling_calibrator(
                model_input,
                calib_data_reader,
                op_types_to_calibrate,
                activation_type,
                calibrate_method,
                use_external_data_format,
                ["CPUExecutionProvider"],
                quantized_tensor_type,
                calib_extra_options,
            )
        else:
            logger.warning("Please switch to another execution provider via the argument 'execution_providers'.")

    except Exception as e:
        logger.error(f"Encountered an unexpected error: {e}")

    finally:
        if tensors_range is None:
            memory_usage = get_memory_usage()

            if memory_usage < 90:
                logger.info(f"The host memory usage is {memory_usage:.1f}%.")
                raise RuntimeError("The calibration failed, please check your model and data reader.")
            else:
                logger.warning(f"The host memory usage is {memory_usage:.1f}%.")
                raise RuntimeError("The calibration failed, please consider to reduce the data size.")

    end_time = time.perf_counter()
    calib_time = end_time - start_time
    logger.info(f"The calibration has been finished. It took {calib_time:.1f}s to complete.")

    return tensors_range


@log_errors
def fake_calibration(model_input: Union[str, Path, onnx.ModelProto]) -> TensorsData:
    """A calibration function that produces fake tensor range of [0,1],
    intended for scenarios that don't need actual calibration, such as
    block FP quantization, to accelerate the entire process.
    """

    def _get_fake_tensor_range(model: onnx.ModelProto) -> dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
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
