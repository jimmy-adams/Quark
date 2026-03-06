# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import importlib.util
import json
import logging
import string
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import ml_dtypes
import numpy as np
import numpy.typing as npt
import onnx
import onnx_tool
import onnxruntime as ort

import ryzenai_onnx_utils
from ryzenai_onnx_utils.typing import is_static_shape

_logger = logging.getLogger(__name__)


def get_np_dtype(onnx_type_str: str) -> npt.DTypeLike:
    """
    Map ONNX type string to a NumPy dtype.
    This function handles common types. Modify as needed.
    """
    ort_type_to_np = {
        "tensor(float)": np.float32,
        "tensor(double)": np.float64,
        "tensor(int8)": np.int8,
        "tensor(int16)": np.int16,
        "tensor(int32)": np.int32,
        "tensor(int64)": np.int64,
        "tensor(uint8)": np.uint8,
        "tensor(uint16)": np.uint16,
    }

    return ort_type_to_np[onnx_type_str]


def create_dummy_inputs(session: ort.InferenceSession) -> dict[str, npt.NDArray[Any]]:
    """
    For each input in the ONNX model, extract the name, shape, and type,
    then create a dummy NumPy tensor.
    """
    dummy_inputs = {}
    for inp in session.get_inputs():
        name = inp.name
        shape = inp.shape
        # Some dimensions can be dynamic (None or -1), replace them with 1
        fixed_shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in shape]
        dtype = get_np_dtype(inp.type)
        dummy_tensor = np.random.random(fixed_shape).astype(dtype)
        dummy_inputs[name] = dummy_tensor
        _logger.info(f"Input: {name} | Shape: {fixed_shape} | Dtype: {dtype}")
    return dummy_inputs


def run_onnx_model_with_dummy_inputs(
    model_path: Path, provider: str = "DmlExecutionProvider", sess_option: Any = None
) -> None:
    """
    Run an ONNX model with DD on NPU.
    """
    # Create an ONNX Runtime session
    session = ort.InferenceSession(model_path, sess_option=sess_option, providers=[provider])

    # Create dummy inputs based on the model's expected input shapes
    dummy_inputs = create_dummy_inputs(session)

    # Run the model with the dummy inputs
    outputs = session.run(None, dummy_inputs)
    _logger.info("Model outputs:")
    for idx, output in enumerate(outputs):
        _logger.info(f"Output {idx}: shape = {output.shape}")


def get_valid_filename(name: str) -> str:
    valid_chars = f"-_.() {string.ascii_letters}{string.digits}"
    return "".join(c for c in name if c in valid_chars)


def is_broadcastable(shape1: tuple[int | str, ...], shape2: tuple[int | str, ...]) -> bool:
    """Return True if shape1 and shape2 are broadcast-compatible (ONNX rules; str dims skipped)."""
    for dim1, dim2 in zip(reversed(shape1), reversed(shape2), strict=False):
        if isinstance(dim1, str) or isinstance(dim2, str):
            continue
        if dim1 != dim2 and dim1 != 1 and dim2 != 1:
            return False
    return True


def float_tensor_to_bfloat_tensor(tensor: onnx.TensorProto, flatten: bool = False) -> onnx.TensorProto:
    assert onnx_tool.tensor.onnxdtype2npdtype(tensor.data_type) is not None, "Unsupported type by onnx_tool"
    np_f = onnx_tool.tensor.tensorproto2ndarray(tensor)
    return float_numpy_to_bfloat_tensor(np_f, tensor.name + ".bfloat16", flatten)


def float_numpy_to_bfloat_tensor(
    np_array: npt.NDArray[Any], tensor_name: str, flatten: bool = False
) -> onnx.TensorProto:
    np_f = np_array.flatten() if flatten else np_array
    np_bf = np_f.astype(ml_dtypes.bfloat16)
    return onnx.helper.make_tensor(tensor_name, onnx.TensorProto.BFLOAT16, np_bf.shape, np_bf)


def transpose_tensor(tensor: onnx.TensorProto, new_axes: list[int]) -> onnx.TensorProto:
    assert onnx_tool.tensor.onnxdtype2npdtype(tensor.data_type) is not None, "Unsupported type by onnx_tool"
    np_f = onnx_tool.tensor.tensorproto2ndarray(tensor).transpose(new_axes)
    return onnx.helper.make_tensor(tensor.name + ".transpose", tensor.data_type, np_f.shape, np_f)


def get_rng() -> np.random.Generator:
    seed = 123
    return np.random.default_rng(seed)


def validate_io_num(io: list[str], io_num: int, label: str) -> None:
    if len(io) != io_num:
        raise ValueError(f"Number of {label} must be {io_num}, not {len(io)}")


def get_rng_data(
    tvis: list[onnx.ValueInfoProto], lows: float | list[float], highs: float | list[float]
) -> dict[str, npt.NDArray[Any]]:
    if not isinstance(lows, list):
        lows = [lows] * len(tvis)
    if not isinstance(highs, list):
        highs = [highs] * len(tvis)

    rng = get_rng()
    rng_data = {}
    for tvi, low, high in zip(tvis, lows, highs, strict=True):
        shape = ryzenai_onnx_utils.matcher.get_shape(tvi)
        assert is_static_shape(shape)
        dtype = tvi.type.tensor_type.elem_type
        if dtype == onnx.TensorProto.FLOAT:
            data = rng.uniform(low, high, shape).astype(np.float32)
        elif dtype == onnx.TensorProto.FLOAT16:
            data = rng.uniform(low, high, shape).astype(np.float16)
        else:
            raise ValueError(f"Unhandled type: {dtype}")
        rng_data[tvi.name] = data
    return rng_data


def load_module_from_file(file_name: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, file_name)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader = spec.loader
    assert loader is not None
    loader.exec_module(module)
    return module


def dynamic_shape_list_handler(value: str) -> Any:
    value = json.loads(value.replace("'", '"').strip())
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TypeError("invalid dynamic_shape_list attr, should be list(dict)")
    return value


def io_cast_handler(value: str) -> Any:
    value = json.loads(value.replace("'", '"').strip())
    if not isinstance(value, dict):
        raise TypeError("invalid io_cast attr, should be dict")
    return value


def parse_runtime_attributes(
    attributes: list[str] | None, custom_handlers: dict[str, Callable[[str], Any]] | None = None
) -> dict[str, Any]:
    """
    Convert a list of key-value pairs of the form "key=value" from the command-line to a dictionary

    Args:
        attributes (list[str] | None): Key-value pairs from the CLI
        custom_handlers (dict[str, Callable[[str], Any]] | None, optional): If any keys need special
            handling, you can use a custom handler to convert the value to the final one. Defaults
            to None.

    Raises:
        ValueError: Raised if unexpected key-value pair is passed

    Returns:
        dict[str, Any]: Dictionary of attributes
    """
    default_custom_handlers: dict[str, Callable[[str], Any]] = {
        "dynamic_shape_list": dynamic_shape_list_handler,
        "io_cast": io_cast_handler,
    }
    if custom_handlers is not None:
        default_custom_handlers.update(custom_handlers)

    attributes_dict: dict[str, Any] = {}
    if attributes is not None:
        for attribute in attributes:
            if "=" not in attribute:
                raise ValueError(f"Invalid attribute key-value provided: {attribute}")
            split_string = attribute.split("=")
            key = split_string[0].strip()
            if key in default_custom_handlers:
                attributes_dict[key] = default_custom_handlers[key](split_string[1])
            else:
                attributes_dict[key] = split_string[1].strip()
    return attributes_dict
