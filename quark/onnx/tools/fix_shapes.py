#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
'''
If the model has tensors without a shape, this tool will assign shapes to them.

Use the fix_shapes.py to assign shapes for a model:

```
python fix_shapes.py --input_model_path $INPUT_MODEL_PATH --output_model_path $OUTPUT_MODEL_PATH
```

'''

import tempfile
import onnx
import numpy as np
import onnxruntime as ort
from pathlib import Path
from onnx import helper, ModelProto
from argparse import ArgumentParser, Namespace
from typing import Dict, Tuple, Any, List
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def parse_input_and_output_shapes(fix_shapes: str) -> Dict[str, List[int]]:
    shapes_dict = {}
    name_shape_list = [item.strip() for item in fix_shapes.split(";")]
    names = []
    shapes = []
    for name_shape_item in name_shape_list:
        name_shape = [item.strip() for item in name_shape_item.rsplit(":", 1)]
        names.append(name_shape[0])
        if name_shape[1].startswith('[') and name_shape[1].endswith(']'):
            shapes.append([int(dim) for dim in name_shape[1][1:-1].split(',')])
        else:
            logger.info(
                "Has Error: Plase Check the input shape format. like: 'input_1:[1,224,224,3];input_2:[1,96,96,3];output_1:[1, 1000];output_2:[1,10]'"
            )
            exit(-1)
    assert len(names) == len(shapes)
    for i in range(len(names)):
        shapes_dict[names[i]] = shapes[i]
    return shapes_dict


def fix_input_and_output_shapes(input_model_path: str, fix_shapes: str) -> ModelProto:
    model = onnx.load(input_model_path)
    shapes_dict = parse_input_and_output_shapes(fix_shapes)
    for i in range(len(model.graph.input)):
        name = model.graph.input[i].name
        shapes = shapes_dict[name]
        for j in range(len(shapes)):
            dim_value = shapes[j]
            model.graph.input[i].type.tensor_type.shape.dim[j].dim_value = dim_value
    for i in range(len(model.graph.output)):
        name = model.graph.output[i].name
        shapes = shapes_dict[name]
        for j in range(len(shapes)):
            dim_value = shapes[j]
            model.graph.output[i].type.tensor_type.shape.dim[j].dim_value = dim_value
    return model


def generate_random_data(input_model_path: str) -> Dict[str, np.ndarray[Any, Any]]:
    np.random.seed(42)
    sess = ort.InferenceSession(input_model_path)
    input_info = sess.get_inputs()
    input_data = {}

    for inp in input_info:
        input_name = inp.name
        input_shape = inp.shape
        input_dtype = inp.type

        if input_dtype == 'tensor(int8)':
            dtype = np.int8
        elif input_dtype == 'tensor(uint8)':
            dtype = np.uint8  # type: ignore
        elif input_dtype == 'tensor(int16)':
            dtype = np.int16  # type: ignore
        elif input_dtype == 'tensor(uint16)':
            dtype = np.uint16  # type: ignore
        elif input_dtype == 'tensor(int32)':
            dtype = np.int32  # type: ignore
        elif input_dtype == 'tensor(uint32)':
            dtype = np.uint32  # type: ignore
        elif input_dtype == 'tensor(int64)':
            dtype = np.int64  # type: ignore
        elif input_dtype == 'tensor(uint64)':
            dtype = np.uint64  # type: ignore
        elif input_dtype == 'tensor(float16)':
            dtype = np.float16  # type: ignore
        elif input_dtype == 'tensor(float)':
            dtype = np.float32  # type: ignore
        elif input_dtype == 'tensor(double)':
            dtype = np.float64  # type: ignore
        elif input_dtype == 'tensor(bool)':
            dtype = np.bool_  # type: ignore
        else:
            raise ValueError(f"Unsupported dtype: {input_dtype}")

        random_input_data = np.random.random(input_shape).astype(dtype)
        input_data[input_name] = random_input_data

    return input_data


def infer_all_tensors_shape(input_model_path: str, save_as_external_data: bool = False) -> Dict[str, Tuple[int]]:
    model = onnx.load(input_model_path)

    original_outputs = [output.name for output in model.graph.output]

    intermediate_outputs = original_outputs[:]

    tensor_names = set()
    for node in model.graph.node:
        for tensor_name in node.output:
            if tensor_name not in original_outputs:
                tensor_names.add(tensor_name)

    for tensor_name in tensor_names:
        if not any(v.name == tensor_name for v in model.graph.value_info):
            for tensor in model.graph.initializer:
                if tensor_name == tensor.name:
                    dtype = tensor.date_type
                    value_info = helper.make_tensor_value_info(tensor_name, dtype, None)
                    model.graph.value_info.append(value_info)

    for info in model.graph.value_info:
        shape = [dim.dim_value for dim in info.type.tensor_type.shape.dim]
        if 0 in shape:
            intermediate_outputs.append(info.name)
            model.graph.output.append(info)

    output_list = intermediate_outputs

    tmp_path = tempfile.TemporaryDirectory(prefix="vai.quant.")
    tmp_model_path = Path(tmp_path.name).joinpath("all_tensors_output.onnx").as_posix()
    onnx.save(model, tmp_model_path, save_as_external_data=save_as_external_data)

    input_data = generate_random_data(input_model_path)
    ort_session = ort.InferenceSession(tmp_model_path)
    output = ort_session.run(output_list, input_data)

    assert len(output_list) == len(output)
    tensor_name_shape_dict = {}
    for i in range(len(output_list)):
        tensor_name_shape_dict[output_list[i]] = output[i].shape
    return tensor_name_shape_dict


def save_all_tensors_shape(input_model_path: str, tensor_name_shape_dict: Dict[str, Tuple[int]]) -> ModelProto:
    model = onnx.load(input_model_path)
    for tensor_name, new_shape in tensor_name_shape_dict.items():
        if len(new_shape) > 0:
            for value_info in model.graph.value_info:
                if value_info.name == tensor_name:
                    new_dtype = value_info.type.tensor_type.elem_type
                    updated_value_info = helper.make_tensor_value_info(tensor_name, new_dtype, new_shape)
                    value_info.CopyFrom(updated_value_info)
    return model


def parse_args() -> Namespace:
    parser = ArgumentParser("FixShapes")
    parser.add_argument("--input_model_path", type=str, required=True)
    parser.add_argument("--output_model_path", type=str, required=True)
    parser.add_argument(
        "--fix_shapes",
        type=str,
        required=False,
        help=
        "Model input/output name & input/output shape to replace shape of. Provide fix_shapes if name specified. like: 'input_1:[1,224,224,3];input_2:[1.96.96.3];output_1:[1, 1000];output_2:[1,10]'",
    )
    parser.add_argument('--save_as_external_data', action='store_true')
    args, _ = parser.parse_known_args()
    return args


def fix_shapes(args: Namespace) -> None:
    try:
        tmp_path = tempfile.TemporaryDirectory(prefix="vai.quant.")
        tmp_model_path = Path(tmp_path.name).joinpath("fixed_shapes.onnx").as_posix()
        if args.fix_shapes:
            temp_model = fix_input_and_output_shapes(args.input_model_path, args.fix_shapes)
        else:
            temp_model = onnx.load(args.input_model_path)
        onnx.save(temp_model, tmp_model_path, save_as_external_data=args.save_as_external_data)

        tensor_name_shape_dict = infer_all_tensors_shape(tmp_model_path, args.save_as_external_data)
        model = save_all_tensors_shape(tmp_model_path, tensor_name_shape_dict)
        onnx.save(model, args.output_model_path, save_as_external_data=args.save_as_external_data)
        logger.info(f"Shapes fixed model is saved at {args.output_model_path}")
    except Exception as e:
        logger.warning(f"Fail to fix shapes of the input model {args.input_model_path} beacuse {e}, ")


if __name__ == '__main__':
    args = parse_args()
    fix_shapes(args)
