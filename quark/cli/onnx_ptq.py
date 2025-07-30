#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Wrapper for the "quantize-onnx" subcommand.
# This basically comprises a combo of the files called quantize_quark.py from the examples/onnx/.... examples.
'''
TODO
* replace mandatory options with positional args - input, output paths.
* these could potentially be set in the top level CLI (if all examples use input and output path)
* adding examples to cover whole group --> implies examples could be replaced with a command line example that calls the CLI
  flags suitable
'''
'''
Examples covered:

* /examples/onnx/ryzen_ai/resnet50/
* /examples/onnx/ryzen_ai/yolov8/
'''

# Gracefully handle imports, as user may not be aware of dependencies required.
try:
    import argparse
    import copy
    import cv2
    import numpy as np
    import os
    import onnx
    from typing import List, Tuple
except ImportError:
    print("AMD Quark CLI dependencies need to be installed with `pip3 install -r quark/cli/requirements.txt`.")
    exit(1)

# Gracefully handle imports, as user may not have Quark installed.
try:
    from quark.cli import base_cli
    from quark.onnx.quantization.config.config import Config
    from quark.onnx.quantization.config.custom_config import get_default_config
    from onnxruntime.quantization import CalibrationDataReader
    from quark.onnx import ModelQuantizer
except ImportError:
    print("AMD Quark needs to be installed with e.g. `pip3 install amd-quark`.")
    exit(1)

DEFAULT_ADAROUND_PARAMS = {
    'DataSize': 1000,
    'FixedSeed': 1705472343,
    'BatchSize': 2,
    'NumIterations': 1000,
    'LearningRate': 0.1,
    'OptimAlgorithm': 'adaround',
    'OptimDevice': 'cpu',
    'InferDevice': 'cpu',
    'EarlyStop': True,
}

DEFAULT_ADAQUANT_PARAMS = {
    'DataSize': 1000,
    'FixedSeed': 1705472343,
    'BatchSize': 2,
    'NumIterations': 1000,
    'LearningRate': 0.00001,
    'OptimAlgorithm': 'adaquant',
    'OptimDevice': 'cpu',
    'InferDevice': 'cpu',
    'EarlyStop': True,
}


def get_model_input_name(input_model_path: str) -> str:
    model = onnx.load(input_model_path)
    model_input_name = model.graph.input[0].name
    return model_input_name


def parse_subgraphs_list(exclude_subgraphs: str) -> List[Tuple[List[str]]]:
    subgraphs_list = []
    tuples = exclude_subgraphs.split(";")
    for tup in tuples:
        tup = tup.strip()
        pattern = r'\[.*?\]'
        matches = re.findall(pattern, tup)
        assert len(matches) == 2
        start_nodes = matches[0].strip("[").strip("]").split(",")
        start_nodes = [node.strip() for node in start_nodes]
        end_nodes = matches[1].strip("[").strip("]").split(",")
        end_nodes = [node.strip() for node in end_nodes]
        subgraphs_list.append((start_nodes, end_nodes))
    return subgraphs_list


class ImageDataReader(CalibrationDataReader):

    def __init__(self, calibration_image_folder: str, input_name: str, image_dim: int):
        self.enum_data = None
        self.input_name = input_name
        self.data_list = self._preprocess_images(calibration_image_folder, image_dim)

    def _preprocess_images(self, image_folder: str, image_dim: int) -> list:
        data_list = []
        img_names = [f for f in os.listdir(image_folder) if f.endswith('.png') or f.endswith('.jpg')]
        for name in img_names:
            input_image = cv2.imread(os.path.join(image_folder, name))
            # Resize the input image. Because the size of Resnet50 is 224, and the size of yolov8n is 640.
            if image_dim:
                input_image = cv2.resize(input_image, (image_dim, image_dim))

            input_data = np.array(input_image).astype(np.float32)
            # Customer Pre-Process
            input_data = input_data.transpose(2, 0, 1)
            input_size = input_data.shape
            if input_size[1] > input_size[2]:
                input_data = input_data.transpose(0, 2, 1)
            input_data = np.expand_dims(input_data, axis=0)
            input_data = input_data / 255.0
            data_list.append(input_data)

        return data_list

    def get_next(self):
        if self.enum_data is None:
            self.enum_data = iter([{self.input_name: data} for data in self.data_list])
        return next(self.enum_data, None)

    def rewind(self) -> None:
        self.enum_data = None


class OnnxPTQ_CLI(base_cli.BaseQuarkCLICommand):

    @staticmethod
    def register_subcommand(parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--adaquant', action='store_true')
        parser.add_argument('--adaround', action='store_true')
        parser.add_argument("--auto_search_config",
                            help="The configuration for auto search quantization setting",
                            type=str,
                            default="default_auto_search")
        parser.add_argument("--calib_data_path",
                            help="Specify the calibration data path for quantization",
                            required=True)
        parser.add_argument(
            "--calib_image_dim",
            type=int,
            help=
            "Dimension, in pixels, to resize calibration image to. Give one side of square. e.g.'224' for 224x224 Resnet50, and '640' for 640x640 yolov8n."
        )
        parser.add_argument('--cle', action='store_true')

        # TODO(Anton) replace default with something basic
        parser.add_argument("--config", help="The configuration for quantization", type=str, default="XINT8")

        # TODO(Anton) does it make sense to have a default here, surely it should detect best device _unless_ user ovverides here
        parser.add_argument("--device",
                            help="The device type of executive provider, it can be set to 'cpu', 'rocm' or 'cuda'",
                            type=str,
                            default="cpu")

        parser.add_argument("--exclude_nodes", help="The names of excluding nodes", type=str, default='')
        parser.add_argument("--exclude_subgraphs", help="The lists of excluding subgraphs", type=str, default='')
        parser.add_argument("--input_model_path", help="Specify the input model to be quantized", required=True)
        parser.add_argument("--learning_rate", help="The learing_rate for fastfinetune", type=float, default=0.1)
        parser.add_argument("--num_iters", help="The number of iterations for fastfinetune", type=int, default=1000)
        parser.add_argument("--output_model_path",
                            help="Specify the path to save the quantized model",
                            type=str,
                            default='quantized.onnx')
        parser.add_argument('--save_as_external_data', action='store_true')

    def run(self) -> None:
        args = self.args

        quant_config = get_default_config(args.config)
        config_copy = copy.deepcopy(quant_config)
        config_copy.use_external_data_format = args.save_as_external_data

        if args.adaround or args.adaquant:
            config_copy.include_fast_ft = True
            if args.adaround:
                config_copy.extra_options['FastFinetune'] = DEFAULT_ADAROUND_PARAMS
            if args.adaquant:
                config_copy.extra_options['FastFinetune'] = DEFAULT_ADAQUANT_PARAMS
            if args.learning_rate:
                config_copy.extra_options['FastFinetune']['LearningRate'] = args.learning_rate
            if args.num_iters:
                config_copy.extra_options['FastFinetune']['NumIterations'] = args.num_iters
        if args.cle:
            config_copy.include_cle = True
        if args.exclude_nodes:
            exclude_nodes = args.exclude_nodes.split(";")
            exclude_nodes = [node_name.strip() for node_name in exclude_nodes]
            config_copy.nodes_to_exclude = exclude_nodes
        if args.exclude_subgraphs:
            exclude_subgraphs = parse_subgraphs_list(args.exclude_subgraphs)
            config_copy.subgraphs_to_exclude = exclude_subgraphs

        model_input_name = get_model_input_name(args.input_model_path)
        calib_datareader = ImageDataReader(args.calib_data_path, model_input_name, args.calib_image_dim)
        quant_config = Config(global_quant_config=config_copy)
        quantizer = ModelQuantizer(quant_config)  # Note(Anton) this is quark.onnx.ModelQuantizer()
        quantizer.quantize_model(args.input_model_path, args.output_model_path, calib_datareader)
