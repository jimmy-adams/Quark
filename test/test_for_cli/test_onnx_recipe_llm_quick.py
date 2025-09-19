#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import tempfile

import pytest

from quark.experimental.cli.main import main

configs = ["INT8_TRANSFORMER_DEFAULT", "MATMUL_NBITS"]


@pytest.mark.parametrize("config_name", configs)
def test_onnx_cli_llm_quantization_basic(config_name):
    with tempfile.TemporaryDirectory() as tmpdir:
        # TODO: Use Github Actions variables for paths
        model_path = "/group/amdneuralopt/tcostiga/onnx/tiny-llama-10m/model.onnx"
        assert model_path is not None
        assert os.path.exists(model_path)

        output_path = f"{tmpdir}/model_quantized.onnx"

        main(
            [
                "onnx-ptq",
                "--input_model_path",
                model_path,
                "--output_model_path",
                output_path,
                "--config",
                config_name,
                "--calib_dataset_name",
                "pileval",
            ]
        )

        assert "model_quantized.onnx" in os.listdir(tmpdir)


algos = ["use_gptq", "include_sq"]


@pytest.mark.parametrize("algo", algos)
def test_onnx_cli_llm_algos(algo):
    with tempfile.TemporaryDirectory() as tmpdir:
        # TODO: Use Github Actions variables for paths
        model_path = "/group/amdneuralopt/tcostiga/onnx/tiny-llama-10m/model.onnx"
        assert model_path is not None
        assert os.path.exists(model_path)

        output_path = f"{tmpdir}/model_quantized.onnx"

        main(
            [
                "onnx-ptq",
                "--input_model_path",
                model_path,
                "--output_model_path",
                output_path,
                "--config",
                "INT8_TRANSFORMER_DEFAULT",
                f"--{algo}",
                "--calib_dataset_name",
                "pileval",
            ]
        )

        assert "model_quantized.onnx" in os.listdir(tmpdir)


def test_onnx_cli_llm_quarot():
    with tempfile.TemporaryDirectory() as tmpdir:
        # TODO: Use Github Actions variables for paths
        model_path = "/group/amdneuralopt/tcostiga/onnx/tiny-llama-10m/model.onnx"
        assert model_path is not None
        os.path.exists(model_path)

        output_path = f"{tmpdir}/model_quantized.onnx"

        script_directory = os.path.dirname(os.path.abspath(__file__))

        main(
            [
                "onnx-ptq",
                "--input_model_path",
                model_path,
                "--output_model_path",
                output_path,
                "--config",
                "INT8_TRANSFORMER_DEFAULT",
                "--include_rotation",
                "--use_moving_average",
                "--r_config_path",
                f"{script_directory}/../../quark/experimental/cli/rotation_config.json--hidden_size",
                "4096",
                "--num_calib_data",
                "64",
                "--calib_dataset_name",
                "pileval",
            ]
        )

        assert "model_quantized.onnx" in os.listdir(tmpdir)
