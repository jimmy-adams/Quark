#
# Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# NOTE(Anton) Required change from examples/ path structure.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
from customized_configuration import (
    OCP_MXFP8_E4M3_SPEC,
)

from quark.shares.utils.log import ScreenLogger
from quark.torch.quantization import (
    AutoSmoothQuantConfig,
    AWQConfig,
    FP8E4M3PerTensorSpec,
    Int4PerChannelSpec,
    load_quant_algo_config_from_file,
)

logger = ScreenLogger(__name__)

"""
Instructions for Setting Up Quark Quantization Configuration:
Step 1: Configure `QTensorConfig` for torch.Tensors. Specify attributes such as dtype, observer_method, etc.
Step 2: Establish `QLayerConfig` for nn.Module. Define the QTensorConfig of input_tensors, output_tensors, weight, and bias.
Step 3: Set up the overall `QConfig` for the model. This includes:
        - global_quant_config (required)
        - layer_type_quant_config
        - layer_quant_config
        - kv_cache_quant_config
        - exclude
        - pre_quant_opt_config
        - algo_config
        - quant_mode
"""

# Step 1: Configure `DataTypeSpec` for torch.Tensors. Specify attributes such as dtype, observer_method, etc. More customer settings refer customized_configuration.py
FP8_PER_TENSOR_SPEC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False).to_quantization_spec()
FP8_PER_TENSOR_SPEC_DYNAMIC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=True).to_quantization_spec()
INT4_PER_CHANNEL_SPEC = Int4PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()
MXFP8_PER_GROUP_SPEC = OCP_MXFP8_E4M3_SPEC(is_dynamic=True)


def load_algo_config(quant_algo, quant_scheme, quant_algo_config_file_path, model_type):
    if quant_algo == "rotation":
        default_algo_config_file = Path("models", model_type, "rotation_config.json")
    elif quant_algo == "quarot":
        default_algo_config_file = Path("models", model_type, "quarot_config.json")
    elif quant_algo == "smoothquant":
        default_algo_config_file = Path("models", model_type, "smooth_config.json")
    elif quant_algo == "awq":
        default_algo_config_file = Path("models", model_type, "awq_config.json")
    elif quant_algo == "autosmoothquant":
        default_algo_config_file = Path("models", model_type, "autosmoothquant_config.json")
    elif quant_algo == "gptq":
        if quant_scheme not in ["w_uint4_per_group_asym", "w_uint4_per_channel_asym", "w_mxfp4_a_mxfp4"]:
            logger.warning(
                f"GPTQ is only tested with uint4_per_group, w_uint4_per_channel_asym, and w_mxfp4_a_mxfp4 quantization in Quark, be careful to apply GPTQ on {quant_scheme}."
            )
        default_algo_config_file = Path("models", model_type, "gptq_config.json")
    elif quant_algo == "qronos":
        default_algo_config_file = Path("model", model_type, "qronos_config.json")

    quant_algo_config_file_path = (
        quant_algo_config_file_path if quant_algo_config_file_path else default_algo_config_file
    )

    if os.path.exists(quant_algo_config_file_path):
        algo_config = load_quant_algo_config_from_file(quant_algo_config_file_path)
    elif quant_algo_config_file_path:
        raise ValueError(
            f"The quantization configuration: {quant_algo_config_file_path}, does not exist."
            "Please ensure this is the correct path."
        )
    else:
        if quant_algo == "awq":
            algo_config = AWQConfig()
        elif quant_algo == "autosmoothquant":
            algo_config = AutoSmoothQuantConfig()
        else:
            raise ValueError("Missing quantization algorithm configuration")
    return algo_config
