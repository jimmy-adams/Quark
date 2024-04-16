#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from typing import Any
from dataclasses import fields

from quark.torch.quantization.config.config import QuantizationConfig, QuantizationSpec
from quark.torch.quantization.config.type import Dtype


def verify_quantization_spec(any_config: Any) -> None:
    if isinstance(any_config, QuantizationSpec):
        check_quantization_spec(any_config)
    elif hasattr(any_config, '__dataclass_fields__'):
        for field in fields(any_config):
            field_value = getattr(any_config, field.name)
            verify_quantization_spec(field_value)
    elif isinstance(any_config, dict):
        for value in any_config.values():
            verify_quantization_spec(value)
    elif isinstance(any_config, (list, tuple)):
        for item in any_config:
            verify_quantization_spec(item)


def check_quantization_spec(quantization_spec: QuantizationSpec) -> None:
    try:
        if quantization_spec.dtype in [Dtype.int8, Dtype.int4, Dtype.uint4, Dtype.fp8_e4m3]:
            if quantization_spec.is_dynamic is None:
                raise ValueError(
                    f"[Quark] Config-Error: The is_dynamic cannot be None when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                )
            if quantization_spec.observer_cls is None:
                raise ValueError(
                    f"[Quark] Config-Error: The observer_cls cannot be None when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                )
            if quantization_spec.qscheme is None:
                raise ValueError(
                    f"[Quark] Config-Error: The qscheme cannot be None when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                )
        if quantization_spec.dtype in [Dtype.int8, Dtype.int4, Dtype.uint4]:
            if quantization_spec.symmetric is None:
                raise ValueError(
                    f"[Quark] Config-Error: The symmetric cannot be None when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                )
            if quantization_spec.round_method is None:
                raise ValueError(
                    f"[Quark] Config-Error: The round_method cannot be None when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                )
            if quantization_spec.scale_type is None:
                raise ValueError(
                    f"[Quark] Config-Error: The scale_type cannot be None when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                )
        if quantization_spec.dtype in [Dtype.float16, Dtype.bfloat16]:
            for field in fields(quantization_spec):
                quant_config_spec = getattr(quantization_spec, field.name)
                if (field.name not in ['observer_cls', 'dtype', "has_customized_qrange"]) and \
                        (quant_config_spec is not None):
                    print(
                        f"[Quark] Config-Warnning: {field.name} will not be used when Dtype is {quantization_spec.dtype.name} in QuantizationSpec"
                    )
    except ValueError as e:
        print(e)
        sys.exit(1)


def init_quantization_config(quantization_config: QuantizationConfig) -> tuple[bool, bool]:
    is_dynamic = True
    is_weight_only = True
    for field in fields(QuantizationConfig):
        quantization_spec = getattr(quantization_config, field.name)
        if isinstance(quantization_spec, QuantizationSpec):
            if quantization_spec.dtype in [Dtype.int8, Dtype.int4, Dtype.uint4, Dtype.fp8_e4m3
                                           ] and quantization_spec.is_dynamic is False:
                is_dynamic = False
            if field.name in ["input_tensors", "output_tensors"
                              ] and quantization_spec.dtype not in [Dtype.float16, Dtype.bfloat16]:
                is_weight_only = False
    return is_dynamic, is_weight_only
