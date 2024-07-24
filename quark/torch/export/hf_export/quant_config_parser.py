#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from quark.torch.quantization.config.config import Config
from quark.torch.quantization.config.type import Dtype, QSchemeType


@dataclass
class FP8Config:
    activation_scheme: Optional[str] = None
    ignored_layers: List[str] = field(default_factory=list)
    kv_cache_scheme: Optional[str] = None
    quant_method: str = "fp8"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "activation_scheme": self.activation_scheme,
            "ignored_layers": self.ignored_layers,
            "kv_cache_scheme": self.kv_cache_scheme,
            "quant_method": self.quant_method
        }


@dataclass
class AwqConfig:
    quant_method: str = field(default="awq")
    zero_point: bool = field(default=True)
    group_size: Optional[int] = None
    bit: int = field(default=4)
    version: str = field(default="gemm")
    modules_to_not_convert: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bits": self.bit,
            "group_size": self.group_size,
            "modules_to_not_convert": self.modules_to_not_convert,
            "quant_method": self.quant_method,
            "version": self.version,
            "zero_point": self.zero_point
        }


def parse_quant_config(quant_config: Config) -> Optional[Dict[str, Any]]:
    if quant_config.layer_type_quant_config is not None and len(quant_config.layer_type_quant_config) > 0:
        return quant_config.to_dict()

    if quant_config.layer_quant_config is not None and len(quant_config.layer_quant_config) > 0:
        return quant_config.to_dict()

    if quant_config.pre_quant_opt_config is not None:
        return quant_config.to_dict()

    if quant_config.global_quant_config is None:
        return None

    weight_config = quant_config.global_quant_config.weight
    bias_config = quant_config.global_quant_config.bias
    input_config = quant_config.global_quant_config.input_tensors
    output_config = quant_config.global_quant_config.output_tensors

    if weight_config is None:
        if bias_config is None and input_config is None and output_config is None:
            return None
        else:
            return quant_config.to_dict()

    if weight_config.dtype == Dtype.fp8_e4m3 and weight_config.qscheme == QSchemeType.per_tensor:
        if input_config is None and output_config is None:
            activation_scheme = None
            kv_cache_scheme = None
        elif (input_config is not None and input_config.dtype == Dtype.fp8_e4m3
              and input_config.qscheme == QSchemeType.per_tensor and output_config is not None
              and output_config.dtype == Dtype.fp8_e4m3 and output_config.qscheme == QSchemeType.per_tensor):
            if input_config.is_dynamic is False:
                activation_scheme = "static"
                kv_cache_scheme = "static"
            else:
                activation_scheme = "dynamic"
                kv_cache_scheme = "dynamic"
        else:
            return quant_config.to_dict()

        if bias_config is None or (bias_config.dtype == Dtype.fp8_e4m3
                                   and bias_config.qscheme == QSchemeType.per_tensor):
            ignored_layers = quant_config.exclude
            return FP8Config(activation_scheme=activation_scheme,
                             kv_cache_scheme=kv_cache_scheme,
                             ignored_layers=ignored_layers).to_dict()
        else:
            return quant_config.to_dict()
    elif quant_config.algo_config is not None and quant_config.algo_config.name.lower() == "awq":
        if weight_config.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8, Dtype.uint8
                                   ] and weight_config.qscheme == QSchemeType.per_group:
            if input_config is None and output_config is None and bias_config is None:
                if weight_config.dtype in [Dtype.int4, Dtype.uint4]:
                    bit = 4
                else:
                    bit = 8
                if weight_config.symmetric is True:
                    zero_point = False
                else:
                    zero_point = True
                return AwqConfig(quant_method="awq",
                                 zero_point=zero_point,
                                 group_size=weight_config.group_size,
                                 bit=bit,
                                 modules_to_not_convert=quant_config.exclude).to_dict()
            else:
                return quant_config.to_dict()
        else:
            return quant_config.to_dict()

    return quant_config.to_dict()
