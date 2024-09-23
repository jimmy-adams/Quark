#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations
from typing import Dict, Any, List, Optional, Type
from dataclasses import dataclass, field, replace
from quark.torch.quantization.config.config import Config
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.quantization.utils import deep_compare
import torch.nn as nn
import fnmatch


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
    bits: int = field(default=4)
    version: str = field(default="gemm")
    modules_to_not_convert: Optional[List[str]] = None
    pack_method: str = field(default="reorder")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bits": self.bits,
            "group_size": self.group_size,
            "modules_to_not_convert": self.modules_to_not_convert,
            "quant_method": self.quant_method,
            "version": self.version,
            "zero_point": self.zero_point,
            "pack_method": self.pack_method,
        }


def get_quant_config(
    quant_config: Dict[Any, Any], layer_type: Type[nn.Module], layer_name: str
) -> tuple[bool, Optional[Dict[Any, Any]], Optional[Dict[Any, Any]], Optional[Dict[Any, Any]], Optional[Dict[Any,
                                                                                                             Any]]]:

    if quant_config["quant_method"] == "fp8":
        if quant_config["ignored_layers"] is not None:
            for ignored_layer in quant_config["ignored_layers"]:
                if fnmatch.fnmatch(layer_name, ignored_layer):
                    return False, None, None, None, None

        weight_dic = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "dynamic": False}
        inp_dic = None
        out_dic = None
        if quant_config["activation_scheme"] == "dynamic":
            inp_dic = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "dynamic": True}
            out_dic = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "dynamic": True}
        elif quant_config["activation_scheme"] == "static":
            inp_dic = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "dynamic": False}
            out_dic = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "dynamic": False}

        return True, weight_dic, None, inp_dic, out_dic

    elif quant_config["quant_method"] == "awq":
        if quant_config["modules_to_not_convert"] is not None:
            for modules_to_not_convert in quant_config["modules_to_not_convert"]:
                if fnmatch.fnmatch(layer_name, modules_to_not_convert):
                    return False, None, None, None, None

        weight_dict: Dict[str, Any] = {}
        weight_dict["qscheme"] = "per_group"
        weight_dict["axis"] = 1
        weight_dict["group_size"] = quant_config["group_size"]
        weight_dict["round_method"] = None
        weight_dict["scale_type"] = "float"

        if quant_config["bits"] == 8:
            if not quant_config["zero_point"]:
                weight_dict["dtype"] = "int8"
                weight_dict["symmetric"] = True
            else:
                weight_dict["dtype"] = "uint8"
                weight_dict["symmetric"] = False
        else:
            if not quant_config["zero_point"]:
                weight_dict["dtype"] = "int4"
                weight_dict["symmetric"] = True
            else:
                weight_dict["dtype"] = "uint4"
                weight_dict["symmetric"] = False
        return True, weight_dict, None, None, None

    else:
        if "exclude" in quant_config and quant_config["exclude"] is not None:
            for exclude_layer in quant_config["exclude"]:
                if fnmatch.fnmatch(layer_name, exclude_layer):
                    return False, None, None, None, None

        if "layer_quant_config" in quant_config and quant_config["layer_quant_config"] is not None:
            if layer_name in quant_config["layer_quant_config"]:
                tmp_config = quant_config["layer_quant_config"][layer_name]

        if "layer_type_quant_config" in quant_config and quant_config['layer_type_quant_config'] is not None:
            if layer_type.__name__ in quant_config["layer_type_quant_config"]:
                tmp_config = quant_config["layer_type_quant_config"][layer_type.__name__]

        tmp_config = quant_config["global_quant_config"]
        return True, tmp_config["weight"], tmp_config["bias"], tmp_config["input_tensors"], tmp_config["output_tensors"]


class QuantConfigParser:

    def __init__(self, quant_config: Config, json_config: JsonExporterConfig) -> None:
        self._pack_method = json_config.pack_method
        self._config = replace(quant_config, pack_method=self._pack_method)
        self._kv_cache_group = json_config.kv_cache_group
        self._fp8_kv_cache_scheme = None
        self._custom_mode: Optional[str] = None
        self._output_quant: bool = False

    @property
    def custom_mode(self) -> Optional[str]:
        return self._custom_mode

    @property
    def output_quant(self) -> bool:
        return self._output_quant

    @property
    def kv_cache_group(self) -> Optional[List[str]]:
        return self._kv_cache_group

    def fp8_kv_cache_check(self, layer_quant_config: Dict[str, Any]) -> None:
        if self.kv_cache_group is None or len(self.kv_cache_group) == 0:
            self._fp8_kv_cache_scheme = None
            return

        layer_names = list(layer_quant_config.keys())
        if set(self.kv_cache_group) != set(layer_names):
            self._fp8_kv_cache_scheme = None
            return

        quant_configs = [layer_quant_config[name] for name in layer_names]
        if not all(deep_compare(quant_config, quant_configs[0]) for quant_config in quant_configs):
            self._fp8_kv_cache_scheme = None
            return

        weight_config = quant_configs[0].weight
        if weight_config is None or weight_config.dtype != Dtype.fp8_e4m3 or weight_config.qscheme != QSchemeType.per_tensor:
            self._fp8_kv_cache_scheme = None
            return

        input_config = quant_configs[0].input_tensors
        if input_config is not None and (input_config.dtype != Dtype.fp8_e4m3
                                         or input_config.qscheme != QSchemeType.per_tensor):
            self._fp8_kv_cache_scheme = None
            return

        output_config = quant_configs[0].output_tensors
        if output_config is None or (output_config.dtype != Dtype.fp8_e4m3
                                     or output_config.qscheme != QSchemeType.per_tensor):
            self._fp8_kv_cache_scheme = None
            return
        self._fp8_kv_cache_scheme = "dynamic" if output_config.is_dynamic is True else "static"  # type: ignore

    def parse(self) -> Optional[Dict[str, Any]]:
        if self._config.layer_type_quant_config is not None and len(self._config.layer_type_quant_config) > 0:
            return self._config.to_dict()

        if self._config.layer_quant_config is not None and len(self._config.layer_quant_config) > 0:
            self.fp8_kv_cache_check(self._config.layer_quant_config)
            if self._fp8_kv_cache_scheme is None:
                return self._config.to_dict()

        # if self._config.pre_quant_opt_config is not None and len(self._config.pre_quant_opt_config) > 0:
        #     return self._config.to_dict()

        if self._config.global_quant_config is None:
            return None

        weight_config = self._config.global_quant_config.weight
        bias_config = self._config.global_quant_config.bias
        input_config = self._config.global_quant_config.input_tensors
        output_config = self._config.global_quant_config.output_tensors
        if output_config is not None:
            self._output_quant = True

        if weight_config is None:
            if bias_config is None and input_config is None and output_config is None:
                return None
            else:
                return self._config.to_dict()

        if weight_config.dtype == Dtype.fp8_e4m3 and weight_config.qscheme == QSchemeType.per_tensor:
            if input_config is None:
                activation_scheme = None
            elif (input_config.dtype == Dtype.fp8_e4m3 and input_config.qscheme == QSchemeType.per_tensor):
                if output_config is None or (output_config.dtype == Dtype.fp8_e4m3
                                             and output_config.qscheme == QSchemeType.per_tensor):
                    activation_scheme = "dynamic" if input_config.is_dynamic is True else "static"
                else:
                    return self._config.to_dict()
            else:
                return self._config.to_dict()

            if bias_config is None or (bias_config.dtype == Dtype.fp8_e4m3
                                       and bias_config.qscheme == QSchemeType.per_tensor):
                ignored_layers = self._config.exclude
                self._custom_mode = "fp8"
                return FP8Config(activation_scheme=activation_scheme,
                                 kv_cache_scheme=self._fp8_kv_cache_scheme,
                                 ignored_layers=ignored_layers).to_dict()
            else:
                return self._config.to_dict()
        elif self._config.algo_config is not None and self._config.algo_config.name.lower() == "awq":
            if weight_config.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8, Dtype.uint8
                                       ] and weight_config.qscheme == QSchemeType.per_group:
                if input_config is None and output_config is None and bias_config is None:
                    if weight_config.dtype in [Dtype.int4, Dtype.uint4]:
                        bits = 4
                    else:
                        bits = 8
                    if weight_config.symmetric is True:
                        zero_point = False
                    else:
                        zero_point = True
                    self._custom_mode = "awq"
                    return AwqConfig(quant_method="awq",
                                     zero_point=zero_point,
                                     group_size=weight_config.group_size,
                                     bits=bits,
                                     modules_to_not_convert=self._config.exclude,
                                     pack_method=self._pack_method).to_dict()
                else:
                    return self._config.to_dict()
            else:
                return self._config.to_dict()

        return self._config.to_dict()
