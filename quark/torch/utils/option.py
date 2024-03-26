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
from __future__ import annotations
import os
from enum import Enum, unique
from typing import Callable, Any, Dict, Union, Type, Optional
from quark.torch.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


@unique
class EnvVars(Enum):
    QUARK_DUMP_GRAPH = (
        "QUARK_DUMP_GRAPH",
        "used to dump captured graph, prepared graph and quantized graph",
        bool, lambda x: isinstance(x, bool))

    QUARK_DUMP_QUANT_RES = ("QUARK_DUMP_QUANT_RES",
                            "used to dump res of quantized tensor", bool,
                            lambda x: isinstance(x, bool))

    QUARK_NO_QUANT = ("QUARK_NO_QUANT", "disable quantization", bool,
                      lambda x: isinstance(x, bool))

    def __init__(self, var_name: str, var_description: str,
                 var_type: Union[Type[bool], Type[int], Type[str]],
                 validation_func: Callable[..., Any]) -> None:
        self.var_name = var_name
        self.var_type = var_type
        self.validation_func = validation_func
        self.var_description = var_description

    def validate(self, value: Union[int, bool, str]) -> None:
        if not self.validation_func(value):
            raise ValueError(f"Invalid value for {self.var_name}: {value}")


class OptionMgr:
    _instance: Optional[OptionMgr] = None
    ENV_PREFIX = "QUARK"
    _initialized: bool

    def __new__(cls) -> OptionMgr:
        if cls._instance is None:
            cls._instance = super(OptionMgr, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return

        self.options: Dict[str, Union[int, str, bool]] = {}
        self._initialize_options()

        self._initialized = True

    def _initialize_options(self) -> None:
        for key, value in os.environ.items():
            if key.startswith(self.ENV_PREFIX):
                if key not in (var.var_name for var in EnvVars):
                    logger.warning(
                        f"Unsupported Optional env variable: {key}\n Supported options: {[var.var_name for var in EnvVars]}"
                    )
                else:
                    var = [var for var in EnvVars if var.var_name == key][0]
                    self.set_option(var, value)

    def set_option(self, var: EnvVars, value: Union[int, bool, str]) -> None:
        converted_value: Union[int, bool, str]
        try:
            if var.var_type == bool:
                converted_value = str(value).lower() in {"true", "1"}
            elif var.var_type == int:
                converted_value = int(value)
            elif var.var_type == str:
                converted_value = str(value)
            else:
                raise ValueError(f"Unsupported type for {var.var_name}")

            var.validate(converted_value)
            self.options[var.var_name] = converted_value
        except (ValueError, TypeError) as e:
            logger.warning(f"Failed to set {var.var_name}: {e}")

    def get_option(self, var: EnvVars) -> Optional[Union[int, bool, str]]:
        return self.options.get(var.name, None)
