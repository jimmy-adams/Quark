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
import fnmatch
import torch
from typing import Dict
from dataclasses import fields
from quark.torch.quantization.config.config import Config, QuantizationConfig
from quark.torch.quantization.config.config_verification import init_quantization_config, verify_quantization_spec
from quark.torch.quantization.transformation.model_transformation import set_op_by_name
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.tensor_quantize import FakeQuantize


class AMDTorchQuantizer:
    """
    The api for LLM quantization
    """

    def __init__(self, config: Config, **kwargs) -> None:
        self.config = config
        self.is_all_dynamic = None
        self.is_weight_only = None
        self.init_config()

    def quantize_model(self, model, dataloader=None):

        # step1[optional]: pre quant optimization

        # step2: prepare quantizable model, in-place replace linear or other types which need quantization
        # setup  quant config per layer
        named_modules = dict(model.named_modules(remove_duplicate=False))
        module_configs: Dict[str, QuantizationConfig] = {}
        for name, module in named_modules.items():
            if isinstance(module, torch.nn.Linear):
                excluded = False
                for name_pattern in self.config.exclude:
                    if fnmatch.fnmatch(name, name_pattern):
                        excluded = True
                        break
                if excluded:
                    continue

                reset = False
                for name_pattern, quant_config in self.config.layer_quant_config.items(
                ):
                    if fnmatch.fnmatch(name, name_pattern):
                        module_configs[name] = quant_config
                        reset = True
                        break

                if not reset:
                    module_configs[name] = self.config.global_quant_config
        # Inplace replace
        for name, module in named_modules.items():
            if name in module_configs:
                qlinear_module = QuantLinear.from_float(
                    module, module_configs[name])
                set_op_by_name(model, name, qlinear_module)

        # step3[optional]: apply advanced quant algo such as gptq/awq ...
        # if self.config.algo_config is not None:
        #     self.apply_advanced_quant_algo(model, dataloader)

        # step4[optional]: do calibration, weight-only(wo) don't need calibration
        # just calib, turn off quantize
        if self.is_all_dynamic is True:
            print("\n[Quark] Dynamic quantization, so there is no calibration")
        else:
            print("\n[Quark] Calibration start.")
            for module in model.modules():
                if isinstance(module, FakeQuantize):
                    module.disable_fake_quant()

            for idx, data in enumerate(dataloader):
                print(f"calibration iter: {idx}")
                model(data)
            print("\n[Quark] Calibration end.")

        # step5[optional]: do evaluation, turn on quantize
        for module in model.modules():
            if isinstance(module, FakeQuantize):
                module.enable_fake_quant()
        return model

    def init_config(self):
        config = self.config
        verify_quantization_spec(config)

        self.is_all_dynamic = True
        self.is_weight_only = True
        for field in fields(Config):
            if field.name in ["global_quant_config"]:
                quantization_config = getattr(config, field.name)
                is_dynamic, is_weight_only = init_quantization_config(
                    quantization_config)
                if is_weight_only is False:
                    self.is_weight_only = is_weight_only
                if is_dynamic is False:
                    self.is_all_dynamic = False
            elif field.name in [
                    "layer_type_quant_config", "layer_quant_config"
            ]:
                quantization_config_list = getattr(config, field.name)
                for quantization_config in quantization_config_list.values():
                    is_dynamic, is_weight_only = init_quantization_config(
                        quantization_config)
                    if is_weight_only is False:
                        self.is_weight_only = is_weight_only
                    if is_dynamic is False:
                        self.is_all_dynamic is False

    def apply_advanced_quant_algo(self):
        pass
