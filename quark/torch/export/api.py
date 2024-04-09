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
"""Quark Export API for PyTorch."""

import json
import tempfile
from pathlib import Path
from typing import Union, List

import torch
import torch.nn as nn
from safetensors.torch import save_file
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.export.npz_export.config_converter import ConfigConverter
from quark.torch.export.npz_export.config_utils import ModelConfigUtils
from quark.torch.export.npz_export.tensorrt_llm_converter import TensorRTLLMConverter


class AMDTorchExporter:
    """
    The api for LLM quantized model exporting
    """

    def __init__(self, export_dir: Union[Path, str] = tempfile.gettempdir()):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def export_model_config(self,
                            model: nn.Module,
                            decoder_type: str,
                            dtype: torch.dtype = torch.float16,
                            inference_tensor_parallel: int = 0,
                            export_tensorrt_llm_config: bool = False):
        """Exports json and safetensors files and save to the export_dir."""
        converter = ConfigConverter(model=model, decoder_type=decoder_type, dtype=dtype)
        converter.convert()
        model_config = converter.model_config
        weights = {}
        model_config_dict = ModelConfigUtils.model_config_to_dict(model_config)
        # We split the weights from model_config and save them separately as two files.
        ModelConfigUtils.split_config_and_weights(model_config_dict, weights)

        rank = model_config.rank
        if rank == 0:
            # We only export the json once across ranks as all jsons should be the same except for the rank.
            if export_tensorrt_llm_config:
                TrtLlmConverter = TensorRTLLMConverter(model_config)
                tensorrt_llm_config = TrtLlmConverter.convert(model_config)
                with open(self.export_dir / "config.json", "w") as f:
                    json.dump(tensorrt_llm_config, f, indent=4)
            else:
                json_path = self.export_dir / f"{decoder_type}_tp{inference_tensor_parallel}.json"
                with open(json_path, "w") as f:
                    json.dump(model_config_dict, f, indent=4)

        weights_path = self.export_dir / f"rank{rank}.safetensors"
        save_file(weights, weights_path)

        print("\n[Quark] Quantized model exported to {} successfully.".format(self.export_dir))

    def export_onnx_model(self,
                          model: nn.Module,
                          input_args: Union[torch.Tensor, tuple],
                          input_names: List[str] = [],
                          output_names: List[str] = [],
                          verbose: bool = False,
                          opset_version: str = None,
                          do_constant_folding: bool = True,
                          operator_export_type=torch.onnx.OperatorExportTypes.ONNX):
        # need turn on quantize when export onnx model
        for module in model.modules():
            if isinstance(module, FakeQuantize):
                module.disable_observer()
                module.enable_fake_quant()
        onnx_path = str(self.export_dir / "quark_model.onnx")
        torch.onnx.export(model.eval(),
                          input_args,
                          onnx_path,
                          verbose=verbose,
                          input_names=input_names,
                          output_names=output_names,
                          opset_version=opset_version,
                          do_constant_folding=do_constant_folding,
                          operator_export_type=operator_export_type)
