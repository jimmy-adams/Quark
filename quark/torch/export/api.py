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

import json
import tempfile
import traceback
from pathlib import Path
from typing import Union, List

import torch
import torch.nn as nn
from safetensors.torch import save_file
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.export.npz_export.distribute import get_rank
from quark.torch.export.npz_export.model_config_export import torch_to_model_config
from quark.torch.export.npz_export.model_config_utils import model_config_to_dict, split_config_and_weights
from quark.torch.export.npz_export.vllm_utils import convert_to_vllm_config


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
                            inference_gpus: int = 0,
                            inference_tensor_parallel: int = 0,
                            inference_pipeline_parallel: int = 1,
                            export_vllm_config: bool = False):
        """Exports the torch model to model_config and save to the export_dir.

        Args:
            model: the torch model.
            decoder_type: the type of the decoder, e.g. gpt2, gptj, llama or gptnext.
            dtype: the target weights data type for the export.
            inference_gpus (deprecate soon): same as inference_tensor_parallel.
            inference_tensor_parallel: The target inference time tensor parallel.
                We will merge or split the calibration tensor parallelism to inference.
                Default is 0, meaning using the calibration without manual config merge or split.
            inference_pipeline_parallel: The target inference time pipeline parallel.
            export_vllm_config: Whether or not to export vLLM checkpoint config file
                and postprocess weights to fully match the requirements of vLLM checkpoint.
                If so, the exported checkpoint can be directly used to build vLLM engines.

        We will save the model_config as two files:

            * ``.json``: The nested dict without the weights.
            * ``.safetensors``: The file for the list of weights as safetensors. Unique for each rank.
        """
        # Argument backward compatbility.
        if inference_tensor_parallel == 0 and inference_gpus > 0:
            print(
                "Warning: inference_gpus is going to be deprecated soon. Please use"
                " inference_tensor_parallel instead.")
            inference_tensor_parallel = inference_gpus

        if inference_pipeline_parallel > 1:
            assert export_vllm_config, (
                "Inference time pipeline parallel is only supported with export_vllm_config on"
            )

        try:
            for model_config in torch_to_model_config(
                    model=model,
                    decoder_type=decoder_type,
                    dtype=dtype,
                    inference_tensor_parallel=inference_tensor_parallel,
                    inference_pipeline_parallel=inference_pipeline_parallel):
                weights = {}
                model_config_dict = model_config_to_dict(model_config)
                # We split the weights from model_config and save them separately as two files.
                split_config_and_weights(model_config_dict, weights)

                rank = model_config.rank
                if rank == 0:
                    # We only export the json once across ranks as all jsons should be the same except for the rank.
                    if export_vllm_config:
                        vllm_config = convert_to_vllm_config(model_config)
                        with open(self.export_dir / "config.json", "w") as f:
                            json.dump(vllm_config, f, indent=4)
                    else:
                        json_path = self.export_dir / f"{decoder_type}_tp{inference_tensor_parallel}.json"
                        with open(json_path, "w") as f:
                            json.dump(model_config_dict, f, indent=4)

                if export_vllm_config:
                    weights_path = self.export_dir / f"rank{rank}.safetensors"
                    save_file(weights, weights_path)
                else:
                    weights_path = self.export_dir / f"rank{rank}.safetensors"
                    save_file(weights, weights_path)
            print("\n[Quark] Quantized model exported to {} successfully.".
                  format(self.export_dir))

        except Exception as e:
            fallback_model_path = self.export_dir / f"quark_model.{get_rank()}.pth"
            torch.save(model.state_dict(), fallback_model_path)
            print(
                "Cannot export model to the model_config. The QUARK optimized model state_dict"
                f" (including the quantization factors) is saved to {fallback_model_path} using"
                " torch.save for further inspection.")
            print(f"Detailed export error: {e}")
            traceback.print_exc()

    def export_onnx_model(
            self,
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
        onnx_path = str(self.export_dir / f"quark_model.onnx")  # noqa: F541
        torch.onnx.export(model.eval(),
                          input_args,
                          onnx_path,
                          verbose=verbose,
                          input_names=input_names,
                          output_names=output_names,
                          opset_version=opset_version,
                          do_constant_folding=do_constant_folding,
                          operator_export_type=operator_export_type)
