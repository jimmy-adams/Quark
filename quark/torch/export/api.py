#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Export API for PyTorch."""

import json
import tempfile
from pathlib import Path
from typing import Union, List, Dict, Tuple, Optional
import dataclasses

import torch
import torch.nn as nn
from safetensors.torch import save_file
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.export.json_export.builder.llm_model_info_builder import create_llm_model_builder
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.export.json_export.utils.utils import split_model_info
from quark.torch.export.json_export.converter.ammo_converter import AmmoConverter
from quark.torch.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


class AMDTorchExporter:
    """
    The api for LLM quantized model exporting
    """

    def __init__(self, export_dir: Union[Path, str] = tempfile.gettempdir()):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def export_model_info(self,
                          model: nn.Module,
                          model_type: str,
                          model_dtype: torch.dtype = torch.float16,
                          export_type: str = "native") -> None:
        params_dict: Dict[str, torch.Tensor] = {}
        if export_type == "native":
            builder = NativeModelInfoBuilder(model=model, model_type=model_type, model_dtype=model_dtype)
            info = builder.build_model_info(params_dict)

        elif export_type == "vllm-adopt":
            llm_builder = create_llm_model_builder(model=model, model_type=model_type, model_dtype=model_dtype)
            model_info = llm_builder.build_model_info()

            info = dataclasses.asdict(model_info)
            split_model_info(info, params_dict)
            converter = AmmoConverter(info, params_dict)
            info = converter.convert()
        else:
            raise ValueError("Only support native and vllm-adopt export type currently")

        json_path = self.export_dir / f"{model_type}.json"
        with open(json_path, "w") as f:
            json.dump(info, f, indent=4)

        # handle tensors shared
        data_ptr_list: List[str] = []
        for key, value in params_dict.items():
            if str(value.data_ptr()) in data_ptr_list:
                params_dict[key] = value.clone()
            else:
                data_ptr_list.append(str(value.data_ptr()))

        params_path = self.export_dir / f"{model_type}.safetensors"
        save_file(params_dict, params_path)

        logger.info("Quantized model exported to {} successfully.".format(self.export_dir))

    def export_onnx_model(
            self,
            model: nn.Module,
            input_args: Union[torch.Tensor, Tuple[float]],
            input_names: List[str] = [],
            output_names: List[str] = [],
            verbose: bool = False,
            opset_version: Optional[str] = None,
            do_constant_folding: bool = True,
            operator_export_type: torch.onnx.OperatorExportTypes = torch.onnx.OperatorExportTypes.ONNX) -> None:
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
