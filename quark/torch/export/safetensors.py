#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from typing import List, Optional, Dict, Any, Union, TYPE_CHECKING
import torch
import json
from torch import nn
from quark.shares.utils.log import ScreenLogger
from quark.shares.utils.import_utils import is_transformers_available, is_accelerate_available, is_safetensors_available

if TYPE_CHECKING and is_transformers_available():
    from transformers import PreTrainedModel, PreTrainedTokenizer

if is_accelerate_available():
    from accelerate.utils.modeling import find_tied_parameters

if is_safetensors_available():
    from safetensors.torch import load_file

SAFE_WEIGHTS_NAME = "model.safetensors"
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
logger = ScreenLogger(__name__)


def export_hf_model(model: "PreTrainedModel",
                    export_dir: Union[str, Path],
                    tokenizer: Optional["PreTrainedTokenizer"] = None) -> None:
    '''
    This function is used to export models in Hugging Face safetensors format.
    '''

    logger.info("Start exporting huggingface_format quantized model ...")

    # Save model to safetensors.
    model.save_pretrained(export_dir)

    # Optionally, save the tokenizer from the original model.
    if tokenizer is not None:
        tokenizer.save_pretrained(export_dir)

    logger.info(f"hf_format quantized model exported to {export_dir} successfully.")


def import_hf_model(
        model_importer: "ModelImporter",  # type: ignore [name-defined]
        model: nn.Module,
        model_info_dir: str) -> nn.Module:
    '''
    Load the model file, perform preprocessing and post-processing, load weights into the model.
    '''
    if not is_safetensors_available():
        raise ImportError(
            "The function `import_hf_model` requires the package `safetensors` to be installed, but it was not found. Please install `safetensors`."
        )
    model_state_dict = _load_weights_from_safetensors(model_info_dir)

    model_config = model_importer.get_model_config()
    model = model_importer._build_model(model, model_config, model_state_dict)

    if is_accelerate_available():
        _untie_parameters(model, model_state_dict)

    model.load_state_dict(model_state_dict)

    logger.info("hf_format quantized model imported successfully.")
    return model  # type: ignore [no-any-return]


def _load_weights_from_safetensors(model_info_dir: str) -> Dict[str, torch.Tensor]:
    '''
    Load the state dict from safetensor file with safetensors.torch.load_file, possibly from multiple safetensors files in case of sharded model.
    '''
    model_state_dict: Dict[str, torch.Tensor] = {}
    safetensors_dir = Path(model_info_dir)
    safetensors_path = safetensors_dir / SAFE_WEIGHTS_NAME
    safetensors_index_path = safetensors_dir / SAFE_WEIGHTS_INDEX_NAME
    if safetensors_path.exists():
        # In this case, the weights are in a single `model.safetensors` file.
        model_state_dict = load_file(str(safetensors_path))
    elif safetensors_index_path.exists():
        # In this case, the weights are split in several `.safetensors` files.
        with open(str(safetensors_index_path), "r") as file:
            safetensors_indices = json.load(file)
        safetensors_files = [value for _, value in safetensors_indices["weight_map"].items()]
        safetensors_files = list(set(safetensors_files))
        for filename in safetensors_files:
            filepath = safetensors_dir / filename
            model_state_dict.update(load_file(str(filepath)))
    else:
        raise FileNotFoundError(
            f"Neither {str(safetensors_path)} nor {str(safetensors_index_path)} were found. Please check that the model path specified {str(safetensors_dir)} is correct."
        )
    return model_state_dict


def _untie_parameters(model: nn.Module, model_state_dict: Dict[str, Any]) -> None:
    '''
    Some parameters share weights, such as embedding and lm_head, and when exporting with `PretrainedModel.save_pretrained`
    only one of them will be exported, so need to copy the parameters.
    '''
    # TODO: Only embedding for now, need to solve other cases, such as encoder-decoder tied
    tied_param_groups = find_tied_parameters(model)
    if len(tied_param_groups) > 0:
        if len(tied_param_groups) > 1 or "lm_head.weight" not in tied_param_groups[0]:
            raise ValueError(
                f"Your have tied_param_groups: {tied_param_groups}, temporarily does not support the case where tied_param is not 'lm_head and embedding'"
            )
        missing_key: List[str] = []
        tied_param_value: Optional[torch.Tensor] = None
        for tied_param_name in tied_param_groups[0]:
            if tied_param_name in model_state_dict.keys():
                tied_param_value = model_state_dict[tied_param_name]
            else:
                missing_key.append(tied_param_name)
        if tied_param_value is not None:
            for tied_param_key in missing_key:
                model_state_dict[tied_param_key] = tied_param_value
        else:
            raise ValueError("Cannot assign a value to tied_params because tied_param_value is None")
