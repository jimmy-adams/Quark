# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass lets you save the model in between other passes for debug purposes.
"""

import copy

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass


def replace_name(name: str, key: str, placeholder: str, default: str, attributes: dict[str, str]) -> str:
    if key in attributes:
        return name.replace(placeholder, str(attributes[key]))
    return name.replace(placeholder, default)


@global_pass
def save_model(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    name = "debug_MODEL_INDEX_LABEL"
    if "local_name" in params.attributes:
        name = params.attributes["local_name"]
    else:
        name = replace_name(name, "local_prefix", "MODEL", "model", params.attributes)
        name = replace_name(name, "local_label", "LABEL", str("_".join(pass_id.split("_")[:-1])), params.attributes)
        name = replace_name(name, "local_index", "INDEX", str(pass_id.split("_")[-1]), params.attributes)

    ryzenai_onnx_utils.matcher.save_model_without_external_data(
        copy.deepcopy(extractor.model), params.output_path.parent / f"{name}.onnx"
    )


PATTERN = []
REPLACEMENT = save_model
