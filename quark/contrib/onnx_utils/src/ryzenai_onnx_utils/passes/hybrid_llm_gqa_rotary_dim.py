# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
The ORT CPU version of GQA does not support an attribute called
"rotary_embedding_dim" so remove it. It is added when rotary embedding is fused
into GQA before it's converted to GQO. In the case where we're not replacing GQA
with GQO, we need to remove this attribute.
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    ryzenai_onnx_utils.matcher.delete_attribute(subgraph[0], "rotary_embedding_dim")

    def risky_input(input_name: str) -> bool:
        return input_name and not ryzenai_onnx_utils.matcher.is_initializer_or_const(input_name, extractor)

    do_rotary = ryzenai_onnx_utils.matcher.get_attribute(subgraph[0], "do_rotary", 0)
    if do_rotary and any(risky_input(x) for x in (subgraph[0].input[7], subgraph[0].input[8])):
        # CPU GQA with RoPE fused requires that the first dim of sin/cos cache > total_seq_len.
        # For models like Qwen2.5 VL Quant, the sin/cos cache is sized [seq_len, head_size] and
        # to run on CPU, the RoPE needs to remain unfused into GQA. In our custom ops, we handle
        # this case; it's only an issue is GQA remains in its original domain in the final graph.
        warn_msg = (
            f"At least one sin/cos input to GQA {subgraph[0].name} is not an "
            "initializer or constant with do_rotary set. This operator may not "
            "run if the sin/cos cache isn't larger than the total_seq_len."
        )
        _logger.warning(warn_msg)
    return subgraph, [], None


PATTERN = [
    "GroupQueryAttention([?,?,?,?,?,?,?,?,?], [?,?,?])",
]
REPLACEMENT = replacement
