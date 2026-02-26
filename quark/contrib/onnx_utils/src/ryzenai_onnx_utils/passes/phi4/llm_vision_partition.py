# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

import logging

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

_logger = logging.getLogger(__name__)


@global_pass
def run_manual_passes_for_scan_body(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    passes = [
        # Add
        "normalize_binary_ops",
        "hybrid_llm_to_dd.add",
        # fast gelu to VBiasGelu
        "gemma3_vision.bias_gelu",
        # SkipLayerNormalization to VSkipLayerNormalization
        "gemma3_vision.skip_layer_norm",
        # matmulnbits to LLMVisionMatMulNBits
        "normalize_matmulnbits",
        "hybrid_llm_to_dd.matmulnbits",
        # Attention to LLMVisionAttention
        "phi4.attention_to_llmvision_attention",
    ]

    _logger.info("Starting passes...")
    if extractor.model.graph.name == "DPU_Subgraph":
        _, total_replaced_num = ryzenai_onnx_utils.partitioner.partition(extractor, passes, params, {})
        if total_replaced_num < 0:
            _logger.info("  Finished pass")
        else:
            _logger.info(f"  Replaced {total_replaced_num} nodes")


PATTERN: PatternType = []
REPLACEMENT = run_manual_passes_for_scan_body
