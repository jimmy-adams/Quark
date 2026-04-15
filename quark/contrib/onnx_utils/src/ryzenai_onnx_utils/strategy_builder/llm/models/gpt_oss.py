# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

from .. import LlmMode, LlmModel, LlmModelBase
from . import register_model


@register_model
class GptOss(LlmModelBase):
    model_type = LlmModel.GPT_OSS
    default_jit_enabled = False

    def _override_eager_attributes(self) -> None:
        # run lm head on CPU since it was profiled to be faster
        self._set_attribute("skip_lm_head", "True")
        # based on profiling CPU is faster for small N - router linear layers
        self._set_attribute("skip_small_n", 128)

        # need long context flow to support GQA with head sink input
        self.genai_config.set_option("hybrid_opt_chunk_context", "1")
        # during NPU eager token phase use custom CPU MHA
        self.genai_config.set_option("hybrid_opt_chunk_context_threshold", "0")
        # add these so users can control dynamic loading of experts in QMoE
        self.genai_config.set_option("hybrid_opt_qmoe_dynamic_experts", "0")
        self.genai_config.set_option("hybrid_opt_qmoe_num_dynamic_layers", "0")

    def _override_eager_operators(self, operators: set[str]) -> set[str]:
        assert self.llm_mode == LlmMode.NPU_EAGER, "gpt-oss model only supports npu_eager mode"
        # qmoe is excluded by default, add it back
        self._add_operator("qmoe", operators)
        # always enable embeddings, independent of memory priority
        self._add_operator("embeddings", operators)
        # disable first SLRN offload as no txns present
        self._remove_operator("slrn", operators)
        return operators

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path
