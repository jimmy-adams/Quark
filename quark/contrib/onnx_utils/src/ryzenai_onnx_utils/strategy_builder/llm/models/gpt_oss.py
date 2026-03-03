# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

from .. import LlmMode, LlmModel, LlmModelBase
from . import register_model


@register_model
class GptOss(LlmModelBase):
    model_type = LlmModel.GPT_OSS
    default_jit_enabled = False

    def _override_eager_attributes(self) -> None:
        self._set_attribute("skip_lm_head", "True")
        self._set_attribute("skip_small_n", 128)

    def _override_eager_operators(self, operators: set[str]) -> set[str]:
        assert self.llm_mode == LlmMode.NPU_EAGER, "gpt-oss model only supports npu_eager mode"
        # qmoe is excluded by default, add it back
        operators.add("qmoe")
        # always enable embeddings, indepenednt of memory priority
        operators.add("embeddings")
        # disable first SLRN offload as no txns present
        operators.discard("slrn")

        return operators

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path
