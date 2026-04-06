# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import re
from pathlib import Path

from .. import LlmModel, LlmModelBase
from . import register_model


@register_model
class Gemma2(LlmModelBase):
    model_type = LlmModel.GEMMA2

    def _override_token_fusion_attributes(self):
        # this model has MatMulNBits (lm_head) -> Div -> Tanh -> Mul -> logits
        # so exclude it from DD fusion. Other muls get absorbed into flatmlp
        self._set_attribute("dd_fuse_mul", False)

    def _override_prefill_fusion_attributes(self):
        self._set_attribute("dd_fuse_mul", False)
        # prefill fusion xclbin has pdi=1 with Gelu since gemma has gelu flatmlp
        self._set_attribute("pdi_id", 1)

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return re.findall(r"gemma[-_]?2", input_path)


@register_model
class Gemma3_4B_Text(LlmModelBase):
    model_type = LlmModel.GEMMA3_4B_TEXT

    def _override_eager_attributes(self) -> None:
        self.genai_config.set_option("hybrid_dbg_use_flash_mha", "1")

    def _override_token_fusion_attributes(self):
        self._set_attribute("pdi_id", 1)

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return "gemma-3-4b" in input_path and Path(input_path).stem.endswith("gemma-3-text")
