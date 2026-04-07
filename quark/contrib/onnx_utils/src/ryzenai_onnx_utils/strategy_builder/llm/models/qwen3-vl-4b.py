# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

from .. import LlmModel, LlmModelBase
from . import register_model


@register_model
class Qwen3_VL_4B(LlmModelBase):
    model_type = LlmModel.QWEN3_VL_4B

    def _override_eager_attributes(self) -> None:
        self._set_attribute("skip_lm_head", False)
        if self.args.lora:
            self._set_attribute("skip_empty_matmulnbits_bias", True)

    def _override_token_fusion_attributes(self):
        self._set_attribute("skip_small_n", 128)
        self._set_attribute("skip_lm_head", False)
        if self.args.lora:
            self._set_attribute("skip_empty_matmulnbits_bias", True)

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path
