# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

from .. import LlmModel, LlmModelBase
from . import register_model


@register_model
class Qwen3_4B(LlmModelBase):
    model_type = LlmModel.QWEN3_4B

    def _override_eager_attributes(self) -> None:
        self._set_attribute("skip_first_slrn", False)
        self._set_attribute("skip_lm_head", False)
        if self.args.lora:
            self._set_attribute("skip_empty_matmulnbits_bias", True)

    def _override_token_fusion_attributes(self):
        self._set_attribute("skip_lm_head", False)
        if self.args.lora:
            self._set_attribute("skip_empty_matmulnbits_bias", True)
            self.genai_config.set_option("fusion_opt_io_bind_kv_cache", "1")
            self.genai_config.set_option("hybrid_dbg_use_flash_mha", "1")
            self.genai_config.set_option("fusion_opt_skip_ext_buf_copy", "0")
            self.genai_config.set_search_option("flattened_kv", True)

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path
