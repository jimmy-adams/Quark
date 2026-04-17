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
            dyn_list = [
                {"attention_mask_padded": 256},
                {"attention_mask_padded": 512},
                {"attention_mask_padded": 1024},
                {"attention_mask_padded": 2048},
                {"attention_mask_padded": 3072},
                {"attention_mask_padded": 4096},
            ]

            if self._long_context():
                dyn_list.append({"attention_mask_padded": 6144})
                dyn_list.append({"attention_mask_padded": 8192})
                dyn_list.append({"attention_mask_padded": 12288})
                dyn_list.append({"attention_mask_padded": 16384})
                self._set_attribute("pdi_id", 2)
            else:
                dyn_list.append({"attention_mask_padded": 384})
                dyn_list.append({"attention_mask_padded": 1536})
                dyn_list.append({"attention_mask_padded": 2368})
            dyn_list.sort(key=lambda x: x["attention_mask_padded"])
            self._set_attribute("dynamic_shape_list", dyn_list)

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path
