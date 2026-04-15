# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import logging

import ryzenai_onnx_utils.strategy_builder as strategy_builder

from .. import LlmMode, LlmModel, LlmModelBase
from . import register_model

_logger = logging.getLogger(__name__)


class Phi4(LlmModelBase):
    def _eager(self) -> None:
        super()._eager()
        self.genai_config.set_option("hybrid_opt_npu_pdi_name", "DPU_9")

    def _override_prefill_fusion_attributes(self):
        if self.args.mladf_version != strategy_builder.MladfVersion.AIE4_V1:
            self._set_attribute("pdi_id", 9)

    def _override_eager_operators(self, operators: set[str]) -> set[str]:
        # the conv in this graph transforms into NhwcConv which we don't support
        # in eager for this model nor do we have a good pass to revert it back to conv
        self._remove_operator("conv", operators)
        return operators

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path


@register_model
class Phi4_Text(Phi4):
    model_type = LlmModel.PHI_4


@register_model
class Phi4_MM(Phi4):
    model_type = LlmModel.PHI_4_MM

    def _eager(self) -> None:
        super()._eager()
        if self.llm_mode != LlmMode.HYBRID:
            self._set_attribute("dyn_pos_ids", True)
        else:
            _logger.warning(
                "Resetting to static position IDs for hybrid model. Long context accuracy will be affected."
            )
        self._set_attribute("skip_lm_head", True)

    def _override_token_fusion_attributes(self):
        self._set_attribute("dyn_pos_ids", True)
        self._set_attribute("input_name", "inputs_embeds")
