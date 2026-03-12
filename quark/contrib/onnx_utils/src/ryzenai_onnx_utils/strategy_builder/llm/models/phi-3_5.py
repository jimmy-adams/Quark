# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import logging

from .. import LlmMode, LlmModel, LlmModelBase
from . import register_model

_logger = logging.getLogger(__name__)


@register_model
class Phi3_5(LlmModelBase):
    model_type = LlmModel.PHI_3_5

    def _override_eager_attributes(self):
        # this model has some external computations for position IDs so we need
        # to use that instead of computing our own. Hybrid doesn't support
        # dynamic position IDs so model will likely only be accurate upto
        # the regular max_seq_len
        if self.llm_mode != LlmMode.HYBRID:
            self._set_attribute("dyn_pos_ids", True)
        else:
            _logger.warning(
                "Resetting to static position IDs for hybrid model. Long context accuracy will be affected."
            )

    def _override_token_fusion_attributes(self):
        self._set_attribute("dyn_pos_ids", True)

    @classmethod
    def matches(cls, input_path: str) -> bool:
        return cls.model_type.value in input_path
