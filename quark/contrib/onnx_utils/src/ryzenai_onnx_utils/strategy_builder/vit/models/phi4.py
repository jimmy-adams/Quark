# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from .. import VitModel
from ..builder import VitModelBase
from . import register_model


@register_model
class Phi4Vision(VitModelBase):
    """VIT strategy builder for Phi-4 vision models.

    Builds a partition strategy for Phi-4 vision encoder models using the
    phi4.llm_vision_partition pass, followed by simplify_casts and dd_vision
    composition steps. Model type is inferred from the input path when
    \"phi-4\" appears in the path (see matches()).
    """

    model_type = VitModel.PHI4
    op_namespaces = "phi4"

    def _build_passes(self) -> None:
        """Build the pass list for Phi-4 vision partition strategy."""
        self.pass_builder.add_pass("phi4.llm_vision_partition")
        self.pass_builder.add_step(self._common_path("simplify_casts"))
        self.pass_builder.add_step(self._path("dd_vision"))

    @classmethod
    def matches(cls, input_path: str) -> bool:
        """Check if the input path matches the Phi-4 vision model."""
        return "phi-4" in input_path
