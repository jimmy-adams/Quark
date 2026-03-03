# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from .. import VitModel
from ..builder import VitModelBase
from . import register_model


@register_model
class Gemma3Vision(VitModelBase):
    """VIT strategy builder for Gemma-3 vision models.

    Builds a partition strategy for Gemma-3 vision encoder models by adding
    composition steps in order: skip_layer_norm, bias_gelu, matmul, vision_attn,
    simplify_casts, remove_reshapes, and dd_vision. Model type is inferred from
    the input path when \"gemma-3\" appears in the path (see matches()).
    """

    model_type = VitModel.GEMMA3
    op_namespaces = "gemma3"

    def _build_passes(self) -> None:
        """Build the pass list for Gemma-3 vision partition strategy."""
        self.pass_builder.add_step(self._path("skip_layer_norm"))
        self.pass_builder.add_step(self._path("bias_gelu"))
        self.pass_builder.add_step(self._path("matmul"))
        self.pass_builder.add_step(self._path("vision_attn"))
        self.pass_builder.add_step(self._common_path("simplify_casts"))
        self.pass_builder.add_step(self._path("remove_reshapes"))
        self.pass_builder.add_step(self._path("dd_vision"))

    @classmethod
    def matches(cls, input_path: str) -> bool:
        """Check if the input path matches the Gemma-3 vision model."""
        return "gemma-3" in input_path.lower()
