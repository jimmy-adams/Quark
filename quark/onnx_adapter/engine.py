#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from collections import OrderedDict
from typing import Any

import onnx
from onnx import ModelProto

from .onnx_adapter_pass import REGISTRY, ONNXAdapterPass


class Engine:
    """The engine executes the registered Passes.

    It facilitate evaluation of the output models using provided evaluation criteria and produces output model(s).
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self._config = config
        self._passes_registry: dict[str, type[ONNXAdapterPass]] = OrderedDict()
        self._initialized: bool = False

    def initialize(self) -> None:
        """Initialize engine state. This should be done before running the registered passes."""

        for name, cls in REGISTRY.items():
            self.register(name, cls)

        self._initialized = True

    def register(
        self,
        name: str,
        pass_obj: type[ONNXAdapterPass],
    ) -> None:
        """Register a pass configuration so that it could be instantiated and executed later."""
        self._passes_registry[name] = pass_obj

    def run(self, float_model: ModelProto | None = None) -> ModelProto | None:
        """Run all the registered passes on the input model and produce one or more (intermediate) output models."""
        if float_model is None:
            model = onnx.load(self._config["input_model_path"])
        else:
            model = float_model
        for pass_ in self._config["passes"]:
            pass_class = self._passes_registry[pass_]
            pass_instance = pass_class(self._config["passes"][pass_])
            # TODO: Add code that if `Engine.save_intermediate_models is True`, save the model after each pass for debugging purposes
            model = pass_instance._run_for_config(model, self._config["passes"][pass_])
        if float_model is not None:
            return model
        onnx.save(model, self._config["output_model_path"])
        return None
