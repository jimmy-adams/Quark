# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path
from typing import Any

import ryzenai_onnx_utils.partitioner as partitioner


class PassBuilder:
    def __init__(self):
        self.setup_passes = []
        self.passes = []
        self.cleanup_passes = []

        self.post_passes = []

    def add_step(self, step: Path):
        self._add_step(step, self.setup_passes, self.passes, self.cleanup_passes)

    def add_post_step(self, step: Path):
        self._add_step(step, None, self.post_passes, None)

    def add_pass(self, pass_name: str):
        self.passes.append(pass_name)

    def add_conditional_pass(self, pass_name: str, predicate: str):
        if predicate in self.setup_passes or predicate in self.passes:
            self.passes.append(pass_name)

    def finalize(self) -> dict[str, Any]:
        steps = self.setup_passes.copy()
        for p in self.passes:
            if p not in self.setup_passes:
                steps.append(p)
        for p in self.cleanup_passes:
            if p not in steps:
                steps.append(p)
        for p in self.post_passes:
            steps.append(p)
        return steps

    def _add_step(self, step: Path, setup_list: list[str] | None, pass_list: list[str], cleanup_list: list[str] | None):
        strategy = partitioner._load_strategy(step)

        setup_passes = strategy.get("setup", [])
        for s in setup_passes:
            if setup_list is not None and s not in setup_list:
                setup_list.append(s)

        pass_list.extend(strategy.get("passes", []))

        cleanup_passes = strategy.get("cleanup", [])
        for s in reversed(cleanup_passes):
            if cleanup_list is not None and s not in cleanup_list:
                # insert at the beginning to ensure cleanup passes run in reverse order of setup passes
                cleanup_list.insert(0, s)
