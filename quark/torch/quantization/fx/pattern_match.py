#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
from typing import List, Type, Union
from torch.fx import Graph, Node


def _is_match(node_module: nn.Module,
              pattern_part: Union[List[Type[nn.Module]], Type[nn.Module]]):
    if isinstance(pattern_part, list):
        return any(isinstance(node_module, p) for p in pattern_part)
    else:
        return isinstance(node_module, pattern_part)


def find_pattern_matches_for_nn_module(
        pattern: List[Type[nn.Module]], graph: Graph,
        model: torch.nn.Module) -> List[List[Node]]:
    results: List[List[Node]] = []
    for node in graph.nodes:
        if node.op != 'call_module':
            continue

        queue = []
        module = model.get_submodule(node.target)
        if _is_match(module, pattern[0]):
            queue = [(node, 0, [node])]

        while queue:
            current_node, pattern_idx, current_path = queue.pop(0)

            if pattern_idx == len(pattern) - 1:
                results.append(current_path)
                continue

            next_pattern_part = pattern[pattern_idx + 1]

            for next_node in current_node.users:
                if next_node.op == 'call_module':
                    next_module = model.get_submodule(next_node.target)
                    if _is_match(next_module, next_pattern_part):
                        queue.append((next_node, pattern_idx + 1,
                                      current_path + [next_node]))

    return results
