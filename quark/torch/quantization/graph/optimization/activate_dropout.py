#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from torch import ops  # type: ignore[attr-defined]
from torch.fx import GraphModule
from quark.torch.quantization.graph.fx.base import GraphTransform


class ActivateDropoutNode(GraphTransform):

    def __init__(self) -> None:
        super(ActivateDropoutNode, self).__init__()

    def apply(self, graph_model: GraphModule, activate: bool = True) -> GraphModule:
        for node in graph_model.graph.nodes:
            if node.op != "call_function" or node.target != ops.aten.native_dropout.default:
                continue
            if activate is True:
                node.args = (node.args[0], node.args[1], True)
            else:
                node.args = (node.args[0], node.args[1], False)

        graph_model.graph.eliminate_dead_code()
        graph_model.recompile()
        return graph_model
