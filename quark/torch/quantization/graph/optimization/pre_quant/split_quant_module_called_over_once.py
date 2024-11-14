#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
from torch.fx import GraphModule
# from torch.nn.utils.fusion import fuse_conv_bn_weights
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d, QuantConvTranspose2d
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def split_quant_module_called_over_once(m: GraphModule) -> GraphModule:
    '''
    For better deployment for AMD's specific hard, e.g IPU
    if one module used over one in forward, we will instance a quant module for each all proceduce
    '''
    need_process_qt_module = (QuantConv2d, QuantConvTranspose2d, QuantLinear, QuantizedConvBatchNorm2d)
    device = [module for module in m.parameters()][0].device  # cpu/gpu
    qt_module_target = set()

    def _get_split_module_name(name: str) -> str:
        idx = 1
        while name + "_sp_" + str(idx) in qt_module_target:
            idx += 1
        return name + "_sp_" + str(idx)

    for n in m.graph.nodes:
        if not n.op == "call_module":
            continue
        if not isinstance(getattr(m, n.target), need_process_qt_module):
            continue
        if n.target in qt_module_target:
            getattr(m, n.target)
            split_module = copy.deepcopy(getattr(m, n.target)).to(device)
            new_module_name = _get_split_module_name(n.target)
            setattr(m, new_module_name, split_module)
            n.target = new_module_name
            qt_module_target.add(new_module_name)
            logger.info("Node {}, call moduele: {}, instant another dependent module: {}".format(
                n.name,
                getattr(m, n.target).__class__.__name__, new_module_name))
        else:
            qt_module_target.add(n.target)

    m.graph.eliminate_dead_code()
    m.recompile()
    return m
