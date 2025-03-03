#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from torch.fx import GraphModule
from quark.torch.quantization.graph.processor.processor_utils import _convert_scalars_to_attrs
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def convert_scalars_2_attrs(m: GraphModule) -> GraphModule:
    '''
    TODO model the code here haoliang tan
    '''
    model = _convert_scalars_to_attrs(m)
    return model
