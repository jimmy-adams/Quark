#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.quantization.config.config import QuantizationSpec, TQTSpec
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType, TQTThresholdInitMeth
from quark.torch.quantization.observer.tqt_observer import TQTObserver

DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT = QuantizationSpec(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_tensor,
    observer_cls=TQTObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
    qat_spec=TQTSpec(threshold_init_meth=TQTThresholdInitMeth._3SD))

DEFAULT_QAT_INT4_PER_TENSOR_SPEC_TQT_INPUT = QuantizationSpec(
    dtype=Dtype.int4,
    qscheme=QSchemeType.per_tensor,
    observer_cls=TQTObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
    qat_spec=TQTSpec(threshold_init_meth=TQTThresholdInitMeth._KL_J))

seed = 11
torch.manual_seed(seed=seed)

devices = [torch.device("cuda"), torch.device("cpu")]

def test_tqt_FakeQuantize():
    for device in devices:
        data = torch.randn((1, 3, 16, 16)).to(device)
        tqt_quantizer_weight = FakeQuantize(
            DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT)
        tqt_quantizer_input = FakeQuantize(
            DEFAULT_QAT_INT4_PER_TENSOR_SPEC_TQT_INPUT)

        output1 = tqt_quantizer_weight(data)
        output2 = tqt_quantizer_weight(data)
        loss = torch.nn.CrossEntropyLoss()(output1, output1)
        loss.backward()
        output3 = tqt_quantizer_input(data)
