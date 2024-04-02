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

from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig, AWQConfig, SmoothQuantConfig, GPTQConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType
from quark.torch.quantization.observer.observer import MinMaxObserver, PerChannelMinMaxObserver

# Bfloat16 config
BFLOAT16_SPEC = QuantizationSpec(dtype=Dtype.bfloat16, observer_cls=MinMaxObserver)

# Per tensor config
INT4_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                        qscheme=QSchemeType.per_tensor,
                                        observer_cls=MinMaxObserver,
                                        symmetric=True,
                                        scale_type=ScaleType.float,
                                        rount_method=8,
                                        is_dynamic=False)

INT8_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                        qscheme=QSchemeType.per_tensor,
                                        observer_cls=MinMaxObserver,
                                        symmetric=True,
                                        scale_type=ScaleType.float,
                                        rount_method=8,
                                        is_dynamic=False)

INT8_PER_TENSER_DYNAMIC_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                qscheme=QSchemeType.per_tensor,
                                                observer_cls=MinMaxObserver,
                                                symmetric=True,
                                                scale_type=ScaleType.float,
                                                rount_method=8,
                                                is_dynamic=True)

FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                       qscheme=QSchemeType.per_tensor,
                                       observer_cls=MinMaxObserver,
                                       is_dynamic=False)

DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)

DEFAULT_WINT4_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT4_PER_TENSER_SPEC)

DEFAULT_WINT8_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT8_PER_TENSER_SPEC)

DEFAULT_WINT8_AINT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC,
                                                           weight=INT8_PER_TENSER_SPEC)

DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_DYNAMIC_SPEC,
                                                                   weight=INT8_PER_TENSER_DYNAMIC_SPEC)

DEFAULT_WINT4_ABFLOAT16_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=BFLOAT16_SPEC, weight=INT4_PER_TENSER_SPEC)

DEFAULT_WBFLOAT16_ABFLOAT16_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=BFLOAT16_SPEC, weight=BFLOAT16_SPEC)

# Per Channel Config

INT4_PER_CHANNEL_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                         observer_cls=PerChannelMinMaxObserver,
                                         symmetric=False,
                                         scale_type=ScaleType.float,
                                         rount_method=8,
                                         qscheme=QSchemeType.per_channel,
                                         ch_axis=0,
                                         is_dynamic=False,
                                         quant_max=15,
                                         quant_min=0)

INT8_PER_CHANNEL_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                         observer_cls=PerChannelMinMaxObserver,
                                         symmetric=True,
                                         scale_type=ScaleType.float,
                                         rount_method=8,
                                         qscheme=QSchemeType.per_channel,
                                         ch_axis=0,
                                         is_dynamic=False)

DEFAULT_WINT4_PER_CHANNEL_CONFIG = QuantizationConfig(weight=INT4_PER_CHANNEL_SPEC)

DEFAULT_WINT4_ABFLOAT16_PER_CHANNEL_CONFIG = QuantizationConfig(input_tensors=BFLOAT16_SPEC,
                                                                weight=INT4_PER_CHANNEL_SPEC)

DEFAULT_WINT8_PER_CHANNEL_CONFIG = QuantizationConfig(weight=INT8_PER_CHANNEL_SPEC)

DEFAULT_WINT8_AINT8_PER_CHANNEL_CONFIG = QuantizationConfig(input_tensors=INT8_PER_CHANNEL_SPEC,
                                                            weight=INT8_PER_CHANNEL_SPEC)

# Default AWQ Config
DEFAULT_AWQ_INT4_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                                        observer_cls=PerChannelMinMaxObserver,
                                                        symmetric=False,
                                                        scale_type=ScaleType.float,
                                                        rount_method=8,
                                                        qscheme=QSchemeType.per_group,
                                                        ch_axis=0,
                                                        is_dynamic=False,
                                                        quant_max=15,
                                                        quant_min=0,
                                                        group_size=128)

DEFAULT_AWQ_WINT4_PER_GROUP_CONFIG = QuantizationConfig(weight=DEFAULT_AWQ_INT4_PER_GROUP_ASYM_SPEC)

DEFAULT_AWQ_CONFIG = Config(global_quant_config=DEFAULT_AWQ_WINT4_PER_GROUP_CONFIG, algo_config=AWQConfig)

DEFAULT_SMOOTH_QUANT_CONFIG = Config(global_quant_config=DEFAULT_AWQ_WINT4_PER_GROUP_CONFIG,
                                     algo_config=SmoothQuantConfig)

DEFAULT_GPTQ_CONFIG = Config(global_quant_config=DEFAULT_AWQ_WINT4_PER_GROUP_CONFIG, algo_config=GPTQConfig)
