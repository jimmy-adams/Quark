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

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Union, Optional, Dict, List, Type
from quark.torch.quantization.observer.observer import ObserverBase
from quark.torch.quantization.config.type import Dtype, ScaleType, RoundType, QSchemeType, DeviceType
# from quark.torch.quantization.algorithm import BaseAlgoProcessor, AwqAlgoProcessor


@dataclass
class SmoothQuantConfig:
    name: str = "smooth_quant"
    alpha: int = 1
    scale_clamp_min: float = 1e-3


@dataclass
class EqualizationConfig:
    name: str = "equalization"


PreQuantOptConfig = Union[SmoothQuantConfig, EqualizationConfig]


@dataclass
class AWQConfig:
    name: str = "awq"
    bit: int = 4  # The bit width for weights, default is 4 bits.
    sym: bool = False  # If symmetric quantization, default is False.
    group_size: int = 128  # The size of the group for grouped quantization, default is 128.
    # algo_processor: BaseAlgoProcessor = AwqAlgoProcessor


@dataclass
class GPTQConfig:
    name: str = "gptq"
    bit: int = 4
    sym: bool = False
    group_size: int = 128
    damp_percent: float = 0.01
    desc_act: bool = True
    static_groups: bool = False
    true_sequential: bool = True


AlgoConfig = Union[SmoothQuantConfig, AWQConfig, GPTQConfig]


@dataclass(eq=True, frozen=True)
class QuantizationSpec:
    """
    Defines the specification for quantizing tensors within a model. 
    """

    ###################################################################################################
    # Quantization Specification for Dtype  in [Bfloat16, FP8, Int]

    # The data type (e.g. int8, int4).
    dtype: Dtype

    ###################################################################################################
    # Quantization Specification for Dtype  in [FP8, Int]

    # Dynamic quantization or static quantization.
    is_dynamic: Optional[bool] = None

    # The class of observer to be used for determining quantization parameters (e.g., min/max values).
    # If None, quantization will follow a higher-level specified observer or default to a general observer strategy.
    observer_cls: Optional[Type[ObserverBase]] = None

    # Quantization scheme (e.g. per_tensor, per_channel).
    qscheme: Optional[QSchemeType] = None

    # The channel axis for per-channel quantization.
    ch_axis: Optional[int] = None

    # The size of the group for per_groupe quantization.
    group_size: Optional[int] = None

    ###################################################################################################
    # Quantization Specification for Dtype in [Int]

    # Optional boolean indicating if the quantization should be symmetric around zero.
    # If True, quantization will be symmetric. If None, defaults to a higher-level or global setting.
    symmetric: Optional[bool] = None

    # The rounding method during quantization (e.g., half_even).
    # If None, the rounding method defers to a higher-level setting or defaults to a standard method.
    rount_method: Optional[RoundType] = None

    # Defines the scale type to be used for quantization (e.g., power of two, float).
    # If None, it defers to a higher-level setting or uses a default method.
    scale_type: Optional[ScaleType] = None

    # If use customized qrange for asymmetric quantization
    has_customized_qrange: Optional[bool] = False

    # Customized quant_min for asymmetric quantization
    quant_min: Optional[int] = None

    # Customized quant_max for asymmetric quantization
    quant_max: Optional[int] = None

    def __post_init__(self) -> None:
        pass


@dataclass(eq=True)
class QuantizationConfig:
    """
    A configuration class for defining quantization parameters of modules.
    """

    # Input tensors quantization specification. If None, following the hierarchical quantization setup.
    # e.g. If the input_tensors in layer_type_quant_config is None, the configuration from global_quant_config will be used instead.
    # If None in global_quant_config, input_tensors are not quantized.
    input_tensors: Optional[QuantizationSpec] = None

    # Output tensors quantization specification. If None, the same as above.
    output_tensors: Optional[QuantizationSpec] = None

    # The weights tensors quantization specification. If None, the same as above.
    weight: Optional[QuantizationSpec] = None

    # The bias tensors quantization specification. If None, the same as above.
    bias: Optional[QuantizationSpec] = None

    # Configuration specifying the target device (e.g., CPU, GPU, IPU) for the quantized model.
    target_device: Optional[DeviceType] = None


@dataclass(eq=True)
class Config:
    '''
    A Config class that encapsulates the sum of quantization configurations across distinct aspects.
    '''

    # Global quantization configuration applied to the entire model unless overridden at the layer level.
    global_quant_config: QuantizationConfig

    # A dictionary mapping from layer types (e.g., 'Conv2D', 'Dense') to their quantization configurations.
    layer_type_quant_config: Dict[str, QuantizationConfig] = field(
        default_factory=dict)

    # A dictionary mapping from layer names to their quantization configurations, allowing for per-layer customization.
    layer_quant_config: Dict[str,
                             QuantizationConfig] = field(default_factory=dict)

    # A list of layer names to be excluded from quantization, enabling selective quantization of the model.
    exclude: List = field(default_factory=list)

    # Optional configuration for the quantization algorithm, such as GPTQ and AWQ
    # After this process, the datatype/fake_datatype of weights will be changed with quantization scales.
    algo_config: Optional[AlgoConfig] = None

    # Optional pre-processing optimization, such as Equalization and SmoothQuant.
    # After this process, the value of weights will be changed, but the dtype/fake_dtype will be the same.
    pre_quant_opt_config: Optional[Union[PreQuantOptConfig,
                                         List[PreQuantOptConfig]]] = None
