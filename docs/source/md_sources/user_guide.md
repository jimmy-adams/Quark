# User Guide
- [Quantization](#quantization)
  + [DataLoader Setting](#dataloader-setting)
  + [Configuration Setting](#configuration-setting)
- [Exporting](#exporting)
- [Benchmarking](#benchmarking)

## Quantization

### DataLoader Setting

Quark utilizes [Pytorch Dataloader](https://pytorch.org/tutorials/beginner/basics/data_tutorial.html) for normalization during quantization calibration. The Pytorch Dataloader accepts instances of the Pytorch Dataset class as input. Pytorch datasets can be formatted as torch.Tensors, lists, or other types, provided they conform to specific rules (For the official guide on creating a Dataset, please refer to this [link](https://pytorch.org/tutorials/beginner/basics/data_tutorial.html)). 

For large language models, the input data for PyTorch models is often represented as either a torch.Tensor or a dictionary. Here we provide three types of input PyTorch Dataset formats for the dataloader as examples. Users can define their own PyTorch Dataset for Dataloader, which must be compatible with PyTorch model input. 

#### 1. Dataloader with Dataset as torch.Tensor

If the Dataset format is torch.Tensor, the the method of generating Pytorch Dataloader is simple. For example:

``` python

input_tensor = torch.rand(128, 128)
calib_dataloader = DataLoader(input_tensor, batch_size=4, shuffle=False)

```

#### 2. Dataloader with List[Dict[str, torch.Tensor]] or List[torch.Tensor]

If the Dataset format is 

``` python

input_list = [{'input_ids':torch.rand(128, 128)}, {'input_ids':torch.rand(128, 128)}]
calib_dataloader = DataLoader(input_list, batch_size=None, shuffle=False)

```

#### 3. Dataloader with Dict[str, torch.Tensor]

If the Dataset format is Dict, user should define the function of collate_fn, for example:

``` python

def my_collate_fn(blocks: List[Dict[str, List[List[str]]]]) -> Dict[str, torch.Tensor]:
    data_batch = {}
    data_batch["input_ids"] = torch.Tensor([block["input_ids"] for block in blocks])
    if device:
        data_batch["input_ids"] = data_batch["input_ids"].to(device)
    return data_batch

input_dict = {'input_ids':torch.rand(128, 128)}
calib_dataloader = DataLoader(input_dict, batch_size=4, collate_fn=my_collate_fn)

```

More details and datasets of running examples can be found at this [link](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/examples/torch/language_modeling/data_preparation.py).

### Configuration Setting

Configuration is set by python `dataclass` because it is rigorous and can help users avoid typos. The class names of the configurations, in descending order of scope, are `Config`, `QuantizationConfig`, `QuantizationSpec`, `AlgoConfig` and `PreProcessConfig`. The instances of these classes are named as: `global_quant_config`, `layer_type_quant_config`, `layer_quant_config`, `algo_config` and `pre_process_config`. 

Click [here](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/quark/torch/quantization/config/config.py) to view the source python code of configuration definition.

#### Example of Configuration Setting

``` python

FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                       qscheme=QSchemeType.per_tensor,
                                       observer_cls=PerTensorMinMaxObserver,
                                       is_dynamic=False)

DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)

quant_config = Config(global_quant_config=DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG)

from quark.torch import AMDTorchQuantizer
quantizer = AMDTorchQuantizer(quant_config)
model = quantizer.quantize_model(model, calib_dataloader)

```

We offer several customizable configuration settings. Click [here](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/quark/torch/quantization/config/custom_config.py) to view the source python code of customizable configuration.

More examples for configuration setting can refer [LLM examples](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/examples/torch/language_modeling).

## Exporting

## Benchmarking

