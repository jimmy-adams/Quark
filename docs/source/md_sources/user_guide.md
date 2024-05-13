# User Guide
- [Supported Features](#supported-features)
- [Quantization](#quantization)
  + [DataLoader Setting](#dataloader-setting)
  + [Configuration Setting](#configuration-setting)
- [Exporting](#exporting)

## Supported Features

Quark for PyTorch provides the key features as below:

| Feature Name           | Feature Value                                        |
| ---------------------- | ---------------------------------------------------- |
| Data Type              | Float16 / Bfloat16 / Int4 / Uint4 / Int8/ FP8(e4m3fn)|
| Quant Type             | Static quant / Dynamic quant / Weight only quant     |
| Quant Scheme           | Per tensor / Per channel / Per group                 |
| Symmetric              | Symmetric / Asymmetric                               |
| Calibration method     | Maxmin / Percentile                                  |
| Scale Type             | Float32 / Float16                                    |
| KV-Cache Quant         | FP8 KV-Cache Quant                                   |
| In-Place Replace OP    | nn.Linear                                            |
| Pre-Quant Optimization | SmoothQuant                                          |
| Quant Algorithm        | AWQ / GPTQ                                           |
| Export Format          | ONNX / SafeTensors                                   |
| Computing platform     | ROCm / CUDA / CPU                                    |
| Operating Systems      | Windows / Linux                                      |

### Data Type

Quark for PyTorch supports quantizing Pytorch float model(`float32`/`float16`/`bfloat16`) to the [`float16`](https://en.wikipedia.org/wiki/Half-precision_floating-point_format), [`bfloat16`](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format), `int4`, `uint4`, `int8`, and [`fp8(e4m3fn)`](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-06-20-pdf). Conventionally, `int4` and `int8` are commonly used for symmetric quantization, while `uint4` is used for asymmetric quantization.

### Quantization Strategies

We offer three distinct quantization strategies tailored to meet the requirements of various HW backends:

- **Post Training Weight-Only Quantization**: The weights are quantized ahead of time but the activations are not quantized(using original float data type) during inference. 

- **Post Training Dynamic Quantization**: The weights are quantized ahead of time but the activations are dynamically quantized during inference.

- **Post Training Static Quantization**: Post Training Static Quantization quantizes both the weights and activations in the model. To achieve the best results, this process necessitates calibration with a dataset that accurately represents the actual data, which allows for precise determination of the optimal quantization parameters for activations.

The strategies share the same user API. Users simply need to set the strategy through the quantization configuration, as demonstrated in the example below:

``` python
# 1. Set model
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
model.eval()
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

# 2. Set quantization configuration
from quark.torch.quantization.config.config import Config

# 2-1. For weight only quantization, please uncomment the following 2 lines.
from quark.torch.quantization.config.custom_config import DEFAULT_W_UINT4_PER_GROUP_CONFIG
quant_config = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG)

# 2-2. For dynamic quantization, please uncomment the following 2 lines.
# from quark.torch.quantization.config.custom_config import DEFAULT_W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG
# quant_config = Config(global_quant_config=DEFAULT_W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG)

# 2-3. For static quantization , please uncomment the following 2 lines.
# from quark.torch.quantization.config.custom_config import DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG
# quant_config = Config(global_quant_config=DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG)

# 3. Define calibration dataloader
from torch.utils.data import DataLoader
text = "Hello, how are you?"
tokenized_outputs = tokenizer(text, return_tensors="pt")
calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

# 4. In-place replacement with quantized modules in model
from quark.torch import AMDTorchQuantizer
quantizer = AMDTorchQuantizer(quant_config)
quant_model = quantizer.quantize_model(model, calib_dataloader)
```

### Quant Scheme

Quark for PyTorch is capable of handling `per tensor`, `per channel` and `per group` quantization, supporting both symmetric and asymmetric methods. 

- **Per Tensor Quantization** means that quantize the tensor with one scalar. The scaling factor is a scalar.

- **Per Channel Quantization** means that for each dimension, typically the channel dimension of a tensor, the values in the tensor are quantized with different quantization parameters. The scaling factor is a 1-D tensor, with the length of the quantization axis. For the input tensor with shape `(D0, ..., Di, ..., Dn)` and `ch_axis=i`, The scaling factor is a 1-D tensor of length `Di`.

- **Per Group Quantization** means that divides the tensor into smaller blocks that are independently quantized. The scaling factor has the same dimension with the input tensor. For the input tensor with shape `(D0, ..., Di, ..., Dn)` and `ch_axis=i` and `group_size=m`, The scaling factor has the shape of `(D0, ..., Di/m, ..., Dn)`.

### Symmetric/Asymmetric Quantization

`Symmetric/Asymmetric quantization` is primarily used to describe the quantization of integers. `Symmetric quantization` involves scaling the data by a fixed scaling factor, and zero-point is generally set at zero. `Asymmetric quantization` uses a scaling factor and a zero-point that can shift, allowing the zero of the quantized data to represent a value other than zero.

### Calibration method

- **MinMax Calibration method**: The `MinMax` calibration method for computing the quantization parameters based on the running min and max values. This method uses the tensor min/max statistics to compute the quantization parameters. The module records the running minimum and maximum of incoming tensors and uses this statistic to compute the quantization parameters.

$$
\begin{aligned}
            \text{Symmetric:}&\\
            &scaling\_factor = 2 \max(|x_\text{min}|, |x_\text{max}|) /
                \left( Q_\text{max} - Q_\text{min} \right) \\
            &zero\_point = 0 \\
            \text{Asymmetric:}&\\
                &scaling\_factor = \left( x_\text{max} - x_\text{min}  \right ) /
                    \left( Q_\text{max} - Q_\text{min} \right ) \\
                &zero\_point = Q_\text{min} - \text{round}(x_\text{min} / s)
        \end{aligned}
$$

- **Percentile Calibration method**: The `Percentile` calibration method, often used in robust scaling, involves scaling features based on percentile information from a static histogram, rather than using the absolute minimum and maximum values. This method is particularly useful for managing outliers in data.

- **MSE Calibration method**: The `MSE` (Mean Squared Error) calibration method refers to a method where calibration is performed by minimizing the mean squared error between the predicted outputs and the actual outputs. This method is typically used in regression contexts where the goal is to adjust model parameters or data transformations to reduce the average squared difference between estimated values and the true values. MSE calibration helps in refining model accuracy by fine-tuning predictions to be as close as possible to the real data points.

### Scaling Factor Data Type

Quark for PyTorch supports `float32`, `float16`, and `bfloat16` as scaling factor data types.

### KV-Cache Quant

Quark for PyTorch supports the quantization of `kv cache` in the attention layer of transformer models.

### In-Place Replace OP

Quark for PyTorch supports `nn.Linear` as the in-place replace operation.

### Pre-Quant Optimization

Quark for PyTorch supports `SmoothQuant` as the pre-quant optimization.

### Quant Algorithm

Quark for PyTorch supports `AWQ` and `GPTQ` as the pre-quant optimization.

- [**AWQ**](https://arxiv.org/pdf/2306.00978) : Quark for PyTorch re-implements the algorithm of AWQ. Quark for PyTorch only supports `AWQ` with quantization data type as `uint4` and `per group`, running on `Linux` with the `GPU mode` for now.

- [**GPTQ**](https://arxiv.org/pdf/2210.17323) : Quark for PyTorch re-implements the algorithm of GPTQ. Quark for PyTorch only supports `GPTQ` with quantization data type as `uint4` and `per group`, running on `Linux` with the `GPU mode` for now.

### Export Format

Quark for PyTorch supports exporting quantized models in `ONNX` and `SafeTensors` formats.

### Computing platform

Quark for PyTorch is compatible with ROCm, CUDA, and CPU platforms. The version of the computing platform used depends on the version of PyTorch.

### Operating Systems

Quark for PyTorch can be run on Linux with the GPU mode and on Windows with the CPU mode.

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

### Json-Safetensors Exporting

Json-safetensors exporting is specifically designed for the VLLM compiler. Currently, the supported quantization formats include only fp8 per_tensor quantization, weight-only int4 per_group quantization, and w4a8 per_group quantization. The models supported include Llama2-7b, Llama2-13b, Llama2-70b, and Llama3-8b.

#### Example of Json-Safetensors Exporting

``` python

export_path = "./output_dir"
from quark.torch import AMDTorchExporter
exporter = AMDTorchExporter(export_path)
exporter.export_model_info(model, model_type, model_dtype, export_type="vllm-adopt")

```

### Onnx Exporting

PyTorch provides a function to export the ONNX graph at this [link](https://pytorch.org/docs/stable/onnx_torchscript.html#torch.onnx.export). Quark supports the export of onnx graph for int4, in8, fp8 , float16 and bfloat16 quantized models. 
For int4, int8, and fp8 quantization, the quantization operators used in onnx graph are [QuantizerLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html)_[DequantizerLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) pair. For float16 and bfloat16 quantization, the quantization operators are the cast_cast pair.
 Mix quantization of int4/uint4 and int8/uint8 is not supported currently. In other words, if the model contains both quantized nodes of uint4/int4 and uint8/int8, this function cannot be used to export the ONNX graph.m

 #### Example of Onnx Exporting

``` python

export_path = "./output_dir"
batch_iter = iter(calib_dataloader)
input_args = next(batch_iter)
if args.quant_scheme in ["w_int4_per_channel_sym", "w_uint4_per_group_asym", "w_int4_per_group_sym", "w_uint4_a_bfloat16_per_group_asym"]:
    uint4_int4_flag = True
else:
    uint4_int4_flag = False

from quark.torch import AMDTorchExporter
exporter = AMDTorchExporter(export_path)
exporter.export_onnx_model(model, input_args, uint4_int4_flag=uint4_int4_flag)

```
