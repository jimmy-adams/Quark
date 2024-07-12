#  Vision Model Quantization using Quark

In this example, we present a vision model quantization workflow. The user specified a `nn.Module` and transformed the model to `torch.fx.GraphModule` format by using PyTorch API. During the quantization process, after annotation and insertion quantizers, this modified `fx.GraphModule` can be used to perform PTQ (Post Training Quantization, and QAT :Quantization Aware Training will be released in the future.). We supply a demonstration code and show how users assign `quant config`, more information can be found in  [User Guide](./../../../docs/source/md_sources/user_guide.md).

### PTQ

In PTQ, after the `FakeQuantize` is inserted, during the calibration, the `observer` is activated for recoding the tensor's distribution the values such as min and max will be recorded to calculate quant parameters, while not performing fake quantizing. This means all the calculations are under FP32 precision. After the calibration, we will activate the fake quantizer to perform quantization and evaluation.

## Quick Start

Perform PTQ to get the quantized model and export to ONNX

```
python3 quantize.py --data_dir [Train and Test Data floder] \
                    --model_name [mobilenetv2 or resnet18] \
                    --pretrained [Pre-trained model file address] \
                    --model_export onnx
                    --export_dir [dir to save exported model]
```

## **Fine-Grained User Guide**

**Step1:Prepare float point model, dataset, loss function**

```python
from torchvision.models import resnet18
float_model = resnet18(pretrained=False)
float_model.load_state_dict(torch.load(pretrained))
val_loader = prepare_data_loaders(args.data_dir)
criterion = nn.CrossEntropyLoss().to(device)
```

**Step 2: transformer the `torch.nn.Module` to `torch.fx.GraphModule`.**

```
from torch._export import capture_pre_autograd_graph
example_inputs = (torch.rand(args.train_batch_size, 3, 224, 224).to(device), )
graph_model = capture_pre_autograd_graph(float_model, example_inputs)
```



**Step3: Init the quantizer and quantization configuration**

```
from quark.torch.quantization.config.config import QuantizationSpec, QuantizationConfig, Config
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType, QuantizationMode
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver
INT8_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                        qscheme=QSchemeType.per_tensor,
                                        observer_cls=PerTensorMinMaxObserver,
                                        symmetric=True,
                                        scale_type=ScaleType.float,
                                        round_method=RoundType.half_even,
                                        is_dynamic=False)
quant_config = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC,
                                      output_tensors=INT8_PER_TENSER_SPEC,
                                      weight=INT8_PER_TENSER_SPEC,
                                      bias=INT8_PER_TENSER_SPEC)
quant_config = Config(global_quant_config=quant_config,
				quant_mode=QuantizationMode.fx_graph_mode)
quantizer = ModelQuantizer(quant_config)
```

**Step4: Generate the prepared graph model and perform calibration**

```
prepared_model = quantizer.quantize_model(graph_model, val_loader)
```

**Step5: Export to ONNX**

```
from quark.torch import ModelExporter
from quark.torch.export.config.custom_config import DEFAULT_EXPORTER_CONFIG
config = DEFAULT_EXPORTER_CONFIG
freezed_model = quantizer.freeze(prepared_model)
exporter = ModelExporter(config=config, export_dir=args.export_dir)
example_inputs = (torch.rand(batch_size, 3, 224, 224).to(device),)
exporter.export_onnx_model(freezed_model, example_inputs[0])
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
