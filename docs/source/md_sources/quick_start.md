# Getting Started

## Getting started of Quark for PyTorch

Setting up the environment by following the [Installation Guide](install.md). After successfully installing the necessary packages, you can now proceed to run your first quantization program.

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
# from quark.torch.quantization.config.custom_config import DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG
# quant_config = Config(global_quant_config=DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG)

# 2-3. For static quantization , please uncomment the following 2 lines.
# from quark.torch.quantization.config.custom_config import DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG
# quant_config = Config(global_quant_config=DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG)

# 3. Define calibration dataloader
from torch.utils.data import DataLoader
text = "Hello, how are you?"
tokenized_outputs = tokenizer(text, return_tensors="pt")
calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

# 4. In-place replacement with quantized modules in model
from quark.torch import AMDTorchQuantizer
quantizer = AMDTorchQuantizer(quant_config)
quant_model = quantizer.quantize_model(model, calib_dataloader)

# --------------------------------------------------------------------------
# Terminal output :

# [QUARK-INFO]: Configuration checking start.

# [QUARK-INFO]: Configuration checking end. The configuration is effective. This is weight only quantization.

# [QUARK-INFO]: In-place OPs replacement start.
# 100%|███████████████████████████████████████| 140/140 [00:00<00:00, 160.83it/s]

# [QUARK-INFO]: In-place OPs replacement end.

# [QUARK-INFO]: Weight only quantization start.

# [QUARK-INFO]: Weight only quantization end.
# --------------------------------------------------------------------------
```

We offer three distinct quantization strategies tailored to meet the requirements of various HW backends:

1. Weight-Only Quantization

2. Dynamic Quantization 

2. Static Quantization

The strategies share the same user API. Users simply need to set the strategy through the quantization configuration, as demonstrated in the example above.

Note: Further configuration and dataloader setting instruction can be found under [User Guide](user_guide.md).

## License
 
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
