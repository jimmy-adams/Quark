# Quark for ONNX - Configuration Description


## Configurations

Configuration of quantization in `Quark for ONNX` is set by python `dataclass` because it is rigorous and can help users avoid typos. We provide a class `Config` in `quark.onnx.quantization.config.config` for configuration, as demonstrated in the example above. In `Config`, users should set certain instances (all instances are optional except global_quant_config):

+ `global_quant_config(QuantizationConfig)`: Global quantization configuration applied to the entire model.

The `Config` should be like:

```python
from quark.onnx.quantization.config.config import Config
quant_config = Config(global_quant_config=...)
```
We defined some default global configrations, including `DEFAULT_XINT8_CONFIG` and `DEFAULT_U8S8_AAWS_CONFIG`, which can be used like this:
```python
quant_config = Config(global_quant_config=DEFAULT_U8S8_AAWS_CONFIG)
```

### More Pre-Set Quantization Configurations

#### 1. Configurations for Fast Finetune
If users want to apply fast finetune to the quantized model, they can use the configuration like `DEFAULT_U8S8_AAWS_ADAROUND_CONFIG`.
```python
from quark.onnx.quantization.config.config import Config
quant_config = Config(global_quant_config=DEFAULT_U8S8_AAWS_ADAROUND_CONFIG)
```

#### 2. Configurations for Mixed Data Format
If users want the quantized model in mixed data format, they can use the configuration like `DEFAULT_U16S8_AAWS_CONFIG`.
```python
from quark.onnx.quantization.config.config import Config
quant_config = Config(global_quant_config=DEFAULT_U16S8_AAWS_CONFIG)
```

#### 3. Configurations for BFP16
If users want the quantized model in BFP16 format, they can use the configuration like `DEFAULT_BF16_CONFIG`.
```python
from quark.onnx.quantization.config.config import Config
quant_config = Config(global_quant_config=DEFAULT_BF16_CONFIG)
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->