---
name: 🐛 Bug report
about: Create a report to help us reproduce and fix the bug
title: ''
labels: 'bug'
assignees: ''

---

**Before submitting a bug, please make sure the issue hasn't been already addressed by searching through [the existing and past issues](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/issues?q=is%3Aissue+sort%3Acreated-desc+)**

## Describe the bug

Please provide a clear and concise description of what the bug is.

If relevant, add a minimal example so that we can reproduce the error by running the code. It is very important for the snippet to be as succinct (minimal) as possible, so please take time to trim down any irrelevant code to help us debug efficiently. We are going to copy-paste your code and we expect to get the same result as you did: avoid any external data, and include the relevant imports, etc. For example:

```python
# All necessary imports at the beginning
from quark.torch.quantization.config.type import Dtype, ScaleType, RoundType, QSchemeType
from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.observer.observer import PerChannelMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantize

# A succinct reproducing example trimmed down to the essential parts:
DEFAULT_INT8_PER_TENSOR_SYM_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                    qscheme=QSchemeType.per_channel,
                                                    observer_cls=PerChannelMinMaxObserver,
                                                    symmetric=False,
                                                    scale_type=ScaleType.float,
                                                    round_method=RoundType.half_even,
                                                    ch_axis=1,
                                                    is_dynamic=False)
scale = torch.tensor([4.0624, 5.7138, 7.5172, 9.7354, 6.5853, 2.2768, 1.7770, 0.7387, 1.3623, 5.6237])
zero_point = torch.tensor([2, 3, 2, 1, 4, 1, 0, 2, 6, 1])
input_tensor = torch.randn(10,10)

fake_quantize = FakeQuantize(quantization_spec)
fake_quantize.observer_enabled = torch.tensor([1], dtype=torch.uint8)
output_tensor = fake_quantize(input_tensor)
```

If the code is too long (hopefully, it isn't), feel free to put it in a public gist and link it in the issue: https://gist.gitenterprise.xilinx.com/.

Please also paste or describe the results you observe instead of the expected results. If you observe an error, please paste the error message including the **full** traceback of the exception. It may be relevant to wrap error messages in ```` ```triple quotes blocks``` ````.

## Version

Please run the following and paste the output below:

```shell
# Refer to https://gitenterprise.xilinx.com/AMDNeuralOpt/quark/#from-source to clone Quark repository first
cd Quark  # Enter Quark's root directory
# For security purposes, please check the contents of collect_env.py before running it.
python tools/collect_env.py
```

(Paste the output here)

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
