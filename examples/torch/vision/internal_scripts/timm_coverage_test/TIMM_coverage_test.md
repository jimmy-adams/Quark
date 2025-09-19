## TIMM model coverage test (Beta)

1. **How to run**:
   1. Go to path:  ./examples/torch/vision/internal_scripts
   2. **Run**: nohup python to_run_timm_test.py > output.log 2>&1 &
2. Analysis:
   1. After the script run is finished,  `output.log` is generated.
   2. Run `python analysis_split.py ./output.log`
      1. Using this script, the CNN models that cannot pass the quantization test will be filtered out.

<!--
## License
Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
