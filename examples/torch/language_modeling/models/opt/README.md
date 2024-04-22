# OPT Models

## Benchmark

A100, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| facebook/opt-125m         |         |         |     |                  |                          |                              |                               |                                      |               |
| facebook/opt-13b          |         |         |     |                  |                          |                              |                               |                                      |               |

MI250, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| facebook/opt-125m         |         |         |     |                  |                          |                              |                               |                                      |               |
| facebook/opt-13b          |         |         |     |                  |                          |                              |                               |                                      |               |

## License

Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
