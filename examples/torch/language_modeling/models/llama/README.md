# Llama Models

## Benchmark

Linux, GPU Mode, A100, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| meta-llama/Llama-2-7b-hf  | 5.4720  |         |     |                  |                          | 5.6166                       |                               |                                      |               |
| meta-llama/Llama-2-13b-hf |         |         |     |                  |                          |                              |                               |                                      |               |
| meta-llama/Llama-2-70b-hf |         |         |     |                  |                          |                              |                               |                                      |               |

Linux, GPU Mode, MI250, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| meta-llama/Llama-2-7b-hf  |         |         |     |                  |                          |                              |                               |                                      |               |
| meta-llama/Llama-2-13b-hf |         |         |     |                  |                          |                              |                               |                                      |               |
| meta-llama/Llama-2-70b-hf |         |         |     |                  |                          |                              |                               |                                      |               |

Windows, CPU Mode, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| meta-llama/Llama-2-7b-hf  |         |         |     |                  |                          |                              |                               |                                      |               |
| meta-llama/Llama-2-13b-hf |         |         |     |                  |                          |                              |                               |                                      |               |
| meta-llama/Llama-2-70b-hf |         |         |     |                  |                          |                              |                               |                                      |               |

## Scripts

- FP16 without quantization

- FP8

- FP8+FP8_KV_CACHE

- W_UIN4(Per group)+A_BF16

- W_UIN4(Per group)+A_FP16+AWQ

- W_UIN4(Per group)+A_FP16+GPTQ

- W_UIN4(Per group)+A_FP16+SmoothQuant

- W_INT8+A_INT8
