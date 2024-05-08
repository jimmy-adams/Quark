# Qwen1.5 Models

Linux, GPU Mode, A100, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| Qwen/Qwen1.5-0.5B         |         |         |     |                  |                          |                              |                               |                                      |               |
| Qwen/Qwen1.5-7B           |         |         |     |                  |                          |                              |                               |                                      |               |

Linux, GPU Mode, MI250, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| Qwen/Qwen1.5-0.5B         |         |         |     |                  |                          |                              |                               |                                      |               |
| Qwen/Qwen1.5-7B           |         |         |     |                  |                          |                              |                               |                                      |               |

Windows, CPU Mode, torch==2.2.0, transformers==4.37.2

| Model Name                | FP16    | BFP16   | FP8 | FP8+FP8_KV_CACHE | W_UIN4(Per group)+A_BF16 | W_UIN4(Per group)+A_FP16+AWQ | W_UIN4(Per group)+A_FP16+GPTQ | W_UIN4(Per group)+A_FP16+SmoothQuant | W_INT8+A_INT8 |
| ------------------------- | ------- | ------- | --- | ---------------- | ------------------------ | ---------------------------- | ----------------------------- | ------------------------------------ | ------------- |
| Qwen/Qwen1.5-0.5B         |         |         |     |                  |                          |                              |                               |                                      |               |
| Qwen/Qwen1.5-7B           |         |         |     |                  |                          |                              |                               |                                      |               |

## Scripts

- FP16 without quantization

- FP8

- FP8+FP8_KV_CACHE

- W_UIN4(Per group)+A_BF16

- W_UIN4(Per group)+A_FP16+AWQ

- W_UIN4(Per group)+A_FP16+GPTQ

- W_UIN4(Per group)+A_FP16+SmoothQuant

- W_INT8+A_INT8
