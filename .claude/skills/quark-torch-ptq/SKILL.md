---
name: quark-torch-ptq
description: >
  End-to-end Torch LLM PTQ workflow for AMD Quark — for PyTorch / HuggingFace transformers models (safetensors
  input). Use when the user wants a complete PTQ pipeline: model inspection, quantization planning, script
  generation, and optional execution. Trigger for "quantize my model", "run PTQ end to end", "run model
  quantization", "full quantization pipeline", "quantize Llama/Qwen/Mistral with FP8/INT4", or any request that
  spans more than one PTQ step. Not for .onnx input models — use quark-onnx-cnn-ptq instead.
---

Read and follow the instructions in `.claude/skills-impl/l2-workflows/torch/quark-torch-llm-ptq-workflow/SKILL.md`.
