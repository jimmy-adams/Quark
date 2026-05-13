---
name: quark-quantization-result-validator
description: >
  Validate Quark quantization output using four lightweight checks: auxiliary file copy alignment,
  excluded tensor MD5 byte-identity, config.json deep comparison after stripping quantization keys,
  and safetensors header pattern/dtype summaries. Intended for post-export or file2file validation.
  Trigger for "validate quantization result", "check quantized model output", "verify exported weights".
---

Read and follow the instructions in `.claude/skills-impl/l1-atomic/quark-quantization-result-validator/SKILL.md`.
