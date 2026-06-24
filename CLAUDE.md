# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Guidelines

All project guidelines are maintained in [AGENTS.md](AGENTS.md), which follows the
[Agentic AI Foundation](https://agents.md/) open standard.

Please refer to AGENTS.md for:

- Project overview and setup commands
- Build and test instructions
- Code quality requirements
- Documentation standards
- PR instructions
- Architecture overview
- Common patterns

## Agent Skills

This repo ships a Claude Code skill system for Quark quantization workflows.

- **Entry stubs** in `.claude/skills/` — auto-discovered by Claude Code
- **Implementations** in `.claude/skills-impl/` — organized by layer (`l0-foundation` → `l1-atomic` → `l2-workflows` → `l3-recipes`); `meta/` is orthogonal (skill-system governance)
- **Docs** in `docs/agent_skills/` — architecture, contracts, governance, contributor guide
- **Sample prompts** in `examples/agent_skills/prompts/`

User-facing skills:

| Skill | Triggers on |
|-------|-------------|
| `quark-torch-ptq` | "quantize my model", "FP8", "INT4", full PTQ pipeline (PTQ only, stops at the quantized output) |
| `quark-torch-llm-ptq-eval` | "quantize and validate", "quantize and evaluate", "PTQ end to end with accuracy check" |
| `quark-onnx-ptq` | "quantize my .onnx" (vision/CNN), "quantize yolov8/resnet50 with XINT8/A8W8/BFP16" |
| `quark-onnx-autosearch-pro` | "auto search", "tune quantization", "find best quant config", "ADVANCED_SEARCH / XINT8_SEARCH / A8W8_SEARCH / A16W8_SEARCH for my .onnx" |
| `quark-env-preflight` | "check my environment", "what GPU do I have" |
| `quark-install` | "install Quark", "pip install amd-quark" |
| `quark-torch-install` | "install PyTorch", "torch version mismatch" |
| `quark-onnx-install` | "install onnxruntime", "onnxruntime-gpu vs onnxruntime", "onnx version mismatch" |
| `quark-torch-debug` | error messages, stack traces, "PTQ failed" |
| `quark-onnx-debug` | "Quark ONNX error", "onnxruntime error", "quantize_static failed", "CUDAExecutionProvider not available", "custom op library load failed" |
| `quark-torch-export` | "export model", "convert to GGUF/ONNX" |
| `quark-torch-model-intake` | "analyze my model", "is this model supported" |
| `quark-onnx-model-intake` | "analyze my ONNX model", "what opset is this", "is my model NPU-compatible", "does my model already have QDQ" |
| `quark-onnx-result-validator` | "validate ONNX quantization result", "check quantized .onnx output", "verify ONNX initializers", "did QDQ insertion happen" |

### Backend selection

When the user's task references a specific model artifact, pick the backend by file type:

- **`.onnx` files** (with or without an adjacent `.onnx_data` external-weights file), `quantize_static` / `ModelQuantizer` usage, or any mention of ONNX Runtime execution providers → `quark-onnx-*` skills. For full PTQ pipelines on vision / CNN models → `quark-onnx-ptq`. For atomic steps: `quark-onnx-install`, `quark-onnx-debug`, `quark-onnx-model-intake`.
- **HuggingFace / safetensors / PyTorch checkpoints** (`config.json` + `*.safetensors` or `*.bin`, or a HF repo id like `Qwen/Qwen3-8B`), `transformers` / `torch` imports, or any mention of `quantize_quark.py` → `quark-torch-*` skills (`quark-torch-ptq`, `quark-torch-llm-ptq-eval`, `quark-torch-model-intake`, `quark-torch-export`, `quark-torch-debug`, `quark-torch-install`). Use `quark-torch-ptq` for PTQ only; use `quark-torch-llm-ptq-eval` when the user also wants validation and/or accuracy evaluation.

If the model format is ambiguous (e.g., the user says "my model" without a path or repo id), ask before routing. Never silently mix backends — do not feed a `.onnx` file into `quark-torch-ptq`, and do not feed a HF repo id into `quark-onnx-debug`. The backend-neutral skills (`quark-env-preflight`, `quark-install`, `quark-workspace-validate`) apply to both flows and can run before backend selection.

See [.claude/skills-impl/README.md](.claude/skills-impl/README.md) for the full skill list and layering rules, and [.claude/skills-impl/CONTRIBUTING.md](.claude/skills-impl/CONTRIBUTING.md) for how to add a new skill.
