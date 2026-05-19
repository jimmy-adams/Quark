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
| `quark-torch-ptq` | "quantize my model", "FP8", "INT4", full PTQ pipeline |
| `quark-env-preflight` | "check my environment", "what GPU do I have" |
| `quark-install` | "install Quark", "pip install amd-quark" |
| `quark-torch-install` | "install PyTorch", "torch version mismatch" |
| `quark-torch-debug` | error messages, stack traces, "PTQ failed" |
| `quark-torch-export` | "export model", "convert to GGUF/ONNX" |
| `quark-torch-model-intake` | "analyze my model", "is this model supported" |

See [.claude/skills-impl/README.md](.claude/skills-impl/README.md) for the full skill list and layering rules, and [.claude/skills-impl/CONTRIBUTING.md](.claude/skills-impl/CONTRIBUTING.md) for how to add a new skill.
