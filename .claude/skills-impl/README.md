# Quark Agent Skills

Skill system for Quark task routing, PTQ planning, workflow orchestration, and governance. Skills here are auto-discovered by Claude Code via the entry stubs in `.claude/skills/`.

## Goals

- Organize skills by capability tier instead of historical file layout.
- Standardize every user-facing skill on the same interaction contract.
- Make `Torch + LLM PTQ` the first fully connected MVP path.
- Keep knowledge traceable to existing Quark docs, CLI behavior, and source entry points.
- Add a minimal governance loop so skill drift is detectable.

## Directory Layout

Every layer is subdivided by **backend scope**: `shared/`, `torch/`, `onnx/`. Skills under `<scope>/` carry the matching name infix (`quark-torch-*` / `quark-onnx-*` / bare `quark-*`).

```text
.claude/
├── skills/                          # User-facing entry stubs (1:1 with implementations)
└── skills-impl/                     # This directory — actual skill bodies
    ├── l0-foundation/
    │   └── shared/                  # quark-env-preflight, quark-workspace-validate
    ├── l1-atomic/
    │   ├── shared/                  # quark-install
    │   ├── torch/                   # quark-torch-router, quark-torch-install,
    │   │                            # quark-torch-model-intake, quark-torch-quant-plan,
    │   │                            # quark-torch-llm-eval, quark-torch-export,
    │   │                            # quark-torch-debug, quark-torch-result-validator,
    │   │                            # quark-torch-file2file-quantization
    │   └── onnx/                    # (empty — owned by ONNX team)
    ├── l2-workflows/
    │   ├── torch/                   # quark-torch-llm-ptq-workflow
    │   └── onnx/                    # (empty — owned by ONNX team)
    ├── l3-recipes/                  # (placeholder for deployment-specific compositions)
    ├── meta/
    │   ├── shared/                  # quark-skill-creator
    │   ├── torch/                   # quark-torch-skill-sync, quark-torch-doc-drift-check,
    │   │                            # quark-torch-eval-runner
    │   └── onnx/                    # (empty — owned by ONNX team)
    └── shared/                      # contracts/, templates/ (cross-skill resources, not skills)
```

Skill-system narrative docs live in [`docs/agent_skills/`](../../docs/agent_skills/README.md). Sample prompts live in [`examples/agent_skills/prompts/`](../../examples/agent_skills/prompts/). To add or modify a skill, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Layering Rules

- `.claude/skills/`: thin SKILL.md stubs Claude Code auto-discovers. Each stub references its real implementation via `Read and follow the instructions in .claude/skills-impl/...`.
- `l0-foundation`: environment detection, workspace checks, version and path validation.
- `l1-atomic`: single-responsibility skills with explicit inputs, outputs, and recovery behavior.
- `l2-workflows`: generic orchestrators (PTQ, QAT) that chain atomic skills, manage checkpoints, and hand off artifacts.
- `l3-recipes`: customer- or deployment-specific compositions that target a named context (e.g. PTQ for InferenceMax models) by configuring and combining L2 workflows.
- `meta`: sync, eval, regression, and drift checks that maintain the skill system itself. Orthogonal to L0-L3 — operates on skills, not in the user-facing data flow.
- `shared`: reusable contracts, templates, schemas, and conventions; no business-specific PTQ logic.

## MVP Skills

### User-facing (entry points in `.claude/skills/`)

| Skill | Backend | Triggers on |
|-------|---------|-------------|
| `quark-torch-ptq` | torch | "quantize my model", "FP8", "INT4", full PTQ pipeline |
| `quark-torch-install` | torch | "install PyTorch", "torch version mismatch" |
| `quark-torch-model-intake` | torch | "analyze my model", "is this model supported" |
| `quark-torch-export` | torch | "export model", "convert to GGUF/ONNX (output)" |
| `quark-torch-debug` | torch | torch tracebacks, "PTQ failed", CUDA OOM |
| `quark-torch-result-validator` | torch | "validate quantized output", "verify exported weights" |
| `quark-torch-llm-eval` | torch | "evaluate this model", "run gsm8k/mmlu" |
| `quark-torch-file2file-quantization` | torch | "file2file", large safetensors, low-memory quant |
| `quark-install` | shared | "install Quark", "pip install amd-quark" |
| `quark-env-preflight` | shared | "check my environment", "what GPU do I have" |

### Internal (no entry point, referenced by workflows)

- `quark-torch-router` (L1/torch) — intent routing
- `quark-workspace-validate` (L0/shared) — path validation
- `quark-torch-quant-plan` (L1/torch) — scheme selection
- `quark-torch-llm-ptq-workflow` (L2/torch) — Torch LLM PTQ orchestrator (backs `quark-torch-ptq`)
- `quark-torch-skill-sync` / `quark-torch-doc-drift-check` / `quark-torch-eval-runner` (meta/torch) — governance
- `quark-skill-creator` (meta/shared) — authoring assistant for new skills, enforces format contract

## Core Contracts

- `session_context.json`
- `model_analysis.json`
- `quant_plan.json`
- `run_manifest.yaml`
- `validation_report.md`

JSON schemas live under [`shared/contracts/`](shared/contracts/), narrative docs (interaction/artifact/skill-format contracts) live under [`docs/agent_skills/`](../../docs/agent_skills/).

## Upstream Alignment

Skills in this directory reference Quark source files using **repo-root-relative paths** (e.g., `tools/ci/install_torch.sh`, `docs/source/install.rst`). Since this skill system now lives inside the Quark repository, the upstream source of truth is the surrounding repo itself — keep skill behavior aligned to current Quark docs, examples, requirements, and source entry points.
