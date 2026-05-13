# Quark Agent Skills

Skill system for Quark task routing, PTQ planning, workflow orchestration, and governance. Skills here are auto-discovered by Claude Code via the entry stubs in `.claude/skills/`.

## Goals

- Organize skills by capability tier instead of historical file layout.
- Standardize every user-facing skill on the same interaction contract.
- Make `Torch + LLM PTQ` the first fully connected MVP path.
- Keep knowledge traceable to existing Quark docs, CLI behavior, and source entry points.
- Add a minimal governance loop so skill drift is detectable.

## Directory Layout

```text
.claude/
├── skills/                 # User-facing entry stubs (auto-discovered by Claude Code)
└── skills-impl/            # This directory — actual skill bodies
    ├── l0-foundation/      # quark-env-preflight, quark-workspace-validate
    ├── l1-atomic/          # quark-router, quark-install, quark-pytorch-install,
    │                       # quark-model-intake, quark-torch-quant-plan,
    │                       # quark-llm-eval, quark-export, quark-debug
    ├── l2-workflows/       # quark-llm-ptq-workflow
    ├── l3-recipes/         # (placeholder for deployment-specific compositions)
    ├── meta/               # quark-skill-sync, quark-doc-drift-check, quark-eval-runner
    └── shared/             # contracts/, templates/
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

| Skill | Triggers on |
|-------|-------------|
| `quark-ptq` | "quantize my model", "FP8", "INT4", full PTQ pipeline |
| `quark-env-preflight` | "check my environment", "what GPU do I have" |
| `quark-install` | "install Quark", "pip install amd-quark" |
| `quark-pytorch-install` | "install PyTorch", "torch version mismatch" |
| `quark-model-intake` | "analyze my model", "is this model supported" |
| `quark-export` | "export model", "convert to GGUF/ONNX" |
| `quark-debug` | error messages, stack traces, "PTQ failed" |

### Internal (no entry point, referenced by workflows)

- `quark-router` — intent routing (L1)
- `quark-workspace-validate` — path validation (L0)
- `quark-torch-quant-plan` — scheme selection (L1)
- `quark-llm-eval` — LLM quality evaluation, e.g. perplexity, MMLU (L1)
- `quark-llm-ptq-workflow` — Torch LLM PTQ orchestrator (L2, backs `quark-ptq`)
- `quark-skill-sync`, `quark-doc-drift-check`, `quark-eval-runner` — governance (meta)
- `quark-skill-creator` — authoring assistant for new skills, enforces format contract (meta)

## Core Contracts

- `session_context.json`
- `model_analysis.json`
- `quant_plan.json`
- `run_manifest.yaml`
- `validation_report.md`

JSON schemas live under [`shared/contracts/`](shared/contracts/), narrative docs (interaction/artifact/skill-format contracts) live under [`docs/agent_skills/`](../../docs/agent_skills/).

## Upstream Alignment

Skills in this directory reference Quark source files using **repo-root-relative paths** (e.g., `tools/ci/install_torch.sh`, `docs/source/install.rst`). Since this skill system now lives inside the Quark repository, the upstream source of truth is the surrounding repo itself — keep skill behavior aligned to current Quark docs, examples, requirements, and source entry points.
