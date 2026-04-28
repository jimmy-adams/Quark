# Contributing a Skill

## Skill Directory Structure

Each skill lives in its own directory under the appropriate layer:

```text
.claude/skills-impl/<layer>/<skill-name>/
└── SKILL.md
```

Layers: `l0-foundation`, `l1-atomic`, `l2-workflows`, `l3-recipes`, `meta` (orthogonal — skill-system governance).

User-facing skills also need a thin entry stub at `.claude/skills/<skill-name>/SKILL.md` that points at the implementation via `Read and follow the instructions in .claude/skills-impl/<layer>/<skill-name>/SKILL.md`.

## What Goes in a SKILL.md

Every SKILL.md needs two parts:

**1. YAML Frontmatter:**

```yaml
---
name: <skill-name>
description: <when to trigger and what it does>
layer: <l0-foundation | l1-atomic | l2-workflows | l3-recipes | meta>
primary_artifact: <main output file>
source_knowledge:
  - <upstream Quark doc or source file, repo-root-relative>
---
```

**2. Required Sections:**

| Section | What to Write |
|---------|---------------|
| `## Purpose` | One paragraph — what this skill does |
| `## Contracts` | Pointer block to `interaction-contract.md` and `artifact-contracts.md` so Claude loads them at runtime (copy from the template verbatim) |
| `## Inputs` | What the skill needs before it can run |
| `## Outputs` | What the skill produces |
| `## Interaction Flow` | Steps the skill walks through |
| `## Recovery` | Common failures and how to recover |

Beyond these, add whatever sections your skill needs (examples, decision tables, rules, etc.).

## Contracts to Follow

These define how skills interact with each other — read them before writing a new skill:

- [Interaction Contract](../../docs/agent_skills/interaction-contract.md) — the five-stage flow (Intake, Route, Plan, Confirm, Execute)
- [Artifact Contracts](../../docs/agent_skills/artifact-contracts.md) — the five canonical handoff artifacts
- [Skill Format Contract](../../docs/agent_skills/skill-format-contract.md) — why each frontmatter field and section is required

The skill template is at [`shared/templates/skill-template.md`](shared/templates/skill-template.md).

For architecture, governance, and validation docs, see [`docs/agent_skills/`](../../docs/agent_skills/README.md).

## Length Budgets

Skills load into Claude's context, so keep them tight:

- **SKILL.md ≤ 315 lines.** Move detail into reference files alongside SKILL.md.
- **`description` ≤ 100 words.** It loads in baseline context on every session.
