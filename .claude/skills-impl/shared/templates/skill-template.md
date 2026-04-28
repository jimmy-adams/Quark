# Skill Template

```yaml
---
name: <skill-name>
description: <trigger phrases and the user goal this skill solves>
layer: <l0-foundation | l1-atomic | l2-workflows | l3-recipes | meta>
primary_artifact: <artifact file name or report name>
source_knowledge:
  - <Quark upstream doc or source file>
---
```

## Purpose

One paragraph describing the stable responsibility boundary of the skill.

## Inputs

- required inputs
- optional defaults

## Outputs: <primary_artifact filename>

Schema: [`<primary_artifact>.schema.json`](../../shared/contracts/<primary_artifact>.schema.json)

```json
{ "...": "example matching the schema" }
```

## Interaction Flow

1. Intake
2. Route
3. Plan
4. Confirm
5. Execute or Summarize

## Recovery

- common failure modes
- recovery advice

## Notes

- traceability to upstream docs, CLI, or code
- guardrails that should not be silently skipped
