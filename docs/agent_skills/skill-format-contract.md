# Skill Format Contract

Every `SKILL.md` must follow the template at `.claude/skills-impl/shared/templates/skill-template.md`. This contract explains what is checked and why.

## Frontmatter (required fields)

| Field | Why |
|-------|-----|
| `name` | Used as the skill identifier across routing, logging, and evaluation |
| `description` | The trigger surface — Claude decides whether to invoke a skill based on this field |
| `layer` | Must be one of `l0-foundation`, `l1-atomic`, `l2-workflows`, `l3-recipes`, `meta`. Determines what a skill is allowed to depend on (see `docs/architecture.md`) |
| `primary_artifact` | Names the main output artifact so downstream skills know what to expect |
| `source_knowledge` | Links to upstream Quark docs or source files this skill is derived from. Keeps skills traceable when upstream changes |

## Required Sections

| Section | Purpose |
|---------|---------|
| `## Purpose` | One paragraph — what this skill does and why it exists as a separate unit |
| `## Inputs` | What the skill needs before it can run (artifacts, user info, environment facts) |
| `## Outputs` | What the skill produces (artifacts, reports, side effects) |
| `## Interaction Flow` | The steps this skill walks through, following the five-stage interaction contract |
| `## Recovery` | What to do when the skill fails — common errors, fallback actions |

## Validation

Authors should manually verify frontmatter fields and required section headings against this contract before submitting a skill.
