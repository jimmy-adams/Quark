---
name: quark-llm-eval
description: >
  Evaluate an LLM on standard quality benchmarks (perplexity, lm-evaluation-harness tasks such as MMLU, GSM8K, HumanEval)
  before or after Quark quantization. Use to measure quality impact of quantization, validate that a quantized model meets
  a quality bar, or benchmark a baseline model. Trigger for "evaluate the model", "run lm-eval", "measure perplexity",
  "check accuracy after quantization", "compare quantized vs baseline", "MMLU score", "benchmark this LLM". Not for
  evaluating Quark Agent Skills themselves — that is `quark-eval-runner` in the meta layer.
layer: l1-atomic
primary_artifact: eval_report.md
source_knowledge:
  - examples/contrib/llm_eval/llm_eval.py
  - examples/torch/language_modeling/llm_ptq/quantize_quark.py
---

# quark-llm-eval

## Purpose

Run a reproducible quality evaluation against a single LLM checkpoint (HuggingFace path or local directory) and produce a single eval report. The skill handles benchmark selection, runner configuration, and result aggregation, but does not orchestrate baseline-vs-quantized comparison — that belongs to a future L2 workflow that calls this skill twice. Scope is one model, one report.

## Inputs

Required:

- `model_path` — HuggingFace repo ID or local checkpoint directory
- `tasks` — at least one benchmark identifier (e.g. `wikitext`, `mmlu`, `gsm8k`, `humaneval`) or a preset (`smoke`, `core`, `full`)

Optional:

- `model_analysis.json` — output of `quark-model-intake`, used to confirm tokenizer / dtype / device assumptions
- `quant_plan.json` — when evaluating post-quantization, the plan that produced the model (recorded in the report for traceability)
- `device` — `cuda`, `rocm`, `cpu`, or `auto` (default `auto`)
- `batch_size`, `num_fewshot`, `limit` — passthrough to lm-eval-harness
- `quality_target` — optional thresholds per task (e.g. `mmlu >= 0.62`); when set, report status reflects pass/fail

## Outputs: eval_report.md

Markdown report with per-task metrics, configuration, and pass/fail vs target.

> Schema: a dedicated `eval_report.schema.json` should live under `skills/shared/contracts/`. Until it lands, the report follows the structure below.

```markdown
# LLM Eval Report

## Subject
- model: Qwen/Qwen3-8B (quantized: fp8, plan_id: qp-2026-04-23-001)
- runner: lm-evaluation-harness vX.Y.Z
- device: cuda (1× H100 80GB)
- timestamp: 2026-04-23T14:02:00Z

## Results

| Task | Metric | Score | Target | Status |
|------|--------|-------|--------|--------|
| wikitext | word_perplexity | 8.41 | ≤ 9.0 | pass |
| mmlu | acc | 0.624 | ≥ 0.62 | pass |
| gsm8k | exact_match | 0.512 | ≥ 0.50 | pass |

## Status
pass

## Configuration
- num_fewshot: { mmlu: 5, gsm8k: 8 }
- batch_size: 8
- limit: null

## Notes
- Calibration data, quantization scheme, and any deviations from the plan should be cited here.
- For comparison vs a baseline, run this skill twice and diff the reports in a wrapping workflow.
```

## Interaction Flow

1. **Intake**: Confirm `model_path` resolves and the tokenizer loads. If `model_analysis.json` is available, cross-check architecture and dtype.
2. **Plan**: Resolve `tasks` (expand presets, validate against runner registry). Surface the runner command and estimated runtime to the user.
3. **Confirm**: For long runs (estimated > 10 min) or large benchmark suites, get explicit confirmation before executing.
4. **Execute**: Invoke lm-evaluation-harness (or perplexity script for `wikitext`-only runs). Stream progress; capture exit code and stderr.
5. **Summarize**: Aggregate per-task metrics, compare against `quality_target` if provided, and emit `eval_report.md`.

## Recovery

- **Tokenizer / model load failure** → hand off to `quark-debug` with the stack trace.
- **CUDA OOM during eval** → reduce `batch_size`, then `limit`, then suggest a smaller device profile. Do not silently switch to CPU on a multi-GPU model.
- **Unknown task identifier** → list the closest matches from the runner registry and ask the user to pick.
- **Runner version drift** (lm-eval-harness API changed) → escalate to `quark-doc-drift-check`; do not paper over with shims.
- **Quantized model fails to load with the runner** → check that the export format matches what the runner expects (HF SafeTensors usually works; GGUF needs a different runner path); hand off to `quark-export` if a re-export is needed.

## Notes

- This skill is read-only with respect to the model — it never modifies weights.
- When called from a workflow doing baseline-vs-quantized comparison, the workflow is responsible for diffing two `eval_report.md` files; this skill produces them independently.
- Default presets (`smoke`, `core`, `full`) should be defined in an adjacent reference file once the benchmark menu stabilizes — keep SKILL.md itself short.
