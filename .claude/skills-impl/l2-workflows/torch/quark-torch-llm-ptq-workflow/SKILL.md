---
name: quark-torch-llm-ptq-workflow
description: >
  End-to-end Torch LLM PTQ workflow for AMD Quark — from model selection to quantized output.
  Use when the user wants a complete PTQ pipeline: model inspection, quantization planning,
  script generation, and optional execution. Trigger for "quantize my model", "run PTQ end to end",
  "run model quantization", "full quantization pipeline", "quantize Llama/Qwen/Mistral with
  FP8/INT4", or any request that spans more than one PTQ step. When in doubt between routing to
  an atomic skill vs. the workflow, prefer this workflow if the user's request implies they want
  to go from model to quantized output.
layer: l2-workflows
primary_artifact: run_manifest.yaml
source_knowledge:
  - examples/torch/language_modeling/llm_ptq/quantize_quark.py
  - examples/torch/language_modeling/llm_ptq/example_quark_torch_llm_ptq.rst
  - examples/torch/language_modeling/llm_ptq/requirements.txt
---

# quark-torch-llm-ptq-workflow

## Purpose

Chain the MVP PTQ path — model intake → quantization planning → manifest generation → confirmed execution — while keeping the user informed at each checkpoint. This workflow orchestrates the atomic skills so the user does not have to manually chain them.

## Inputs

- Model path (HuggingFace ID or local directory)
- User goal (target precision, hardware, accuracy)
- Output directory for the quantized model
- `session_context.json` for user goal and constraints
- `env_context.json` for hardware facts
- `workspace_context.json` for validated paths
- `pytorch_install_result.json` and `quark_install_result.json` to confirm runtime is ready

## Outputs: run_manifest.yaml

Records the executed command and config. Side artifacts: quantized model files written to the user's output directory. The manifest is built in Step 3 above.

Schema: [`run_manifest.schema.json`](../../../shared/contracts/run_manifest.schema.json)

## Interaction Flow

1. **Intake** — call quark-torch-model-intake to produce `model_analysis.json`
2. **Plan** — call quark-torch-quant-plan to produce `quant_plan.json`
3. **Confirm** — generate `run_manifest.yaml` and stop for user approval
4. **Execute** — run the confirmed command and report the artifact paths

## CRITICAL RULES

1. **NEVER run `quantize_quark.py` directly.** Always go through the 4 steps below.
2. **NEVER skip a step.** Even if the user provides all details upfront, execute each step in order.
3. **STOP at every checkpoint** and wait for user confirmation before continuing.
4. **Show concrete output** at each step — tables, JSON, commands — not just prose descriptions.
5. **NEVER modify Quark's own source code or examples.** The Quark repo (`quark/`, `examples/`, `tools/`, `docs/`, `tests/`) is read-only from this workflow's perspective. See *Upstream Quark Code is Read-Only* below.

## Upstream Quark Code is Read-Only

The Quark repository is the upstream source of truth. This workflow may read it freely (config files, source for diagnostics, example commands) but must not write into it. That includes:

- No edits to `quark/` package source.
- No edits to anything under `examples/` — including `examples/torch/language_modeling/llm_ptq/quantize_quark.py`. Even small "just to make the script accept my flag" patches are forbidden, because they make the run irreproducible against a clean Quark install.
- No edits to `tools/`, `docs/`, `tests/`, or `pyproject.toml` / `requirements.txt`.

**If the Quark example as shipped does not cover what the user needs**, write a fresh standalone script in the user's working directory (or `/tmp/`) that imports from `quark` rather than patching the example. Pattern:

```python
# user_workspace/my_custom_ptq.py — NOT inside the Quark repo
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import Config
# ... user-specific logic that the shipped example doesn't handle ...
```

Then reference *that* script in the `run_manifest.yaml` instead of a modified example. The shipped `quantize_quark.py` stays untouched, the user's customization is local to their workspace, and the run remains reproducible against any Quark version.

If the user actually needs an upstream Quark change (a new flag, a new model template), surface it as a Quark contribution — do not silently patch their local checkout.

## Required Artifact Flow

```text
Step 1 (Intake)   ──► model_analysis.json
Step 2 (Plan)     ──► quant_plan.json
Step 3 (Manifest) ──► run_manifest.yaml  (contains the exact command)
Step 4 (Execute)  ──► quantized model output  (only after user says yes)
```

---

## Step 1: Model Intake

**Goal**: Analyze the model architecture and produce `model_analysis.json`.

### Actions

1. **Locate the Quark PTQ script.** Find `quantize_quark.py` — it is typically at:

   ```text
   <Quark repo>/examples/torch/language_modeling/llm_ptq/quantize_quark.py
   ```

   If the path is unknown, search for it:

   ```bash
   find / -name "quantize_quark.py" -path "*/llm_ptq/*" 2>/dev/null | head -5
   ```

2. **Read model config WITHOUT loading weights.** Run:

   ```bash
   python3 -c "
   from transformers import AutoConfig
   config = AutoConfig.from_pretrained('<MODEL_PATH>', trust_remote_code=True)
   import json
   info = {
       'model_type': config.model_type,
       'num_hidden_layers': config.num_hidden_layers,
       'hidden_size': config.hidden_size,
       'intermediate_size': getattr(config, 'intermediate_size', None),
       'num_attention_heads': config.num_attention_heads,
       'num_key_value_heads': getattr(config, 'num_key_value_heads', None),
       'vocab_size': config.vocab_size,
       'num_experts': getattr(config, 'num_local_experts', getattr(config, 'num_experts', None)),
       'torch_dtype': str(getattr(config, 'torch_dtype', 'unknown')),
   }
   print(json.dumps(info, indent=2))
   "
   ```

3. **Check against Quark's supported templates.** Quark supports 36 model families:
   - Standard: llama, mistral, opt, phi, phi3, qwen, qwen2, gptj, cohere, olmo
   - Advanced: qwen3, qwen3_next, deepseek, deepseek_v2, deepseek_v3, deepseek_v32
   - MoE: mixtral, dbrx, llama4, qwen2_moe, qwen3_moe, qwen3_5_moe, gpt_oss, granitemoehybrid, glm4_moe
   - Vision-Language: mllama, deepseek_vl_v2, qwen3_vl_moe
   - Other: chatglm, gemma2, gemma3, gemma3_text, grok-1, instella, kimi_k25, minimax_m2

4. **Identify risks:**
   - MoE models → need `prepare_for_moe_quant()`, flag this
   - Very large models (>70B) → may need `--multi_gpu` or `--file2file_quantization`
   - Transformer version constraints (e.g., llama4 needs >=4.51.0, qwen3_5_moe needs >=5.2.0)
   - All models require `transformers < 5.3`

### Output to Show User

Present a summary table:

```text
Model Analysis:
  Model path:       Qwen/Qwen3-8B
  Model type:       qwen3
  Hidden layers:    36
  Linear layers:    ~224 (quantization targets)
  MoE:              No
  Exclude defaults: [lm_head]
  Risks:            None / <list any>
  Compatibility:    OK (transformers >=4.48.0,<5.3)
```

### >>> CHECKPOINT 1: Confirm model analysis is correct before continuing

---

## Step 2: Quantization Plan

**Goal**: Build `quant_plan.json` from the model analysis and user's stated preferences.

### Actions

1. **Determine the scheme.** If the user stated a scheme (e.g., "FP8"), use it. Otherwise, recommend based on their priority:

   | Priority | Recommended Scheme | Algorithm |
   |----------|--------------------|-----------|
   | Best accuracy | `fp8` or `ptpc_fp8` | `smoothquant` (optional) |
   | Smallest model | `int4_wo_32` | `awq` or `gptq` |
   | CPU deployment | `int8` | none |
   | AMD MI300X/MI355X | `fp8` or `amdfp4` | none |
   | NVIDIA H100 | `fp8` | none |
   | GGUF export | `uint4_wo_32` | `awq` |

2. **Fill the decision table.** Show ALL decisions with defaults:

   | Decision | Value | Reason |
   |----------|-------|--------|
   | `global_scheme` | `fp8` | User requested FP8 |
   | `kv_cache_scheme` | `fp8` | Recommended for FP8 inference |
   | `exclude_layers` | `["lm_head"]` | Standard — lm_head stays full precision |
   | `layer_quant_config` | `{}` | No per-pattern overrides (or e.g. `{"*self_attn*": "fp8"}` if the user asked to quantize attention with a non-global scheme) |
   | `algorithm` | `null` | RTN baseline (fastest) |
   | `calibration_dataset` | `pileval` | Fast default |
   | `num_calib_data` | `128` | Standard default |
   | `seq_len` | `512` | Standard default |
   | `evaluation_intent` | `smoke` | Quick PPL check after quantization |

3. **Ask the user if they want to change anything.**

### >>> CHECKPOINT 2: User MUST confirm or adjust the plan before continuing

Wait for the user to say "ok", "confirm", "looks good", "continue", or similar. If they request changes (e.g., "use smoothquant", "increase calibration to 256"), update the table and re-present.

---

## Step 3: Manifest Generation

**Goal**: Translate the confirmed plan into the exact `quantize_quark.py` command and produce `run_manifest.yaml`.

### Actions

1. **Build the command.** Map plan fields to CLI arguments:

   | Plan Field | CLI Argument |
   |------------|-------------|
   | model path | `--model_dir` |
   | output dir | `--output_dir` |
   | `global_scheme` | `--quant_scheme` |
   | `kv_cache_scheme` | `--kv_cache_dtype` (only if non-null) |
   | `layer_quant_config` | one `--layer_quant_scheme PATTERN SCHEME` per dict entry (only if non-empty) |
   | `exclude_layers` | `--exclude_layers` |
   | `algorithm` | `--quant_algo` (only if non-null) |
   | `num_calib_data` | `--num_calib_data` |
   | `seq_len` | `--seq_len` |
   | export format | `--model_export` (default: `hf_format`) |
   | data type | `--data_type auto` |
   | device | `--device cuda` |

2. **Present the exact command:**

   ```bash
   python3 <path_to_quantize_quark.py> \
     --model_dir <MODEL> \
     --output_dir <OUTPUT> \
     --quant_scheme <SCHEME> \
     --kv_cache_dtype <KV_SCHEME> \
     --num_calib_data <N> \
     --seq_len <LEN> \
     --model_export hf_format \
     --data_type auto \
     --device cuda
   ```

   **Note on `layer_quant_config` patterns.** Patterns are wildcard module-name matches against the model's `named_modules()`. Common LLaMA-style picks: `'*self_attn*'` (attention block), `'*experts*'` (MoE experts — covers all expert FFN submodules in one entry), `'lm_head'` (output head). For models with different naming (e.g. `attention`, `attn`, `self_attention`, DeepSeek MLA), the pattern matches nothing silently and no override is applied — inspect `named_modules()` and adjust the pattern before running.

3. **Show expected output:**

   ```text
   Output directory: <OUTPUT>/
     ├── config.json
     ├── model.safetensors (or sharded)
     ├── tokenizer.json
     ├── tokenizer_config.json
     └── quark_profile.yaml
   ```

### >>> CHECKPOINT 3: Show the command and ask "shall I run this?"

Do NOT proceed to execution unless the user explicitly confirms. Acceptable confirmations: "yes", "run it", "go", "execute", or similar.

If the user says "no" or wants changes, go back to the relevant step.

---

## Step 4: Execute PTQ

**Goal**: Run the quantization command and report results.

### Precondition

**This step runs ONLY after the user explicitly confirms in Step 3.**

### Actions

1. **Create the output directory:**

   ```bash
   mkdir -p <OUTPUT_DIR>
   ```

2. **Run the quantization command** from Step 3. Monitor for:
   - CUDA/ROCm OOM → suggest reducing `--num_calib_data` or using `--multi_gpu`
   - Transformers version errors → report the version mismatch
   - Model loading failures → check `trust_remote_code` or model path

3. **After completion, verify outputs exist:**

   ```bash
   ls -lh <OUTPUT_DIR>/
   ```

4. **Report results:**

   ```text
   Quantization complete:
     Output:      <OUTPUT_DIR>/
     Model size:  X.X GB
     Format:      HuggingFace SafeTensors
     Perplexity:  X.XX (wikitext)
   ```

### Error Recovery

- If quantization fails, do NOT retry blindly. Report the error and suggest fixes based on `quark-torch-debug` patterns.
- If OOM occurs, suggest: reduce `--num_calib_data`, reduce `--batch_size 1`, or use `--multi_gpu auto`.
- If transformers version is wrong, show the required version range.

---

## Complete Example

For an end-to-end walkthrough (FP8 quantization of Qwen3-8B), see
[`example-fp8-qwen3-8b.md`](example-fp8-qwen3-8b.md) alongside this file.

## Recovery

- If any upstream artifact is missing, stop and name the missing producer skill. Do not improvise a partial artifact.
- If the workflow reaches a blocked state (e.g., model cannot be loaded, scheme is incompatible), report the blocker and suggest fixes.
- If execution fails, report the error with diagnostic context rather than attempting ad-hoc fixes.
- If the user wants to change a decision mid-workflow (e.g., switch from FP8 to INT4 after seeing model analysis), go back to the relevant step — do not restart from scratch.
