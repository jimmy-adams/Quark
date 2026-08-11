# AMD Quark — Speculative Decoding (EAGLE-3)

An AMD/ROCm-native, Quark-integrated pipeline to **train EAGLE-3 draft models from
scratch**, synthesize on-policy training data, export to a **vLLM-loadable** draft,
deploy on vLLM, and evaluate acceptance length and throughput.

Speculative decoding uses a small **draft** model to propose several tokens that the
**target** model verifies in one forward pass; the effective speedup is bounded by
the **acceptance length (AL)**. This package trains the draft, aligned to a Quark
(optionally quantized) target, using EAGLE-3's low/mid/high-level hidden-state
features and a training-time-test (TTT) objective.

> **Status: experimental.** The export path (`export_hf` / `convert_to_vllm`) emits a
> draft in vLLM's `LlamaForCausalLMEagle3` format (architecture + weight key names +
> shapes validated byte-for-byte against a known-good draft), so exports load directly
> into a vLLM speculative serve. The native training path (`qsd.train`, single-GPU,
> online extraction) is **format-validated**; the fully GPU-validated, end-to-end
> reproducible recipe (data → train → serve → measured speedup) is the runnable
> [`examples/experimental/speculative_decoding`](../../../examples/experimental/speculative_decoding)
> example, which drives the proven TorchSpec streaming trainer. See
> [Extraction regimes](#extraction-regimes) and [Status & limitations](#status--limitations).

## Background: speculative decoding and EAGLE-3

### Speculative decoding

Autoregressive decoding emits one token per target-model forward pass, which is the
main latency and throughput bottleneck for large models. Speculative decoding
accelerates generation **without changing the output**: a small **draft** model
proposes several candidate next tokens, and the **target** model verifies them all in
a single forward pass. Tokens that match what the target would have produced are
accepted together; generation continues from the first mismatch. Because every emitted
token is still verified by the target, the output distribution is preserved (the method
is lossless). The key quality metric is the **acceptance length (AL)** — the average
number of tokens accepted per target verification step. AL = 1 means no acceleration;
a strong EAGLE-3 draft on real workloads typically lands around 2.5–3.5.

### EAGLE-3 (and EAGLE-3.1)

EAGLE is a family of *feature-level* draft models. Instead of bolting on an unrelated
small language model, an EAGLE draft is trained against the target model's own internal
representations, which is what makes its proposals so acceptable to the verifier. Across
generations it has improved draft quality and acceptance rate (EAGLE → EAGLE2 → EAGLE3);
**EAGLE-3** combines **low-, mid-, and high-level hidden states** from the target with a
**training-time-test (TTT)** objective — the draft is unrolled several steps during
training so it learns to propose multiple tokens in a row, matching how it is used at
inference. This package trains an **EAGLE-3.1** draft: a small refinement of EAGLE-3 that
adds extra normalization inside the draft head to stabilize cold-start (from-scratch)
training. The draft is a single decoder layer and exports to vLLM's
`LlamaForCausalLMEagle3` serving format.

## Pipeline

```text
           quant/       extraction/
              │             │
              ▼             ▼
data/ ──▶ convert() ──▶ training/ ──▶ export/ ──▶ eval/
```

`quant/` (Quark MXFP4/FP8 target used as the verifier / hidden-state source) feeds
`convert()`; `extraction/` (target hidden states — online / offline / streaming) feeds
`training/`. Each stage is described in [Module layout](#module-layout) below.

## Requirements

- Python 3.10+, PyTorch (ROCm build), `transformers`, `safetensors`, `pyyaml`, `tqdm`.
- For `online`/`streaming` extraction: a vLLM-ROCm build whose worker exposes the
  hidden-state extraction hook.
- For quantized targets: `quark.torch` (MXFP4/FP8 verifier loading).
- Data synthesis (`data/synth.py`) depends only on the standard library + `tqdm`.

## Quickstart — Python API

The public surface is intentionally small:

```python
import quark.experimental.speculative_decoding as qsd

# 1) target -> trainable EAGLE-3 spec model (frozen target verifier + fresh draft)
spec = qsd.convert(
    "Qwen/Qwen3-8B",
    spec_cfg={
        "method": "eagle3",
        "aux_hidden_layers": [2, -3, -1],   # low / mid / high target layers
        "ttt_length": 7,
        "eagle_architecture_config": {"num_hidden_layers": 1, "fc_norm": True, "norm_output": True},
    },
)

# 2) cold-start training (online extraction by default)
qsd.train(spec, data_cfg=qsd.DataConfig(train="data/onpolicy.jsonl", eval="data/eval.jsonl"),
          train_cfg=qsd.TrainConfig(num_epochs=1, output_dir="ckpts/eagle3"))

# 3) export a vLLM-loadable EAGLE-3 draft
qsd.export_hf(spec, "release/draft_hf")
```

Data utilities and evaluation:

```python
qsd.data.synthesize(prompts, target_endpoint, served_model_name, out)   # on-policy data
qsd.data.calibrate_draft_vocab(tokenizer, data, draft_vocab_size=32000) # optional lm_head compression
qsd.eval.acceptance(draft_hf, target, dataset, target_endpoint=...)     # served AL@NST
qsd.eval.throughput_sweep(endpoint, served_model_name, conc=[1,8,32], isl_osl=[(1024,1024)])
```

Serve the exported draft with vLLM:

```bash
vllm serve <target> --speculative-config \
    '{"method":"eagle3","model":"release/draft_hf","num_speculative_tokens":3}'
```

## Quickstart — YAML recipe + CLI

`run.py` chains `convert → train → export_hf → convert_to_vllm`. Pick the target
with a single `--base_model` flag (it defaults to the packaged
`recipes/eagle3_default.yaml`):

```bash
python -m quark.experimental.speculative_decoding.run --base_model Qwen/Qwen3-8B
```

`--base_model` is a friendly alias for `model.target_model_path=`. For anything
else (a different recipe, output dir, epochs, ...) use OmegaConf-style dotlist
overrides — explicit dotlists win over `--base_model`:

```bash
python -m quark.experimental.speculative_decoding.run \
    --config recipes/eagle3_default.yaml \
    --base_model Qwen/Qwen3-8B \
    training.output_dir=ckpts/qwen3-8b-eagle3 training.num_epochs=2
```

A recipe and a hand-built config are interchangeable (they load into the same
dataclasses).

## Module layout

| Path | Purpose |
|----|----|
| `config.py` | Typed configs (`SpecConfig`, `DataConfig`, `TrainConfig`, `InferenceConfig`, `QuantConfig`, ...) — single source of truth for the API. |
| `convert.py` | `convert(target, spec_cfg) -> SpecModel` (frozen target verifier + EAGLE-3 draft). |
| `run.py` | Config-driven entry point (YAML + CLI dotlist overrides). |
| `data/` | On-policy `synthesize`, dataset/tokenization, draft-vocab calibration (`d2t`/`t2d`). |
| `extraction/` | Target hidden-state extraction: `online` / `offline` / `streaming`. |
| `eagle/` | EAGLE-3 draft `modeling_eagle3.py` (vLLM-compatible), `config.py`, TTT `losses.py`. |
| `training/` | Cold-start TTT `trainer.py` + LR `schedule.py`. |
| `export/` | `export_hf` (vLLM `LlamaForCausalLMEagle3`) + `convert_to_vllm` (fold in verifier metadata). |
| `eval/` | `acceptance` (served AL from vLLM `/metrics`) + `throughput_sweep` (per-GPU tok/s). |
| `quant/` | Quark quantization integration (quantized target as verifier; optional draft PTQ/QAT hook). |
| `recipes/` | Ready-to-run YAML recipes. |
| `utils/` | Logging, checkpointing, ROCm env, extraction watchdog. |

## Extraction regimes

All three deliver the same training signal (the target's aux hidden states per
position); they differ in *where* the target runs and *how* features reach the trainer.

| Regime | When | Status |
|---|---|---|
| `online` | Target co-located with the trainer (e.g. Qwen3-8B) | Implemented; the recommended path here. |
| `offline` | Dump hidden states to disk, then train the draft alone | Provides `dump`/`load_shard` primitives; not yet wired into the training loop. |
| `streaming` | A live vLLM serve streams hidden states (large MoE) | Interface + environment checks only; a concrete transport is not implemented — use the TorchSpec-based example for scale. |

## Quark quantization integration

The strongest real-world setup is a **quantized target (MXFP4/FP8) + a speculative
draft**. `quant/integrate.py` loads a Quark-quantized target as the verifier /
hidden-state source (via `quark.torch.import_model_from_safetensors`, falling back to plain HF),
and exposes a hook to optionally quantize the draft itself. This is the Quark-specific
angle of this package. See `recipes/eagle3_mxfp4_moe.yaml`.

## Evaluation

- **Acceptance length (AL)** — quality/diagnostic. `eval/acceptance.py` drives a running
  vLLM speculative serve and reads the real AL from the engine's spec-decode
  Prometheus `/metrics` (served AL is the metric to trust; in-training proxies overestimate).
- **Throughput** — the deployment/SLA metric. `eval/throughput_sweep.py` sweeps
  concurrency × (ISL, OSL) and reports tokens/s per GPU.

## Recipes

| Recipe | Target | Extraction |
|---|---|---|
| `recipes/eagle3_default.yaml` | small/medium dense (e.g. Qwen3-8B), full vocab | `online` |
| `recipes/eagle3_mxfp4_moe.yaml` | large Quark MXFP4 MoE (e.g. MiniMax-M3) | `streaming` |

## Relationship to the example and TorchSpec

- [`examples/experimental/speculative_decoding`](../../../examples/experimental/speculative_decoding)
  is the runnable, end-to-end **reproducible** quickstart (`run_all.sh --base_model
  <hf-id>`, default Qwen3-8B). It drives the proven TorchSpec streaming trainer and
  produces a measured speedup today; it does **not** import this library.
- This package is the **Quark-native reference implementation** of the same pipeline,
  whose export format matches vLLM and whose distinguishing feature is Quark
  quantization integration.

## Status & limitations

- **Experimental.** APIs may change.
- The draft is a **single EAGLE-3 layer** (`num_hidden_layers` must be 1; the vLLM
  `LlamaForCausalLMEagle3` serving format is single-layer). Other values raise.
- `online` extraction is the implemented training path; `offline` is partial and
  `streaming` is an interface stub (see above).
- Export is byte-validated against vLLM; the native trainer is not yet scale-validated
  here — use the example for a reproduced speedup.

## License

Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT.
