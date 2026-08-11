# Speculative Decoding (EAGLE-3) on AMD Instinct

Train an **EAGLE-3 draft** for any Hugging Face causal LM from scratch, export it
to a **vLLM-loadable** draft, deploy it with vLLM speculative decoding on ROCm,
and measure the speedup — end to end, on a single 8x AMD Instinct node. You pick
the target with a single `--base_model` flag; the default is `Qwen/Qwen3-8B`.

This example wraps the **proven, vLLM-compatible** training path (TorchSpec's
disaggregated EAGLE-3 trainer + streaming hidden-state extraction), so the draft
it produces loads directly into vLLM as `LlamaForCausalLMEagle3`. Everything runs
inside one ROCm container image you build in step 0.

## TL;DR

```bash
cd examples/experimental/speculative_decoding

# One time: TorchSpec + ROCm image + download the target model.
bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B

# ~30-40 min: verify the whole pipeline works on tiny data.
PROFILE=quick bash run_all.sh --base_model Qwen/Qwen3-8B

# ~4-5 h: full run -> real speedup (Qwen3-8B: AL 2.58, 1.32x).
bash run_all.sh --base_model Qwen/Qwen3-8B
```

`--base_model` takes any Hugging Face repo id (or a local dir) and is the only
thing you change to target a different model — it defaults to `Qwen/Qwen3-8B`, so
you can also just run `bash scripts/00_setup.sh` and `bash run_all.sh` with no
flags. `00_setup.sh` checks your prerequisites first and tells you exactly what's
missing. `run_all.sh` prints a live heartbeat for the long phases and a final
baseline-vs-speculative speedup table, then leaves the vLLM draft in
`release/<model>_eagle3_hf`. If you Ctrl-C, it cleans up its GPU containers.

### Choosing the target model

The target is chosen entirely by `--base_model`; pass the same value to both
commands (any Hugging Face repo id or local dir, defaults to `Qwen/Qwen3-8B`):

```bash
bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B
bash run_all.sh --base_model Qwen/Qwen3-8B
```

The draft architecture (width, heads, vocab) is **auto-derived** from the
target's `config.json` (`scripts/make_draft_config.py`), so you don't hand-write a
per-model draft config. Two things to know for non-default targets:

- **Chat template**: set `CHAT_TEMPLATE=<family>` to match the target's chat
  format; the default is `qwen`.
- **Validated target**: the numbers below are for `Qwen/Qwen3-8B`. Other **dense
  HF causal LMs** should work with the same flow; very large, MoE, or quantized
  targets may need TP / memory tuning in `configs/qwen3_8b_eagle3.yaml`.

> Status: this is the validated path. The native `quark.experimental.speculative_decoding`
> library in this repo is a reference implementation of the same pipeline and is
> **not** the execution path here (its from-scratch draft is not yet wired to
> vLLM's EAGLE-3 serving format). This example is what reproduces a real speedup today.

## Pipeline

```text
prepare prompts -> on-policy data (target generates responses)
   -> cold-start EAGLE-3 training (streaming, 8 GPUs)
   -> convert to vLLM draft -> serve (baseline vs spec) -> measure speedup
```

## Requirements

- A node with **8x AMD Instinct** GPUs (MI300X/MI350X) on ROCm + Docker with GPU access.
- Internet (to pull the base vLLM-ROCm image, clone TorchSpec, download the target model).
- ~45 GB free disk for the model + data + checkpoints (`00_setup.sh` warns if low).

No CUDA/NVIDIA required. Dependencies (TorchSpec MIT, vLLM Apache-2.0, Mooncake
Apache-2.0) are installed into the image by `docker/Dockerfile.rocm`.

## Reproduction cost (GPUs + time)

To reproduce the result below (Qwen3-8B, ~150k on-policy samples, 2 epochs, AL
2.58 / 1.32x) you need **one 8x AMD Instinct node** (measured on 8x MI350X). All
stages use the same 8 GPUs, so a single node is enough end to end.

| Stage | GPUs | Wall-clock (8x MI350X) |
|---|---|---|
| One-time setup (build image + download Qwen3-8B) | — | ~30-60 min (network-bound) |
| On-policy data generation (~150k) | 8 (8 target serves) | ~0.5 h |
| Cold-start EAGLE-3 training (2 epochs, 9,358 steps) | 8 (4 train + 4 extract) | ~3-3.5 h |
| Convert checkpoint -> vLLM draft | 1 (mostly CPU) | a few min |
| Serve baseline + spec, benchmark | 2 | ~15-30 min |
| **End to end (after one-time setup)** | **8** | **~4-5 h** |

Numbers are approximate and scale with prompt length, GPU model, and network.
More data or more epochs (for higher AL / speedup) increase the data-gen and
training time roughly linearly.

## 0. One-time setup

```bash
cd examples/experimental/speculative_decoding
bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B   # prereqs, clone TorchSpec, build image, download target
```

It is idempotent: rerun it anytime — it skips whatever is already done. Omit
`--base_model` to use the default (`Qwen/Qwen3-8B`).

## 1. Verify the pipeline (fast), then run it for real

```bash
PROFILE=quick bash run_all.sh --base_model Qwen/Qwen3-8B   # ~2k samples, 1 epoch (~30-40 min)
bash run_all.sh --base_model Qwen/Qwen3-8B                 # full: ~150k samples, 2 epochs (~4-5 h)
```

`quick` uses tiny data on purpose: it validates data-gen -> train -> convert ->
serve -> benchmark end to end in well under an hour so you don't discover a bad
config 3 hours in. Its acceptance length / speedup will be low; only the full
run produces the numbers below.

Both profiles print a live heartbeat during the long phases and a final
speedup + acceptance length (AL) table. The trained vLLM draft lands in
`release/<model>_eagle3_hf` (e.g. `release/qwen3-8b_eagle3_hf`).

### Knobs (all optional)

| Flag / Env | Meaning | Default (full) |
|---|---|---|
| `--base_model` | target HF repo id or local dir | `Qwen/Qwen3-8B` |
| `CHAT_TEMPLATE` | TorchSpec chat-template family | `qwen` |
| `PROFILE` | `full` or `quick` | `full` |
| `NUM_PROMPTS` | on-policy samples to generate | `150000` |
| `EPOCHS` | training epochs | `2` |
| `EVAL_N` | held-out eval prompts (multiple of 8) | `256` |
| `BENCH_N` | prompts used in the speedup benchmark | `40` |
| `SKIP_DATA=1` | reuse `data/onpolicy_*.jsonl` | — |
| `SKIP_TRAIN=1` | reuse checkpoints in `outputs/` | — |
| `SKIP_BENCH=1` | stop after producing the draft | — |

Example: `SKIP_DATA=1 EPOCHS=3 bash run_all.sh` retrains for 3 epochs on data you
already generated.

## Step by step (what run_all.sh does)

You don't need this — `run_all.sh` does it all — but here is each stage if you
want to run or debug them individually:

The commands below spell out the default `Qwen/Qwen3-8B` target. Export
`BASE_MODEL` first if your shell isn't inside `run_all.sh` — the `scripts/*.sh`
helpers source `scripts/_common.sh`, which derives `MODEL`, `MODEL_NAME` and
`MODEL_SLUG` from it (so substitute those into the literal paths below too):

```bash
# 0) derive the draft architecture from the target's config.json
docker run --rm -v "$PWD/models":/models -v "$PWD":/workspace -w /workspace --entrypoint python3 quark-specdec-rocm:latest \
    scripts/make_draft_config.py --target /models/Qwen3-8B --out outputs/draft_config.json

# 1) prompts + on-policy data: 8 target serves (GPU0-7) regenerate responses
docker run --rm -v "$PWD":/workspace -w /workspace --entrypoint python3 quark-specdec-rocm:latest \
    scripts/prepare_prompts.py --n 150000 --out data/prompts.jsonl
for i in 0 1 2 3 4 5 6 7; do GPUS=$i bash scripts/serve_target.sh qsd-gen-$i $((8000+i)) 1; done
bash scripts/gen_data.sh data/prompts.jsonl data/onpolicy_all.jsonl \
    localhost:8000,localhost:8001,localhost:8002,localhost:8003,localhost:8004,localhost:8005,localhost:8006,localhost:8007
# (then split into data/onpolicy_{train,eval}.jsonl)

# 2) cold-start EAGLE-3 training (4 vLLM extraction + 4 FSDP, streaming)
bash scripts/train.sh outputs/active_config.yaml qsd-train

# 3) convert best checkpoint -> vLLM draft (LlamaForCausalLMEagle3)
DRAFT_CONFIG=/workspace/outputs/draft_config.json \
    bash scripts/convert.sh outputs/qwen3-8b-eagle3/checkpoints/iter_XXXXXXX release/qwen3-8b_eagle3_hf

# 4) serve baseline + spec, measure speedup + AL
GPUS=0 bash scripts/serve_target.sh qsd-base 8000 1
GPUS=1 bash scripts/serve_spec.sh   qsd-spec 8100 release/qwen3-8b_eagle3_hf 1 3
python3 scripts/bench.py --eval data/onpolicy_eval.jsonl --model target --baseline-port 8000 --spec-port 8100
```

## Why these choices (lessons baked in)

- **On-policy data is the #1 lever on AL** — `gen_data.sh` regenerates every
  response with the target itself. Off-policy "gold" answers lower AL.
- **Full-vocab draft** (`draft_vocab_size == vocab_size`) — avoids a training-time
  vocab-pruning mapping, so `convert_to_hf --vllm` produces a clean vLLM draft.
- **Cold-start, streaming extraction** — the draft trains from scratch against the
  target's own hidden states streamed from live vLLM engines (no TB-scale disk dump).
- **Trust served AL, not the training metric** — the in-training `sim_acc_len`
  overestimates; `scripts/bench.py` reports the real served AL from vLLM's
  spec-decode `/metrics`.
- **Enough data matters** — on a fast 8B target the draft must be strong enough
  that its acceptance length beats the drafting overhead; ~150k on-policy samples
  and >=2 epochs give a clear speedup. More data / more steps push it higher.

## Results

| On-policy samples | Epochs | Served AL | Net speedup (concurrency 1) |
|---|---|---|---|
| ~150k | 2 | **2.58** | **1.32x** |

Measured on 8x MI350X, Qwen3-8B, roughly 1K-token prompts, `num_speculative_tokens=3`,
temp 0 (baseline 227 tok/s -> EAGLE-3 300 tok/s). Numbers depend on prompt mix
and hardware; read your own `bench.py` output. Speculative decoding helps most at
**low concurrency**.

> Note: **more on-policy data and/or more training steps (epochs) raise the
> acceptance length and thus the speedup.** Acceptance length is the ceiling on
> the speedup, so if you want a bigger win, run with a larger `NUM_PROMPTS`
> and/or more `EPOCHS` (e.g. `NUM_PROMPTS=300000 EPOCHS=3 bash run_all.sh`).

## Files

| Path | Purpose |
|----|----|
| `run_all.sh` | one command, end to end (`--base_model`, profiles, live progress, cleanup) |
| `scripts/00_setup.sh` | prereq checks, clone TorchSpec, build image, download `--base_model` |
| `scripts/_common.sh` | shared helpers: derives model paths/slug, preflight, GPU/disk checks, cleanup |
| `docker/Dockerfile.rocm` | builds the ROCm image (vLLM-ROCm + TorchSpec deps + Mooncake) |
| `scripts/prepare_prompts.py` | build a prompt pool from a public dataset |
| `scripts/make_draft_config.py` | derive the EAGLE-3 draft architecture from the target's `config.json` |
| `scripts/serve_target.sh` | serve the target model (data-gen / baseline) |
| `scripts/gen_data.sh` | on-policy data generation via TorchSpec's generate_data |
| `scripts/train.sh` | cold-start EAGLE-3 training (TorchSpec, 8 GPUs) |
| `scripts/convert.sh` | FSDP checkpoint -> vLLM `LlamaForCausalLMEagle3` draft |
| `scripts/serve_spec.sh` | serve target + draft (speculative decoding) |
| `scripts/bench.py` | baseline vs spec throughput + served AL |
| `configs/qwen3_8b_eagle3.yaml` | TorchSpec training recipe (base recipe; `run_all.sh` templates it per target) |
| `configs/qwen3_8b_eagle3_draft.json` | validated Qwen3-8B draft architecture (other targets are auto-derived) |

Generated at runtime (git-ignored): `TorchSpec/`, `models/`, `data/`,
`outputs/` (incl. `active_config.yaml` + `draft_config.json`), `release/`, `cache/`.

## Troubleshooting

- **`image '...' not found` / `<model> ... not found`** — run `bash scripts/00_setup.sh --base_model <hf-id>` first (use the same `--base_model` on `run_all.sh`).
- **`cannot reach the docker daemon`** — start Docker and make sure your user is in the `docker` group.
- **`/dev/kfd or /dev/dri is missing`** — the host has no ROCm GPU access; containers won't see GPUs.
- **A serve "did not become ready"** — check `docker logs <name>` (e.g. `qsd-gen-0`, `qsd-base`); usually OOM or a bad `--max-model-len`.
- **Stuck / want to stop** — press Ctrl-C; `run_all.sh` removes its own `qsd-*` containers on exit. To clear them manually: `docker rm -f $(docker ps -aq --filter name=qsd-)`.
- **Rerun cheaply** — `SKIP_DATA=1` / `SKIP_TRAIN=1` reuse prior phases so you don't repeat the expensive ones.
