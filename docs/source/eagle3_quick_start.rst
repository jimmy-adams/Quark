.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Speculative Decoding (EAGLE-3) on AMD Instinct
==============================================

.. note::

   You can get the example code after downloading and unzipping ``amd_quark.zip``
   (refer to :doc:`Installation Guide <install>`). This example and the relevant
   files are available at ``/experimental/speculative_decoding``.

   For the Quark-native library API behind this feature, see
   :doc:`EAGLE-3 <eagle3>`.

.. warning::

   Speculative decoding is an **experimental** feature. The scripts, flags, and
   measured numbers described here may change in a future release.

Train an **EAGLE-3 draft** for any Hugging Face causal LM from scratch, export it
to a **vLLM-loadable** draft, deploy it with vLLM speculative decoding on ROCm,
and measure the speedup -- end to end, on a single 8x AMD Instinct node. You pick
the target with a single ``--base_model`` flag; the default is ``Qwen/Qwen3-8B``.

This example wraps the **proven, vLLM-compatible** training path (TorchSpec's
disaggregated EAGLE-3 trainer plus streaming hidden-state extraction), so the
draft it produces loads directly into vLLM as ``LlamaForCausalLMEagle3``.
Everything runs inside one ROCm container image you build in step 0.

.. note::

   This is the validated path. The native
   :doc:`quark.experimental.speculative_decoding <eagle3>`
   library in this repository is a reference implementation of the same pipeline
   and is **not** the execution path here: its from-scratch draft is not yet wired
   to vLLM's EAGLE-3 serving format. This example is what reproduces a real
   speedup today.

Quick start
-----------

.. code-block:: bash

   cd examples/experimental/speculative_decoding

   # One time: TorchSpec + ROCm image + download the target model.
   bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B

   # ~30-40 min: verify the whole pipeline works on tiny data.
   PROFILE=quick bash run_all.sh --base_model Qwen/Qwen3-8B

   # ~4-5 h: full run -> real speedup (Qwen3-8B: AL 2.58, 1.32x).
   bash run_all.sh --base_model Qwen/Qwen3-8B

``--base_model`` takes any Hugging Face repository ID (or a local directory) and
is the only thing you change to target a different model. It defaults to
``Qwen/Qwen3-8B``, so you can also just run ``bash scripts/00_setup.sh`` and
``bash run_all.sh`` with no flags.

``00_setup.sh`` checks your prerequisites first and tells you exactly what is
missing. ``run_all.sh`` prints a live heartbeat for the long phases and a final
baseline-versus-speculative speedup table, then leaves the vLLM draft in
``release/<model>_eagle3_hf``. If you press Ctrl-C, it cleans up its GPU
containers.

Choosing the target model
~~~~~~~~~~~~~~~~~~~~~~~~~

The target is chosen entirely by ``--base_model``. Pass the same value to both
commands (any Hugging Face repository ID or local directory; defaults to
``Qwen/Qwen3-8B``):

.. code-block:: bash

   bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B
   bash run_all.sh --base_model Qwen/Qwen3-8B

The draft architecture (width, heads, vocabulary) is **auto-derived** from the
target's ``config.json`` by ``scripts/make_draft_config.py``, so you do not
hand-write a per-model draft config. Two things to know for non-default targets:

- **Chat template.** Set ``CHAT_TEMPLATE=<family>`` to match the target's chat
  format. The default is ``qwen``.
- **Validated target.** The numbers below are for ``Qwen/Qwen3-8B``. Other **dense
  Hugging Face causal LMs** should work with the same flow, but very large, MoE,
  or quantized targets may need tensor-parallelism or memory tuning in
  ``configs/qwen3_8b_eagle3.yaml``.

Pipeline
--------

.. code-block:: text

   prepare prompts -> on-policy data (target generates responses)
      -> cold-start EAGLE-3 training (streaming, 8 GPUs)
      -> convert to vLLM draft -> serve (baseline vs spec) -> measure speedup

Requirements
------------

- A node with **8x AMD Instinct** GPUs (MI300X or MI350X) on ROCm, plus Docker
  with GPU access.
- Internet access, to pull the base vLLM-ROCm image, clone TorchSpec, and
  download the target model.
- About 45 GB of free disk for the model, data, and checkpoints.
  ``00_setup.sh`` warns if disk space is low.

No CUDA or NVIDIA hardware is required. Dependencies (TorchSpec, MIT licensed;
vLLM, Apache-2.0; Mooncake, Apache-2.0) are installed into the image by
``docker/Dockerfile.rocm``.

Reproduction cost (GPUs and time)
---------------------------------

To reproduce the result below (Qwen3-8B, roughly 150k on-policy samples, 2 epochs,
AL 2.58 and 1.32x speedup) you need **one 8x AMD Instinct node**, measured on 8x
MI350X. All stages use the same 8 GPUs, so a single node is enough end to end.

.. list-table:: Wall-clock cost per stage
   :header-rows: 1
   :widths: 45 20 35

   * - Stage
     - GPUs
     - Wall-clock (8x MI350X)
   * - One-time setup (build image, download Qwen3-8B)
     -
     - ~30-60 min (network-bound)
   * - On-policy data generation (~150k samples)
     - 8 (8 target serves)
     - ~0.5 h
   * - Cold-start EAGLE-3 training (2 epochs, 9,358 steps)
     - 8 (4 train + 4 extract)
     - ~3-3.5 h
   * - Convert checkpoint to vLLM draft
     - 1 (mostly CPU)
     - a few minutes
   * - Serve baseline and speculative, then benchmark
     - 2
     - ~15-30 min
   * - **End to end (after one-time setup)**
     - **8**
     - **~4-5 h**

Numbers are approximate and scale with prompt length, GPU model, and network
bandwidth. More data or more epochs (for a higher AL and speedup) increase the
data-generation and training time roughly linearly.

Step 0: one-time setup
----------------------

.. code-block:: bash

   cd examples/experimental/speculative_decoding
   bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B   # prereqs, clone TorchSpec, build image, download target

The script is idempotent: rerun it anytime and it skips whatever is already done.
Omit ``--base_model`` to use the default (``Qwen/Qwen3-8B``).

Step 1: verify the pipeline (fast), then run it for real
--------------------------------------------------------

.. code-block:: bash

   PROFILE=quick bash run_all.sh --base_model Qwen/Qwen3-8B   # ~2k samples, 1 epoch (~30-40 min)
   bash run_all.sh --base_model Qwen/Qwen3-8B                 # full: ~150k samples, 2 epochs (~4-5 h)

The ``quick`` profile uses tiny data on purpose: it validates data generation,
training, conversion, serving, and benchmarking end to end in well under an hour,
so you do not discover a bad config three hours in. Its acceptance length and
speedup are low; only the full run produces the numbers below.

Both profiles print a live heartbeat during the long phases and a final speedup
and acceptance length (AL) table. The trained vLLM draft lands in
``release/<model>_eagle3_hf``, for example ``release/qwen3-8b_eagle3_hf``.

Knobs (all optional)
~~~~~~~~~~~~~~~~~~~~

.. list-table:: Flags and environment variables
   :header-rows: 1
   :widths: 20 55 25

   * - Flag or environment variable
     - Meaning
     - Default (full profile)
   * - ``--base_model``
     - Target Hugging Face repository ID or local directory.
     - ``Qwen/Qwen3-8B``
   * - ``CHAT_TEMPLATE``
     - TorchSpec chat-template family.
     - ``qwen``
   * - ``PROFILE``
     - ``full`` or ``quick``.
     - ``full``
   * - ``NUM_PROMPTS``
     - On-policy samples to generate.
     - ``150000``
   * - ``EPOCHS``
     - Training epochs.
     - ``2``
   * - ``EVAL_N``
     - Held-out evaluation prompts (must be a multiple of 8).
     - ``256``
   * - ``BENCH_N``
     - Prompts used in the speedup benchmark.
     - ``40``
   * - ``SKIP_DATA=1``
     - Reuse existing ``data/onpolicy_*.jsonl``.
     -
   * - ``SKIP_TRAIN=1``
     - Reuse checkpoints in ``outputs/``.
     -
   * - ``SKIP_BENCH=1``
     - Stop after producing the draft.
     -

For example, ``SKIP_DATA=1 EPOCHS=3 bash run_all.sh`` retrains for 3 epochs on
data you already generated.

Step by step: what run_all.sh does
----------------------------------

You do not need this section, because ``run_all.sh`` does it all, but here is each
stage if you want to run or debug them individually.

The commands below spell out the default ``Qwen/Qwen3-8B`` target. Export
``BASE_MODEL`` first if your shell is not inside ``run_all.sh``: the
``scripts/*.sh`` helpers source ``scripts/_common.sh``, which derives ``MODEL``,
``MODEL_NAME``, and ``MODEL_SLUG`` from it, so substitute those into the literal
paths below too.

.. code-block:: bash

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

Why these choices (lessons baked in)
------------------------------------

- **On-policy data is the number one lever on AL.** ``gen_data.sh`` regenerates
  every response with the target itself. Off-policy "gold" answers lower AL.
- **Full-vocabulary draft** (``draft_vocab_size == vocab_size``) avoids a
  training-time vocabulary-pruning mapping, so ``convert_to_hf --vllm`` produces a
  clean vLLM draft.
- **Cold-start, streaming extraction.** The draft trains from scratch against the
  target's own hidden states, streamed from live vLLM engines, with no
  terabyte-scale disk dump.
- **Trust served AL, not the training metric.** The in-training ``sim_acc_len``
  overestimates; ``scripts/bench.py`` reports the real served AL from vLLM's
  spec-decode ``/metrics`` endpoint.
- **Enough data matters.** On a fast 8B target the draft must be strong enough
  that its acceptance length beats the drafting overhead. Roughly 150k on-policy
  samples and at least 2 epochs give a clear speedup; more data and more steps
  push it higher.

Results
-------

.. list-table:: Measured on 8x MI350X, Qwen/Qwen3-8B
   :header-rows: 1
   :widths: 30 15 25 30

   * - On-policy samples
     - Epochs
     - Served AL
     - Net speedup (concurrency 1)
   * - ~150k
     - 2
     - **2.58**
     - **1.32x**

Measured with roughly 1K-token prompts, ``num_speculative_tokens=3``, and
temperature 0 (baseline 227 tokens/s, EAGLE-3 300 tokens/s). Numbers depend on the
prompt mix and hardware; read your own ``bench.py`` output. Speculative decoding
helps most at **low concurrency**.

.. note::

   **More on-policy data and/or more training steps (epochs) raise the acceptance
   length and thus the speedup.** Acceptance length is the ceiling on the speedup,
   so if you want a bigger win, run with a larger ``NUM_PROMPTS`` and/or more
   ``EPOCHS``, for example ``NUM_PROMPTS=300000 EPOCHS=3 bash run_all.sh``.

Files
-----

.. list-table:: Files in this example
   :header-rows: 1
   :widths: 35 65

   * - Path
     - Purpose
   * - ``run_all.sh``
     - One command, end to end (``--base_model``, profiles, live progress,
       cleanup).
   * - ``scripts/00_setup.sh``
     - Prerequisite checks, clone TorchSpec, build the image, download
       ``--base_model``.
   * - ``scripts/_common.sh``
     - Shared helpers: derives model paths and slug, preflight, GPU and disk
       checks, cleanup.
   * - ``docker/Dockerfile.rocm``
     - Builds the ROCm image (vLLM-ROCm, TorchSpec dependencies, Mooncake).
   * - ``scripts/prepare_prompts.py``
     - Builds a prompt pool from a public dataset.
   * - ``scripts/make_draft_config.py``
     - Derives the EAGLE-3 draft architecture from the target's ``config.json``.
   * - ``scripts/serve_target.sh``
     - Serves the target model (data generation and baseline).
   * - ``scripts/gen_data.sh``
     - On-policy data generation via TorchSpec's ``generate_data``.
   * - ``scripts/train.sh``
     - Cold-start EAGLE-3 training (TorchSpec, 8 GPUs).
   * - ``scripts/convert.sh``
     - FSDP checkpoint to vLLM ``LlamaForCausalLMEagle3`` draft.
   * - ``scripts/serve_spec.sh``
     - Serves target plus draft (speculative decoding).
   * - ``scripts/bench.py``
     - Baseline versus speculative throughput and served AL.
   * - ``configs/qwen3_8b_eagle3.yaml``
     - TorchSpec training recipe (base recipe; ``run_all.sh`` templates it per
       target).
   * - ``configs/qwen3_8b_eagle3_draft.json``
     - Validated Qwen3-8B draft architecture (other targets are auto-derived).

Generated at run time and Git-ignored: ``TorchSpec/``, ``models/``, ``data/``,
``outputs/`` (including ``active_config.yaml`` and ``draft_config.json``),
``release/``, and ``cache/``.

Troubleshooting
---------------

- ``image '...' not found`` or ``<model> ... not found`` -- run
  ``bash scripts/00_setup.sh --base_model <hf-id>`` first, and use the same
  ``--base_model`` on ``run_all.sh``.
- ``cannot reach the docker daemon`` -- start Docker and make sure your user is in
  the ``docker`` group.
- ``/dev/kfd or /dev/dri is missing`` -- the host has no ROCm GPU access, so
  containers will not see GPUs.
- A serve "did not become ready" -- check ``docker logs <name>`` (for example
  ``qsd-gen-0`` or ``qsd-base``); this is usually an out-of-memory condition or a
  bad ``--max-model-len``.
- Stuck, or want to stop -- press Ctrl-C; ``run_all.sh`` removes its own ``qsd-*``
  containers on exit. To clear them manually, run
  ``docker rm -f $(docker ps -aq --filter name=qsd-)``.
- Rerun cheaply -- ``SKIP_DATA=1`` and ``SKIP_TRAIN=1`` reuse prior phases so you
  do not repeat the expensive ones.
