#!/usr/bin/env bash
# Convert the FSDP checkpoint to a vLLM-loadable HF draft (LlamaForCausalLMEagle3).
# Full-vocab draft -> no vocab-pruning mapping needed.
# Usage: [BASE_MODEL=<hf-id>] [DRAFT_CONFIG=/workspace/<draft>.json] \
#            bash scripts/convert.sh <iter_dir> <out_dir>
#   e.g. bash scripts/convert.sh outputs/qwen3-8b-eagle3/checkpoints/iter_0001420 release/qwen3-8b_eagle3_hf
set -euo pipefail
cd "$(dirname "$0")/.."
# See serve_target.sh: this is what makes BASE_MODEL effective outside run_all.sh.
source scripts/_common.sh
ITER="${1:?checkpoint iter dir (relative to example)}"; OUT="${2:?output dir}"
# Draft architecture (container path). The default is the target-derived config that
# 00_setup/run_all write via make_draft_config.py; a stale per-model default here
# would silently convert against the wrong architecture.
DRAFT_CONFIG="${DRAFT_CONFIG:-/workspace/outputs/draft_config.json}"

docker run --rm --network=host -v "$MODELS":/models -v "$EX_DIR":/workspace -w /workspace \
  -e PYTHONPATH=/workspace/TorchSpec --entrypoint python3 "$IMG" \
  TorchSpec/tools/convert_to_hf.py \
    --input-dir "/workspace/$ITER/model" \
    --output-dir "/workspace/$OUT" \
    --config "$DRAFT_CONFIG" \
    --target-model-path "$MODEL" \
    --trust-remote-code --vllm --force
echo "converted -> $OUT"
