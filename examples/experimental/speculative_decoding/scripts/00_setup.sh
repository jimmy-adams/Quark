#!/usr/bin/env bash
# One-time setup for the EAGLE-3 example:
#   1) check prerequisites (docker, git, ROCm devices, disk)
#   2) clone TorchSpec (the proven EAGLE-3 training core)
#   3) build the ROCm training/serving image
#   4) download the target ("base") model once
#
# Usage (from the example dir):
#   bash scripts/00_setup.sh                                  # default target: Qwen/Qwen3-8B
#   bash scripts/00_setup.sh --base_model Qwen/Qwen3-8B       # pick any HF causal-LM target
set -euo pipefail
cd "$(dirname "$0")/.."
EX_DIR="$(pwd)"

# Parse --base_model (optional) before sourcing _common so MODEL/paths derive from it.
while [ $# -gt 0 ]; do
  case "$1" in
    --base_model) BASE_MODEL="${2:?--base_model needs a value}"; shift 2;;
    --base_model=*) BASE_MODEL="${1#*=}"; shift;;
    -h|--help) echo "usage: bash scripts/00_setup.sh [--base_model <hf-id-or-local-dir>]"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 1;;
  esac
done
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}"
source scripts/_common.sh

info "Step 0/3: checking prerequisites"
preflight_setup

# 1) TorchSpec (MIT) — the proven EAGLE-3 training core (vLLM-loadable drafts).
if [ -d TorchSpec/.git ]; then
  info "Step 1/3: TorchSpec already cloned — skipping"
else
  info "Step 1/3: cloning TorchSpec"
  git clone https://github.com/lightseekorg/TorchSpec.git
fi

# 2) Build the ROCm training/serving image (vLLM-ROCm + TorchSpec deps + Mooncake stub).
info "Step 2/3: building image $IMG (cached layers make repeat runs fast)"
docker build -f docker/Dockerfile.rocm -t "$IMG" docker/

# 3) Download the target model once (classic HTTPS path; xet disabled to avoid CAS 401s).
mkdir -p "$MODELS"
if [ -f "$MODELS/$MODEL_NAME/config.json" ]; then
  info "Step 3/3: $MODEL_NAME already present under $MODELS — skipping"
else
  info "Step 3/3: downloading $BASE_MODEL -> $MODELS/$MODEL_NAME (one time)"
  docker run --rm -v "$MODELS":/models -e HF_HUB_DISABLE_XET=1 --entrypoint python3 "$IMG" -c \
    "from huggingface_hub import snapshot_download; snapshot_download('$BASE_MODEL', local_dir='/models/$MODEL_NAME', ignore_patterns=['*.pth','original/*','*.gguf'])"
fi

echo
info "Setup complete.  BASE_MODEL=$BASE_MODEL  IMG=$IMG  MODELS=$MODELS"
info "Next (pass the same --base_model you used here):"
echo "    PROFILE=quick bash run_all.sh --base_model $BASE_MODEL   # ~30-40 min: verify the whole pipeline end to end"
echo "    bash run_all.sh --base_model $BASE_MODEL                 # ~4-5 h:   full run for real speedup numbers"
