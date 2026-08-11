#!/usr/bin/env bash
# Cold-start EAGLE-3 training via TorchSpec (streaming extraction), all 8 GPUs.
# Usage: bash scripts/train.sh [config] [name]
set -euo pipefail
cd "$(dirname "$0")/.."
EX_DIR="$(pwd)"
CFG="${1:-configs/qwen3_8b_eagle3.yaml}"; NAME="${2:-qsd-train}"
IMG="${IMG:-quark-specdec-rocm:latest}"
MODELS="${MODELS:-$EX_DIR/models}"

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" \
  --network=host --ipc=host --shm-size 64G \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$MODELS":/models -v "$EX_DIR":/workspace -w /workspace \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  -e VLLM_ATTENTION_BACKEND=TRITON_ATTN -e MC_STORE_MEMCPY=0 \
  -e TORCHINDUCTOR_CACHE_DIR=/workspace/cache/compiled_kernels \
  -e PYTHONPATH=/workspace/TorchSpec \
  --entrypoint python3 "$IMG" -m torchspec.train_entry --config "$CFG"
echo "launched $NAME (cfg=$CFG). logs: docker logs -f $NAME"
