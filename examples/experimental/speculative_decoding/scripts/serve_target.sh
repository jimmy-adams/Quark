#!/usr/bin/env bash
# Serve the target model with vLLM on ROCm (plain) for data-gen or the no-spec baseline.
# Usage: GPUS=0 bash scripts/serve_target.sh <name> <port> [tp] [extra vllm args...]
set -euo pipefail
cd "$(dirname "$0")/.."
# Provides EX_DIR / IMG / MODELS / SERVED_NAME and derives MODEL from BASE_MODEL,
# so running this script directly honours BASE_MODEL exactly like run_all.sh does.
# Any of those already exported (e.g. by run_all.sh) still wins.
source scripts/_common.sh
NAME="${1:?name}"; PORT="${2:?port}"; TP="${3:-1}"; shift 3 || true

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" \
  --network=host --ipc=host --shm-size 16G \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$MODELS":/models -v "$EX_DIR":/workspace \
  ${GPUS:+-e CUDA_VISIBLE_DEVICES=$GPUS} \
  -e VLLM_ROCM_USE_AITER=1 \
  --entrypoint vllm "$IMG" \
  serve "$MODEL" --served-model-name "$SERVED_NAME" --trust-remote-code \
    --tensor-parallel-size "$TP" --max-model-len 8192 \
    --host 0.0.0.0 --port "$PORT" "$@"
echo "launched $NAME (gpus=${GPUS:-all} port=$PORT). logs: docker logs -f $NAME"
