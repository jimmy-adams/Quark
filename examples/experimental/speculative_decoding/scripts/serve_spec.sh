#!/usr/bin/env bash
# Serve the target model WITH the trained EAGLE-3 draft (speculative decoding).
# Usage: GPUS=1 bash scripts/serve_spec.sh <name> <port> <draft_dir> [tp] [nst]
set -euo pipefail
cd "$(dirname "$0")/.."
# See serve_target.sh: this is what makes BASE_MODEL effective outside run_all.sh.
source scripts/_common.sh
NAME="${1:?name}"; PORT="${2:?port}"; DRAFT="${3:?draft dir (host path under example)}"; TP="${4:-1}"; NST="${5:-3}"
# DRAFT is given relative to the example dir; it maps to /workspace/... in the container.
DRAFT_CONTAINER="/workspace/${DRAFT#"$EX_DIR/"}"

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
    --host 0.0.0.0 --port "$PORT" \
    --speculative-config "{\"method\":\"eagle3\",\"model\":\"${DRAFT_CONTAINER}\",\"num_speculative_tokens\":${NST}}"
echo "launched $NAME (spec, port=$PORT, nst=$NST, draft=$DRAFT_CONTAINER). logs: docker logs -f $NAME"
