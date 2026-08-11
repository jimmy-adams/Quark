#!/usr/bin/env bash
# Generate on-policy data (the target model regenerates the responses).
# Assumes N target serves are up on localhost:PORT.. (see run_all.sh).
# Usage: bash scripts/gen_data.sh <prompts.jsonl> <out.jsonl> <server_csv> [conc] [max_tokens]
set -euo pipefail
cd "$(dirname "$0")/.."
EX_DIR="$(pwd)"
IN="${1:?prompts jsonl (relative to example dir)}"; OUT="${2:?out jsonl}"; SRV="${3:?comma-separated host:port list}"
CONC="${4:-512}"; MAXTOK="${5:-1024}"
IMG="${IMG:-quark-specdec-rocm:latest}"
SERVED_NAME="${SERVED_NAME:-target}"
IFS=',' read -ra S <<< "$SRV"; SRV_ARGS=(--server-address "${S[@]}")

docker rm -f qsd-gen >/dev/null 2>&1 || true
docker run -d --name qsd-gen --network=host -v "$EX_DIR":/workspace -w /workspace \
  --ulimit nofile=1048576:1048576 -e PYTHONPATH=/workspace/TorchSpec \
  --entrypoint python3 "$IMG" TorchSpec/tools/generate_data.py \
    --model "$SERVED_NAME" --temperature 0 --max-tokens "$MAXTOK" --concurrency "$CONC" \
    "${SRV_ARGS[@]}" \
    --input-file-path "/workspace/$IN" --output-file-path "/workspace/$OUT"
echo "launched qsd-gen: $IN -> $OUT. logs: docker logs -f qsd-gen"
