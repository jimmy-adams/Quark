#!/usr/bin/env bash
# EAGLE-3 speculative decoding, end to end on one 8x AMD Instinct node:
#   on-policy data -> cold-start training -> convert -> measured speedup.
#
# Prereq (one time):  bash scripts/00_setup.sh --base_model <hf-id>
#
# Usage:
#   bash run_all.sh                                  # full run, default target Qwen/Qwen3-8B
#   bash run_all.sh --base_model Qwen/Qwen3-8B       # pick any HF causal-LM target
#   PROFILE=quick bash run_all.sh --base_model ...   # fast plumbing check (~30-40m)
#
# Handy knobs (all optional, via env):
#   NUM_PROMPTS=  EPOCHS=  EVAL_N=  BENCH_N=          # override profile defaults
#   CHAT_TEMPLATE=qwen                                # TorchSpec chat template family
#   SKIP_DATA=1   SKIP_TRAIN=1  SKIP_BENCH=1          # reuse earlier phases
set -euo pipefail
cd "$(dirname "$0")"
EX_DIR="$(pwd)"

# Parse --base_model (optional) before sourcing _common so paths derive from it.
while [ $# -gt 0 ]; do
  case "$1" in
    --base_model) BASE_MODEL="${2:?--base_model needs a value}"; shift 2;;
    --base_model=*) BASE_MODEL="${1#*=}"; shift;;
    -h|--help) echo "usage: [PROFILE=quick] bash run_all.sh [--base_model <hf-id-or-local-dir>]"; exit 0;;
    *) echo "unknown argument: $1 (did you mean --base_model?)" >&2; exit 1;;
  esac
done
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}"
source scripts/_common.sh

# --- Profile: sets sensible defaults you can still override via env ----------
PROFILE="${PROFILE:-full}"
case "$PROFILE" in
  quick) NUM_PROMPTS="${NUM_PROMPTS:-2000}";   EPOCHS="${EPOCHS:-1}"; EVAL_N="${EVAL_N:-64}";  EVAL_INTERVAL=100; BENCH_N="${BENCH_N:-16}";;
  full)  NUM_PROMPTS="${NUM_PROMPTS:-150000}"; EPOCHS="${EPOCHS:-2}"; EVAL_N="${EVAL_N:-256}"; EVAL_INTERVAL=500; BENCH_N="${BENCH_N:-40}";;
  *) die "unknown PROFILE='$PROFILE' (use 'full' or 'quick').";;
esac
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen}"   # non-Qwen targets: set to the matching family

# Everything below is derived from the target model (see scripts/_common.sh).
OUT_DIR="outputs/${MODEL_SLUG}-eagle3"          # training checkpoints (host path)
RELEASE_DIR="release/${MODEL_SLUG}_eagle3_hf"   # vLLM-loadable draft (host path)
DRAFT_CFG="outputs/draft_config.json"           # derived draft architecture (host path)
DATA_ALL="data/onpolicy_all.jsonl"
TRAIN="data/onpolicy_train.jsonl"
EVAL="data/onpolicy_eval.jsonl"

preflight_run
trap cleanup_containers EXIT INT TERM
mkdir -p data outputs release cache

info "target=$BASE_MODEL  profile=$PROFILE  prompts=$NUM_PROMPTS  epochs=$EPOCHS  eval=$EVAL_N  bench=$BENCH_N  image=$IMG"
[ "$PROFILE" = quick ] && warn "QUICK is a plumbing check on tiny data — expect a LOW acceptance length / speedup. Use the full run for real numbers."

# Draft architecture config: reuse the validated Qwen3-8B JSON, else derive one
# from the target's config.json (width / heads / vocab must match the target).
if [ "$MODEL_NAME" = "Qwen3-8B" ] && [ -f configs/qwen3_8b_eagle3_draft.json ]; then
  info "draft config: reusing validated configs/qwen3_8b_eagle3_draft.json"
  cp configs/qwen3_8b_eagle3_draft.json "$DRAFT_CFG"
else
  info "draft config: deriving from $MODEL_NAME/config.json -> $DRAFT_CFG"
  docker run --rm -v "$MODELS":/models -v "$EX_DIR":/workspace -w /workspace --entrypoint python3 "$IMG" \
    scripts/make_draft_config.py --target "$MODEL" --out "/workspace/$DRAFT_CFG"
fi

# --- Phase 1: prompts + on-policy data (8 target serves on GPU0-7) ----------
if [ "${SKIP_DATA:-0}" != "1" ]; then
  info "Phase 1/4: on-policy data generation ($NUM_PROMPTS prompts)"
  docker run --rm -v "$EX_DIR":/workspace -w /workspace --entrypoint python3 "$IMG" \
    scripts/prepare_prompts.py --n "$NUM_PROMPTS" --out data/prompts.jsonl
  SRV=""; for i in 0 1 2 3 4 5 6 7; do GPUS=$i bash scripts/serve_target.sh qsd-gen-$i $((8000+i)) 1 >/dev/null; SRV="$SRV,localhost:$((8000+i))"; done
  SRV="${SRV#,}"; info "waiting for 8 target serves to load $MODEL_NAME..."; wait_ready "$SRV"
  bash scripts/gen_data.sh data/prompts.jsonl "$DATA_ALL" "$SRV"
  rc="$(follow_until_exit qsd-gen 30)"; [ "$rc" = 0 ] || die "data generation failed (exit $rc). See: docker logs qsd-gen"
  for i in 0 1 2 3 4 5 6 7; do docker rm -f qsd-gen-$i >/dev/null 2>&1; done
  docker rm -f qsd-gen >/dev/null 2>&1 || true
  # split train/eval (eval size kept a multiple of 8)
  docker run --rm -v "$EX_DIR":/workspace -w /workspace --entrypoint python3 "$IMG" -c "
import json,random
rows=[l for l in open('$DATA_ALL') if l.strip()]
assert len(rows) > $EVAL_N, f'only {len(rows)} rows; need > $EVAL_N for eval split'
random.Random(0).shuffle(rows)
open('$EVAL','w').writelines(rows[:$EVAL_N])
open('$TRAIN','w').writelines(rows[$EVAL_N:])
print('train',len(rows)-$EVAL_N,'eval',$EVAL_N)"
else
  info "Phase 1/4: skipped (SKIP_DATA=1) — reusing $TRAIN / $EVAL"
  [ -f "$TRAIN" ] || die "no training data found; run without SKIP_DATA=1 first."
fi

# --- Phase 2: cold-start EAGLE-3 training (8 GPUs, streaming) ----------------
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  info "Phase 2/4: cold-start EAGLE-3 training ($EPOCHS epoch(s))"
  # Derive an active config from the recipe: point it at this target + draft config,
  # set the output dir / data paths, and apply the per-profile epochs & eval interval.
  sed -e "s#^\(\s*target_model_path:\).*#\1 ${MODEL}#" \
      -e "s#^\(\s*draft_model_config:\).*#\1 /workspace/${DRAFT_CFG}#" \
      -e "s#^\(\s*train_data_path:\).*#\1 /workspace/${TRAIN}#" \
      -e "s#^\(\s*eval_data_path:\).*#\1 /workspace/${EVAL}#" \
      -e "s#^\(output_dir:\).*#\1 /workspace/${OUT_DIR}#" \
      -e "s/^\(\s*chat_template:\).*/\1 ${CHAT_TEMPLATE}/" \
      -e "s/^\(\s*num_epochs:\).*/\1 ${EPOCHS}/" \
      -e "s/^\(\s*eval_interval:\).*/\1 ${EVAL_INTERVAL}/" \
      configs/qwen3_8b_eagle3.yaml > outputs/active_config.yaml
  bash scripts/train.sh outputs/active_config.yaml qsd-train
  rc="$(follow_until_exit qsd-train 120)"; [ "$rc" = 0 ] || die "training failed (exit $rc). See: docker logs qsd-train"
else
  info "Phase 2/4: skipped (SKIP_TRAIN=1) — reusing checkpoints in $OUT_DIR/"
fi

# --- Phase 3: convert best checkpoint to a vLLM draft -----------------------
info "Phase 3/4: convert checkpoint -> vLLM draft"
ITER="$(ls -d ${OUT_DIR}/checkpoints/iter_* 2>/dev/null | sort | tail -1)"
[ -n "$ITER" ] || die "no checkpoint found under ${OUT_DIR}/checkpoints/"
DRAFT_CONFIG="/workspace/${DRAFT_CFG}" bash scripts/convert.sh "${ITER#"$EX_DIR/"}" "$RELEASE_DIR"

# --- Phase 4: baseline + spec serves, measure speedup ----------------------
if [ "${SKIP_BENCH:-0}" != "1" ]; then
  info "Phase 4/4: baseline vs speculative speedup ($BENCH_N prompts)"
  GPUS=0 bash scripts/serve_target.sh qsd-base 8000 1 >/dev/null
  GPUS=1 bash scripts/serve_spec.sh   qsd-spec 8100 "$RELEASE_DIR" 1 3 >/dev/null
  info "waiting for baseline + spec serves..."; wait_ready "localhost:8000,localhost:8100"
  docker run --rm --network=host -v "$EX_DIR":/workspace -w /workspace --entrypoint python3 "$IMG" \
    scripts/bench.py --eval "$EVAL" --model "$SERVED_NAME" --baseline-port 8000 --spec-port 8100 --n "$BENCH_N"
  docker rm -f qsd-base qsd-spec >/dev/null 2>&1
else
  info "Phase 4/4: skipped (SKIP_BENCH=1)"
fi

info "Done. vLLM-loadable draft: $(_c '1;32' "$EX_DIR/$RELEASE_DIR")"
[ "$PROFILE" = quick ] && info "Plumbing verified. Now run the full pipeline for real numbers:  bash run_all.sh --base_model $BASE_MODEL"
