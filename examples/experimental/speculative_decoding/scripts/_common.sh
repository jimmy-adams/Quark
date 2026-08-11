#!/usr/bin/env bash
# Shared helpers for the Qwen3-8B EAGLE-3 example (sourced by the other scripts).
# Provides: colored logging, prerequisite checks, GPU/disk detection, a friendly
# "wait for serves", a heartbeat log-follower, and container cleanup on exit.

# Resolve the example root regardless of where the caller cd'd to.
: "${EX_DIR:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${IMG:=quark-specdec-rocm:latest}"
: "${MODELS:=$EX_DIR/models}"
# Target ("base") model. Override with `--base_model <hf-id-or-local-dir>` on
# 00_setup.sh / run_all.sh, or with the BASE_MODEL env var. Everything else
# (weights dir, draft config, output/release names) is derived from it.
: "${BASE_MODEL:=Qwen/Qwen3-8B}"
MODEL_NAME="$(basename "$BASE_MODEL")"     # e.g. Qwen3-8B
: "${MODEL:=/models/$MODEL_NAME}"          # container path to the target weights
: "${SERVED_NAME:=target}"                 # vLLM served-model-name alias (model-agnostic)
# Lowercase, filesystem-safe slug used for output/release dir names (e.g. qwen3-8b).
MODEL_SLUG="$(printf '%s' "$MODEL_NAME" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9._-' '-' | sed -E 's/-+/-/g; s/^-//; s/-$//')"
# Export so env overrides propagate to the sub-scripts run_all calls.
export EX_DIR IMG MODELS BASE_MODEL MODEL_NAME MODEL SERVED_NAME MODEL_SLUG

_c() { # color helper: _c <code> <text>  (color when stderr is a tty)
  if [ -t 2 ]; then printf '\033[%sm%s\033[0m' "$1" "$2"; else printf '%s' "$2"; fi
}
# All human-facing logs go to stderr so command substitution ($(...)) that reads
# a function's real return value on stdout is never polluted by log lines.
info() { echo "$(_c '1;36' '==>') $*" >&2; }
warn() { echo "$(_c '1;33' 'WARN:') $*" >&2; }
die()  { echo "$(_c '1;31' 'ERROR:') $*" >&2; exit 1; }
have_cmd() { command -v "$1" >/dev/null 2>&1; }

gpu_count() {
  # Prefer rocm-smi (accurate); fall back to counting render nodes. Some hosts
  # expose far more /dev/dri/renderD* nodes than physical GPUs, so rocm-smi wins.
  local n=""
  if have_cmd rocm-smi; then
    n="$(rocm-smi --showid 2>/dev/null | grep -oE 'GPU\[[0-9]+\]' | sort -u | wc -l | tr -d ' ')"
  fi
  if [ -z "$n" ] || [ "$n" = 0 ]; then
    n="$(ls /dev/dri/renderD* 2>/dev/null | wc -l | tr -d ' ')"
  fi
  echo "${n:-0}"
}

# Human-readable free space (GB) at a path.
free_gb() { df -PB1 "$1" 2>/dev/null | awk 'NR==2{printf "%d", $4/1024/1024/1024}'; }

# Prerequisites needed before the one-time setup (docker, git, ROCm devices, disk).
preflight_setup() {
  have_cmd docker || die "docker not found. Install Docker with ROCm GPU access."
  docker info >/dev/null 2>&1 || die "cannot reach the docker daemon (is it running? are you in the 'docker' group?)."
  have_cmd git || die "git not found (needed to clone TorchSpec)."
  { [ -e /dev/kfd ] && [ -e /dev/dri ]; } || \
    warn "/dev/kfd or /dev/dri is missing — ROCm GPUs may not be visible inside containers."
  local g; g="$(gpu_count)"
  info "Detected $g GPU render node(s); $(free_gb "$EX_DIR")GB free at $EX_DIR."
  [ "$(free_gb "$EX_DIR")" -ge 45 ] 2>/dev/null || \
    warn "less than ~45GB free at $EX_DIR — model + data + checkpoints may not fit."
}

# Prerequisites needed before running the pipeline (image + weights + GPUs present).
preflight_run() {
  docker image inspect "$IMG" >/dev/null 2>&1 || \
    die "image '$IMG' not found. Run the one-time setup first:  bash scripts/00_setup.sh --base_model $BASE_MODEL"
  [ -f "$MODELS/$MODEL_NAME/config.json" ] || \
    die "$MODEL_NAME weights not found under $MODELS. Run:  bash scripts/00_setup.sh --base_model $BASE_MODEL"
  [ -d "$EX_DIR/TorchSpec" ] || \
    die "TorchSpec/ not found in the example dir. Run:  bash scripts/00_setup.sh"
  local g; g="$(gpu_count)"
  if [ "${g:-0}" -lt 8 ]; then
    warn "detected $g GPU(s); this example is tuned for an 8-GPU node and may fail or run slowly."
  fi
}

# Poll vLLM /v1/models until every host:port in the CSV answers 200 (or time out).
wait_ready() { # <host:port,host:port,...>  [max_tries]
  local tries="${2:-120}" hp
  IFS=',' read -ra _S <<< "$1"
  for hp in "${_S[@]}"; do
    local ok=0 i
    for ((i=0; i<tries; i++)); do
      if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://$hp/v1/models" 2>/dev/null)" = "200" ]; then
        ok=1; break
      fi
      sleep 5
    done
    [ "$ok" = 1 ] || die "server $hp did not become ready in time. Check: docker logs <name>"
  done
}

# Block until a detached container exits, printing a heartbeat so long phases
# never look "stuck". Returns the container's exit code.
follow_until_exit() { # <container> [heartbeat_secs]
  local name="$1" hb="${2:-60}" t0 el last
  t0="$(date +%s)"
  info "$name is running — live logs:  docker logs -f $name"
  while [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" = "true" ]; do
    sleep "$hb"
    el=$(( ($(date +%s) - t0) / 60 ))
    last="$(docker logs --tail 1 "$name" 2>&1 | tr -d '\r' | tail -1)"
    info "[$name] ~${el}m elapsed — ${last:-（still warming up）}"
  done
  docker inspect -f '{{.State.ExitCode}}' "$name" 2>/dev/null || echo 1
}

# Remove any containers this example may have created (safety net on Ctrl-C / error).
QSD_CONTAINERS="qsd-gen qsd-gen-0 qsd-gen-1 qsd-gen-2 qsd-gen-3 qsd-gen-4 qsd-gen-5 qsd-gen-6 qsd-gen-7 qsd-train qsd-base qsd-spec"
cleanup_containers() { docker rm -f $QSD_CONTAINERS >/dev/null 2>&1 || true; }
