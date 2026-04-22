#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
    echo "Usage: $0 <model_path> <tp_size> <tasks> <num_fewshot> <output_dir> [vllm_version] [vllm_serve_args] [lm_eval_limit] [vllm_env_vars] [lm_eval_batch_size] [lm_eval_model_args_extra] [eval_backend] [gsm8k_num_questions] [vllm_reinstall_from_source] [lm_eval_install] [lm_eval_pip_spec] [eval_ppl] [lm_eval_ppl_model_args_extra]"
}

log_info() {
    echo "[INFO] $*"
}

log_error() {
    echo "[ERROR] $*" >&2
}

log_command() {
    local label="$1"
    shift
    local rendered_cmd=""
    printf -v rendered_cmd '%q ' "$@"
    log_info "${label}: ${rendered_cmd% }"
}

SERVER_PID=""
VLLM_SRC_DIR="${VLLM_SRC_DIR:-/tmp/vllm}"
VLLM_READY_MAX_POLLS="${VLLM_READY_MAX_POLLS:-120}"
VLLM_READY_POLL_INTERVAL_SEC="${VLLM_READY_POLL_INTERVAL_SEC:-10}"
VLLM_GSM8K_EVAL_REF="${VLLM_GSM8K_EVAL_REF:-v0.13.0}"

cleanup() {
    if [ -n "${SERVER_PID}" ]; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}

install_vllm_from_source() {
    local version="$1"
    log_info "Reinstalling vLLM from source (version=${version}) ..."
    pip uninstall vllm -y || true
    rm -rf "${VLLM_SRC_DIR}"
    git clone https://github.com/vllm-project/vllm.git "${VLLM_SRC_DIR}"
    pushd "${VLLM_SRC_DIR}" > /dev/null
    git checkout "${version}"
    pip install -r requirements/rocm.txt
    python setup.py develop
    popd > /dev/null
}

resolve_gsm8k_eval_script() {
    local local_script="${VLLM_SRC_DIR}/tests/evals/gsm8k/gsm8k_eval.py"
    local ref="${VLLM_GSM8K_EVAL_REF}"
    local sanitized_ref="${ref//\//_}"
    local cached_script="/tmp/gsm8k_eval_${sanitized_ref}.py"
    local remote_url="https://raw.githubusercontent.com/vllm-project/vllm/${ref}/tests/evals/gsm8k/gsm8k_eval.py"

    if [ -f "${local_script}" ]; then
        log_info "Using local vLLM gsm8k_eval.py: ${local_script}" >&2
        echo "${local_script}"
        return 0
    fi

    if [ -f "${cached_script}" ]; then
        log_info "Using cached vLLM gsm8k_eval.py: ${cached_script}" >&2
        echo "${cached_script}"
        return 0
    fi

    log_info "Local vLLM gsm8k_eval.py not found; downloading pinned ${ref} script from ${remote_url}" >&2
    if ! curl -fsSL "${remote_url}" -o "${cached_script}"; then
        log_error "Failed to download gsm8k_eval.py from ${remote_url}"
        return 1
    fi
    log_info "Downloaded vLLM gsm8k_eval.py to: ${cached_script}" >&2
    echo "${cached_script}"
}

install_lm_eval() {
    local pip_spec="${1:-lm-eval[api]}"
    log_info "Installing lm-eval via pip spec: ${pip_spec}"
    pip install "${pip_spec}"
}

install_quark_runtime() {
    local workspace_root_dir=""
    local quark_wheel=""
    local python_version=""
    local accelerator_version=""

    workspace_root_dir="${WORKSPACE_ROOT_DIR:-}"
    if [ -z "${workspace_root_dir}" ]; then
        workspace_root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
        log_info "WORKSPACE_ROOT_DIR is not set, fallback to inferred repo root: ${workspace_root_dir}"
    fi

    log_info "Reinstalling Quark runtime for vLLM ..."
    pip uninstall -y amd-quark quark > /dev/null 2>&1 || true

    # Prefer the wheel built in quantization stage for exact version parity.
    # Typical path: <workspace_root_dir>/output_whl/amd_quark-*.whl
    quark_wheel="$(ls -t "${workspace_root_dir}"/output_whl/amd_quark-*.whl 2>/dev/null | head -n 1 || true)"
    if [ -n "${quark_wheel}" ]; then
        log_info "Installing Quark from local wheel: ${quark_wheel}"
        pip install --no-cache-dir "${quark_wheel}"
    elif [ -f "${workspace_root_dir}/tools/ci/install_quark.sh" ]; then
        log_info "Local wheel not found. Calling install_quark_from_current_src from install_quark.sh ..."
        python_version="${PYTHON_VERSION:-$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')}"
        accelerator_version="${ACCELERATOR_VERSION:-rocm}"
        if bash -c '
set -e
source "$1" "$2" "$3" "$4"
install_quark_from_current_src "false" "$3"
' _ "${workspace_root_dir}/tools/ci/install_quark.sh" "${python_version}" "${workspace_root_dir}" "${accelerator_version}"; then
            log_info "Installed Quark via install_quark_from_current_src."
        else
            log_error "install_quark_from_current_src failed and no local Quark wheel is available."
            return 1
        fi
    else
        log_error "Workspace source layout not found and no local Quark wheel is available."
        return 1
    fi

    python3 - << 'PY'
import importlib
q = importlib.import_module("quark")
print(f"[INFO] Quark import check passed. version={getattr(q, '__version__', 'unknown')}")
PY
}

is_true() {
    local value="${1:-}"
    case "${value,,}" in
        1|true|yes|y|on) return 0 ;;
        *) return 1 ;;
    esac
}

apply_extra_vllm_env_vars() {
    local extra_env_vars="${1:-}"
    local -a env_pairs=()

    if [ -z "${extra_env_vars}" ]; then
        log_info "vLLM extra env vars: <none>"
        return 0
    fi

    read -r -a env_pairs <<< "${extra_env_vars}"
    for kv in "${env_pairs[@]}"; do
        if [[ "${kv}" != *=* ]]; then
            log_error "Invalid env var token: ${kv}. Expected KEY=VALUE."
            return 1
        fi
        export "${kv}"
    done
    log_info "vLLM extra env vars: ${extra_env_vars}"
}

start_vllm_server() {
    local model_path="$1"
    local tp_size="$2"
    local server_port="$3"
    local vllm_log="$4"
    local extra_serve_args="${5:-}"
    local extra_env_vars="${6:-}"
    local -a serve_cmd=()
    local -a parsed_extra_args=()

    log_info "Starting vLLM server ..."
    apply_extra_vllm_env_vars "${extra_env_vars}"
    serve_cmd=(
        vllm serve "${model_path}"
        -tp "${tp_size}"
        --trust-remote-code
        --port "${server_port}"
    )

    if [ -n "${extra_serve_args}" ]; then
        read -r -a parsed_extra_args <<< "${extra_serve_args}"
        serve_cmd+=("${parsed_extra_args[@]}")
    fi

    log_info "vLLM extra serve args: ${extra_serve_args:-<none>}"
    log_command "vLLM serve command" "${serve_cmd[@]}"
    "${serve_cmd[@]}" > "${vllm_log}" 2>&1 &
    SERVER_PID=$!
}

wait_for_vllm_server() {
    local server_url="$1"
    local vllm_log="$2"
    local max_polls="$3"
    local poll_interval_sec="$4"

    log_info "Waiting for vLLM server to be ready ..."
    for i in $(seq 1 "${max_polls}"); do
        if curl -sf "${server_url}/health" > /dev/null 2>&1; then
            log_info "vLLM server is ready after $(( i * poll_interval_sec ))s."
            return 0
        fi
        if [ "${i}" -eq "${max_polls}" ]; then
            log_error "vLLM server failed to become ready."
            cat "${vllm_log}" || true
            return 1
        fi
        sleep "${poll_interval_sec}"
    done
}

resolve_served_model_name() {
    local server_url="$1"
    local fallback_name="$2"
    local response=""
    local detected_name=""

    response="$(curl -sf "${server_url}/v1/models" 2>/dev/null || true)"
    if [ -n "${response}" ]; then
        detected_name="$(printf '%s' "${response}" | python3 -c '
import json
import sys

try:
    payload = json.load(sys.stdin)
    models = payload.get("data")
    if isinstance(models, list):
        for item in models:
            if isinstance(item, dict) and item.get("id"):
                print(item["id"])
                break
except Exception:
    pass
')"
    fi

    if [ -n "${detected_name}" ]; then
        log_info "Detected served model name from vLLM API: ${detected_name}" >&2
        echo "${detected_name}"
        return 0
    fi

    log_info "Could not detect served model name; fallback to path basename: ${fallback_name}" >&2
    echo "${fallback_name}"
}

run_lm_eval() {
    local model_name="$1"
    local server_url="$2"
    local tasks="$3"
    local num_fewshot="$4"
    local output_dir="$5"
    local output_label="${6:-${tasks}}"
    local lm_eval_limit="${7:-}"
    local lm_eval_batch_size="${8:-1}"
    local lm_eval_model_args_extra="${9:-}"
    local model_args
    local lm_eval_log
    local lm_eval_results
    local -a eval_cmd=()

    model_args="model=${model_name},base_url=${server_url}/v1/completions"
    if [ -n "${lm_eval_model_args_extra}" ]; then
        model_args="${model_args},${lm_eval_model_args_extra}"
    fi
    log_info "Running lm_eval ..."
    lm_eval_results="${output_dir}/lm_eval_${output_label}_results.json"
    eval_cmd=(
        lm_eval
        --model local-completions
        --model_args "${model_args}"
        --tasks "${tasks}"
        --batch_size "${lm_eval_batch_size}"
        --output_path "${lm_eval_results}"
    )

    if [ -n "${num_fewshot}" ]; then
        eval_cmd+=(--num_fewshot "${num_fewshot}")
    fi

    if [ -n "${lm_eval_limit}" ]; then
        eval_cmd+=(--limit "${lm_eval_limit}")
    fi

    lm_eval_log="${output_dir}/lm_eval_${output_label}.log"
    log_info "Saving lm_eval results to: ${lm_eval_results}"
    log_info "Saving lm_eval stdout/stderr to: ${lm_eval_log}"
    log_command "lm_eval command" "${eval_cmd[@]}"
    "${eval_cmd[@]}" 2>&1 | tee "${lm_eval_log}"
}

run_gsm8k_eval() {
    local server_host="$1"
    local server_port="$2"
    local output_dir="$3"
    local gsm8k_num_questions="${4:-1000}"
    local gsm8k_eval_script=""
    local gsm8k_log
    local gsm8k_results
    local -a eval_cmd=()

    gsm8k_log="${output_dir}/gsm8k_eval.log"
    gsm8k_results="${output_dir}/gsm8k_eval_results.json"
    gsm8k_eval_script="$(resolve_gsm8k_eval_script)"
    log_info "Running vLLM gsm8k_eval.py ..."
    log_info "Saving gsm8k eval results to: ${gsm8k_results}"
    log_info "Saving gsm8k eval stdout/stderr to: ${gsm8k_log}"
    eval_cmd=(
        python3 "${gsm8k_eval_script}"
        --host "http://${server_host}"
        --port "${server_port}"
        --num-questions "${gsm8k_num_questions}"
        --save-results "${gsm8k_results}"
    )
    log_command "gsm8k_eval command" "${eval_cmd[@]}"
    "${eval_cmd[@]}" 2>&1 | tee "${gsm8k_log}"
}

run_additional_ppl_eval() {
    local model_name="$1"
    local server_url="$2"
    local output_dir="$3"
    local lm_eval_batch_size="${4:-1}"
    local tokenizer_path="$5"
    local lm_eval_ppl_model_args_extra="${6:-}"
    local ppl_model_args_extra="${lm_eval_ppl_model_args_extra}"

    if [ -n "${tokenizer_path}" ]; then
        if [ -n "${ppl_model_args_extra}" ]; then
            ppl_model_args_extra="${ppl_model_args_extra},tokenizer=${tokenizer_path}"
        else
            ppl_model_args_extra="tokenizer=${tokenizer_path}"
        fi
    fi

    log_info "eval_ppl=true, running additional lm_eval wikitext task for PPL-compatible metrics ..."
    run_lm_eval "${model_name}" "${server_url}" "wikitext" "" "${output_dir}" "wikitext" "" "${lm_eval_batch_size}" "${ppl_model_args_extra}"
}

main() {
    if [ "$#" -lt 5 ]; then
        usage
        exit 1
    fi

    local model_path="$1"
    local tp_size="${2:-4}"
    local tasks="${3:-gsm8k}"
    local num_fewshot="${4:-}"
    local output_dir="$5"
    local vllm_version="${6:-${VLLM_VERSION:-}}"
    local vllm_serve_args="${7:-${VLLM_SERVE_ARGS:-}}"
    local lm_eval_limit="${8:-${LM_EVAL_LIMIT:-}}"
    local vllm_env_vars="${9:-${VLLM_EXTRA_ENV_VARS:-}}"
    local lm_eval_batch_size="${10:-${LM_EVAL_BATCH_SIZE:-1}}"
    local lm_eval_model_args_extra="${11:-${LM_EVAL_MODEL_ARGS_EXTRA:-}}"
    local eval_backend="${12:-${EVAL_BACKEND:-lm_eval}}"
    local gsm8k_num_questions="${13:-${GSM8K_NUM_QUESTIONS:-1000}}"
    local vllm_reinstall_from_source="${14:-${VLLM_REINSTALL_FROM_SOURCE:-true}}"
    local lm_eval_install="${15:-${LM_EVAL_INSTALL:-true}}"
    local lm_eval_pip_spec="${16:-${LM_EVAL_PIP_SPEC:-lm-eval}}"
    local eval_ppl="${17:-${EVAL_PPL:-false}}"
    local lm_eval_ppl_model_args_extra="${18:-${LM_EVAL_PPL_MODEL_ARGS_EXTRA:-}}"
    local resolved_model_name=""
    local server_port="${VLLM_SERVER_PORT:-8000}"
    local server_host="${VLLM_SERVER_HOST:-127.0.0.1}"
    local server_url="http://${server_host}:${server_port}"
    local vllm_log="${output_dir}/vllm_server.log"

    trap cleanup EXIT
    mkdir -p "${output_dir}"

    log_info "model_path=${model_path}"
    log_info "tp_size=${tp_size}"
    log_info "tasks=${tasks}"
    log_info "num_fewshot=${num_fewshot:-<none>}"
    log_info "output_dir=${output_dir}"
    log_info "requested_vllm_version=${vllm_version}"
    log_info "vllm_serve_args=${vllm_serve_args:-<none>}"
    log_info "lm_eval_limit=${lm_eval_limit:-<none>}"
    log_info "vllm_env_vars=${vllm_env_vars:-<none>}"
    log_info "lm_eval_batch_size=${lm_eval_batch_size}"
    log_info "lm_eval_model_args_extra=${lm_eval_model_args_extra:-<none>}"
    log_info "eval_backend=${eval_backend}"
    log_info "gsm8k_num_questions=${gsm8k_num_questions}"
    log_info "vllm_reinstall_from_source=${vllm_reinstall_from_source}"
    log_info "lm_eval_install=${lm_eval_install}"
    log_info "lm_eval_pip_spec=${lm_eval_pip_spec}"
    log_info "eval_ppl=${eval_ppl}"
    log_info "lm_eval_ppl_model_args_extra=${lm_eval_ppl_model_args_extra:-<none>}"

    if is_true "${vllm_reinstall_from_source}"; then
        if [ -z "${vllm_version}" ]; then
            log_error "vLLM reinstall requested but no version/commit provided. Set eval_vllm_version."
            exit 1
        fi
        install_vllm_from_source "${vllm_version}"
    else
        log_info "Skipping vLLM reinstall from source; using image preinstalled vLLM."
    fi
    install_quark_runtime
    start_vllm_server "${model_path}" "${tp_size}" "${server_port}" "${vllm_log}" "${vllm_serve_args}" "${vllm_env_vars}"
    wait_for_vllm_server "${server_url}" "${vllm_log}" "${VLLM_READY_MAX_POLLS}" "${VLLM_READY_POLL_INTERVAL_SEC}"
    case "${eval_backend}" in
        lm_eval)
            if is_true "${lm_eval_install}"; then
                install_lm_eval "${lm_eval_pip_spec}"
            else
                log_info "Skipping lm-eval installation; using image preinstalled lm-eval."
            fi
            resolved_model_name="$(resolve_served_model_name "${server_url}" "$(basename "${model_path}")")"
            run_lm_eval "${resolved_model_name}" "${server_url}" "${tasks}" "${num_fewshot}" "${output_dir}" "${tasks}" "${lm_eval_limit}" "${lm_eval_batch_size}" "${lm_eval_model_args_extra}"
            if is_true "${eval_ppl}"; then
                run_additional_ppl_eval "${resolved_model_name}" "${server_url}" "${output_dir}" "${lm_eval_batch_size}" "${model_path}" "${lm_eval_ppl_model_args_extra}"
            fi
            ;;
        gsm8k_eval)
            run_gsm8k_eval "${server_host}" "${server_port}" "${output_dir}" "${gsm8k_num_questions}"
            if is_true "${eval_ppl}"; then
                if is_true "${lm_eval_install}"; then
                    install_lm_eval "${lm_eval_pip_spec}"
                else
                    log_info "Skipping lm-eval installation; using image preinstalled lm-eval."
                fi
                resolved_model_name="$(resolve_served_model_name "${server_url}" "$(basename "${model_path}")")"
                run_additional_ppl_eval "${resolved_model_name}" "${server_url}" "${output_dir}" "${lm_eval_batch_size}" "${model_path}" "${lm_eval_ppl_model_args_extra}"
            fi
            ;;
        *)
            log_error "Unsupported eval backend: ${eval_backend}. Supported: lm_eval, gsm8k_eval"
            exit 1
            ;;
    esac

    log_info "Evaluation complete. Results saved to ${output_dir}"
}

main "$@"
