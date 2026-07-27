#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
    echo "Usage: $0 <model_path> <tp_size> <eval_gsm8k> <gsm8k_num_fewshot> <output_dir> [vllm_version] [vllm_serve_args] [gsm8k_limit] [vllm_env_vars] [eval_batch_size] [gsm8k_model_args_extra] [eval_backend] [gsm8k_num_questions] [vllm_reinstall_from_source] [lm_eval_install] [lm_eval_pip_spec] [eval_ppl] [ppl_model_args_extra] [gsm8k_gen_kwargs] [eval_trust_remote_code] [transformers_pip_spec]"
    echo "  eval_gsm8k:   true|false – whether to run the gsm8k task"
    echo "  eval_ppl:     true|false – whether to additionally run the wikitext PPL task"
    echo "  eval_backend: lm_eval (server + local-completions), gsm8k_eval (server + gsm8k_eval.py), or lm_eval_vllm (offline lm_eval --model vllm; no vllm serve)"
    echo "  EVAL_CHAT_COMPLETIONS (env, lm_eval backend only): true drives gsm8k via local-chat-completions + /v1/chat/completions with --apply_chat_template --fewshot_as_multiturn (PPL stays on plain /v1/completions)"
    echo "  EVAL_VLLM_PATCH_URLS (env): optional space-separated unified-diff URLs (e.g. a GitHub PR .diff) applied in place on top of the installed vLLM before serving; empty = no patching"
    echo "  gsm8k_gen_kwargs: optional comma-separated value for lm_eval --gen_kwargs (e.g. temperature=1.0,top_p=0.95,top_k=40)"
    echo "  eval_trust_remote_code: true|false – when true, add lm_eval CLI flag --trust_remote_code (auto-merges into model_args)"
    echo "  transformers_pip_spec: optional pip spec installed before evaluation (e.g. 'transformers==5.3.0' or"
    echo "                         'git+https://github.com/huggingface/transformers.git'). Keep eval-side transformers"
    echo "                         in lockstep with the quantization-side version so the saved checkpoint's model_type"
    echo "                         is recognized at load time. Leave empty to use whatever ships in the eval image."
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

# Apply one or more patches (space-separated URLs to unified diffs, e.g. a
# GitHub PR ".diff") on top of the *already-installed* vLLM, in place, without
# rebuilding. Intended for pure-Python fixes that landed after the image was
# built (e.g. vLLM PR #45794, which adds MiniMax-M3 MXFP4 packed_modules_mapping
# + swiglu params and is required for that model to load). No-op when the
# argument is empty (the matrix default). Fails hard if a patch cannot be
# applied so a silently-unpatched run never produces misleading results.
apply_vllm_patches() {
    local urls="$1"
    [ -z "${urls}" ] && return 0
    local pkg_parent
    pkg_parent="$(python -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
    if [ -z "${pkg_parent}" ] || [ ! -d "${pkg_parent}/vllm" ]; then
        log_error "Cannot locate installed vLLM package dir to patch (pkg_parent='${pkg_parent}')."
        exit 1
    fi
    log_info "Applying vLLM patch(es) in place under ${pkg_parent} ..."
    local url patch_file
    for url in ${urls}; do
        patch_file="$(mktemp /tmp/vllm_patch_XXXXXX.diff)"
        log_info "Downloading vLLM patch: ${url}"
        if ! curl -fsSL "${url}" -o "${patch_file}"; then
            log_error "Failed to download vLLM patch: ${url}"
            exit 1
        fi
        # -p1 strips the a/ b/ prefixes so a/vllm/... maps to <site-packages>/vllm/...
        if patch -p1 -d "${pkg_parent}" --forward < "${patch_file}"; then
            log_info "Applied vLLM patch: ${url}"
        elif patch -p1 -d "${pkg_parent}" -R --dry-run < "${patch_file}" > /dev/null 2>&1; then
            log_info "vLLM patch already present; skipping: ${url}"
        else
            log_error "Failed to apply vLLM patch: ${url}"
            exit 1
        fi
    done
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

purge_stale_site_package() {
    # Force-remove a package's installed files (top-level dir + dist-info /
    # egg-info) from site-packages so a subsequent `pip install` is a clean fresh
    # install rather than an upgrade. Works around pip aborting an upgrade with
    # "OSError: [Errno 39] Directory not empty" on eval images whose preinstalled
    # packages left untracked files behind (observed for onnx's
    # backend/test/data/... tree and transformers' models/<arch> dirs). Uses
    # sysconfig to locate site-packages (no hardcoded path) and is best-effort:
    # a no-op when the package is absent. The <pkg>-* globs only match the exact
    # package (e.g. "onnx-*.dist-info" does not match "onnxruntime-*").
    local pkg="$1"
    pip uninstall -y "${pkg}" > /dev/null 2>&1 || true
    PURGE_PKG="${pkg}" python3 - <<'PY' 2>/dev/null || true
import glob, os, shutil, sysconfig
pkg = os.environ["PURGE_PKG"]
targets = set()
for key in ("purelib", "platlib"):
    site_dir = sysconfig.get_paths().get(key)
    if not site_dir:
        continue
    for pat in (pkg, f"{pkg}-*.dist-info", f"{pkg}-*.egg-info"):
        targets.update(glob.glob(os.path.join(site_dir, pat)))
for path in targets:
    shutil.rmtree(path, ignore_errors=True)
    if os.path.exists(path):
        print(f"[warn] could not fully remove stale {pkg} path: {path}")
PY
}

install_lm_eval() {
    # Accepts a whitespace-separated list of pip specs so callers can install
    # auxiliary deps (e.g. ray, which lm_eval/models/vllm_causallms.py imports
    # unconditionally at module load and is missing from some rolling vLLM
    # nightly images) in the same step. Example: "lm-eval[api]==0.4.10 ray".
    local pip_spec="${1:-lm-eval[api]}"
    local -a pip_args=()
    read -r -a pip_args <<< "${pip_spec}"
    log_info "Installing lm-eval via pip spec: ${pip_spec}"
    pip install "${pip_args[@]}"
}

install_transformers() {
    # Pin the eval-side transformers to the same version as the quant container so
    # newly added model architectures (e.g. qwen3_5_moe, glm-5, kimi-k2.6) saved by
    # quantization can be loaded by HF Auto* in this image without the
    # "Transformers does not recognize this architecture" ValueError.
    local pip_spec="${1:-}"
    if [ -z "${pip_spec}" ]; then
        log_info "No transformers pip spec provided; using image-preinstalled transformers."
        return 0
    fi
    # Same "Directory not empty" upgrade hazard as onnx above: bumping the image's
    # preinstalled transformers (e.g. 5.11.0 -> 5.12.0) aborts on untracked
    # transformers/models/<arch> dirs. Purge first so this is a clean fresh install.
    purge_stale_site_package transformers
    log_info "Installing transformers via pip spec: ${pip_spec}"
    pip install --no-cache-dir "${pip_spec}"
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

    # amd-quark depends on a newer onnx than some eval images ship; pip's UPGRADE
    # (uninstall old onnx) aborts with "OSError: [Errno 39] Directory not empty"
    # on the image's untracked onnx/backend/test/data/... tree. Purge onnx first
    # so the quark install lays down a clean fresh onnx (no uninstall step).
    purge_stale_site_package onnx

    # Prefer the wheel built in quantization stage for exact version parity.
    # Typical path: <workspace_root_dir>/output_whl/amd_quark-*.whl
    quark_wheel="$(ls -t "${workspace_root_dir}"/output_whl/amd_quark-*.whl 2>/dev/null | head -n 1 || true)"

    # Quark 0.12+ ships PyTorch C++ extensions, so the wheel is tagged for a
    # specific CPython ABI (e.g. cp313-cp313-manylinux_2_28_x86_64). The quant stage
    # builds against env.PYTHON_VERSION (currently 3.13) but the vLLM eval
    # image ships its own Python (e.g. 3.12 for rocm/vllm-dev:nightly_main_*).
    # If we silently `pip install` a cp313 wheel into a cp312 interpreter,
    # pip rejects it ("not a supported wheel on this platform"). Detect the
    # mismatch up front and fall through to the source-build branch below,
    # which compiles the extensions against the eval container's own Python.
    # Wheels without a cp tag (py3-none-any) pass through unchanged.
    if [ -n "${quark_wheel}" ]; then
        local wheel_py_tag current_py_tag
        wheel_py_tag="$(basename "${quark_wheel}" | sed -nE 's/.*-(cp[0-9]+)-cp[0-9]+-.*/\1/p')"
        current_py_tag="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
        if [ -n "${wheel_py_tag}" ] && [ "${wheel_py_tag}" != "${current_py_tag}" ]; then
            log_info "Prebuilt wheel ${quark_wheel##*/} is ${wheel_py_tag} but the eval container's Python is ${current_py_tag}; ignoring it and falling back to source build."
            quark_wheel=""
        fi
    fi

    if [ -n "${quark_wheel}" ]; then
        log_info "Installing Quark from local wheel: ${quark_wheel}"
        pip install --no-cache-dir "${quark_wheel}"
    elif [ -f "${workspace_root_dir}/tools/ci/install_quark.sh" ]; then
        log_info "Local wheel not found. Calling install_quark_from_current_src from install_quark.sh ..."
        python_version="${PYTHON_VERSION:-$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')}"
        accelerator_version="${ACCELERATOR_VERSION:-rocm}"
        # install_quark_from_current_src runs `python -m build --no-isolation`
        # which requires the PEP 517 `build` frontend. The Quark/quant build
        # container preinstalls it but the vLLM eval images don't, so install
        # here as part of the fallback path. `setuptools` and `wheel` are
        # near-universal but pinned defensively for the same reason. None of
        # this affects the quant-side flow.
        log_info "Ensuring PEP 517 build tooling (build, setuptools, wheel) is present ..."
        pip install --no-cache-dir --upgrade "build>=1.0" "setuptools>=61.0" wheel
        # install_quark_from_current_src writes the rebuilt wheel into the
        # same output_whl/ and then runs `pip install output_whl/*.whl`.
        # Any stale wheel left over from the quant stage (typically a
        # cp313-cp313 wheel that we just rejected above due to ABI mismatch)
        # would be matched by that glob and make pip abort with
        # "not a supported wheel on this platform" before it ever reaches
        # the freshly built cp312 wheel. Wipe the directory here so only
        # the about-to-be-built wheel is present at install time.
        if compgen -G "${workspace_root_dir}/output_whl/amd_quark-*.whl" > /dev/null; then
            log_info "Wiping stale wheels from ${workspace_root_dir}/output_whl/ before rebuild ..."
            rm -f "${workspace_root_dir}"/output_whl/amd_quark-*.whl
        fi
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

# Decide whether an eval task actually succeeded. The exit code alone is NOT
# reliable: lm_eval / vLLM can print a fatal traceback (EngineDeadError, a HIP /
# CUDA OOM, or a crashed WorkerProc) and STILL exit 0, which would let a broken
# run pass CI. So we fail on a non-zero status OR any known fatal marker found in
# the captured task log.
EVAL_FATAL_LOG_MARKERS="${EVAL_FATAL_LOG_MARKERS:-EngineDeadError|EngineCore encountered a fatal error|WorkerProc hit an exception|(HIP|CUDA) out of memory|OutOfMemoryError}"
eval_task_status() {
    local status="$1"
    local log_file="$2"
    if [ "${status}" -ne 0 ]; then
        return "${status}"
    fi
    if [ -f "${log_file}" ] && grep -Eq "${EVAL_FATAL_LOG_MARKERS}" "${log_file}"; then
        log_error "Fatal runtime error detected in ${log_file} despite exit code 0; treating task as failed."
        return 1
    fi
    return 0
}

clean_aiter_jit_cache_if_requested() {
    # aiter ships per-arch HIP-JIT artifacts under <aiter_pkg>/jit/*.so. When the
    # eval container was built against a different gfx target (e.g. gfx90a for
    # MI250/MI300) and the runner is MI325 (gfx942), those cached .so files load
    # but their kernels mis-target the live GPU. Enabling
    # ``eval_vllm_clean_aiter_jit_cache: true`` (matrix field) wipes the cache
    # here so the next aiter import re-JITs against the GPU_ARCHS env var (which
    # must be supplied via eval_vllm_env_vars, e.g. "GPU_ARCHS=gfx942").
    local enabled="${EVAL_CLEAN_AITER_JIT_CACHE:-false}"
    if ! is_true "${enabled}"; then
        return 0
    fi

    local aiter_pkg_dir
    aiter_pkg_dir="$(python3 -c 'import aiter, os; print(os.path.dirname(aiter.__file__))' 2>/dev/null || true)"
    if [ -z "${aiter_pkg_dir}" ] || [ ! -d "${aiter_pkg_dir}/jit" ]; then
        log_info "aiter is not importable or has no jit/ subdir; skipping JIT cache cleanup."
        return 0
    fi

    log_info "Clearing aiter JIT cache under ${aiter_pkg_dir}/jit/ ..."
    local removed=0
    while IFS= read -r so; do
        rm -f "${so}" && removed=$((removed + 1))
    done < <(find "${aiter_pkg_dir}/jit" -maxdepth 1 -name '*.so' -type f 2>/dev/null)
    log_info "Removed ${removed} aiter JIT .so file(s); next aiter import will re-JIT against GPU_ARCHS."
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
    local trust_remote_code="${7:-true}"
    local -a serve_cmd=()
    local -a parsed_extra_args=()

    log_info "Starting vLLM server ..."
    apply_extra_vllm_env_vars "${extra_env_vars}"
    serve_cmd=(
        vllm serve "${model_path}"
        -tp "${tp_size}"
        --port "${server_port}"
    )

    if is_true "${trust_remote_code}"; then
        serve_cmd+=(--trust-remote-code)
    else
        log_info "trust_remote_code=false, vLLM serve will NOT use --trust-remote-code."
    fi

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
    local task="$3"
    local num_fewshot="$4"
    local output_dir="$5"
    local output_label="${6:-${task}}"
    local task_limit="${7:-}"
    local batch_size="${8:-1}"
    local task_model_args_extra="${9:-}"
    local trust_remote_code="${10:-false}"
    local use_chat="${11:-false}"
    local model_args
    local lm_eval_log
    local lm_eval_results
    local -a eval_cmd=()
    local lm_eval_model_type="local-completions"
    local endpoint="/v1/completions"
    if is_true "${use_chat}"; then
        lm_eval_model_type="local-chat-completions"
        endpoint="/v1/chat/completions"
    fi

    model_args="model=${model_name},base_url=${server_url}${endpoint}"
    if [ -n "${task_model_args_extra}" ]; then
        model_args="${model_args},${task_model_args_extra}"
    fi
    log_info "Running lm_eval (task=${task}, model=${lm_eval_model_type}) ..."
    lm_eval_results="${output_dir}/lm_eval_${output_label}_results.json"
    eval_cmd=(
        lm_eval
        --model "${lm_eval_model_type}"
        --model_args "${model_args}"
        --tasks "${task}"
        --batch_size "${batch_size}"
        --output_path "${lm_eval_results}"
    )

    if is_true "${use_chat}"; then
        eval_cmd+=(--apply_chat_template --fewshot_as_multiturn)
    fi

    if [ -n "${num_fewshot}" ]; then
        eval_cmd+=(--num_fewshot "${num_fewshot}")
    fi

    if [ -n "${task_limit}" ]; then
        eval_cmd+=(--limit "${task_limit}")
    fi

    if is_true "${trust_remote_code}"; then
        eval_cmd+=(--trust_remote_code)
    fi

    lm_eval_log="${output_dir}/lm_eval_${output_label}.log"
    log_info "Saving lm_eval results to: ${lm_eval_results}"
    log_info "Saving lm_eval stdout/stderr to: ${lm_eval_log}"
    log_command "lm_eval command" "${eval_cmd[@]}"
    "${eval_cmd[@]}" 2>&1 | tee "${lm_eval_log}"
    # Use PIPESTATUS[0] (lm_eval), not tee's; and also scan the log because
    # lm_eval can crash (EngineDeadError / OOM) yet still exit 0.
    local lm_eval_status="${PIPESTATUS[0]}"
    eval_task_status "${lm_eval_status}" "${lm_eval_log}"
    return $?
}

run_lm_eval_vllm() {
    local model_path="$1"
    local tp_size="$2"
    local task="$3"
    local num_fewshot="$4"
    local output_dir="$5"
    local output_label="${6:-${task}}"
    local task_limit="${7:-}"
    local batch_size="${8:-1}"
    local task_model_args_extra="${9:-}"
    local task_gen_kwargs="${10:-}"
    local trust_remote_code="${11:-false}"
    local model_args
    local lm_eval_log
    local lm_eval_results
    local -a eval_cmd=()

    model_args="pretrained=${model_path},tensor_parallel_size=${tp_size}"
    if [ -n "${task_model_args_extra}" ]; then
        model_args="${model_args},${task_model_args_extra}"
    fi
    log_info "Running lm_eval --model vllm (offline, task=${task}) ..."
    lm_eval_results="${output_dir}/lm_eval_${output_label}_results.json"
    eval_cmd=(
        lm_eval
        --model vllm
        --model_args "${model_args}"
        --tasks "${task}"
        --batch_size "${batch_size}"
        --output_path "${lm_eval_results}"
    )

    if [ -n "${num_fewshot}" ]; then
        eval_cmd+=(--num_fewshot "${num_fewshot}")
    fi

    if [ -n "${task_limit}" ]; then
        eval_cmd+=(--limit "${task_limit}")
    fi

    if [ -n "${task_gen_kwargs}" ]; then
        eval_cmd+=(--gen_kwargs "${task_gen_kwargs}")
    fi

    if is_true "${trust_remote_code}"; then
        eval_cmd+=(--trust_remote_code)
    fi

    lm_eval_log="${output_dir}/lm_eval_${output_label}.log"
    log_info "Saving lm_eval results to: ${lm_eval_results}"
    log_info "Saving lm_eval stdout/stderr to: ${lm_eval_log}"
    log_command "lm_eval command" "${eval_cmd[@]}"
    "${eval_cmd[@]}" 2>&1 | tee "${lm_eval_log}"
    # Use PIPESTATUS[0] (lm_eval), not tee's; and also scan the log because
    # lm_eval can crash (EngineDeadError / OOM) yet still exit 0.
    local lm_eval_status="${PIPESTATUS[0]}"
    eval_task_status "${lm_eval_status}" "${lm_eval_log}"
    return $?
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
    # Use PIPESTATUS[0], not tee's; also scan the log for fatal markers in case
    # the server/engine died but the client still exited 0.
    local gsm8k_status="${PIPESTATUS[0]}"
    eval_task_status "${gsm8k_status}" "${gsm8k_log}"
    return $?
}

run_additional_ppl_eval() {
    local model_name="$1"
    local server_url="$2"
    local output_dir="$3"
    local batch_size="${4:-1}"
    local tokenizer_path="$5"
    local ppl_model_args_extra_in="${6:-}"
    local trust_remote_code="${7:-false}"
    local ppl_model_args_extra="${ppl_model_args_extra_in}"

    if [ -n "${tokenizer_path}" ]; then
        if [ -n "${ppl_model_args_extra}" ]; then
            ppl_model_args_extra="${ppl_model_args_extra},tokenizer=${tokenizer_path}"
        else
            ppl_model_args_extra="tokenizer=${tokenizer_path}"
        fi
    fi

    log_info "eval_ppl=true, running additional lm_eval wikitext task for PPL-compatible metrics ..."
    run_lm_eval "${model_name}" "${server_url}" "wikitext" "" "${output_dir}" "wikitext" "" "${batch_size}" "${ppl_model_args_extra}" "${trust_remote_code}"
}

main() {
    if [ "$#" -lt 5 ]; then
        usage
        exit 1
    fi

    local model_path="$1"
    local tp_size="${2:-4}"
    # Scheme A: per-task boolean flags decide which tasks to run.
    local eval_gsm8k="${3:-${EVAL_GSM8K:-true}}"
    local gsm8k_num_fewshot="${4:-${GSM8K_NUM_FEWSHOT:-}}"
    local output_dir="$5"
    local vllm_version="${6:-${VLLM_VERSION:-}}"
    local vllm_serve_args="${7:-${VLLM_SERVE_ARGS:-}}"
    local gsm8k_limit="${8:-${GSM8K_LIMIT:-}}"
    local vllm_env_vars="${9:-${VLLM_EXTRA_ENV_VARS:-}}"
    local eval_batch_size="${10:-${EVAL_BATCH_SIZE:-1}}"
    local gsm8k_model_args_extra="${11:-${GSM8K_MODEL_ARGS_EXTRA:-}}"
    local eval_backend="${12:-${EVAL_BACKEND:-lm_eval}}"
    # Opt-in (env-only): for the lm_eval backend, drive the generative task via the
    # chat-completions endpoint (local-chat-completions + /v1/chat/completions) with
    # --apply_chat_template --fewshot_as_multiturn. Default false = plain
    # local-completions. Only affects gsm8k; PPL stays on plain /v1/completions
    # since chat endpoints can't serve loglikelihood_rolling.
    local eval_chat_completions="${EVAL_CHAT_COMPLETIONS:-false}"
    local gsm8k_num_questions="${13:-${GSM8K_NUM_QUESTIONS:-1000}}"
    local vllm_reinstall_from_source="${14:-${VLLM_REINSTALL_FROM_SOURCE:-true}}"
    # Optional space-separated unified-diff URLs applied in place on top of the
    # installed vLLM (see apply_vllm_patches). Empty = no patching (default).
    local vllm_patch_urls="${EVAL_VLLM_PATCH_URLS:-}"
    local lm_eval_install="${15:-${LM_EVAL_INSTALL:-true}}"
    local lm_eval_pip_spec="${16:-${LM_EVAL_PIP_SPEC:-lm-eval}}"
    local eval_ppl="${17:-${EVAL_PPL:-false}}"
    local ppl_model_args_extra="${18:-${PPL_MODEL_ARGS_EXTRA:-}}"
    local gsm8k_gen_kwargs="${19:-${GSM8K_GEN_KWARGS:-}}"
    # When true, vLLM serve uses --trust-remote-code AND lm_eval is invoked with
    # --trust_remote_code (which auto-merges into model_args). Default is true to
    # match the prior hard-coded behavior; set to false to opt out per entry.
    local eval_trust_remote_code="${20:-${EVAL_TRUST_REMOTE_CODE:-true}}"
    # Optional pip spec used to align eval-side transformers with the quant-side
    # version (workflow defaults this to transformers==<matrix.transformers_version>).
    local transformers_pip_spec="${21:-${EVAL_TRANSFORMERS_PIP_SPEC:-}}"
    local resolved_model_name=""
    local server_port="${VLLM_SERVER_PORT:-8000}"
    local server_host="${VLLM_SERVER_HOST:-127.0.0.1}"
    local server_url="http://${server_host}:${server_port}"
    local vllm_log="${output_dir}/vllm_server.log"
    local need_lm_eval_engine="false"
    # Tracks whether any eval task failed. We run every enabled task (so a
    # gsm8k failure doesn't hide PPL results and vice versa) and then exit
    # non-zero at the end if any of them failed, so CI turns red.
    local eval_failed=0

    trap cleanup EXIT
    mkdir -p "${output_dir}"

    log_info "model_path=${model_path}"
    log_info "tp_size=${tp_size}"
    log_info "eval_backend=${eval_backend}"
    log_info "eval_batch_size=${eval_batch_size}"
    log_info "eval_gsm8k=${eval_gsm8k}"
    log_info "gsm8k_num_fewshot=${gsm8k_num_fewshot:-<none>}"
    log_info "gsm8k_limit=${gsm8k_limit:-<none>}"
    log_info "gsm8k_model_args_extra=${gsm8k_model_args_extra:-<none>}"
    log_info "gsm8k_gen_kwargs=${gsm8k_gen_kwargs:-<none>}"
    log_info "gsm8k_num_questions=${gsm8k_num_questions}"
    log_info "eval_ppl=${eval_ppl}"
    log_info "eval_chat_completions=${eval_chat_completions}"
    log_info "ppl_model_args_extra=${ppl_model_args_extra:-<none>}"
    log_info "eval_trust_remote_code=${eval_trust_remote_code}"
    log_info "output_dir=${output_dir}"
    log_info "requested_vllm_version=${vllm_version}"
    log_info "vllm_serve_args=${vllm_serve_args:-<none>}"
    log_info "vllm_env_vars=${vllm_env_vars:-<none>}"
    log_info "vllm_reinstall_from_source=${vllm_reinstall_from_source}"
    log_info "vllm_patch_urls=${vllm_patch_urls:-<none>}"
    log_info "lm_eval_install=${lm_eval_install}"
    log_info "lm_eval_pip_spec=${lm_eval_pip_spec}"
    log_info "transformers_pip_spec=${transformers_pip_spec:-<image default>}"

    if ! is_true "${eval_gsm8k}" && ! is_true "${eval_ppl}"; then
        log_info "No evaluation tasks enabled (eval_gsm8k=false, eval_ppl=false). Nothing to do."
        return 0
    fi

    if is_true "${vllm_reinstall_from_source}"; then
        if [ -z "${vllm_version}" ]; then
            log_error "vLLM reinstall requested but no version/commit provided. Set eval_vllm_version."
            exit 1
        fi
        install_vllm_from_source "${vllm_version}"
    else
        log_info "Skipping vLLM reinstall from source; using image preinstalled vLLM."
    fi
    # Apply any in-place vLLM source patches on top of whichever vLLM is now
    # installed (image-preinstalled or freshly built above), before serving.
    apply_vllm_patches "${vllm_patch_urls}"
    install_quark_runtime
    # Order matters: align transformers AFTER vllm/quark so any older transformers
    # pulled in by those installs gets overridden to the quant-side version.
    install_transformers "${transformers_pip_spec}"
    # Wipe stale aiter HIP-JIT .so cache before any vLLM/aiter op is actually
    # executed. Combined with GPU_ARCHS=gfx942 (supplied via eval_vllm_env_vars
    # and exported by apply_extra_vllm_env_vars below), this forces aiter to
    # re-JIT for MI325 on first op call. No-op when EVAL_CLEAN_AITER_JIT_CACHE
    # is unset/false (the matrix default).
    clean_aiter_jit_cache_if_requested

    # Determine whether the lm-eval pip install is needed for the chosen task set / backend.
    case "${eval_backend}" in
        lm_eval|lm_eval_vllm)
            if is_true "${eval_gsm8k}" || is_true "${eval_ppl}"; then
                need_lm_eval_engine="true"
            fi
            ;;
        gsm8k_eval)
            # gsm8k_eval.py does not require lm-eval; only the optional PPL pass does.
            if is_true "${eval_ppl}"; then
                need_lm_eval_engine="true"
            fi
            ;;
    esac

    if [ "${eval_backend}" = "lm_eval_vllm" ]; then
        log_info "Offline mode: skipping vllm serve; lm_eval will load vLLM in-process."
        apply_extra_vllm_env_vars "${vllm_env_vars}"
        if is_true "${need_lm_eval_engine}"; then
            if is_true "${lm_eval_install}"; then
                install_lm_eval "${lm_eval_pip_spec}"
            else
                log_info "Skipping lm-eval installation; using image preinstalled lm-eval."
            fi
        fi
        if is_true "${eval_gsm8k}"; then
            run_lm_eval_vllm "${model_path}" "${tp_size}" "gsm8k" "${gsm8k_num_fewshot}" "${output_dir}" "gsm8k" "${gsm8k_limit}" "${eval_batch_size}" "${gsm8k_model_args_extra}" "${gsm8k_gen_kwargs}" "${eval_trust_remote_code}" \
                || { log_error "gsm8k task (offline lm_eval --model vllm) failed."; eval_failed=1; }
        else
            log_info "eval_gsm8k=false, skipping gsm8k task."
        fi
        if is_true "${eval_ppl}"; then
            local merged_ppl_args="${ppl_model_args_extra}"
            if [ -n "${merged_ppl_args}" ]; then
                merged_ppl_args="${merged_ppl_args},tokenizer=${model_path}"
            else
                merged_ppl_args="tokenizer=${model_path}"
            fi
            run_lm_eval_vllm "${model_path}" "${tp_size}" "wikitext" "" "${output_dir}" "wikitext" "" "${eval_batch_size}" "${merged_ppl_args}" "" "${eval_trust_remote_code}" \
                || { log_error "PPL task (offline lm_eval --model vllm) failed."; eval_failed=1; }
        fi
        if [ "${eval_failed}" -ne 0 ]; then
            log_error "One or more evaluation tasks failed. See logs in ${output_dir}."
            return 1
        fi
        log_info "Evaluation complete. Results saved to ${output_dir}"
        return 0
    fi

    start_vllm_server "${model_path}" "${tp_size}" "${server_port}" "${vllm_log}" "${vllm_serve_args}" "${vllm_env_vars}" "${eval_trust_remote_code}"
    wait_for_vllm_server "${server_url}" "${vllm_log}" "${VLLM_READY_MAX_POLLS}" "${VLLM_READY_POLL_INTERVAL_SEC}"
    case "${eval_backend}" in
        lm_eval)
            if is_true "${need_lm_eval_engine}"; then
                if is_true "${lm_eval_install}"; then
                    install_lm_eval "${lm_eval_pip_spec}"
                else
                    log_info "Skipping lm-eval installation; using image preinstalled lm-eval."
                fi
            fi
            resolved_model_name="$(resolve_served_model_name "${server_url}" "$(basename "${model_path}")")"
            if is_true "${eval_gsm8k}"; then
                run_lm_eval "${resolved_model_name}" "${server_url}" "gsm8k" "${gsm8k_num_fewshot}" "${output_dir}" "gsm8k" "${gsm8k_limit}" "${eval_batch_size}" "${gsm8k_model_args_extra}" "${eval_trust_remote_code}" "${eval_chat_completions}" \
                    || { log_error "gsm8k task (lm_eval) failed."; eval_failed=1; }
            else
                log_info "eval_gsm8k=false, skipping gsm8k task."
            fi
            if is_true "${eval_ppl}"; then
                run_additional_ppl_eval "${resolved_model_name}" "${server_url}" "${output_dir}" "${eval_batch_size}" "${model_path}" "${ppl_model_args_extra}" "${eval_trust_remote_code}" \
                    || { log_error "PPL task (lm_eval wikitext) failed."; eval_failed=1; }
            fi
            ;;
        gsm8k_eval)
            if is_true "${eval_gsm8k}"; then
                run_gsm8k_eval "${server_host}" "${server_port}" "${output_dir}" "${gsm8k_num_questions}" \
                    || { log_error "gsm8k task (gsm8k_eval.py) failed."; eval_failed=1; }
            else
                log_info "eval_gsm8k=false, skipping gsm8k_eval.py."
            fi
            if is_true "${eval_ppl}"; then
                if is_true "${need_lm_eval_engine}"; then
                    if is_true "${lm_eval_install}"; then
                        install_lm_eval "${lm_eval_pip_spec}"
                    else
                        log_info "Skipping lm-eval installation; using image preinstalled lm-eval."
                    fi
                fi
                resolved_model_name="$(resolve_served_model_name "${server_url}" "$(basename "${model_path}")")"
                run_additional_ppl_eval "${resolved_model_name}" "${server_url}" "${output_dir}" "${eval_batch_size}" "${model_path}" "${ppl_model_args_extra}" "${eval_trust_remote_code}" \
                    || { log_error "PPL task (lm_eval wikitext) failed."; eval_failed=1; }
            fi
            ;;
        *)
            log_error "Unsupported eval backend: ${eval_backend}. Supported: lm_eval, gsm8k_eval, lm_eval_vllm"
            exit 1
            ;;
    esac

    if [ "${eval_failed}" -ne 0 ]; then
        log_error "One or more evaluation tasks failed. See logs in ${output_dir}."
        return 1
    fi
    log_info "Evaluation complete. Results saved to ${output_dir}"
}

main "$@"
