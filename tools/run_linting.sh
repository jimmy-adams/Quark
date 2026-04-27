#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export GITHUB_WORKSPACE="${GITHUB_WORKSPACE:-${REPO_ROOT}}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-/tmp/conda_cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/tmp/pip_cache}"
export RUFF_CACHE_DIR="${RUFF_CACHE_DIR:-/tmp/.ruff_cache}"
export MYPY_CACHE_DIR="${MYPY_CACHE_DIR:-/tmp/.mypy_cache}"
export PRE_COMMIT_HOME="${PRE_COMMIT_HOME:-${REPO_ROOT}/.pre-commit-cache}"

usage() {
    cat <<EOF
Usage: $0 [--clean-cache] [--clean-repo]

Run local linting checks aligned with the CI "Pre-commit check" job.

Options:
  --clean-cache     Remove local lint caches and exit
  --clean-repo    Run 'git clean -fdx' before linting (destructive; matches CI)
  -h, --help      Show this help message

Environment overrides:
  CONDA_PKGS_DIRS        (default: ${CONDA_PKGS_DIRS})
  PIP_CACHE_DIR          (default: ${PIP_CACHE_DIR})
  RUFF_CACHE_DIR         (default: ${RUFF_CACHE_DIR})
  MYPY_CACHE_DIR         (default: ${MYPY_CACHE_DIR})
  PRE_COMMIT_HOME        (default: ${PRE_COMMIT_HOME})
EOF
}

log_info() {
    echo "[INFO] $*"
}

log_error() {
    echo "[ERROR] $*" >&2
}


RUN_GIT_CLEAN=0
ACTION="run"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean-cache)
            ACTION="clean"
            ;;
        --clean-repo)
            RUN_GIT_CLEAN=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            log_error "Unknown argument: $1"
            usage
            exit 1
            ;;
    esac
    shift
done

clean_cache() {
    log_info "Cleaning local lint caches..."
    rm -rfv "${PRE_COMMIT_HOME}" "${RUFF_CACHE_DIR}" "${MYPY_CACHE_DIR}"
    log_info "Cache cleaned."
}

create_cache_dirs() {
    mkdir -p \
        "${CONDA_PKGS_DIRS}" \
        "${PIP_CACHE_DIR}" \
        "${RUFF_CACHE_DIR}" \
        "${MYPY_CACHE_DIR}" \
        "${PRE_COMMIT_HOME}"
}

if [[ "${ACTION}" == "clean-cache" ]]; then
    clean_cache
    exit 0
fi

cd "${REPO_ROOT}"

if [[ "${RUN_GIT_CLEAN}" -eq 1 ]]; then
    log_info "Running 'git clean -fdx' to mirror CI exactly..."
    git clean -fdx
fi

create_cache_dirs

log_info "CI-aligned lint configuration:"
log_info "  repo: ${REPO_ROOT}"
if [[ -n "${CONDA_DEFAULT_ENV:-}" ]]; then
    log_info "  conda env: ${CONDA_DEFAULT_ENV}"
else
    log_info "  conda env: <not set>"
fi

log_info "Installing lint dependencies with 'pip install -e .[lint]'..."
pip install .[lint]

log_info "Pre-commit version:"
pre-commit --version

log_info "Running pre-commit on all files..."
pre-commit run --verbose --show-diff-on-failure --color=always --all-files

log_info "Running mypy..."
mypy quark --config-file=pyproject.toml

log_info "Lint checks completed."
