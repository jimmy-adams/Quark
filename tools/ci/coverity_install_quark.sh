#!/bin/bash
set -e
set -x

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source ${HERE}/install_quark.sh

if [[ -z "${PYTHON_VERSION}" ]]; then
  echo "ERROR: The environment variable PYTHON_VERSION must be set, but is not."
  exit 1
fi

if [[ -z "${GITHUB_WORKSPACE}" ]]; then
  echo "ERROR: The environment variable GITHUB_WORKSPACE must be set, but is not."
  exit 1
fi

if [[ -z "${GITHUB_RUN_NUMBER}" ]]; then
  echo "ERROR: The environment variable GITHUB_WORKSPACE must be set, but is not."
  exit 1
fi

run_quark_for_coverity(){
    set_conda ${PYTHON_VERSION} quark_reg_ort192 1.19.2
    install_quark_from_current_src "true"
    verify_quark_basic_import
    clean_quark_torch_extensions_cache
}

COVERITY_UNSUPPORTED=1 run_quark_for_coverity
