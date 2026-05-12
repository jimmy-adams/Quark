#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/utils.sh"
configure_ci_verbose
# Default CI logs to info; use QUARK_LOG_LEVEL=debug locally or in a debug workflow when needed.
export QUARK_LOG_LEVEL="${QUARK_LOG_LEVEL:-info}"
# Pytest slowest-N report; 0 lists all tests. Override: export QUARK_PYTEST_DURATIONS=0
QUARK_PYTEST_DURATIONS="${QUARK_PYTEST_DURATIONS:-30}"

python_version=${1}
if [[ -z "${python_version}" ]]; then
    echo "ERROR: The input python_version must be set, but is not set."
    exit 1
fi

workspace_root_dir=${2}
if [[ -z "${workspace_root_dir}" ]]; then
    echo "ERROR: The input workspace_root_dir must be set, but is not set."
    exit 1
fi

onnxruntime_version=${3}
if [[ -z "${onnxruntime_version}" ]]; then
    echo "ERROR: The input onnxruntime_version must be set, but is not set."
    exit 1
fi

torch_version=${4}
if [[ -z "${torch_version}" ]]; then
    echo "ERROR: The input torch_version must be set, but is not set."
    exit 1
fi

transformers_version=${5}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi

test_quark_component=${6,,}
if [[ -z "${test_quark_component}" ]]; then
    echo "ERROR: The input test_quark_component must be set, but is not set."
    exit 1
fi

run_code_coverage=${7,,}
if [[ -z "${run_code_coverage}" ]]; then
    echo "ERROR: The input run_code_coverage must be set, but is not set."
    exit 1
fi

branch=${8,,}
if [[ -z "${branch}" ]]; then
    echo "ERROR: The input branch must be set, but is not set."
    exit 1
fi

accelerator_version=${9,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

# For HIP
#   LOG_NONE    = 0 (default)
#   LOG_ERROR   = 1
#   LOG_WARNING = 2
#   LOG_INFO    = 3
#   LOG_DEBUG   = 4
# For CUDA: TBD
debug=${10:-""}
if [[ -z ${debug} ]]; then
    echo "INFO: The input debug was not set (debug=${debug}), so let's not enable debug..."
fi

path_or_url_to_quark_wheel=${11:-""}
if [[ -z "${path_or_url_to_quark_wheel}" ]]; then
    echo "INFO: The input path_or_url_to_quark_wheel was not set. Local quark repo will be used instead."
fi

# Common functions needed by the unit test script
source ${THIS_DIR}/utils.sh
source ${THIS_DIR}/install_quark.sh ${python_version} ${workspace_root_dir} ${accelerator_version}

configure_env_vars() {
    # In the CI under the docker image based on ubuntu 20.04, we need to link
    # gcov to build `onnxoptimizer` package that does not release a pre-built wheel
    # for python 3.12 (otherwise getting `undefined reference to `__gcov_init'`).
    # On a local env under ubuntu 24.04 there is no issue, so it is really env-specific here.
    if [[ "${python_version}" == "3.12" ]]; then
        echo "Python 3.12 detected, updating LDFLAGS for gcov"
        export LDFLAGS="-fprofile-arcs"
    fi
    echo "LDFLAGS=${LDFLAGS}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
}

unit_test() {
    conda_env_name=${1}
    if [[ -z "${conda_env_name}" ]]; then
        echo "ERROR: The input conda_env_name must be set, but is not set."
        exit 1
    fi

    if [[ "${test_quark_component}" != "torch" && \
        "${test_quark_component}" != "onnx" && \
        "${test_quark_component}" != "contrib" && \
        "${test_quark_component}" != "cli" && \
        "${test_quark_component}" != "ci" && \
        "${test_quark_component}" != "all"  ]]; then
        echo "Invalid test_quark_component (${test_quark_component})."
        exit 1
    fi

    # Add Contrib tests to pytest check
    CONTRIB_TESTS_FOLDER=""
    for subfolder in ${THIS_DIR}/../../quark/contrib/*/; do
        if [[ -d "$subfolder" && -d "$subfolder/test" ]]; then
            CONTRIB_TESTS_FOLDER+="$(realpath $subfolder/test) "
        fi
    done

    # QUARK_CI_VERBOSE=0 (default): pytest -q, short tracebacks, no -s (capture stdout → smaller logs).
    # QUARK_CI_VERBOSE=1: pytest -s (verbose live output).
    if [[ "${QUARK_CI_VERBOSE:-0}" == "1" ]]; then
        PYTEST_LOG_FLAGS=(-s)
    else
        PYTEST_LOG_FLAGS=(-q --tb=line --color=no)
    fi

    cd ${workspace_root_dir}
    if [[ -n "${run_code_coverage}" && ( "${run_code_coverage}" == "1" || "${run_code_coverage,,}" == "true" || "${run_code_coverage,,}" == "yes" ) ]]; then
        echo "Running unit test with coverage test on conda environment ${conda_env_name} for component ${test_quark_component}..."
        if [[ "${test_quark_component}" == "contrib" ]]; then
            echo "Running Contrib tests..."

            # Make sure the CI actually runs tests on GPU.
            if [[ $(count_cuda_visible_devices) -eq 0 ]]; then
                echo "ERROR: At least one GPU is required to run unit tests."
                exit 1
            else
                python -c "import torch; print(f\"torch.cuda.is_available()={torch.cuda.is_available()}\n\"); \
                           print(f\"torch.version.cuda={torch.version.cuda}\" if torch.version.cuda else f\"torch.version.hip={torch.version.hip}\n\"); \
                           print(f\"torch.cuda.device_count()={torch.cuda.device_count()}\n\"); \
                           print(f\"torch.cuda.get_arch_list()={torch.cuda.get_arch_list()}\n\"); \
                           props=[f\"torch.cuda.get_device_properties({i})={torch.cuda.get_device_properties(i)}\" \
                                for i in range(torch.cuda.device_count())]; print(*(i for i in props), sep='\n');"
                hip_version=$(python -c "import torch; print(torch.version.hip if torch.version.hip else '')")
                cuda_version=$(python -c "import torch; print(torch.version.cuda if torch.version.cuda else '')")
                if [[ -n ${debug} ]]; then
                    if [[ -n "${hip_version}" ]]; then
                        echo "Setting AMD_LOG_LEVEL=${debug}..."
                        # Here AMD_LOG_LEVEL is for ROCm, should it be moved before line139 to enable debug mode for ROCm before testing the kernels?
                        # There are another AMD_LOG_LEVEL Settings in this unit_test.sh (line 214, 341, 431, 561).
                        export AMD_LOG_LEVEL=${debug}
                    elif [[ -n "${cuda_version}" ]]; then
                        # TODO: Set env var to debug CUDA
                        echo "TODO: CUDA debug mode not implemented yet"
                    fi
                else
                    echo "Debug mode is disabled ${debug}..."
                fi
            fi

            # Run only single gpu tests. Note the call to `-m "not require_dual_gpu"`
            echo "Running Contrib tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --cov=quark/contrib \
                    --cov=quark/__init__.py \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    ${CONTRIB_TESTS_FOLDER} \
                    | tee coverage_pytest.log
            )
            mv .coverage .coverage_contrib_single_gpu

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running Contrib tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        --cov=quark/contrib \
                        --cov=quark/__init__.py \
                        --cov-append \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        ${CONTRIB_TESTS_FOLDER} \
                        | tee coverage_pytest.log
                )
                mv .coverage .coverage_contrib_multi_gpu
            else
                echo "Skipping Contrib tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
            coverage combine .coverage_contrib_*
            echo "Save coverage report for Contrib tests to .coverage"
        elif [[ "${test_quark_component}" == "torch" ]]; then
            # Make sure the CI actually runs tests on GPU.
            if [[ $(count_cuda_visible_devices) -eq 0 ]]; then
                echo "ERROR: At least one GPU is required to run unit tests."
                exit 1
            else
                python -c "import torch; print(f\"torch.cuda.is_available()={torch.cuda.is_available()}\n\"); \
                           print(f\"torch.version.cuda={torch.version.cuda}\" if torch.version.cuda else f\"torch.version.hip={torch.version.hip}\n\"); \
                           print(f\"torch.cuda.device_count()={torch.cuda.device_count()}\n\"); \
                           print(f\"torch.cuda.get_arch_list()={torch.cuda.get_arch_list()}\n\"); \
                           props=[f\"torch.cuda.get_device_properties({i})={torch.cuda.get_device_properties(i)}\" \
                                for i in range(torch.cuda.device_count())]; print(*(i for i in props), sep='\n');"
                hip_version=$(python -c "import torch; print(torch.version.hip if torch.version.hip else '')")
                cuda_version=$(python -c "import torch; print(torch.version.cuda if torch.version.cuda else '')")
                if [[ -n ${debug} ]]; then
                    if [[ -n "${hip_version}" ]]; then
                        echo "Setting AMD_LOG_LEVEL=${debug}..."
                        export AMD_LOG_LEVEL=${debug}
                    elif [[ -n "${cuda_version}" ]]; then
                        # TODO: Set env var to debug CUDA
                        echo "TODO: CUDA debug mode not implemented yet"
                    fi
                else
                    echo "Debug mode is disabled ${debug}..."
                fi
            fi

            # Run only single gpu tests. Note the call to `-m "not require_dual_gpu"`
            echo "Running PyTorch tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --cov=quark/torch \
                    --cov=quark/common \
                    --cov=quark/__init__.py \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_torch/ \
                    test/test_for_common/ \
                    | tee coverage_pytest.log
            )
            mv .coverage .coverage_torch_single_gpu

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running PyTorch tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        --cov=quark/torch \
                        --cov=quark/common \
                        --cov=quark/__init__.py \
                        --cov-append \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        test/test_for_torch/ \
                        test/test_for_common/ \
                        | tee -a coverage_pytest.log
                )
                mv .coverage .coverage_torch_multi_gpu
            else
                echo "Skipping PyTorch tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
            coverage combine .coverage_torch_*
        elif [[ "${test_quark_component}" == "onnx" ]]; then
            # TODO: Enable $debug mode for ONNX part based on input ${debug}
            echo "Running ONNX tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --cov=quark/onnx \
                    --cov=quark/common \
                    --cov=quark/__init__.py \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_onnx/ \
                    test/test_for_common/ \
                    | tee coverage_pytest.log
            )
            mv .coverage .coverage_onnx_single_gpu

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running ONNX tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        --cov=quark/onnx \
                        --cov=quark/common \
                        --cov=quark/__init__.py \
                        --cov-append \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        test/test_for_onnx/ \
                        test/test_for_common/ \
                        | tee -a coverage_pytest.log
                )
                mv .coverage .coverage_onnx_multi_gpu
            else
                echo "Skipping ONNX tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
            coverage combine .coverage_onnx_*
        elif [[ "${test_quark_component}" == "cli" ]]; then
            echo "Running CLI tests..."
            pip install -r quark/experimental/cli/requirements.txt
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --cov=quark/experimental/cli \
                    --cov=quark/__init__.py \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_cli/ \
                    | tee coverage_pytest.log
            )
        elif [[ "${test_quark_component}" == "ci" ]]; then
            echo "Running CI tests..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --cov=.github/scripts \
                    --cov=tools/ci \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_ci/ \
                    | tee coverage_pytest.log
            )
        elif [[ "${test_quark_component}" == "all" ]]; then
            # Make sure the CI actually runs tests on GPU.
            if [[ $(count_cuda_visible_devices) -eq 0 ]]; then
                echo "ERROR: At least one GPU is required to run unit tests."
                exit 1
            else
                python -c "import torch; print(f\"torch.cuda.is_available()={torch.cuda.is_available()}\n\"); \
                           print(f\"torch.version.cuda={torch.version.cuda}\" if torch.version.cuda else f\"torch.version.hip={torch.version.hip}\n\"); \
                           print(f\"torch.cuda.device_count()={torch.cuda.device_count()}\n\"); \
                           print(f\"torch.cuda.get_arch_list()={torch.cuda.get_arch_list()}\n\"); \
                           props=[f\"torch.cuda.get_device_properties({i})={torch.cuda.get_device_properties(i)}\" \
                                for i in range(torch.cuda.device_count())]; print(*(i for i in props), sep='\n');"
                hip_version=$(python -c "import torch; print(torch.version.hip if torch.version.hip else '')")
                cuda_version=$(python -c "import torch; print(torch.version.cuda if torch.version.cuda else '')")
                if [[ -n ${debug} ]]; then
                    if [[ -n "${hip_version}" ]]; then
                        echo "Setting AMD_LOG_LEVEL=${debug}..."
                        export AMD_LOG_LEVEL=${debug}
                    elif [[ -n "${cuda_version}" ]]; then
                        # TODO: Set env var to debug CUDA
                        echo "TODO: CUDA debug mode not implemented yet"
                    fi
                else
                    echo "Debug mode is disabled ${debug}..."
                fi
            fi

            # Run only single gpu tests. Note the call to `-m "not require_dual_gpu"`
            echo "Running ALL tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --ignore=test/test_for_cli \
                    --cov=quark/onnx \
                    --cov=quark/torch \
                    --cov=quark/common \
                    --cov=quark/__init__.py \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/ \
                    ${CONTRIB_TESTS_FOLDER} \
                    | tee coverage_pytest.log
            )
            mv .coverage .coverage_all_single_gpu

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running ALL tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        --ignore=test/test_for_cli \
                        --cov=quark/onnx \
                        --cov=quark/torch \
                        --cov=quark/common \
                        --cov=quark/__init__.py \
                        --cov-append \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        test/ \
                        ${CONTRIB_TESTS_FOLDER} \
                        | tee -a coverage_pytest.log
                )
                mv .coverage .coverage_all_multi_gpu
            else
                echo "Skipping ALL tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi

            # Install cli requirements and run cli tests after all the other tests to avoid any dependency clashes in the main tests
            pip install -r quark/experimental/cli/requirements.txt
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --cov=quark/experimental/cli \
                    --cov=quark/__init__.py \
                    --cov-append \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_cli/ \
                    | tee -a coverage_pytest.log
            )
            mv .coverage .coverage_all_contrib_single_gpu
            coverage combine .coverage_all_*
        else
            echo "Invalid test_quark_component (${test_quark_component})."
            exit 1
        fi
    else
        echo "Running unit test without coverage test on conda environment ${conda_env_name}..."
        if [[ "${test_quark_component}" == "torch" ]]; then
            echo "Running PyTorch tests without coverage..."

            if [[ $(count_cuda_visible_devices) -eq 0 ]]; then
                echo "ERROR: At least one GPU is required to run unit tests."
                exit 1
            else
                python -c "import torch; print(f\"torch.cuda.is_available()={torch.cuda.is_available()}\n\"); \
                           print(f\"torch.version.cuda={torch.version.cuda}\" if torch.version.cuda else f\"torch.version.hip={torch.version.hip}\n\"); \
                           print(f\"torch.cuda.device_count()={torch.cuda.device_count()}\n\"); \
                           print(f\"torch.cuda.get_arch_list()={torch.cuda.get_arch_list()}\n\"); \
                           props=[f\"torch.cuda.get_device_properties({i})={torch.cuda.get_device_properties(i)}\" \
                                for i in range(torch.cuda.device_count())]; print(*(i for i in props), sep='\n');"
                hip_version=$(python -c "import torch; print(torch.version.hip if torch.version.hip else '')")
                cuda_version=$(python -c "import torch; print(torch.version.cuda if torch.version.cuda else '')")
                if [[ -n ${debug} ]]; then
                    if [[ -n "${hip_version}" ]]; then
                        echo "Setting AMD_LOG_LEVEL=${debug}..."
                        export AMD_LOG_LEVEL=${debug}
                    elif [[ -n "${cuda_version}" ]]; then
                        # TODO: Set env var to debug CUDA
                        echo "TODO: CUDA debug mode not implemented yet"
                    fi
                else
                    echo "Debug mode is disabled ${debug}..."
                fi
            fi

            # Run only single gpu tests. Note the call to `-m "not require_dual_gpu"`
            echo "Running PyTorch tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_torch/ \
                    test/test_for_common/ \
                    | tee coverage_pytest.log
            )

            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
                echo "Running PyTorch tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        test/test_for_torch/ \
                        test/test_for_common/ \
                        | tee -a coverage_pytest.log
                )
            else
                echo "Skipping PyTorch tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
        elif [[ "${test_quark_component}" == "onnx" ]]; then
            echo "Running ONNX tests without coverage..."
            # TODO: Enable $debug mode for ONNX part based on input ${debug}

            echo "Running ONNX tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_onnx/ \
                    test/test_for_common/ \
                    | tee coverage_pytest.log
            )
            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running ONNX tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        test/test_for_onnx/ \
                        test/test_for_common/ \
                        | tee -a coverage_pytest.log
                )
            else
                echo "Skipping ONNX tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
        elif [[ "${test_quark_component}" == "ci" ]]; then
            echo "Running CI tests..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_ci/ \
                    | tee coverage_pytest.log
            )
        elif [[ "${test_quark_component}" == "cli" ]]; then
            echo "Running CLI tests without coverage..."
            pip install -r quark/experimental/cli/requirements.txt
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_cli/ \
                    | tee coverage_pytest.log
            )
        elif [[ "${test_quark_component}" == "contrib" ]]; then
            echo "Running Contrib tests without coverage..."
            echo "Running Contrib tests which require at most 1 GPU..."
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    ${CONTRIB_TESTS_FOLDER} \
                    | tee coverage_pytest.log
            )

            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
                echo "Running Contrib tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        ${CONTRIB_TESTS_FOLDER} \
                        | tee -a coverage_pytest.log
                )
            else
                echo "Skipping Contrib tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
        elif [[ "${test_quark_component}" == "all" ]]; then
            echo "Running ONNX, PyTorch and Contrib tests which require at most 1 GPU without coverage..."
            if [[ $(count_cuda_visible_devices) -eq 0 ]]; then
                echo "ERROR: At least one GPU is required to run unit tests."
                exit 1
            else
                python -c "import torch; print(f\"torch.cuda.is_available()={torch.cuda.is_available()}\n\"); \
                           print(f\"torch.version.cuda={torch.version.cuda}\" if torch.version.cuda else f\"torch.version.hip={torch.version.hip}\n\"); \
                           print(f\"torch.cuda.device_count()={torch.cuda.device_count()}\n\"); \
                           print(f\"torch.cuda.get_arch_list()={torch.cuda.get_arch_list()}\n\"); \
                           props=[f\"torch.cuda.get_device_properties({i})={torch.cuda.get_device_properties(i)}\" \
                                for i in range(torch.cuda.device_count())]; print(*(i for i in props), sep='\n');"
                hip_version=$(python -c "import torch; print(torch.version.hip if torch.version.hip else '')")
                cuda_version=$(python -c "import torch; print(torch.version.cuda if torch.version.cuda else '')")
                if [[ -n ${debug} ]]; then
                    if [[ -n "${hip_version}" ]]; then
                        echo "Setting AMD_LOG_LEVEL=${debug}..."
                        export AMD_LOG_LEVEL=${debug}
                    elif [[ -n "${cuda_version}" ]]; then
                        # TODO: Set env var to debug CUDA
                        echo "TODO: CUDA debug mode not implemented yet"
                    fi
                else
                    echo "Debug mode is disabled ${debug}..."
                fi
            fi

            # Run only single gpu tests. Note the call to `-m "not require_dual_gpu"`
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    --ignore=test/test_for_cli \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test \
                    ${CONTRIB_TESTS_FOLDER} \
                    | tee coverage_pytest.log
            )

            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
                echo "Running ONNX, PyTorch and Contrib tests which require at least 2 GPUs..."
                (
                    set -o pipefail
                    pytest "${PYTEST_LOG_FLAGS[@]}" \
                        --ignore=test/test_for_cli \
                        -m "require_dual_gpu" \
                        --durations=${QUARK_PYTEST_DURATIONS} \
                        test \
                        ${CONTRIB_TESTS_FOLDER} \
                        | tee -a coverage_pytest.log
                )
            else
                echo "Skipping ONNX, PyTorch and Contrib tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi

            # Install cli requirements and run cli tests after all the other tests to avoid any dependency clashes in the main tests
            pip install -r quark/experimental/cli/requirements.txt
            (
                set -o pipefail
                pytest "${PYTEST_LOG_FLAGS[@]}" \
                    -m "not require_dual_gpu" \
                    --durations=${QUARK_PYTEST_DURATIONS} \
                    test/test_for_cli/ \
                    | tee -a coverage_pytest.log
            )
        else
            echo "Invalid test_quark_component (${test_quark_component})."
            exit 1
        fi
    fi
}

generate_code_coverage() {
    echo "Generating code coverage report for branch ${branch}..."

    # Code coverage must be done from within test folder
    cd ${workspace_root_dir}

    # Generate XML code coverage needed for diff-cover in next steps
    coverage xml
}

configure_env_vars

# Set-up env for quark with ORT ${onnxruntime_version}
# set_conda <python_version> <conda_env_name> <workspace_root_dir> <onnxruntime_version> <torch_version> <accelerator_version> <transformers_version> <conda_env_command> <conda_env_clone_from_env>
conda_env_name="quark-env"
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${accelerator_version} ${transformers_version} "activate"
pip install -r ${workspace_root_dir}/test/requirements.txt
pip install transformers==${transformers_version}

if [[ -n "${run_code_coverage}" && ("${run_code_coverage}" == "1" || "${run_code_coverage}" == "true" || "${run_code_coverage}" == "yes") ]]; then
    echo "Installing Quark from source in editable mode with code-coverage analysis..."
    install_quark_from_current_src "true" ${workspace_root_dir}
elif [[ -n "${path_or_url_to_quark_wheel}" ]]; then
    echo "Installing Quark from local wheel without code-coverage analysis..."
    if ! is_path "${path_or_url_to_quark_wheel}"; then
        echo "${path_or_url_to_quark_wheel} is not a valid quark file path or url."
        exit 1
    fi
    install_quark_from_wheel_file ${path_or_url_to_quark_wheel}
else
    echo "Installing Quark from source without code-coverage analysis..."
    install_quark_from_current_src "false" ${workspace_root_dir}
fi
verify_quark_basic_import

clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build
unit_test ${conda_env_name}

if [[ -n "${run_code_coverage}" && ( "${run_code_coverage}" == "1" || "${run_code_coverage,,}" == "true" || "${run_code_coverage,,}" == "yes" ) ]]; then
    generate_code_coverage
fi

# Return to the original folder before this script ran
cd ${CURRENT_DIR}
