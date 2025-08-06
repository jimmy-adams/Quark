#!/bin/bash
set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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

test_quark_component=${5,,}
if [[ -z "${test_quark_component}" ]]; then
    echo "ERROR: The input test_quark_component must be set, but is not set."
    exit 1
fi

run_code_coverage=${6,,}
if [[ -z "${run_code_coverage}" ]]; then
    echo "ERROR: The input run_code_coverage must be set, but is not set."
    exit 1
fi

branch=${7,,}
if [[ -z "${branch}" ]]; then
    echo "ERROR: The input branch must be set, but is not set."
    exit 1
fi

hardware_type=${8,,}
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The input hardware_type must be set, but is not set."
    exit 1
fi

# For HIP
#   LOG_NONE    = 0 (default)
#   LOG_ERROR   = 1
#   LOG_WARNING = 2
#   LOG_INFO    = 3
#   LOG_DEBUG   = 4
# For CUDA: TBD
debug=${9,,}
if [[ -z ${debug} ]]; then
    echo "INFO: The input debug was not set (debug=${debug}), so let's not enable debug..."
fi

path_or_url_to_quark_wheel=${10:-""}
if [[ -z "${path_or_url_to_quark_wheel}" ]]; then
    echo "INFO: The input path_or_url_to_quark_wheel was not set. Local quark repo will be used instead."
fi

# Common functions needed by the unit test script
source ${THIS_DIR}/utils.sh
source ${THIS_DIR}/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}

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

    if [[ "${test_quark_component}" != "torch" && "${test_quark_component}" != "onnx" && "${test_quark_component}" != "contrib" && "${test_quark_component}" != "all"  ]]; then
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

    export HF_HOME="./"
    cd ${workspace_root_dir}/test
    conda activate ${conda_env_name}
    if [[ -n "${run_code_coverage}" && ( "${run_code_coverage}" == "1" || "${run_code_coverage,,}" == "true" || "${run_code_coverage,,}" == "yes" ) ]]; then
        echo "Running unit test with coverage test on conda environment ${conda_env_name} for component ${test_quark_component}..."
        if [[ "${test_quark_component}" == "contrib" || "${test_quark_component}" == "all" ]]; then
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
            pytest -s \
                   --cov-config=setup.cfg \
                   --cov=../quark/contrib \
                   --cov=../quark/__init__.py \
                   --cov-append \
                   -m "not require_dual_gpu" \
                   --durations=0 \
                   ${CONTRIB_TESTS_FOLDER}

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running Contrib tests which require at least 2 GPUs..."
                pytest -s \
                       --cov-config=setup.cfg \
                       --cov=../quark/contrib \
                       --cov=../quark/__init__.py \
                       --cov-append \
                       -m "require_dual_gpu" \
                       --durations=0 \
                       ${CONTRIB_TESTS_FOLDER}
            else
                echo "Skipping Contrib tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi

            mv .coverage .coverage_contrib
            echo "Save coverage report for Contrib tests to .coverage_contrib"
        fi

        if [[ "${test_quark_component}" == "torch" || "${test_quark_component}" == "all" ]]; then
            echo "Running PyTorch tests..."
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
            pytest -s \
                   --cov-config=setup.cfg \
                   --cov=../quark/torch \
                   --cov=../quark/shares \
                   --cov=../quark/__init__.py \
                   --cov-append \
                   -m "not require_dual_gpu" \
                   --durations=0 \
                   test_for_torch/

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running PyTorch tests which require at least 2 GPUs..."
                pytest -s \
                       --cov-config=setup.cfg \
                       --cov=../quark/torch \
                       --cov=../quark/shares \
                       --cov=../quark/__init__.py \
                       --cov-append \
                       -m "require_dual_gpu" \
                       --durations=0 \
                       test_for_torch/
            else
                echo "Skipping PyTorch tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi

            mv .coverage .coverage_torch
            echo "Save coverage report for PyTorch tests to .coverage_torch"
        fi

        if [[ "${test_quark_component}" == "onnx" || "${test_quark_component}" == "all" ]]; then
            echo "Running ONNX tests..."

            # TODO: Enable $debug mode for ONNX part based on input ${debug}
            echo "Running ONNX tests which require at most 1 GPU..."
            pytest -s \
                   --cov-config=setup.cfg \
                   --cov=../quark/onnx \
                   --cov=../quark/shares \
                   --cov=../quark/__init__.py \
                   --cov-append \
                   -m "not require_dual_gpu" \
                   --durations=0 \
                   test_for_onnx/

            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running ONNX tests which require at least 2 GPUs..."
                pytest -s \
                       --cov-config=setup.cfg \
                       --cov=../quark/onnx \
                       --cov=../quark/shares \
                       --cov=../quark/__init__.py \
                       --cov-append \
                       -m "require_dual_gpu" \
                       --durations=0 \
                       test_for_onnx/
            else
                echo "Skipping ONNX tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
            mv .coverage .coverage_onnx
            echo "Save coverage report for ONNX tests to .coverage_onnx"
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
            pytest -s \
                -m "not require_dual_gpu" \
                --durations=0 \
                test_for_torch/

            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
                echo "Running PyTorch tests which require at least 2 GPUs..."
                pytest -s \
                    -m "require_dual_gpu" \
                    --durations=0 \
                    test_for_torch/
            else
                echo "Skipping PyTorch tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
        elif [[ "${test_quark_component}" == "onnx" ]]; then
            echo "Running ONNX tests without coverage..."
            # TODO: Enable $debug mode for ONNX part based on input ${debug}

            echo "Running ONNX tests which require at most 1 GPU..."
            pytest -s -m "not require_dual_gpu" --durations=0 test_for_onnx/
            # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                echo "Running ONNX tests which require at least 2 GPUs..."
                pytest -s -m "require_dual_gpu" --durations=0 test_for_onnx/
            else
                echo "Skipping ONNX tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
        elif [[ "${test_quark_component}" == "contrib" ]]; then
            echo "Running Contrib tests without coverage..."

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
            echo "Running Contrib tests which require at most 1 GPU..."
            pytest -s \
                -m "not require_dual_gpu" \
                --durations=0 \
                ${CONTRIB_TESTS_FOLDER}

            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
                echo "Running Contrib tests which require at least 2 GPUs..."
                pytest -s \
                    -m "require_dual_gpu" \
                    --durations=0 \
                    ${CONTRIB_TESTS_FOLDER}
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
            pytest -s -m "not require_dual_gpu" --durations=0 ${THIS_DIR}/../../test ${CONTRIB_TESTS_FOLDER}

            if [[ $(count_cuda_visible_devices) -gt 1 ]]; then
                # Run only multi gpu tests. Note the call to `-m "require_dual_gpu"`
                echo "Running ONNX, PyTorch and Contrib tests which require at least 2 GPUs..."
                pytest -s -m "require_dual_gpu" --durations=0 ${THIS_DIR}/../../test ${CONTRIB_TESTS_FOLDER}
            else
                echo "Skipping ONNX, PyTorch and Contrib tests which require at least 2 GPUs (not $(count_cuda_visible_devices) -gt 1)..."
            fi
        else
            echo "Invalid test_quark_component (${test_quark_component})."
            exit 1
        fi
    fi
}

generate_code_coverage() {
    echo "Generating code coverage report for '${test_quark_component}' quark component(s) on branch ${branch}..."

    if [[ "${test_quark_component}" != "torch" && "${test_quark_component}" != "onnx" && "${test_quark_component}" != "contrib" && "${test_quark_component}" != "all"  ]]; then
        echo "Invalid test_quark_component (${test_quark_component})."
        exit 1
    fi

    # Code coverage must be done from within test folder
    cd ${workspace_root_dir}/test

    # When computing coverage for one quark API (e.g. onnx or torch), try to copy cache for the other components from gh-pages branch
    target_subdir="$([ "${branch}" == "main" ] && echo "coverage" || echo "${branch}/coverage")"
    if [[ "${test_quark_component}" == "torch" ]]; then
        if [[ -f "${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_onnx" ]]; then
            echo "Copying coverage cache from ${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_onnx"
            cp ${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_onnx ./
        else
            echo "${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_onnx not found..."
        fi
    elif [[ "${test_quark_component}" == "onnx" ]]; then
        if [[ -f "${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_torch" ]]; then
            echo "Copying coverage cache from ${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_torch"
            cp ${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_torch ./
        else
            echo "${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_torch not found..."
        fi
    elif [[ "${test_quark_component}" == "contrib" ]]; then
        if [[ -f "${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_contrib" ]]; then
            echo "Copying coverage cache from ${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_contrib"
            cp ${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_contrib ./
        else
            echo "${workspace_root_dir}/gh-pages_branch/${target_subdir}/.coverage_contrib not found..."
        fi
    else
        echo "Skipping copy from ${workspace_root_dir}/gh-pages_branch/${target_subdir} because all 'onnx', 'torch' and 'contrib' coverage will be generated."
    fi

    # Combine Quark ONNX and Quark Torch report, if applicable
    if [[ -f .coverage_torch && -f .coverage_onnx && -f .coverage_contrib ]]; then
        echo "Combine code coverage report with .coverage_torch, .coverage_onnx and .coverage_contrib"
        coverage combine --rcfile=setup.cfg --keep .coverage_torch .coverage_onnx .coverage_contrib
    else
        echo "Either or all .coverage_torch, .coverage_onnx or .coverage_contrib were not found. Generating coverage with all the local .coverage_* files."
        [[ -f .coverage_torch ]] || echo "   .coverage_torch NOT found."
        [[ -f .coverage_onnx ]] || echo "   .coverage_onnx NOT found."
        [[ -f .coverage_contrib ]] || echo "   .coverage_contrib NOT found."
        coverage combine --rcfile=setup.cfg --keep .coverage_*  # .coverage is renamed to .coverage_onnx, .coverage_torch or .coverage_contrib in previous steps
    fi

    # Generate HTML code coverage
    coverage html --rcfile=setup.cfg -d htmlcov

    ## Update .coverage_torch and .coverage_onnx to gh-pages for next use
    cp .coverage_* ./htmlcov/

    # Removing .gitignore to allow upload to gh-branches in next steps
    rm -f ./htmlcov/.gitignore

    ## Calculate coverage rate of quark/torch and/or quark/onnx
    if [[ "${test_quark_component}" == "torch" || "${test_quark_component}" == "all" ]]; then
        coverage html --include="../quark/torch/*,../quark/shares/*" -d coverage_torch
    fi
    if [[ "${test_quark_component}" == "onnx" || "${test_quark_component}" == "all" ]]; then
        coverage html --include="../quark/onnx/*,../quark/shares/*" -d coverage_onnx
    fi
    if [[ "${test_quark_component}" == "contrib" || "${test_quark_component}" == "all" ]]; then
        coverage html --include="../quark/contrib/*,../quark/shares/*" -d coverage_contrib
    fi

    # Generate XML code coverage needed for diff-cover in next steps
    coverage xml

    # Update auto generated HTML files with coverage rate for both quark/torch and/or quark/onnx
    if [[ -f htmlcov/index.html && -f htmlcov/class_index.html && -f htmlcov/function_index.html && -f coverage_torch/index.html && -f coverage_onnx/index.html && -f coverage_contrib/index.html ]]; then
        coverage_torch=$(grep -oP '<span class="pc_cov">\K[0-9]+%' coverage_torch/index.html)
        coverage_onnx=$(grep -oP '<span class="pc_cov">\K[0-9]+%' coverage_onnx/index.html)
        coverage_contrib=$(grep -oP '<span class="pc_cov">\K[0-9]+%' coverage_contrib/index.html)
        echo "Coverage of quark/torch: ${coverage_torch}"
        echo "Coverage of quark/onnx: ${coverage_onnx}"
        echo "Coverage of quark/contrib: ${coverage_contrib}"
        sed -i "s|<h1>Coverage report|<h1>Coverage of quark|g" htmlcov/index.html
        sed -i "/<\/h1>/a <br>\n<h2>Coverage of quark/torch:\n\t<span class=\"pc_cov\">${coverage_torch}</span>\n</h2> \n<h2>Coverage of quark/onnx:\n\t<span class=\"pc_cov\">${coverage_onnx}</span>\n</h2> \n<h2>Coverage of quark/contrib:\n\t<span class=\"pc_cov\">${coverage_contrib}</span>\n</h2>" htmlcov/index.html
        sed -i "s|<h1>Coverage report|<h1>Coverage of quark|g" htmlcov/class_index.html
        sed -i "/<\/h1>/a <br>\n<h2>Coverage of quark/torch:\n\t<span class=\"pc_cov\">${coverage_torch}</span>\n</h2> \n<h2>Coverage of quark/onnx:\n\t<span class=\"pc_cov\">${coverage_onnx}</span>\n</h2> \n<h2>Coverage of quark/contrib:\n\t<span class=\"pc_cov\">${coverage_contrib}</span>\n</h2>" htmlcov/class_index.html
        sed -i "s|<h1>Coverage report|<h1>Coverage of quark|g" htmlcov/function_index.html
        sed -i "/<\/h1>/a <br>\n<h2>Coverage of quark/torch:\n\t<span class=\"pc_cov\">${coverage_torch}</span>\n</h2> \n<h2>Coverage of quark/onnx:\n\t<span class=\"pc_cov\">${coverage_onnx}</span>\n</h2> \n<h2>Coverage of quark/contrib:\n\t<span class=\"pc_cov\">${coverage_contrib}</span>\n</h2>" htmlcov/function_index.html
    else
        echo "Something went wrong. Code coverage files not found!"
        [[ -f htmlcov/index.html ]] || echo "   htmlcov/index.html NOT found."
        [[ -f htmlcov/class_index.html ]] || echo "   htmlcov/class_index.html NOT found."
        [[ -f htmlcov/function_index.html ]] || echo "   htmlcov/function_index.html NOT found."
        [[ -f coverage_torch/index.html ]] || echo "   coverage_torch/index.html NOT found."
        [[ -f coverage_onnx/index.html ]] || echo "   coverage_onnx/index.html NOT found."
        [[ -f coverage_contrib/index.html ]] || echo "   coverage_contrib/index.html NOT found."
        exit 1
    fi
}

configure_env_vars
conda_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}"

# Set-up env for quark with ORT ${onnxruntime_version}
# set_conda <python_version> <conda_env_name> <workspace_root_dir> <onnxruntime_version> <torch_version>
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type}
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
