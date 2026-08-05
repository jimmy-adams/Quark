#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/utils.sh"
configure_ci_verbose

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

accelerator_version=${3,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

set_conda() {
    python_version=${1}       # e.g., 3.13 (not 3 nor 313)
    conda_env_name=${2}       # e.g., quark_reg_py313_onnxruntime1222_torch2100_transformers457 for python 3.13, onnxruntime 1.22.2, torch 2.10.0 and transformers 4.57
    workspace_root_dir=${3}   # e.g., /root/github/quark
    onnxruntime_version=${4}  # e.g., 1.22.2
    torch_version=${5}        # e.g., 2.10.0
    accelerator_version=${6}        # e.g., cpu, cuda-11.8, cuda-12.1, cuda-12.4, rocm-6.1, rocm-6.2
    transformers_version=${7} # e.g., 4.57
    conda_env_command=${8}    # e.g., one of "activate", "create" or "clone"
                              #       "activate", means only activate the existed conda env named ${conda_env_name}
                              #       "create",   means create a new conda env named ${conda_env_name}
                              #       "clone",    means clone a new conda env named ${conda_env_name} from the existed one ${conda_env_clone_from_env}
    conda_env_clone_from_env=${9}

    export HOME=${workspace_root_dir}
    conda init
    source ~/.bashrc
    if [[ "${conda_env_command}" == "activate" ]]; then
        echo "Skip creating conda env, only activate ${conda_env_name}"
        conda activate ${conda_env_name} || {
            echo "ERROR: conda env ${conda_env_name} does not exist."
            exit 1
        }
    elif [[ "${conda_env_command}" == "create" ]]; then
        echo "Creating & activating conda env ${conda_env_name} ..."
        # pip is appended explicitly because the conda-forge `python` package no longer pulls
        # it in by default; without it, `pip` falls back to base /opt/conda/bin/pip and silently
        # writes to the wrong site-packages while `python` runs from the activated env.
        conda create -y --override-channels -c conda-forge -n ${conda_env_name} python=${python_version} pip
        conda activate ${conda_env_name} || {
            echo "ERROR: conda env ${conda_env_name} does not exist."
            exit 1
        }
    elif [[ "${conda_env_command}" == "clone" ]]; then
	echo "Cloning conda env ${conda_env_name} from ${conda_env_clone_from_env}..."
	conda create --name ${conda_env_name} --clone ${conda_env_clone_from_env}
	conda activate ${conda_env_name} || {
            echo "ERROR: conda env ${conda_env_name} does not exist."
            exit 1
        }
    else
        echo "ERROR: Unsupported conda_env_command: '${conda_env_command}'"
        echo "Supported values: activate, create, clone"
        exit 1
    fi

    # Ensure pip is installed inside the activated env. The conda-forge `python`
    # package no longer pulls pip in by default, so without this `pip` falls
    # back to base /opt/conda/bin/pip and silently writes to the wrong
    # site-packages while `python` runs from the activated env. The `create`
    # branch above already adds pip explicitly, but this safety net also covers
    # the `activate` and `clone` paths used by the prebuilt CI docker images.
    if [[ -n "${CONDA_PREFIX}" && ! -x "${CONDA_PREFIX}/bin/pip" ]]; then
        echo "[set_conda] pip missing from ${CONDA_PREFIX}; installing it into the env."
        conda install -y pip
    fi

    # Put the env's libstdc++ ahead of the system one on the loader search path.
    # conda-forge's libsqlite >= 3.53.4 pulls ICU into the env, and its
    # libicui18n.so.78 is built with gcc-14, so it needs CXXABI_1.3.15 while the
    # Ubuntu 22.04 system libstdc++ only goes up to CXXABI_1.3.13. The env does
    # ship a new enough libstdc++ (libstdcxx-ng, installed at image build time),
    # but `import torch` loads the system copy first -- the torch wheel's RPATH
    # doesn't cover libstdc++ -- and a SONAME that is already loaded is reused
    # without re-running the search, so ICU inherits the old one and `import
    # sqlite3` (reached via nltk in the llm_ptq examples) fails. Exporting this
    # makes that first load resolve to the env copy, which is ABI backward
    # compatible and therefore safe for torch as well.
    if [[ -n "${CONDA_PREFIX}" ]]; then
        export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        echo "[set_conda] LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
    fi

    # Install pytorch and onnxruntime before other quark dependencies to make sure the correct variant is selected
    source ${THIS_DIR}/install_torch.sh
    install_torch ${torch_version} ${accelerator_version} ${conda_env_name} ${workspace_root_dir}

    source ${THIS_DIR}/install_onnxruntime.sh
    install_onnxruntime ${onnxruntime_version} ${accelerator_version} ${python_version} ${conda_env_name} ${workspace_root_dir}


    # Install specific transformers version from CI matrix
    # Note: transformers is NOT listed in requirements.txt or test/requirements.txt
    # The version is determined by the CI workflow matrix in:
    # - .github/workflows/ci_unittest_main_torch.yml
    # - .github/workflows/ci_unittest_main_onnx.yml
    # Policy: Test with 2 versions - chosen stable version (4.55.4) and latest version (4.57.0) for future compatibility
    echo "Installing transformers==${transformers_version}..."
    pip install transformers==${transformers_version}

    pip install build setuptools wheel
}

verify_quark_basic_import() {
    python -c 'import torch;print(torch.cuda.is_available())'
    python -c 'import quark; print(quark.__version__)'
}

verify_quark_import_with_kernel_build() {
    # Bare import passes even when the stable-ABI JIT silently failed
    # (loader swallows the exception and leaves kernel_ext=None) -- assert
    # the kernel actually loaded so wheel-packaging regressions fail here.
    python -c "
import quark.torch.kernel
import quark.onnx.operators.custom_ops
from quark.torch.kernel.hw_emulation import extensions
assert extensions.kernel_ext is not None, 'hw_emulation kernel_ext is None -- kernel extension failed to load'
"
}

clean_quark_torch_extensions_cache() {
    root_dir=${1:-${workspace_root_dir}}

    kernel_ext_dir="${root_dir}/.cache/torch_extensions"
    echo "Cleaning the Quark's torch_extensions directory at ${kernel_ext_dir}"
    rm -rfv ${kernel_ext_dir}/
}

install_quark_from_current_src() {
    # Builds Quark against the active conda env's torch (installed by
    # install_torch.sh). --no-build-isolation skips pip's isolated build-env
    # torch download and reuses the conda env's torch directly -- faster and
    # guarantees we test the same torch install_torch.sh installed.

    editable_build=${1,,} # e.g., true or false
    root_dir=${2:-${workspace_root_dir}}

    # Fail fast if the caller forgot to run install_torch first.
    python -c "import torch" 2>/dev/null \
        || { echo "ERROR: torch is not importable; install_torch must run first" >&2; exit 1; }

    # protobuf-protoc-bin / mypy-protobuf are PEP 517 build-system requires
    # (see pyproject.toml); --no-(build-)isolation skips pip's auto-install of
    # those, so they must already be in the active env. Installed here (not in
    # set_conda) to avoid pulling types-protobuf into the lint env, where it
    # would shadow mypy's protobuf stubs and surface latent quark.onnx errors.
    pip install "protobuf-protoc-bin==31.1" mypy-protobuf

    # build (PEP 517 frontend for `python -m build` below) + setuptools/wheel
    # (the build backend, needed because --no-build-isolation reuses this env).
    #
    # set_conda already installs these inside Quark's own CI conda images, so the
    # standard regression scripts get them for free. But any caller that runs
    # inside a THIRD-PARTY / prebuilt image (which ships its own Python and is
    # therefore NOT set up via set_conda) reaches this function without them and
    # would hit "No module named build". Concretely today that is:
    #   - tools/ci/run_torch_mix_precision_regression_test.sh
    #       (weekly_mix_precision_reg.yml, runs in the vLLM image)
    #   - tools/ci/run_llm_eval_with_vllm.sh source-build fallback
    #       (vLLM eval image, when the prebuilt wheel's cpXY tag != container Python)
    # i.e. the rule of thumb: if the workflow runs in an image Quark didn't build
    # (no set_conda), it relies on this line. Installing here keeps the source
    # build self-sufficient regardless of how the env was set up (idempotent /
    # "already satisfied" when set_conda did run).
    pip install build setuptools wheel

    cd ${root_dir}
    if [[ -n "${editable_build}" && ("${editable_build}" == "1" || "${editable_build}" == "true" || "${editable_build}" == "yes") ]]; then
        echo "Installing quark in editable mode"
        pip install --no-build-isolation -e .
    else
        echo "Installing quark from locally built wheel"
        python -m build --no-isolation . --sdist --wheel --outdir output_whl
        pip install output_whl/*.whl
    fi
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

quark_wheel_local_tag() {
    # Build the PEP 440 LOCAL version segment (the part after '+') of a native
    # wheel from the same variant dimensions the publish workflow uses
    # (see .github/workflows/_wheel_catalog.yml). Examples:
    #   cpu          + torch 2.10.0 -> torch2.10
    #   cuda-12.8.1  + torch 2.10.0 -> cu128.torch2.10
    #   rocm-7.1     + torch 2.10.0 -> rocm71.torch2.10
    local accel=${1,,}
    local torch=${2}
    local torch_mm
    torch_mm=$(echo "${torch}" | grep -oE '^[0-9]+\.[0-9]+')   # 2.10.0 -> 2.10
    if [[ -z "${torch_mm}" ]]; then echo "ERROR_TORCH"; return 1; fi
    case "${accel}" in
        cpu)
            echo "torch${torch_mm}" ;;
        cuda-*)
            local ver=${accel#cuda-}; local ma=${ver%%.*}; local rest=${ver#*.}; local mi=${rest%%.*}
            echo "cu${ma}${mi}.torch${torch_mm}" ;;
        rocm-*)
            local ver=${accel#rocm-}; local ma=${ver%%.*}; local rest=${ver#*.}; local mi=${rest%%.*}
            echo "rocm${ma}${mi}.torch${torch_mm}" ;;
        *)
            echo "ERROR_ACCEL"; return 1 ;;
    esac
}

quark_wheel_platform_tag() {
    # Build the wheel platform tag from python version + OS, e.g.
    #   3.13 + linux   -> cp313-cp313-manylinux_2_28_x86_64
    #   3.13 + windows -> cp313-cp313-win_amd64
    # Linux wheels are always auditwheel-repaired to manylinux_2_28_x86_64 (see
    # packaging.sh / _wheel_catalog.yml) -- plain linux_x86_64 wheels are no
    # longer published, so the native artifactory lookup must match manylinux.
    local py=${1}
    local os=${2,,}
    if [[ -z "${py}" ]]; then echo "ERROR_PY"; return 1; fi
    local cp="cp${py//./}"   # 3.13 -> cp313
    case "${os}" in
        linux|ubuntu*) echo "${cp}-${cp}-manylinux_2_28_x86_64" ;;
        win|windows|win_amd64) echo "${cp}-${cp}-win_amd64" ;;
        *) echo "ERROR_OS"; return 1 ;;
    esac
}

quark_assert_wheel_matches_env() {
    # Guard against installing a wheel whose precompiled _C is ABI-bound to a
    # different torch/python/accelerator than the test env (which is chosen
    # INDEPENDENTLY by the Docker image the workflow selects); such a mismatch
    # fails cryptically at `import quark`, so we fail FAST here.
    #
    # The ONLY thing a wheel filename reliably tells us about its ABI variant is
    # its PEP 440 local-version tag, and only PUBLISHED native wheels encode the
    # variant there (e.g. +rocm71.torch2.10 / +cu128.torch2.11; see
    # _wheel_catalog.yml). We assert against that tag alone:
    #   * universal py3-none-any wheels carry no _C (JIT on import) -> always ok;
    #   * a recognizable variant tag must equal this env's variant -> else fail;
    #   * any other local tag (in-run CI builds tag the git sha, e.g. +f828ca6;
    #     packaging.sh) encodes no variant, so the name can't be checked -> defer
    #     to verify_quark_import_with_kernel_build, which loads the kernel and so
    #     catches a genuine ABI mismatch at import.
    # The platform tag (linux_x86_64 vs auditwheel's manylinux_2_28_x86_64) is
    # NOT ABI-discriminating and both published and in-run linux wheels ship
    # manylinux, so it is deliberately ignored here.
    local fname="${1##*/}"     # basename of path or URL
    fname="${fname%%\?*}"      # drop any URL query string

    if [[ "${fname}" == *-py3-none-any.whl ]]; then
        echo "Wheel '${fname}' is universal (py3-none-any); compatible with any torch env (JIT on import)."
        return 0
    fi
    if [[ "${fname}" != *.whl ]]; then
        # Not a wheel filename we can reason about (e.g. sdist .zip/.tar.gz) -- leave it to pip.
        return 0
    fi

    # Extract the wheel's local-version tag: the segment between the first '+'
    # and the next '-' (PEP 427: dist-version[+local]-pytag-abitag-plat.whl; our
    # dist name 'amd_quark' has no '-' to confuse the split).
    local wheel_local=""
    if [[ "${fname}" == *+* ]]; then
        wheel_local="${fname#*+}"
        wheel_local="${wheel_local%%-*}"
    fi

    # No recognizable variant tag (in-run git-sha build, untagged, or dev wheel)
    # -> the filename tells us nothing to check; let the import-time kernel check
    # be the safety net.
    if [[ ! "${wheel_local}" =~ ^((cu|rocm)[0-9]+\.)?torch[0-9]+\.[0-9]+$ ]]; then
        echo "Wheel '${fname}' carries no variant tag (local='${wheel_local:-none}'); name can't be matched to the env -- installing as-is (verify_quark_import_with_kernel_build still checks the ABI at import)."
        return 0
    fi

    local accel=${QUARK_WHEEL_ACCELERATOR:-${ACCELERATOR_VERSION:-}}
    local torch=${QUARK_WHEEL_PYTORCH:-${PYTORCH_VERSION:-}}
    if [[ -z "${accel}" || -z "${torch}" ]]; then
        echo "WARNING: cannot verify variant wheel against the test env (missing ACCELERATOR_VERSION/PYTORCH_VERSION); installing '${fname}' as-is."
        return 0
    fi

    local exp_local
    exp_local=$(quark_wheel_local_tag "${accel}" "${torch}")
    if [[ "${exp_local}" == ERROR_* || -z "${exp_local}" ]]; then
        echo "WARNING: cannot build expected variant tag from env (accel='${accel}' torch='${torch}'); installing '${fname}' as-is."
        return 0
    fi

    if [[ "${wheel_local}" == "${exp_local}" ]]; then
        echo "Native wheel '${fname}' matches the test env variant (+${exp_local})."
        return 0
    fi

    echo "ERROR: native wheel '${fname}' variant '+${wheel_local}' does NOT match the test environment."
    echo "  test env (Docker image): torch='${torch}' accelerator='${accel}'"
    echo "  expected variant tag    : +${exp_local}"
    echo "  A native wheel's precompiled kernels are ABI-bound to one torch/accelerator;"
    echo "  installing a mismatched one fails at 'import quark'. To fix, either:"
    echo "    * point quark_wheel_url at a wheel whose variant matches the test env above, or"
    echo "    * use the universal (py3-none-any) wheel (JIT-builds for any torch), or"
    echo "    * change the workflow's torch_version/accelerator_version to match the wheel."
    exit 1
}

quark_relax_jit_guard_for_universal() {
    # A universal (py3-none-any) wheel ships no precompiled _C and JIT-compiles
    # the kernel on import BY DESIGN. The QUARK_BUILD_DISABLE_JIT_FALLBACK guard
    # (set by get_torch_disable_jit_fallback_policy for torch>=2.10) is meant for
    # NATIVE wheels -- it turns a missing precompiled _C into a hard error. If a
    # workflow sets that guard but then installs a UNIVERSAL wheel (e.g. the guard
    # action's `universal` input disagreed with what was actually installed, as
    # happened when an empty quark_wheel_universal reached the guard as "false"
    # but install as "true"), `import quark` hard-fails with:
    #   "hw_emulation not available and QUARK_BUILD_DISABLE_JIT_FALLBACK is set".
    # install_quark and the test run in the SAME shell, so clearing the guard here
    # lets the universal wheel JIT as intended -- making the system self-correct
    # regardless of how the workflow plumbed the input. This fires ONLY for
    # genuine universal wheels, so the native-wheel packaging guard stays intact.
    if [[ -n "${QUARK_BUILD_DISABLE_JIT_FALLBACK:-}" ]]; then
        echo "[install_quark] Installed a universal (py3-none-any) wheel; unsetting QUARK_BUILD_DISABLE_JIT_FALLBACK so the kernel can JIT-compile on import (the guard only applies to native wheels)."
        unset QUARK_BUILD_DISABLE_JIT_FALLBACK
    fi
}

install_quark_from_artifactory() {
    # Selects WHICH wheel variant to install from artifactory by the SAME
    # dimensions the publish workflow builds them with (universal vs native; and
    # for native: accelerator / torch / python / os). The wheel VERSION (dev
    # date for nightly) is orthogonal to the variant and defaults to "latest" --
    # callers don't need to know the date to pick a variant.
    package_name=${1}                   # amd-quark-nightly | amd-quark
    branch_name_or_version=${2:-""}     # nightly: optional dev version pin (e.g. 0.12.dev20260604), empty=latest
                                        # amd-quark: REQUIRED release branch (e.g. release/0.12)
    universal=${3:-true}                # true (default) -> py3-none-any ; false -> native variant
    variant_accel=${4:-}                # native only, e.g. cpu | cuda-12.8.1 | rocm-7.1
    variant_torch=${5:-}                # native only, e.g. 2.10.0
    variant_py=${6:-}                   # native only, e.g. 3.13
    variant_os=${7:-linux}             # native only, linux | windows

    universal=${universal,,}
    local want_universal="false"
    if [[ "${universal}" == "true" || "${universal}" == "1" || "${universal}" == "yes" ]]; then
        want_universal="true"
    fi

    # Only the native path uses accel/torch/py/os; printing them for a universal
    # install is misleading (the universal wheel is torch/accelerator-agnostic).
    if [[ "${want_universal}" == "true" ]]; then
        echo "Installing ${package_name} (${branch_name_or_version:-latest}) from artifactory (universal=true; torch/accelerator-agnostic, JIT on import)..."
        # A universal wheel must JIT on import, so clear any native-wheel guard.
        quark_relax_jit_guard_for_universal
    else
        echo "Installing ${package_name} (${branch_name_or_version:-latest}) from artifactory (universal=false, accel=${variant_accel:-n/a}, torch=${variant_torch:-n/a}, py=${variant_py:-n/a}, os=${variant_os})..."
    fi

    repo_name="uai-pip-local"
    artifactory_host="xcoartifactory.xilinx.com"
    base_url="https://${artifactory_host}/artifactory"

    # For a native variant, build the wheel filename fragments up front and fail
    # fast on bad dimensions. Dots are escaped for use inside grep/sed ERE.
    local localtag="" plattag="" localtag_re="" plattag_re=""
    if [[ "${want_universal}" != "true" ]]; then
        localtag=$(quark_wheel_local_tag "${variant_accel}" "${variant_torch}")
        plattag=$(quark_wheel_platform_tag "${variant_py}" "${variant_os}")
        if [[ "${localtag}" == ERROR_* || -z "${localtag}" ]]; then
            echo "ERROR: cannot build local tag from accelerator='${variant_accel}' torch='${variant_torch}'."
            exit 1
        fi
        if [[ "${plattag}" == ERROR_* || -z "${plattag}" ]]; then
            echo "ERROR: cannot build platform tag from python='${variant_py}' os='${variant_os}'."
            exit 1
        fi
        localtag_re=${localtag//./\\.}
        plattag_re=${plattag//./\\.}
        echo "Native variant tags: +${localtag} ${plattag}"
    fi

    if [[ "${package_name}" == "amd-quark-nightly" ]]; then
        # The nightly index hosts MANY variants of the SAME version, e.g.
        #   amd_quark_nightly-0.12.devYYYYMMDD+cu128.torch2.10-...-win_amd64.whl          (CUDA, Windows)
        #   amd_quark_nightly-0.12.devYYYYMMDD+rocm71.torch2.10-...-manylinux_2_28_x86_64.whl (ROCm)
        #   amd_quark_nightly-0.12.devYYYYMMDD+torch2.10-...-manylinux_2_28_x86_64.whl       (CPU build)
        #   amd_quark_nightly-0.12.devYYYYMMDD-py3-none-any.whl                            (universal)
        # We DEFAULT to the universal wheel (it ships no precompiled _C and
        # JIT-builds the kernel against the host's torch/GPU at import), but a
        # native variant can be selected via universal=false + accel/torch/py/os.
        #
        # We always end up with an exact full version string and pin it with PEP
        # 440 ARBITRARY EQUALITY (===), a STRING match. The universal wheel's
        # version is "0.12.devYYYYMMDD" (no local); native wheels are
        # "0.12.devYYYYMMDD+<local>". So === picks EXACTLY the intended variant
        # (plain == would also match +local wheels, hence ===).
        simple_index="${base_url}/api/pypi/${repo_name}/simple"
        local index_listing pin_re
        index_listing=$(curl -s --insecure "${simple_index}/amd-quark-nightly/")

        # pin_re matches the full wheel FILENAME (for grep); strip_suffix_re is
        # what we cut off the end (after the version) to recover the version with
        # sed. We strip only the platform-tag suffix (which has no '+'), so the
        # captured version keeps its +local segment for native wheels.
        if [[ "${want_universal}" == "true" ]]; then
            # The GENUINE universal wheel has NO local (+...) segment:
            #   amd_quark_nightly-0.12.devYYYYMMDD-py3-none-any.whl
            # The index has also (mistakenly) hosted py3-none-any wheels that DO
            # carry a local tag, e.g. ...devYYYYMMDD+torch2.9-py3-none-any.whl and
            # ...+rocm64.torch2.9-py3-none-any.whl. Those must NOT be picked: they
            # aren't real torch-agnostic universals AND they corrupt the "latest"
            # sort (sort -V ranks '...0530+torch2.9' above the newer '...0607').
            # So forbid '+' in the version part via [^"#+]* instead of [^"#]*.
            wheel_suffix="-py3-none-any.whl"
            pin_re="amd_quark_nightly-[^\"#+]*-py3-none-any\\.whl"
            strip_suffix_re="-py3-none-any\\.whl"
        else
            wheel_suffix="+${localtag}-${plattag}.whl"
            pin_re="amd_quark_nightly-[^\"#]*\\+${localtag_re}-${plattag_re}\\.whl"
            strip_suffix_re="-${plattag_re}\\.whl"
        fi

        package_version="${branch_name_or_version}"
        version_regex='^([0-9]+)(\.[0-9]+)+(\.dev[0-9]{8})$'
        if [[ -n "${package_version}" && ! "${package_version}" =~ ${version_regex} ]]; then
            echo "ERROR: amd-quark-nightly version should be X.Y.Z.devYYYYMMDD or empty (variant is chosen via accel/torch/py/os, not the version)!"
            exit 1
        fi

        if [[ -z "${package_version}" ]]; then
            # No date pinned: discover the latest matching variant from the simple
            # index by parsing only the matching wheel FILENAMES (so we don't
            # depend on how the index formats its hrefs), newest by version sort.
            echo "Discovering latest matching amd-quark-nightly wheel (${wheel_suffix}) from ${simple_index}/amd-quark-nightly/ ..."
            package_version=$(echo "${index_listing}" \
                | grep -oE "${pin_re}" \
                | sed -E "s/^amd_quark_nightly-(.*)${strip_suffix_re}\$/\\1/" \
                | sort -uV | tail -n1)
            if [[ -z "${package_version}" ]]; then
                echo "ERROR: could not find any amd_quark_nightly-*${wheel_suffix} on the index ${simple_index}/amd-quark-nightly/."
                exit 1
            fi
        elif [[ "${want_universal}" != "true" ]]; then
            # Date pinned + native variant: append the local segment so === hits
            # the exact native wheel for that day.
            package_version="${package_version}+${localtag}"
        fi
        echo "Selected amd-quark-nightly version: ${package_version}"

        # Two-step install to keep --pre scoped to amd-quark-nightly only.
        #
        # amd-quark-nightly is published with a pre-release/dev version, so --pre
        # is required for pip to select it. But --pre is GLOBAL: in a single
        # resolve it also lets every dependency pick pre-releases, which silently
        # pulled e.g. scipy 1.18.0rc1 (a pre-release that removed sqrtm's `disp`
        # arg) instead of the stable 1.17.1 the build-wheel flow gets -- breaking
        # the diffusers FID eval. Splitting the install confines --pre to the
        # package itself:
        #   1) install the selected wheel only (=== pin, --pre --no-deps);
        #   2) install its dependencies as STABLE releases (no --pre).
        # -i points the primary index at artifactory (where amd-quark-nightly
        # lives); --extra-index-url re-adds public PyPI so deps like `evaluate`
        # resolve. The release branch below needs neither because it pip-installs
        # a local wheel file with the default index left intact.
        echo pip install "${package_name}===${package_version}" --pre --no-cache --no-deps --trusted-host ${artifactory_host} -i "${simple_index}/"
        pip install "${package_name}===${package_version}" --pre --no-cache --no-deps --trusted-host ${artifactory_host} -i "${simple_index}/"
        echo pip install "${package_name}===${package_version}" --no-cache --trusted-host ${artifactory_host} -i "${simple_index}/" --extra-index-url https://pypi.org/simple/
        pip install "${package_name}===${package_version}" --no-cache --trusted-host ${artifactory_host} -i "${simple_index}/" --extra-index-url https://pypi.org/simple/
    elif [[ "${package_name}" == "amd-quark" ]]; then
        if [[ "${branch_name_or_version}" =~ ^"release" ]]; then
            search_url="/api/storage"
            base_part_url="/${repo_name}/com/amd/quark"
            part_url="/${branch_name_or_version}"

            # The release folder hosts the universal (py3-none-any) wheel AND
            # platform-specific wheels (+cu/+rocm/+torch) plus sdist .zip/.tar.gz.
            # We DEFAULT to the universal wheel, but a native variant can be
            # selected via universal=false + accel/torch/py/os. We list the
            # release folder and pick the matching wheel (latest by version sort);
            # the old ?lastModified logic grabbed whatever was uploaded last,
            # regardless of variant, which is why it could land on a platform
            # wheel or even a .zip.
            #
            # To install a specific rc or an arbitrary wheel, paste its full URL
            # via quark_wheel_url -- that takes priority and is handled by
            # install_quark_from_wheel_file, bypassing this function.
            local release_re release_desc
            if [[ "${want_universal}" == "true" ]]; then
                release_re='amd_quark-[^"/]*-py3-none-any\.whl'
                release_desc="universal (py3-none-any)"
            else
                release_re="amd_quark-[^\"/]*\\+${localtag_re}-${plattag_re}\\.whl"
                release_desc="native (+${localtag} ${plattag})"
            fi
            whlname=$(curl -s --insecure "${base_url}${search_url}${base_part_url}${part_url}" https://${artifactory_host} \
                | grep -oE "${release_re}" \
                | sort -uV | tail -n1)
            if [[ -z "${whlname}" ]]; then
                echo "ERROR: no ${release_desc} amd-quark wheel found under ${base_part_url}${part_url}."
                exit 1
            fi
            whl_with_url="${base_url}${base_part_url}${part_url}/${whlname}"
            echo "Selected ${release_desc} release wheel: ${whlname}"
            wget --no-check-certificate ${whl_with_url}
            pip install --trusted-host ${artifactory_host} ${whlname}
        else
            echo "${package_name} only supports release branch!"
            exit 1
        fi
    else
        echo "Invalid package_name (${package_name})."
        exit 1
    fi

    # QUARK_SITE_PACKAGES_DIRECTORY is used by CI scripts to find kernels compiled during quark import
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

install_quark_from_wheel_file() {
    # Accepts either a local wheel path or a remote wheel URL, e.g.
    #   /path/to/amd_quark-0.8.2-py3-none-any.whl
    #   https://xcoartifactory.xilinx.com/artifactory/uai-pip-local/com/amd/quark/release/0.11/amd_quark-0.11rc2-py3-none-any.whl
    wheel_path_or_url=${1}

    # Fail fast on a native wheel that won't match this test env (universal is
    # always fine). See quark_assert_wheel_matches_env for the rationale.
    quark_assert_wheel_matches_env "${wheel_path_or_url}"

    if is_url "${wheel_path_or_url}"; then
        # Derive the host from the URL and mark it trusted, so pip skips SSL
        # verification for internal artifactory hosts whose certs aren't in the
        # system CA bundle. --trusted-host must match the URL host EXACTLY, so a
        # hardcoded host (e.g. xcoartifactory.xilinx.com) fails when the URL uses
        # a different/short host (e.g. xcoartifactory) -- derive it instead.
        url_host="${wheel_path_or_url#*://}"   # strip scheme://
        url_host="${url_host%%/*}"             # keep [user@]host[:port]
        url_host="${url_host##*@}"             # strip optional userinfo
        url_host="${url_host%%:*}"             # strip optional port
        echo "Installing Quark from remote wheel URL ${wheel_path_or_url} (trusted-host: ${url_host})..."
        pip install --no-cache --trusted-host "${url_host}" "${wheel_path_or_url}"
    elif [[ -e "${wheel_path_or_url}" && "${wheel_path_or_url}" == *".whl" ]]; then
        echo "Installing Quark from local wheel file ${wheel_path_or_url}..."
        pip install --no-cache "${wheel_path_or_url}"
    else
        echo "ERROR: '${wheel_path_or_url}' is neither a wheel URL nor an existing local .whl file."
        exit 1
    fi

    # A universal (py3-none-any) wheel must JIT on import, so clear any
    # native-wheel guard the workflow may have set (e.g. quark_wheel_url points
    # at a universal wheel but quark_wheel_universal wasn't set to true).
    local installed_fname="${wheel_path_or_url##*/}"   # basename of path or URL
    installed_fname="${installed_fname%%\?*}"          # drop any URL query string
    if [[ "${installed_fname}" == *-py3-none-any.whl ]]; then
        quark_relax_jit_guard_for_universal
    fi

    # QUARK_SITE_PACKAGES_DIRECTORY is used by CI scripts to find kernels compiled during quark import
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

install_quark() {
    # Single entry point that selects HOW to install Quark, in priority order:
    #   1) a wheel path or URL          -> install_quark_from_wheel_file
    #   2) an artifactory package name  -> install_quark_from_artifactory
    #   3) neither                      -> install_quark_from_current_src (source)
    #
    # This same three-way selection used to be copy-pasted into every
    # run_*_regression_test.sh after their `set_conda ... "activate"` call; it now
    # lives here so the callers only need a single `install_quark` line.
    #
    # Inputs are read from the env vars the callers already export, but each can
    # be overridden positionally (useful for callers that use different var
    # names, e.g. the AWQ script's lowercase vars):
    #   $1 wheel path/url      (default: PATH_OR_URL_TO_QUARK_WHEEL)
    #   $2 artifactory package (default: QUARK_ARTIFACTORY_PACKAGE)
    #   $3 artifactory version (default: QUARK_ARTIFACTORY_VERSION)
    #   $4 workspace root dir  (default: WORKSPACE_ROOT_DIR, then workspace_root_dir)
    #
    # Artifactory wheel-variant selection (only used on the artifactory path):
    #   QUARK_WHEEL_UNIVERSAL  true (default) -> py3-none-any ; false -> native
    #   QUARK_WHEEL_ACCELERATOR / _PYTORCH / _PYTHON / _OS  native variant dims.
    # The native dims default to the regression env the caller already set up
    # (ACCELERATOR_VERSION / PYTORCH_VERSION / PYTHON_VERSION), so an unset
    # workflow input falls back to "the wheel matching this runner".
    local wheel_path_or_url=${1:-${PATH_OR_URL_TO_QUARK_WHEEL:-}}
    local artifactory_package=${2:-${QUARK_ARTIFACTORY_PACKAGE:-}}
    local artifactory_version=${3:-${QUARK_ARTIFACTORY_VERSION:-}}
    local root_dir=${4:-${WORKSPACE_ROOT_DIR:-${workspace_root_dir}}}
    local wheel_universal=${QUARK_WHEEL_UNIVERSAL:-true}
    local wheel_accel=${QUARK_WHEEL_ACCELERATOR:-${ACCELERATOR_VERSION:-}}
    local wheel_torch=${QUARK_WHEEL_PYTORCH:-${PYTORCH_VERSION:-}}
    local wheel_py=${QUARK_WHEEL_PYTHON:-${PYTHON_VERSION:-}}
    local wheel_os=${QUARK_WHEEL_OS:-linux}

    if [[ -n "${wheel_path_or_url}" ]]; then
        echo "Installing Quark from wheel path/url without code-coverage analysis..."
        if ! is_path "${wheel_path_or_url}" && ! is_url "${wheel_path_or_url}"; then
            echo "${wheel_path_or_url} is not a valid quark file path or url."
            exit 1
        fi
        install_quark_from_wheel_file "${wheel_path_or_url}"
    elif [[ -n "${artifactory_package}" ]]; then
        echo "Installing Quark from artifactory (${artifactory_package} ${artifactory_version:-latest})..."
        install_quark_from_artifactory "${artifactory_package}" "${artifactory_version}" \
            "${wheel_universal}" "${wheel_accel}" "${wheel_torch}" "${wheel_py}" "${wheel_os}"
    else
        echo "Installing Quark from source without code-coverage analysis..."
        install_quark_from_current_src "false" "${root_dir}"
    fi
}

detect_pytorch_extension_subdir() {
    # Function to detect extension_subdir based on Python version and PyTorch GPU support
    # Returns extension_subdir in the format: py<major><minor>_cu<cuda_major><cuda_minor> or py<major><minor>_cpu
    # Uses the detect_pytorch_extension_dir.py utility from quark.common.utils

    echo "Detecting Pytorch extension_subdir..." >&2
    echo "Python version: $(python --version)" >&2
    echo "CUDA version: $(python -c "import torch; print(torch.version.cuda)")" >&2
    echo "HIP version: $(python -c "import torch; print(torch.version.hip)")" >&2

    # Use the utility from quark.common.utils
    THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    DETECT_SCRIPT="${THIS_DIR}/../../quark/common/utils/detect_pytorch_extension_dir.py"

    if [[ ! -f "${DETECT_SCRIPT}" ]]; then
        echo "ERROR: detect_pytorch_extension_dir.py not found at ${DETECT_SCRIPT}" >&2
        exit 1
    fi

    # Call the Python script and capture output
    extension_subdir=$(python "${DETECT_SCRIPT}" 2>&1)
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Python script failed to execute" >&2
        exit 1
    fi

    echo "Detected Pytorch extension_subdir: ${extension_subdir}" >&2
    echo "${extension_subdir}"
}
