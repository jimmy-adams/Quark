#!/bin/bash
set -e
set -x

if [[ -z "${PYTHON_VERSION}" ]]; then
  echo "ERROR: The environment variable PYTHON_VERSION must be set, but is not."
  exit 1
fi

if [[ -z "${WORKSPACE_ROOT_DIR}" ]]; then
  echo "ERROR: The environment variable WORKSPACE_ROOT_DIR must be set, but is not."
  exit 1
fi

if [[ -z "${GITHUB_RUN_NUMBER}" ]]; then
  echo "ERROR: The environment variable GITHUB_RUN_NUMBER must be set, but is not."
  exit 1
fi

cd ${WORKSPACE_ROOT_DIR}
export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions_${GITHUB_RUN_NUMBER}
mkdir -p $TORCH_EXTENSIONS_DIR
chmod 777 $TORCH_EXTENSIONS_DIR
/tools/batonroot/coverity/2024.9.1/bin/cov-configure --template --compiler clang++-17 --comptype gcc --version 17.0.6 --config /proj/coverity/vai_builds/coverity_config_quark_cpp.xml --force
/tools/batonroot/coverity/2024.9.1/bin/cov-configure --template --compiler g++ --comptype g++ --config /proj/coverity/vai_builds/coverity_config_quark_cpp.xml --force
/tools/batonroot/coverity/2024.9.1/bin/cov-build --config /proj/coverity/vai_builds/coverity_config_quark_cpp.xml --dir /proj/coverity/vai_builds/idir_quark_cpp_${GITHUB_RUN_NUMBER} bash -c "source ${WORKSPACE_ROOT_DIR}/tools/ci/coverity_install_quark.sh && COVERITY_UNSUPPORTED=1 python -c 'import quark.torch.kernel; import quark.onnx.operators.custom_ops'"
chmod -R 777 /proj/coverity/vai_builds/idir_quark_${GITHUB_RUN_NUMBER}
/tools/batonroot/coverity/2024.9.1/bin/cov-analyze --dir /proj/coverity/vai_builds/idir_quark_cpp_${GITHUB_RUN_NUMBER} -j 4 --all
ls -l /proj/aiebuilds/IPU/Coverity/auth-key1.txt
/tools/batonroot/coverity/2024.9.1/bin/cov-commit-defects --dir /proj/coverity/vai_builds/idir_quark_cpp_${GITHUB_RUN_NUMBER} --host xsjcoverity02 --dataport 9090 --auth-key-file /proj/aiebuilds/IPU/Coverity/z1aieinfra/auth-key2.txt --stream quark_cpp --description quark_cpp_coverity_${GITHUB_RUN_NUMBER}
