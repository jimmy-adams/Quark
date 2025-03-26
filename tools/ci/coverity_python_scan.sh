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
  echo "ERROR: The environment variable WORKSPACE_ROOT_DIR must be set, but is not."
  exit 1
fi

cd ${WORKSPACE_ROOT_DIR}
echo "Github Workspace: ${WORKSPACE_ROOT_DIR}"
source ${WORKSPACE_ROOT_DIR}/tools/ci/coverity_install_quark.sh

/tools/batonroot/coverity/2024.9.1/bin/cov-configure --python --config /proj/coverity/vai_builds/coverity_config_quark_python.xml
/tools/batonroot/coverity/2024.9.1/bin/cov-build --config /proj/coverity/vai_builds/coverity_config_quark_python.xml --dir /proj/coverity/vai_builds/idir_quark_${GITHUB_RUN_NUMBER} --no-command --fs-capture-search ./

chmod -R 777 /proj/coverity/vai_builds/idir_quark_${GITHUB_RUN_NUMBER}

/tools/batonroot/coverity/2024.9.1/bin/cov-analyze --dir /proj/coverity/vai_builds/idir_quark_${GITHUB_RUN_NUMBER} -j 4 --all
/tools/batonroot/coverity/2024.9.1/bin/cov-commit-defects --dir /proj/coverity/vai_builds/idir_quark_${GITHUB_RUN_NUMBER} --host xsjcoverity02 --dataport 9090 --auth-key-file /proj/aiebuilds/IPU/Coverity/z1aieinfra/auth-key2.txt --stream quark_python --description quark_python_${GITHUB_RUN_NUMBER}
