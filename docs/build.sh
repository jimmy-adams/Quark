#!/bin/bash
set -e

echo "[QUARK-INFO] Delete cache files..."

if [ -e "./_docs" ]; then
  rm -rf ./_docs
fi

cp -r ./source _docs
# Delete unused files
rm -f ./_docs/readme_for_zip.md

if [ -e "../_docs_build" ]; then
  rm -rf ../_docs_build
fi

echo "[QUARK-INFO] Copy version file and example documentation..."
cp -f ../quark/version.txt ./_docs/version.txt
# Examples: copy examples documentation (*.rst) from ../examples/{torch,onnx} to ./_docs/{onnx,pytorch}
mkdir -p ./_docs/{onnx,pytorch}
find ../examples/torch -type f -name "*.rst" | while IFS= read -r mdfile; do
  cp $mdfile ./_docs/pytorch/
done
find ../examples/onnx -type f -name "*.rst" | while IFS= read -r mdfile; do
  cp $mdfile ./_docs/onnx/
done

echo "[QUARK-INFO] Build documents..."
# Using LC_ALL=C to avoid https://stackoverflow.com/questions/14547631/python-locale-error-unsupported-locale-setting
SPHINX_BUILD_LOG_FILE="./_docs/sphinx_build.log"
LC_ALL=C sphinx-build -M html ./_docs/ ../_docs_build/ 2>&1 | tee ${SPHINX_BUILD_LOG_FILE}

# Sphinx does not raise errors: https://github.com/sphinx-doc/sphinx/issues/13388
if grep -q ERROR ${SPHINX_BUILD_LOG_FILE}
then
  error_line="$(cat ${SPHINX_BUILD_LOG_FILE} | grep ERROR)"
  echo "Error when building the documentation:"
  echo "$error_line"
  rm -fv ${SPHINX_BUILD_LOG_FILE}
  exit 1
fi
rm -fv ${SPHINX_BUILD_LOG_FILE}
