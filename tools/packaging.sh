#!/bin/bash
set -e

temp_dir="temp_dist"
mkdir -p ${temp_dir}

echo "Building Quark wheel package..."

if [[ -n "${QUARK_RELEASE}" && ( "${QUARK_RELEASE}" == "1" || "${QUARK_RELEASE,,}" == "true" || "${QUARK_RELEASE,,}" == "yes" ) ]]; then
    echo "Building release wheel..."
    QUARK_RELEASE=${QUARK_RELEASE} python setup.py bdist_wheel --dist-dir ${temp_dir}
    tar_base_name_regex="^[^-]+-[^-]+" # "name-version"
elif [[ -n "${QUARK_NIGHTLY}" && ( "${QUARK_NIGHTLY}" == "1" || "${QUARK_NIGHTLY,,}" == "true" || "${QUARK_NIGHTLY,,}" == "yes" ) ]]; then
    echo "Building nightly wheel..."
    QUARK_NIGHTLY=${QUARK_NIGHTLY} python setup.py bdist_wheel --dist-dir ${temp_dir}
    tar_base_name_regex="^[^-]+-[^-]+" # "name-version"
else
    echo "Building regular wheel..."
    python setup.py bdist_wheel --dist-dir ${temp_dir}
    tar_base_name_regex="^[^-]+-[^-]+\+[^-]+" # "name-version+build"
fi

wheel_file=$(ls ${temp_dir}/*.whl)
base_name=$(basename ${wheel_file} .whl)
tar_base_name=$(echo ${base_name} | grep -oP ${tar_base_name_regex})

target_dir=${tar_base_name}
mkdir -p ${target_dir}

mv ${temp_dir}/*.whl ${target_dir}/

echo "Copying examples directory..."
cp -r examples LICENSE ${target_dir}/
cp docs/source/readme_for_zip.md ${target_dir}/README.md

echo "Compiling Sphinx documentation..."
cd docs
./install_requirements.sh
./build_docs.sh
cd ..
temp_doc_dir="_docs_build/"
mkdir -p ${target_dir}/docs/source
cp -r ${temp_doc_dir}* ${target_dir}/docs/
if [ -n "${QUARK_RELEASE}" ]; then
    echo "Removing internal directories for release package..."
    find "${target_dir}" -type d -name 'internal*' -print -exec rm -r {} +
fi

echo "Creating tar package..."
final_tar_path="${target_dir}.zip"
zip -r ${final_tar_path} ${target_dir}
echo "The tar package has been created: ${final_tar_path}"

rm -rf ${temp_dir}
rm -rf ${target_dir}
rm -rf ${temp_doc_dir}
