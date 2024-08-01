#!/bin/bash
set -e

temp_dir="temp_dist"
mkdir -p $temp_dir


if [ -n "$NIGHTLY" ]; then
    echo "Building nightly wheel..."
    NIGHTLY=$NIGHTLY python setup.py bdist_wheel --dist-dir $temp_dir
else
    echo "Building regular wheel..."
    python setup.py bdist_wheel --dist-dir $temp_dir
fi

wheel_file=$(ls $temp_dir/*.whl)

base_name=$(basename $wheel_file .whl)

# "name-version+build"
tar_base_name=$(echo $base_name | grep -oP '^[^-]+-[^-]+\+[^-]+')

target_dir=$tar_base_name
mkdir -p $target_dir

mv $temp_dir/*.whl $target_dir/

echo "Copying examples directory..."
cp -r examples LICENSE $target_dir/
cp docs/source/md_sources/readme_for_tar.md $target_dir/README.md

echo "Compiling Sphinx documentation..."
cd docs
./install_requirements.sh
./build.sh
cd ..
temp_doc_dir="_docs_build/"
mkdir -p $target_dir/docs/source
cp -r $temp_doc_dir* $target_dir/docs/
if [ -n "$RELEASE" ]; then
    find "$target_dir" -type d -name 'internal*' -exec rm -r {} +
fi

final_tar_path="$target_dir.zip"

echo "Creating tar package..."
zip -r $final_tar_path $target_dir

echo "The tar package has been created: $final_tar_path"

rm -rf $temp_dir
rm -rf $target_dir
rm -rf $temp_doc_dir
