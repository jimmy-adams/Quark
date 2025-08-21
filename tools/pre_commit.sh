#!/bin/bash

function clean_cache() {
    echo "Cleaning the pre-commit cache directory..."
    rm -rf "${PRE_COMMIT_HOME}"
    echo "Cache cleaned."
}

set -e

cache_dir="$(pwd)/.pre-commit-cache"
mkdir -p "${cache_dir}"

export PRE_COMMIT_HOME="${cache_dir}"
echo "PRE_COMMIT_HOME set to ${PRE_COMMIT_HOME}"

if [ "$1" == "clean" ]; then
    clean_cache
    exit 0
fi

echo "Installing pre-commit..."
pip install pre-commit

pre-commit autoupdate --repo https://github.com/pre-commit/pre-commit-hooks

echo "Pre-commit version:"
pre-commit --version


echo "Running pre-commit on all files..."
pre-commit run --all-files --show-diff-on-failure

echo "Pre-commit setup and check complete."
