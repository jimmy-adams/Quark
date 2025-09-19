#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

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

echo "Pre-commit version:"
pre-commit --version

echo "Running pre-commit on all files..."
pre-commit run --all-files --show-diff-on-failure

echo "Pre-commit setup and check complete."

echo "Running mypy on all files..."
mypy quark
