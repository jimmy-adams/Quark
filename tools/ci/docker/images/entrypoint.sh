#!/bin/bash

# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

# This script ensures that commands passed to `docker run` are executed within
# a login shell, which is necessary for the conda environment to be activated.
# The `exec "$@"` part passes all command-line arguments to the new process.

set -e
exec "$@"
