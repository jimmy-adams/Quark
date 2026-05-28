#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Keep files written into the shared HuggingFace cache on NFS
# (/group/amdneuralopt/huggingface/) group-writable.
#
# CI containers run as root. On NFS exports without root_squash, root-created
# files (e.g. datasets FileLock files) land on disk as root-owned 644 under
# the default umask 022, and subsequent CI jobs in the same `quark` group
# then fail to acquire those locks with EACCES. Setting umask 002 here makes
# new files 664 / new dirs 2775 so the cache stays writable across the group.
umask 002

# QUARK_CI_VERBOSE=0 (default): quiet logs, no progress bars. Set to 1 for xtrace debugging.
configure_ci_verbose() {
    if [[ "${QUARK_CI_VERBOSE:-0}" == "1" ]]; then
        set -x
        unset TQDM_DISABLE
        unset HF_HUB_DISABLE_PROGRESS_BARS
    else
        set +x
        export TQDM_DISABLE=1
        export HF_HUB_DISABLE_PROGRESS_BARS=1
    fi
}

# Function to count the number of devices specified in CUDA_VISIBLE_DEVICES
#
# Usage: count_cuda_visible_devices
#
# Environment Variables:
#   CUDA_VISIBLE_DEVICES: A comma-separated list of device indices (e.g., "0,1", "2", "").
#                         If unset or empty, it's treated as 0 available devices.
#
# Returns:
#   The number of devices in CUDA_VISIBLE_DEVICES
#   0 If CUDA_VISIBLE_DEVICES is empty or unset
count_cuda_visible_devices() {
    local available_devices=0

    # --- Count Available Devices from CUDA_VISIBLE_DEVICES ---
    # Check if CUDA_VISIBLE_DEVICES is set and not empty
    if [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
        # Save the current Internal Field Separator
        local old_ifs=${IFS}
        # Set IFS to comma to split the string
        IFS=','
        # Create an array from the comma-separated string
        local device_list=(${CUDA_VISIBLE_DEVICES})
        # Restore the original IFS
        IFS=${old_ifs}
        # Get the number of elements in the array
        available_devices=${#device_list[@]}

        # Handle edge case where CUDA_VISIBLE_DEVICES might be just whitespace
        # or contain empty elements due to extra commas (e.g., "1,,2").
        # A more robust count by filtering empty elements:
        local count=0
        for item in "${device_list[@]}"; do
            # Trim whitespace and check if the item is non-empty
            item_trimmed=$(echo "${item}" | xargs) # xargs trims leading/trailing whitespace
            if [[ -n "${item_trimmed}" ]]; then
                ((count++))
            fi
        done
        available_devices=${count}

    else
        # If CUDA_VISIBLE_DEVICES is empty or unset, count is 0
        available_devices=0
    fi
    echo ${available_devices}
}

# Function to check if the number of devices specified in CUDA_VISIBLE_DEVICES
# is greater than or equal to a required number.
#
# Usage: has_required_cuda_device_count <required_count>
#
# Arguments:
#   required_count: A non-negative integer specifying the minimum number of
#                   CUDA devices required.
#
# Environment Variables:
#   CUDA_VISIBLE_DEVICES: A comma-separated list of device indices (e.g., "0,1", "2", "").
#                         If unset or empty, it's treated as 0 available devices.
#
# Returns:
#   0 (true): If the number of devices in CUDA_VISIBLE_DEVICES is >= required_count.
#   1 (false): If the number of devices in CUDA_VISIBLE_DEVICES is < required_count.
#   2: If the input argument is missing or not a valid non-negative integer.
#
has_required_cuda_device_count() {
    local required_devices=$1

    # --- Input Validation ---
    if [[ -z "${required_devices}" ]]; then
        echo "Usage: has_required_cuda_device_count <required_count>" >&2
        echo "ERROR: Number of required devices not provided." >&2
        return 2 # Use a different error code for usage errors
    fi
    # Check if it's a non-negative integer
    if ! [[ "${required_devices}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Required devices count must be a non-negative integer, got '${required_devices}'." >&2
        return 2
    fi

    # --- Count Available Devices from CUDA_VISIBLE_DEVICES ---
    local available_devices=$(count_cuda_visible_devices)

    # --- Comparison and Return ---
    # echo "DEBUG: Required: ${required_devices}, Available (CUDA_VISIBLE_DEVICES): ${available_devices}" # Optional debug line
    if [[ "${available_devices}" -ge "${required_devices}" ]]; then
        return 0 # Success (true)
    else
        return 1 # Failure (false)
    fi
}

is_path() {
  local input_string="$1"
  if [[ -e "$input_string" ]]; then # Checks if the file or directory exists
    return 0 # It's an existing path
  else
    return 1 # Not an existing path
  fi
}

is_url() {
  local input_string="$1"
  # Basic regex for common URL schemes (http, https, ftp)
  if [[ "$input_string" =~ ^(https?|ftp):// ]]; then
    return 0 # It's a URL
  else
    return 1 # Not a URL
  fi
}
