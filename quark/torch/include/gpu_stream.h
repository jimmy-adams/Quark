//
// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/headeronly/util/shim_utils.h>

// Returns the current CUDA/HIP stream for the active device. Caller must have
// already set the correct device (e.g. via quark::(Optional)DeviceGuard).
inline cudaStream_t getCurrentStream() {
  int device_index;
  cudaGetDevice(&device_index);
  void* stream_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(
    aoti_torch_get_current_cuda_stream(device_index, &stream_ptr)
  );
  return static_cast<cudaStream_t>(stream_ptr);
}
