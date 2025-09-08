// Copyright (c) 2025 Advanced Micro Devices, Inc.

#pragma once
#include <vector>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

namespace ryzenai::onnx_utils {

std::vector<const OrtCustomOp*> create_corelib_ops(
  const Ort::ConstSessionOptions& options
);

}  // namespace ryzenai::onnx_utils
