// Copyright (c) 2025 Advanced Micro Devices, Inc.

#pragma once

#include "onnxruntime_cxx_api.h"

namespace ryzenai::onnx_utils {

class OrtOperator {
 public:
  OrtOperator()
    : memory_info_(
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)
      ) {}

 protected:
  Ort::Op op_{nullptr};
  Ort::MemoryInfo memory_info_;
};

}  // namespace ryzenai::onnx_utils
