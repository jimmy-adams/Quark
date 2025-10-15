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
  void createOp(
    const OrtKernelInfo* info, const char* op_name, const char* domain,
    int version, const char** type_constraint_names,
    const ONNXTensorElementDataType* type_constraint_values,
    size_t type_constraint_count, const Ort::OpAttr* attr_values,
    size_t attr_count, size_t input_count, size_t output_count
  ) {
    try {
      op_ = Ort::Op::Create(
        info, op_name, domain, version, type_constraint_names,
        type_constraint_values, type_constraint_count, attr_values, attr_count,
        input_count, output_count
      );
    } catch (...) {
      // When using with VitisAI EP, the ORT ops don't work so suppress the
      // error here and it'll throw a runtime exception during execution if
      // these ops are actually needed.
    }
  }

  Ort::Op op_{nullptr};
  Ort::MemoryInfo memory_info_;
};

}  // namespace ryzenai::onnx_utils
