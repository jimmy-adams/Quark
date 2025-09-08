// Copyright (c) 2024 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_OPERATORS_MATMUL
#define GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_OPERATORS_MATMUL

#include "hybrid_kernel.hpp"
#include "operator.hpp"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
#include "../gpu/opInterface.h"
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

namespace ryzenai::onnx_utils {

class MatMulKernel : public HybridKernel {
 public:
  MatMulKernel(
    const OrtApi& ort_api, const OrtKernelInfo* info,
    const std::unordered_map<std::string, std::string>& session_configs
  );

  ~MatMulKernel();

  void Compute(OrtKernelContext* context);

 private:
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
  Ort::Op cpu_op_{nullptr};
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
};

static const char kMatMul[] = "MatMul";

struct MatMul : Operator<MatMulKernel, kMatMul> {
  using Operator::Operator;
};

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_OPERATORS_MATMUL
