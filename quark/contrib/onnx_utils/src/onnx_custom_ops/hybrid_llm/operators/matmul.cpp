// Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

#include "matmul.hpp"

#include <any>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <type_traits>

#include "../operators/opUtils.h"
#include "onnxruntime_c_api.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_lite_custom_op.h"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

namespace fs = std::filesystem;

namespace ryzenai::onnx_utils {

MatMulKernel::MatMulKernel(
  const OrtApi& ort_api, const OrtKernelInfo* info,
  const std::unordered_map<std::string, std::string>& session_configs
)
  : HybridKernel(ort_api, info, session_configs) {
  std::cout << "Constructing MatMulKernel custom op...\n";

  Ort::ConstKernelInfo kernel_info{info};

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
  std::cout << "CPU Path: MatMulKernel custom op\n";
  const char* add_type_constraint_names[1] = {"T"};
  const ONNXTensorElementDataType add_type_constraint_values[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
  };

  cpu_op_ = Ort::Op::Create(
    info, "MatMul", "", 13, add_type_constraint_names,
    add_type_constraint_values, 1, nullptr, 0, 2, 1
  );
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
  std::cout << "GPU Path: MatMulKernel custom op\n";
  auto dml_instance = DML_Ops::DMLOps::getInstance(session_configs);
  const auto& [tensor_inputs, tensor_outputs] = gpuTensors();

  size_t input_count = kernel_info.GetInputCount();
  createGpu(session_configs, input_count, 0, 0);

  dml_instance->CreateMatMulOperator(nodeName(), tensor_inputs, tensor_outputs);
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

// NPU
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
  std::cout << "NPU Path: MatMulKernel custom op\n";
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
  std::cout << "constructed MatMulKernel custom op\n";
}

MatMulKernel::~MatMulKernel() {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
  cpu_op_.release();
#endif
}

void MatMulKernel::Compute(OrtKernelContext* context) {
  std::cout << "Running MatMulKernel custom op...\n";

  Ort::KernelContext ctx(context);
  const auto input_num = ctx.GetInputCount();
  const auto output_num = ctx.GetOutputCount();

  auto input_0 = ctx.GetInput(0);
  auto input_1 = ctx.GetInput(1);

  auto input_0_dim = input_0.GetTensorTypeAndShapeInfo().GetShape();
  auto input_1_dim = input_1.GetTensorTypeAndShapeInfo().GetShape();

  // replace K by N
  input_0_dim.back() = input_1_dim.back();

  auto output_0 = ctx.GetOutput(0, input_0_dim);
  const OrtValue* inputs[2] = {input_0, input_1};
  OrtValue* outputs[1] = {output_0};

  auto backend = getBackend(ctx);

  switch (backend) {
    case Backend::Cpu: {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
      std::cout << "CPU Path: Compute function\n";
      cpu_op_.Invoke(context, inputs, input_num, outputs, output_num);
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
      break;
    }
    case Backend::Gpu: {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
      std::cout << "GPU Path: Compute function\n";

      auto reBindD3DResc = computeGpu(ctx);

      auto* dml_instance = dmlInstance();
      auto& [tensor_inputs, tensor_outputs] = gpuTensors();
      dml_instance->ComputeMatMulGPU(nodeName(), tensor_inputs, tensor_outputs);
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
      break;
    }
    case Backend::Npu: {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      std::cout << "NPU Path: Compute function\n";
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      break;
    }
  }

  std::cout << "Ran MatMulKernel custom op\n";
}

}  // namespace ryzenai::onnx_utils
