// Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "ssmlpmul.hpp"

#include <any>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <type_traits>

#include "deferred_init_pool.hpp"
#include "onnxruntime_c_api.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_lite_custom_op.h"
#include "opUtils.h"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

namespace fs = std::filesystem;

namespace ryzenai::onnx_utils {

SSMlpMulKernel::SSMlpMulKernel(
  const OrtApi& ort_api, const OrtKernelInfo* info,
  const std::unordered_map<std::string, std::string>& session_configs
)
  : HybridKernel(ort_api, info, session_configs) {
  printLog("Constructing SSMLPMul Kernel custom op...");

  Ort::ConstKernelInfo kernel_info{info};

  const auto input_count = kernel_info.GetInputCount();
  const auto output_count = kernel_info.GetOutputCount();

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
  if (!disableNpuOps()) {
    printLog("NPU Path: SSMLPMul custom op");
    npu_instance_ = std::make_unique<AMDSSMLPKernel>(info, session_configs);
    if (DeferredInitPool::instance().asyncEnabled()) {
      DeferredInitPool::instance().submit(
        "SSMLPMul", [p = npu_instance_.get()]() { p->initHeavyPhase(); }
      );
    } else {
      npu_instance_->initHeavyPhase();
    }
  }
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU

  printLog("Constructed ", nodeName(), " of type SSMLPMul Custom op\n ");
}

SSMlpMulKernel::~SSMlpMulKernel() {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
  cpu_op_.release();
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
}

void SSMlpMulKernel::Compute(OrtKernelContext* context) {
  Ort::KernelContext ctx(context);
  auto dimensions = ctx.GetInput(0).GetTensorTypeAndShapeInfo().GetShape();

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
  const auto input_num = ctx.GetInputCount();
  const auto output_num = ctx.GetOutputCount();
  std::vector<const OrtValue*> inputs;
  std::vector<OrtValue*> outputs;

  for (int i = 0; i < input_num; i++) {
    auto input = ctx.GetInput(i);
    inputs.push_back(input);
  }

  for (int i = 0; i < output_num; i++) {
    auto output = ctx.GetOutput(i, dimensions);
    outputs.push_back(output);
  }
#endif

  auto backend = getBackend(ctx);

  switch (backend) {
    case Backend::Cpu: {
      // For now stub out cpu fallback as this custom op
      // assumes input is float16, and current NPU implementation
      // always does data conversion of float16 ->bfloat16
      // NOTE: eventually do fallback by setting to !gpu_path && !npu_path
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
      cpu_op_.Invoke(
        context, inputs.data(), input_num, outputs.data(), output_num
      );
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
      break;
    }
    case Backend::Gpu: {
      throw std::runtime_error("GPU is unsupported backend for SSMLPMul op");
      break;
    }
    case Backend::Npu: {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      releaseGpuJitWeights();
      // std::cout << "NPU Path: Compute function\n";
      npu_instance_->Compute(context);
      // PROFILE_THIS(npu_instance_->Compute(context));
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      break;
    }
  }
}

}  // namespace ryzenai::onnx_utils
