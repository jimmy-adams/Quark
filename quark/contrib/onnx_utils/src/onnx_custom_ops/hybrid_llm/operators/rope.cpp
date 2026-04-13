// Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "rope.hpp"

#include <any>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <type_traits>

#include "onnxruntime_c_api.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_lite_custom_op.h"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
#include "../gpu/opInterface.h"
#include "opUtils.h"
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
#include "deferred_init_pool.hpp"
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU

namespace fs = std::filesystem;

namespace ryzenai::onnx_utils {

RotaryEmbeddingKernel::RotaryEmbeddingKernel(
  const OrtApi& ort_api, const OrtKernelInfo* info,
  const std::unordered_map<std::string, std::string>& session_configs
)
  : HybridKernel(ort_api, info, session_configs) {
  std::cout << "Constructing RotaryEmbeddingKernel custom op...\n";

  Ort::ConstKernelInfo kernel_info{info};

  interleaved_ = getAttribute<int64_t>("interleaved");

  const auto input_count = kernel_info.GetInputCount();
  const auto output_count = kernel_info.GetOutputCount();

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
  if (usingGpu()) {
    try {
      createGpu(session_configs, input_count, 0, 0);
      std::cout << " GPU Path: Constructing " << nodeName()
                << " of type RotaryEmbeddingKernel Custom op\n ";

      // DML RoPE is only used for token gen (S=1). Override the sequence
      // dimension to 1 so the DML graph is compiled for the fixed token shape.
      // Only input[0] (activation [B,S,H]) and input[1] (position_ids [B,S])
      // have a runtime sequence dim. input[2]/[3] (cos/sin cache) are static.
      auto& [tensor_inputs, tensor_outputs] = gpuTensors();
      for (int i : {0, 1}) {
        if (i < (int)tensor_inputs.size()) {
          auto& t = tensor_inputs[i];
          if (t.shape.size() >= 2 && t.shape[1] > 1) {
            t.elementCount = t.elementCount / t.shape[1];
            t.shape[1] = 1;
          }
        }
      }
      for (auto& t : tensor_outputs) {
        if (t.shape.size() >= 2 && t.shape[1] > 1) {
          t.elementCount = t.elementCount / t.shape[1];
          t.shape[1] = 1;
        }
      }

      auto* dml_instance = dmlInstance();
      dml_instance->CreateRotaryEmbeddingOperator(
        nodeName(), tensor_inputs, tensor_outputs, interleaved_
      );

      initializeGpu();

      // Allocate an RMM buffer for the INT64→INT32 position_ids conversion.
      // DML Gather requires INT32 indices, but ORT uses INT64.  The buffer
      // must be RMM-managed so the D3D12 resource size matches the DML
      // tensor descriptor (sizeof(int32_t) per element).
      {
        size_t pos_elems = 1;
        for (auto d : tensor_inputs[1].shape) pos_elems *= d;
        pos_ids_i32_buf_ =
          gpuAllocator().AllocateBuffer(pos_elems * sizeof(int32_t));
      }

      if (!withCustomAllocator() && !dml_instance->IsJitWtsLoaderEnabled()) {
        dml_instance->InitializeRotaryEmbedding(
          nodeName(), tensor_inputs, tensor_outputs
        );
      }
    } catch (const std::exception& e) {
      std::cerr << "Exception caught in ROPE constructor: " << e.what()
                << std::endl;
    }
  }
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
  if (!disableNpuOps()) {
    try {
      npu_instance_ = std::make_unique<AMDRoPEKernel>(info, session_configs);
      if (DeferredInitPool::instance().asyncEnabled()) {
        DeferredInitPool::instance().submit(
          "RoPE", [p = npu_instance_.get()]() { p->initHeavyPhase(); }
        );
      } else {
        npu_instance_->initHeavyPhase();
      }
    } catch (const std::exception& e) {
      std::cerr << "RoPE NPU init failed (will use CPU/GPU fallback): "
                << e.what() << std::endl;
    }
  }
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU

  std::cout << "Constructed " << nodeName()
            << " of type RotaryEmbeddingKernel Custom op\n\n ";
}

RotaryEmbeddingKernel::~RotaryEmbeddingKernel() {}

void RotaryEmbeddingKernel::Compute(OrtKernelContext* context) {
  Ort::KernelContext ctx(context);
  const auto input_num = ctx.GetInputCount();
  const auto output_num = ctx.GetOutputCount();

  auto input_0 = ctx.GetInput(0);  // input tensor
  auto input_1 = ctx.GetInput(1);  // position ids
  auto input_2 = ctx.GetInput(2);  // cos cache
  auto input_3 = ctx.GetInput(3);  // sin cache

  // this will be [batch_size, sequence_length, num_heads, head_size]
  auto dimensions = input_0.GetTensorTypeAndShapeInfo().GetShape();

  // output dim should be [batch_size, sequence_length, num_heads, head_size]
  auto output_0 = ctx.GetOutput(0, dimensions);

  auto backend = getBackend(ctx);

  switch (backend) {
    case Backend::Cpu: {
      break;
    }
    case Backend::Gpu: {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
      {
        // Narrow INT64 position_ids → INT32 into the RMM-backed buffer so
        // DML Gather sees a D3D12 resource whose size matches the descriptor.
        auto pos_shape = input_1.GetTensorTypeAndShapeInfo().GetShape();
        size_t n = 1;
        for (auto d : pos_shape) n *= static_cast<size_t>(d);
        auto* src = input_1.GetTensorData<int64_t>();
        auto* dst = static_cast<int32_t*>(pos_ids_i32_buf_.Data());
        for (size_t i = 0; i < n; i++) dst[i] = static_cast<int32_t>(src[i]);

        auto reBindD3DResc = computeGpu(ctx);

        auto* dml_instance = dmlInstance();
        auto& [tensor_inputs, tensor_outputs] = gpuTensors();

        // Override position_ids (input 1) with the INT32 RMM buffer.
        // DML Gather requires INT32 indices; the RMM buffer was allocated
        // at construction time with the correct 4-byte-per-element size.
        // Reset offsetInBytes to 0 — computeGpu inherited a non-zero
        // offset from the INT64 ORT buffer's RMM suballocation, but the
        // INT32 buffer starts at byte 0.
        tensor_inputs[1].d3dResource =
          RyzenMM::Platform::DX::GetUnderlyingD3D12Resource(pos_ids_i32_buf_);
        tensor_inputs[1].pCpuMappedD3DResc = pos_ids_i32_buf_.Data();
        tensor_inputs[1].pExternalBuffer = pos_ids_i32_buf_.Data();
        tensor_inputs[1].offsetInBytes = 0;

        if (withCustomAllocator() || dml_instance->IsJitWtsLoaderEnabled()) {
          dml_instance->InitializeRotaryEmbedding(
            nodeName(), tensor_inputs, tensor_outputs
          );
        }

        dml_instance->ComputeRotaryEmbeddingGPU(
          nodeName(), tensor_inputs, tensor_outputs
        );
      }
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
      break;
    }
    case Backend::Npu: {
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      if (npu_instance_) {
        npu_instance_->Compute(context);
      }
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      break;
    }
  }

  if (TracingEnabled()) {
    const char* name = (backend == Backend::Npu)   ? "npu"
                       : (backend == Backend::Gpu) ? "gpu"
                                                   : "cpu";
    std::cerr << "[RoPE] " << nodeName() << " backend=" << name
              << " seq_len=" << dimensions[1] << "\n";
  }
}

}  // namespace ryzenai::onnx_utils
