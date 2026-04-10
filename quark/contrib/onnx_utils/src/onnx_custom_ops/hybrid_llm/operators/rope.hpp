// Copyright (c) 2024 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_ROPE
#define GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_ROPE

#include <memory>
#include <string>
#include <unordered_map>

#include "hybrid_kernel.hpp"
#include "hybrid_operator.hpp"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
#include "../gpu/opInterface.h"
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
#include "../npu/rope.hpp"
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU

namespace ryzenai::onnx_utils {

/// Applies rotary position embeddings to Q or K projections.
///
/// Three execution tiers:
///   - NPU prefill (S>1): DD transformer::RoPE with FP16↔BF16 conversion
///   - GPU DML token gen (S=1, hybrid mode): compiled DML graph
///   - CPU fallback (S=1, NPU-only mode): scalar FP32 math
///
/// Inputs:  [0] data (FP16/BF16, [B,S,N*H]),  [1] position_ids (INT64, [B,S]),
///          [2] cos_cache (FP16, [max_seq,H/2]),  [3] sin_cache (FP16,
///          [max_seq,H/2])
/// Output:  [0] rotated data (same dtype/shape as input)
class RotaryEmbeddingKernel : public HybridKernel {
 public:
  RotaryEmbeddingKernel(
    const OrtApi& ort_api, const OrtKernelInfo* info,
    const std::unordered_map<std::string, std::string>& session_configs
  );

  ~RotaryEmbeddingKernel();

  void Compute(OrtKernelContext* context);

 private:
  bool interleaved_;

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
  // DML Gather requires INT32 indices but ORT delivers INT64 position_ids.
  // An RMM-allocated INT32 buffer bridges the type gap: each Compute call
  // narrows the INT64 values and writes them here so DML sees a properly
  // sized D3D12 resource.
  RyzenMM::BufferRef pos_ids_i32_buf_;
#endif

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
  std::unique_ptr<AMDRoPEKernel> npu_instance_;
#endif
};

static const char kRotaryEmbedding[] = "RotaryEmbedding";

struct RotaryEmbedding
  : HybridOperator<RotaryEmbeddingKernel, kRotaryEmbedding> {
  explicit RotaryEmbedding(const Ort::ConstSessionOptions& session_options)
    : HybridOperator(session_options, GetSessionConfigKeys()) {}

  std::unordered_set<std::string> GetSessionConfigKeys() const {
    return {"hybrid_opt_execution_mode"};
  }

  size_t GetInputTypeCount() const noexcept override { return 4; }
  size_t GetOutputTypeCount() const noexcept override { return 1; }

  OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(
    size_t
  ) const noexcept override {
    return INPUT_OUTPUT_REQUIRED;
  }
  OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(
    size_t
  ) const noexcept override {
    return INPUT_OUTPUT_REQUIRED;
  }

  ONNXTensorElementDataType GetInputType(size_t index) const noexcept override {
    switch (index) {
      case 0:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;  // data: FP16 or BF16
      case 1:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;  // position_ids
      case 2:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;  // cos_cache
      case 3:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;  // sin_cache
      default:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
  }
  ONNXTensorElementDataType GetOutputType(size_t) const noexcept override {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  }
};

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_ROPE
