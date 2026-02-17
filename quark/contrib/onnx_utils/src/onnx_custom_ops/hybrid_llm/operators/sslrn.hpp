// Copyright (c) 2024 Advanced Micro Devices, Inc.

#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include "hybrid_kernel.hpp"
#include "hybrid_operator.hpp"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

namespace ryzenai::onnx_utils {

class SkipSimplifiedLayerNormKernel : public HybridKernel {
 public:
  SkipSimplifiedLayerNormKernel(
    const OrtApi& ort_api, const OrtKernelInfo* info,
    const std::unordered_map<std::string, std::string>& session_configs
  );

  ~SkipSimplifiedLayerNormKernel();

  void Compute(OrtKernelContext* context);

 private:
  float epsilon_ = 0.0f;
};

template <const char* kName>
struct SkipSimplifiedLayerNormBase
  : public HybridOperator<SkipSimplifiedLayerNormKernel, kName> {
  explicit SkipSimplifiedLayerNormBase(
    const Ort::ConstSessionOptions& session_options
  )
    : HybridOperator<SkipSimplifiedLayerNormKernel, kName>(
        session_options, GetSessionConfigKeys()
      ) {}

  std::unordered_set<std::string> GetSessionConfigKeys() const { return {}; }

  size_t GetInputTypeCount() const noexcept override { return 3; }

  size_t GetOutputTypeCount() const noexcept override { return 2; }

  OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(
    size_t index
  ) const noexcept override {
    switch (index) {
      case 0:  // input
      case 1:  // skip
      case 2:  // rmsnorm weights - gamma
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
      default:
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;
    }
  }

  OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(
    size_t index
  ) const noexcept override {
    switch (index) {
      case 0:  // output
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
      default:
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;
    }
  }
};

static const char kSkipSimplifiedLayerNorm[] =
  "SkipSimplifiedLayerNormalizationBf";

struct SkipSimplifiedLayerNormBf
  : SkipSimplifiedLayerNormBase<kSkipSimplifiedLayerNorm> {
  using SkipSimplifiedLayerNormBase::SkipSimplifiedLayerNormBase;

  ONNXTensorElementDataType GetInputType(size_t index) const noexcept override {
    switch (index) {
      case 0:
      case 1:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
      case 2:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      default:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
  }

  ONNXTensorElementDataType GetOutputType(
    size_t index
  ) const noexcept override {
    switch (index) {
      case 0:
      case 1:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
      default:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
  }
};

}  // namespace ryzenai::onnx_utils
