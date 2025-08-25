// Copyright (c) 2025 Advanced Micro Devices, Inc.

#include "transpose.hpp"

#include <cassert>
#include <numeric>

namespace ryzenai::onnx_utils {

void OrtTranspose::construct(const Ort::ConstKernelInfo& info,
                             std::vector<int64_t> perm) {
  perm_ = std::move(perm);

  const char* transpose_type_constraint_names[1] = {"T"};
  ONNXTensorElementDataType transpose_type_constraint_values[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16};
  // std::vector<int64_t> perm_vec{0, 2, 1, 3};
  auto perm_attr = Ort::OpAttr("perm", perm_.data(), perm_.size(),
                               OrtOpAttrType::ORT_OP_ATTR_INTS);
  Ort::OpAttr transpose_attrs[1] = {std::move(perm_attr)};
  op_ = Ort::Op::Create(
    info, "Transpose", "ai.onnx", 21, transpose_type_constraint_names,
    transpose_type_constraint_values, 1, transpose_attrs, 1, 1,
    1);  // 1 attributes, 1 input, 1 output
}

void OrtTranspose::execute(Ort::BFloat16_t* output_data,
                           Ort::BFloat16_t* input_data,
                           const std::vector<int64_t>& input_shape,
                           OrtKernelContext* context) {
  if (!op_) {
    throw std::runtime_error("Transpose operator is not initialized");
  }
  if (input_shape.size() != perm_.size()) {
    throw std::runtime_error(
      "Input shape size does not match permutation size");
  }
  auto shape_count = input_shape.size();
  auto tensor_size = std::accumulate(input_shape.begin(), input_shape.end(),
                                     1ULL, std::multiplies<>());
  std::vector<int64_t> output_shape{input_shape};
  for (size_t i = 0; i < perm_.size(); ++i) {
    output_shape[i] = input_shape[perm_[i]];
  }
  //   int64_t input_shape[4] = {D0, D1, D2, D3};
  //   int64_t output_shape[4] = {D0, D2, D1, D3};

  Ort::MemoryInfo info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto bf16_enum =
    ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  //   OrtValue* input = nullptr;
  auto input = Ort::Value::CreateTensor<Ort::BFloat16_t>(
    info, input_data, tensor_size * sizeof(uint16_t), input_shape.data(),
    shape_count);
  auto output = Ort::Value::CreateTensor<Ort::BFloat16_t>(
    info, output_data, tensor_size * sizeof(uint16_t), output_shape.data(),
    shape_count);
  const OrtValue* inputs[1] = {input};
  OrtValue* outputs[1] = {output};

  op_.Invoke(context, inputs, 1, outputs, 1);
}

}  // namespace ryzenai::onnx_utils
