// Copyright (c) 2024 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_ICONV_PADDING
#define GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_ICONV_PADDING

#include <any>
#include <memory>

#include "op_fuser/fusion_rt.hpp"

namespace ryzenai::onnx_utils {

void conv_1x1_padding(::Tensor &input, ::Tensor &output);

void conv_3x3_padding(::Tensor &input, ::Tensor &output);

void conv_output_padding(::Tensor &aie_output, ::Tensor &output,
                         bool is_3x3_conv);

void conv_3x3_padding(::Tensor &input, std::vector<int64_t> shapes);
void conv_1x1_padding(::Tensor &input, std::vector<int64_t> shapes);

void conv_padding(::Tensor &input, ::Tensor &output, bool is_3x3_conv);

void conv_padding(::Tensor &input, std::vector<int64_t> shapes,
                  bool is_3x3_conv);

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_ICONV_PADDING
