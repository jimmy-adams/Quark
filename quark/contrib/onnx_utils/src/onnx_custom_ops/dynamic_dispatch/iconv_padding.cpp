// Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

#include <any>
#include <memory>

#include "op_fuser/fusion_rt.hpp"
#if __has_include("ops/matmul_noqdq/bfp.hpp")
#include "ops/conv2matmul_noqdq/conv2matmul_noqdq.hpp"
#include "ops/iconv_noqdq/iconv_noqdq.hpp"
#include "ops/matmul_noqdq/bfp.hpp"
#ifndef DD_COMPUTEX
#define DD_COMPUTEX
#endif  // DD_COMPUTEX
#endif  // __has_include("ops/matmul_noqdq/bfp.hpp")

#ifdef DD_COMPUTEX
namespace ryzenai::onnx_utils {

void conv_1x1_padding(::Tensor &input, ::Tensor &output) {
  std::string a_dtype = "bfloat16";
  int ci = 0;
  int yi = 0;
  int xi = 0;
  int co = 0;
  if (input.shape.at(1) == input.shape.at(2)) {
    ci = input.shape.at(3);
    yi = input.shape.at(1);
    xi = input.shape.at(2);
    co = output.shape.at(3);
  } else {
    ci = input.shape.at(1);
    yi = input.shape.at(2);
    xi = input.shape.at(3);
    co = output.shape.at(1);
  }
  std::map<std::string, std::any> attr;
  attr["input_shape"] = std::vector<int>{1, yi, xi, ci};
  auto conv_ = std::make_unique<
    ::ryzenai::conv2matmul_noqdq<bfp::bfloat16_t, float, bfp::bfloat16_t>>(
    a_dtype, "float", a_dtype, false, attr
  );
  auto [M, Cip, co_pad] = conv_->map_padded_shape(yi * xi, ci, co);

  if (ci < Cip) {  // Padding is required
    bfp::bfloat16_t *a = (bfp::bfloat16_t *)input.data;
    bfp::bfloat16_t *a_padded =
      (bfp::bfloat16_t *)calloc(Cip * yi * xi, sizeof(bfp::bfloat16_t));
    for (int i = 0; i < yi * xi; ++i) {
      memcpy(a_padded + i * Cip, a + i * ci, ci * sizeof(bfp::bfloat16_t));
    }
    if (input.shape.at(1) == input.shape.at(2)) {
      input.shape.at(3) = Cip;
    } else {
      input.shape.at(1) = Cip;
    }
    input.data = a_padded;
  }
  if (co < co_pad) {  // Padded data size should be created
    assert(output.data != nullptr);
    // Crash on free(output.data), seems output.data is invalid
    output.data = (bfp::bfloat16_t *)calloc(
      co_pad * output.shape.at(1) * output.shape.at(2), sizeof(bfp::bfloat16_t)
    );
    assert(output.data != nullptr);
    output.shape.at(3) = co_pad;
  }
}

void conv_3x3_padding(::Tensor &input, ::Tensor &output) {
  std::string a_dtype = "bfloat16";
  int ci = 0;
  int yi = 0;
  int xi = 0;
  int co = 0;
  std::vector<size_t> param_shape;
  if (input.shape.at(1) == input.shape.at(2)) {
    ci = input.shape.at(3);
    yi = input.shape.at(1);
    xi = input.shape.at(2);
    co = output.shape.at(3);
    param_shape = {input.shape.at(3),  input.shape.at(1),  input.shape.at(2),
                   output.shape.at(3), output.shape.at(1), output.shape.at(2)};
  } else {
    ci = input.shape.at(1);
    yi = input.shape.at(2);
    xi = input.shape.at(3);
    co = output.shape.at(1);
    param_shape = {input.shape.at(1),  input.shape.at(2),  input.shape.at(3),
                   output.shape.at(1), output.shape.at(2), output.shape.at(3)};
  }
  std::map<std::string, std::any> attr;
  attr["input_shape"] = std::vector<int>{1, ci, yi, xi};
  auto conv_ = std::make_unique<
    ::ryzenai::iconv_noqdq<bfp::bfloat16_t, float, bfp::bfloat16_t>>(
    a_dtype, "float", a_dtype, false, attr
  );
  auto mapped_shape = conv_->map_padded_shape(param_shape);
  int Cip = mapped_shape[0];
  int co_pad = mapped_shape[3];

  if (ci < Cip) {  // Padding is required
    bfp::bfloat16_t *a = (bfp::bfloat16_t *)input.data;
    bfp::bfloat16_t *a_padded =
      (bfp::bfloat16_t *)calloc(Cip * yi * xi, sizeof(bfp::bfloat16_t));
    // std::cout << Cip << " " << ci << " " << yi << " " << xi << std::endl;
    for (int i = 0; i < yi * xi; ++i) {
      memcpy(a_padded + i * Cip, a + i * ci, ci * sizeof(bfp::bfloat16_t));
    }
    if (input.shape.at(1) == input.shape.at(2)) {
      input.shape.at(3) = Cip;
    } else {
      input.shape.at(1) = Cip;
    }
    input.data = a_padded;
  }
  if (co < co_pad) {  // Padded data size should be created
    assert(output.data != nullptr);
    // Crash on free(output.data), seems output.data is invalid
    output.data = (bfp::bfloat16_t *)calloc(
      co_pad * output.shape.at(1) * output.shape.at(2), sizeof(bfp::bfloat16_t)
    );
    assert(output.data != nullptr);
    output.shape.at(3) = co_pad;
  }
}

void conv_output_padding(
  ::Tensor &aie_output, ::Tensor &output, bool is_3x3_conv
) {
  int co = 0;
  int yo = 0;
  int xo = 0;
  if (output.shape.at(1) == output.shape.at(2)) {
    co = output.shape.at(3);
    yo = output.shape.at(1);
    xo = output.shape.at(2);
  } else {
    co = output.shape.at(1);
    yo = output.shape.at(2);
    xo = output.shape.at(3);
  }

  if (is_3x3_conv && co == 3) {  // Depadding yo*xo*4 -> yo*xo*3
    bfp::bfloat16_t *a = (bfp::bfloat16_t *)aie_output.data;
    bfp::bfloat16_t *a_padded = (bfp::bfloat16_t *)output.data;
    const uint32_t src_stride = 4;
    for (int i = 0; i < yo * xo; i++) {
      memcpy(
        a_padded + i * co, a + i * src_stride, (co * sizeof(bfp::bfloat16_t))
      );
    }
  } else if (!is_3x3_conv && co == 4) {  // Depadding yo*xo*64 -> yo*xo*4
    bfp::bfloat16_t *a = (bfp::bfloat16_t *)aie_output.data;
    bfp::bfloat16_t *a_padded = (bfp::bfloat16_t *)output.data;
    const uint32_t src_stride = 64;
    for (int i = 0; i < yo * xo; i++) {
      memcpy(
        a_padded + i * co, a + i * src_stride, (co * sizeof(bfp::bfloat16_t))
      );
    }
  }
}

void conv_3x3_padding(::Tensor &input, std::vector<int64_t> shapes) {
  std::string a_dtype = "bfloat16";
  int ci = 0;
  int yi = 0;
  int xi = 0;
  int co = 0;
  std::vector<size_t> param_shape;
  if (input.shape.at(1) == input.shape.at(2)) {
    ci = shapes.at(3);
    yi = shapes.at(1);
    xi = shapes.at(2);
    co = shapes.at(7);
    param_shape = {(size_t)shapes.at(3), (size_t)shapes.at(1),
                   (size_t)shapes.at(2), (size_t)shapes.at(7),
                   (size_t)shapes.at(5), (size_t)shapes.at(6)};
  } else {
    ci = shapes.at(1);
    yi = shapes.at(2);
    xi = shapes.at(3);
    co = shapes.at(5);
    param_shape = {(size_t)shapes.at(1), (size_t)shapes.at(2),
                   (size_t)shapes.at(3), (size_t)shapes.at(5),
                   (size_t)shapes.at(6), (size_t)shapes.at(7)};
  }
  std::map<std::string, std::any> attr;
  attr["input_shape"] = std::vector<int>{1, ci, yi, xi};
  auto conv_ = std::make_unique<
    ::ryzenai::iconv_noqdq<bfp::bfloat16_t, float, bfp::bfloat16_t>>(
    a_dtype, "float", a_dtype, false, attr
  );
  auto mapped_shape = conv_->map_padded_shape(param_shape);
  int Cip = mapped_shape[0];
  int co_pad = mapped_shape[3];

  if (ci < Cip) {  // Padding is required
    bfp::bfloat16_t *a = (bfp::bfloat16_t *)input.data;
    bfp::bfloat16_t *a_padded =
      (bfp::bfloat16_t *)calloc(Cip * yi * xi, sizeof(bfp::bfloat16_t));
    // std::cout << Cip << " " << ci << " " << yi << " " << xi << std::endl;
    for (int i = 0; i < yi * xi; ++i) {
      memcpy(a_padded + i * Cip, a + i * ci, ci * sizeof(bfp::bfloat16_t));
    }
    if (input.shape.at(1) == input.shape.at(2)) {
      input.shape.at(3) = Cip;
    } else {
      input.shape.at(1) = Cip;
    }
    input.data = a_padded;
  }
  if (co < co_pad) {  // Padded data size should be created
    assert(input.data != nullptr);
    // Crash on free(input.data), seems input.data is invalid
    input.data = (bfp::bfloat16_t *)calloc(
      co_pad * input.shape.at(1) * input.shape.at(2), sizeof(bfp::bfloat16_t)
    );
    assert(input.data != nullptr);
    input.shape.at(3) = co_pad;
  }
}

void conv_1x1_padding(::Tensor &input, std::vector<int64_t> shapes) {
  std::string a_dtype = "bfloat16";
  int ci = 0;
  int yi = 0;
  int xi = 0;
  int co = 0;
  if (input.shape.at(1) == input.shape.at(2)) {
    ci = shapes.at(3);
    yi = shapes.at(1);
    xi = shapes.at(2);
    co = shapes.at(7);
  } else {
    ci = shapes.at(1);
    yi = shapes.at(2);
    xi = shapes.at(3);
    co = shapes.at(5);
  }
  std::map<std::string, std::any> attr;
  attr["input_shape"] = std::vector<int>{1, yi, xi, ci};
  auto conv_ = std::make_unique<
    ::ryzenai::conv2matmul_noqdq<bfp::bfloat16_t, float, bfp::bfloat16_t>>(
    a_dtype, "float", a_dtype, false, attr
  );
  auto [M, Cip, co_pad] = conv_->map_padded_shape(yi * xi, ci, co);

  if (ci < Cip) {  // Padding is required
    bfp::bfloat16_t *a = (bfp::bfloat16_t *)input.data;
    bfp::bfloat16_t *a_padded =
      (bfp::bfloat16_t *)calloc(Cip * yi * xi, sizeof(bfp::bfloat16_t));
    for (int i = 0; i < yi * xi; ++i) {
      memcpy(a_padded + i * Cip, a + i * ci, ci * sizeof(bfp::bfloat16_t));
    }
    if (input.shape.at(1) == input.shape.at(2)) {
      input.shape.at(3) = Cip;
    } else {
      input.shape.at(1) = Cip;
    }
    input.data = a_padded;
  }
  if (co < co_pad) {  // Padded data size should be created
    assert(input.data != nullptr);
    // Crash on free(output.data), seems output.data is invalid
    input.data = (bfp::bfloat16_t *)calloc(
      co_pad * input.shape.at(1) * input.shape.at(2), sizeof(bfp::bfloat16_t)
    );
    assert(input.data != nullptr);
    input.shape.at(3) = co_pad;
  }
}

void conv_padding(::Tensor &input, ::Tensor &output, bool is_3x3_conv) {
  if (is_3x3_conv) {
    conv_3x3_padding(input, output);
  } else {
    conv_1x1_padding(input, output);
  }
}

void conv_padding(
  ::Tensor &input, std::vector<int64_t> shapes, bool is_3x3_conv
) {
  if (is_3x3_conv) {
    conv_3x3_padding(input, shapes);
  } else {
    conv_1x1_padding(input, shapes);
  }
}

}  // namespace ryzenai::onnx_utils

#endif  // DD_COMPUTEX
