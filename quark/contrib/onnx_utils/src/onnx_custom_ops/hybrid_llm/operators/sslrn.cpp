// Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

#include "sslrn.hpp"

#include <immintrin.h>

#include <any>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <type_traits>

#include "onnxruntime_c_api.h"
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_lite_custom_op.h"
#include "opUtils.h"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

namespace fs = std::filesystem;

namespace ryzenai::onnx_utils {

SkipSimplifiedLayerNormKernel::SkipSimplifiedLayerNormKernel(
  const OrtApi& ort_api, const OrtKernelInfo* info,
  const std::unordered_map<std::string, std::string>& session_configs
)
  : HybridKernel(ort_api, info, session_configs) {
  epsilon_ = getAttribute<float>("epsilon", 0.0f);
}

SkipSimplifiedLayerNormKernel::~SkipSimplifiedLayerNormKernel() {}

struct skip_rmsnorm_payload {
  const std::uint16_t* input_p;
  const std::uint16_t* skip_p;
  const float* gamma_p;
  std::uint16_t* skip_output_p;
  std::uint16_t* output_p;
  int64_t K;
  float epsilon;
  float norm_scale;
};

void skip_rmsnorm(void* data, size_t index) {
  const skip_rmsnorm_payload* payload = (skip_rmsnorm_payload*)data;

  auto K = payload->K;

  auto input_p = &payload->input_p[index * K];
  auto skip_p = &payload->skip_p[index * K];
  auto gamma_p = payload->gamma_p;
  auto skip_output_p = &payload->skip_output_p[index * K];
  auto output_p = &payload->output_p[index * K];

  auto epsilon = payload->epsilon;
  auto norm_scale = payload->norm_scale;

  static constexpr std::uint32_t kBlockSize = 16;
  const std::uint32_t num_blocks = K / kBlockSize;

  __m512 accum = _mm512_setzero_ps();

  for (auto block_idx = 0; block_idx < num_blocks; block_idx++) {
    const std::uint16_t* curr_input_ptr = &input_p[kBlockSize * block_idx];
    const std::uint16_t* curr_skip_input_ptr = &skip_p[kBlockSize * block_idx];
    std::uint16_t* curr_skip_output_ptr =
      &skip_output_p[kBlockSize * block_idx];

    // read 16 bfloat16
    __m256i input_packed16 =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(curr_input_ptr));
    __m256i skip_input_packed16 =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(curr_skip_input_ptr));

    // cast from bloat16 to float32
    __m512 input_fp32 = _mm512_cvtpbh_ps((__m256bh)input_packed16);
    __m512 skip_input_fp32 = _mm512_cvtpbh_ps((__m256bh)skip_input_packed16);

    // step 1 - add input and skip
    __m512 skip_output = _mm512_add_ps(input_fp32, skip_input_fp32);

    // cast back to bfloat16
    __m256bh skip_output_bf16 = _mm512_cvtneps_pbh(skip_output);

    _mm256_storeu_si256(
      reinterpret_cast<__m256i*>(curr_skip_output_ptr),
      (__m256i)skip_output_bf16
    );

    // step 2 - running sum for norm
    accum = _mm512_fmadd_ps(skip_output, skip_output, accum);
  }

  float norm = _mm512_reduce_add_ps(accum) * norm_scale;
  norm += epsilon;

  __m128 x = _mm_set_ss(norm);
  x = _mm_rsqrt_ps(x);
  _mm_store_ss(&norm, x);

  __m512 scale = _mm512_set1_ps(norm);

  for (auto block_idx = 0; block_idx < num_blocks; block_idx++) {
    const std::uint16_t* curr_skip_output_ptr =
      &skip_output_p[kBlockSize * block_idx];
    const float* gamma_ptr = &gamma_p[kBlockSize * block_idx];
    std::uint16_t* curr_output_ptr = &output_p[kBlockSize * block_idx];

    // step 1 - read data
    // read 16 bfloat16
    __m256i input_packed16 = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(curr_skip_output_ptr)
    );

    // read 16 float32
    __m512 gamma = _mm512_loadu_ps(gamma_ptr);

    // cast from bloat16 to float32
    __m512 input_fp32 = _mm512_cvtpbh_ps((__m256bh)input_packed16);

    // step 2 - apply scale factors
    // apply norm
    input_fp32 = _mm512_mul_ps(input_fp32, scale);
    // apply gamma
    input_fp32 = _mm512_mul_ps(input_fp32, gamma);

    // step 3 - write to output
    // cast back to bfloat16
    __m256bh output_bf16 = _mm512_cvtneps_pbh(input_fp32);

    _mm256_storeu_si256(
      reinterpret_cast<__m256i*>(curr_output_ptr), (__m256i)output_bf16
    );
  }
}

void SkipSimplifiedLayerNormKernel::Compute(OrtKernelContext* context) {
  Ort::KernelContext ctx(context);
  const auto input_num = ctx.GetInputCount();
  const auto output_num = ctx.GetOutputCount();

  // [M, K] bfloat16
  auto input = ctx.GetInput(0);
  // [M, K] bfloat16
  auto skip = ctx.GetInput(1);
  // [1, K] float32
  auto gamma = ctx.GetInput(2);

  auto input_p = input.GetTensorData<std::uint16_t>();
  auto skip_p = skip.GetTensorData<std::uint16_t>();
  auto gamma_p = gamma.GetTensorData<float>();

  auto input_dimensions =
    ctx.GetInput(0).GetTensorTypeAndShapeInfo().GetShape();

  auto output = ctx.GetOutput(0, input_dimensions);  // Output

  auto output_p = output.GetTensorMutableData<std::uint16_t>();
  std::uint16_t* skip_output_p = output_p;  // by default use output buffer

  bool has_skip_output = (1 < output_num);

  if (has_skip_output) {
    auto skip_output = ctx.GetOutput(1, input_dimensions);  // skip Output
    skip_output_p = skip_output.GetTensorMutableData<std::uint16_t>();
  }

  int64_t M = 1;

  for (int i = 0; i < input_dimensions.size() - 1; i++) {
    M *= input_dimensions.at(i);
  }

  int64_t K = input_dimensions.back();

  if (K % 16 != 0) {
    throw std::runtime_error("expect K dim to be multiple of 16");
  }

  skip_rmsnorm_payload payload = {input_p,  skip_p, gamma_p,  skip_output_p,
                                  output_p, K,      epsilon_, 1.0f / K};

  ctx.ParallelFor(skip_rmsnorm, static_cast<size_t>(M), 0, &payload);
}

}  // namespace ryzenai::onnx_utils
