// Copyright (c) 2024 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_MATMULNBITS_UTIL
#define GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_MATMULNBITS_UTIL

#include <immintrin.h>
#include <intrin.h>
#include <mmintrin.h>
#include <xmmintrin.h>

#if defined(_WIN32)
#pragma warning(disable : 4996)
#endif

namespace ryzenai::onnx_utils {

inline float bfloat16_to_float(uint16_t x) {
  float y = 0.0;
  uint8_t* src = (uint8_t*)&x;
  uint8_t* dst = (uint8_t*)&y;
  std::memcpy(&dst[2], src, sizeof(uint16_t));
  return y;
}

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_MATMULNBITS_UTIL
