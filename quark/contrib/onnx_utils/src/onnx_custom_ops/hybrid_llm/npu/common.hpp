// Copyright (c) 2024 Advanced Micro Devices, Inc.

#pragma once

#include <string>
#include <unordered_map>

namespace ryzenai::onnx_utils {

template <typename T, typename U = T>
void writeToFile(const std::string& filename, const T* data, size_t size,
                 bool as_binary) {
  std::ofstream ofs{filename, as_binary ? std::ios::binary : std::ios::out};

  if (!ofs) {
    throw std::ios_base::failure("Failed to open file");
  }

  if (as_binary) {
    ofs.write((char*)(data), size * sizeof(T));
  } else {
    for (size_t i = 0; i < size; ++i) {
      ofs << static_cast<U>(data[i]) << "\n";
    }
  }

  if (!ofs) {
    throw std::ios_base::failure("Failed to write data to file");
  }
  ofs.close();
}

float bfloat_to_float_2(uint16_t x);
uint16_t float_to_bfloat16_2(float x);
float bfloat16_to_float_single(uint16_t v);
void float_to_bfloat16_2_avx512_unrolled_2(const float* v, uint16_t* out,
                                           size_t size);
void bfloat16_to_float_avx512_unrolled(const uint16_t* s, float* d, int n);
void vec_float32_to_bf16(uint16_t* dest, const float* src, size_t size);
void vec_bf16_to_float(float* dest, const uint16_t* src, size_t size);
void vec_float32_to_fp16(uint16_t* dest, const float* src, size_t size);
void vec_fp16_to_float(float* dest, const uint16_t* src, size_t size);
uint16_t float_to_bfloat16(float x);
uint16_t float_to_bfloat16_2(float f);
void float_to_bfloat16_avx512_unrolled(const float* v, uint16_t* out,
                                       size_t size);

}  // namespace ryzenai::onnx_utils
