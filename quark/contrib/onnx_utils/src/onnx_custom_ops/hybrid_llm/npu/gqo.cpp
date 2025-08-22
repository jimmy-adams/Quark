/*
 *     The Xilinx Vitis AI Vaip in this distribution are provided under the
 * following free and permissive binary-only license, but are not provided in
 * source code form.  While the following free and permissive license is similar
 * to the BSD open source license, it is NOT the BSD open source license nor
 * other OSI-approved open source license.
 *
 *      Copyright (C) 2022 Xilinx, Inc. All rights reserved.
 *      Copyright (C) 2023 – 2024 Advanced Micro Devices, Inc. All rights
 * reserved.
 *
 *      Redistribution and use in binary form only, without modification, is
 * permitted provided that the following conditions are met:
 *
 *      1. Redistributions must reproduce the above copyright notice, this list
 * of conditions and the following disclaimer in the documentation and/or other
 * materials provided with the distribution.
 *
 *      2. The name of Xilinx, Inc. may not be used to endorse or promote
 * products redistributed with this software without specific prior written
 * permission.
 *
 *      THIS SOFTWARE IS PROVIDED BY XILINX, INC. "AS IS" AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
 * EVENT SHALL XILINX, INC. BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 *      PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE
 */
#include "gqo.hpp"

#include <immintrin.h>
#include <intrin.h>
#include <mmintrin.h>
#include <xmmintrin.h>

#include <Eigen/Dense>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#include <unsupported/Eigen/CXX11/Tensor>
#include <utility>
#include <vector>

#include "hybrid_llm/external_data.hpp"
#include "jit_node_impl.hpp"
#include "ops/ops_common/matmul_matrix.hpp"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

// #include "vitis/ai/profiling.hpp"

namespace fs = std::filesystem;
std::vector<int> grp_sizes_;
std::vector<std::vector<int>> n_sizes_;
#define DEBUG_MHA_CUSTOM_OP 0
#define USE_AIE_GQO 1
#define MHA_PARALLEL_BATCH 1

// DEF_ENV_PARAM(DEBUG_MHA_CUSTOM_OP, "0")
// DEF_ENV_PARAM(USE_AIE_GQO, "1")
// DEF_ENV_PARAM(MHA_PARALLEL_BATCH, "1")
// #define MY_LOG(n) LOG_IF(INFO, ENV_PARAM(DEBUG_MHA_CUSTOM_OP) >= n)

namespace ryzenai::onnx_utils {
template class JitNode<AMDGQOKernel>;
using NPUTensor = ::Tensor;

// Custom Op Domain
bool AMDGQOKernel::is_const_cache = true;
int AMDGQOKernel::instances__ = 0;
int AMDGQOKernel::compute_instances__ = 0;
int64_t AMDGQOKernel::jit_max_bo_size_ = 0;
int AMDGQOKernel::run_instances__ = 0;
int AMDGQOKernel::seq_len_ = 0;
RyzenMM::BufferRef AMDGQOKernel::cos_sin_cache__;
std::once_flag AMDGQOKernel::initFlag;
// kernel expands cos as cos,cos,cos_diff,cos_diff, so K dim should be
// 4*shape_cs_1, sin is the same as cos.
static const int ROPE_WTS_EXPAND_FACTOR = 4;

template <typename T>
static void write_to_txt(const std::string& filename, const T* src, int N) {
  // std::ofstream ofs(filename);
  // for (int i = 0; i < N; ++i) {
  //     ofs << static_cast<float>(src[i]) << "\n";
  // }
  // ofs.close();
}

RyzenMM::BufferRef AttenMaskProvider::get_atten_mask(int32_t S, int32_t T,
                                                     int32_t T_pad) {
  //      T-S
  //    |-----+----S-----|---------|
  //    |      \      *  |         |
  //    S   0    `\      | S       |
  //    |           `\   |         |
  //    |              `\|         |
  // T  |----------------+         | T_pad
  //    |                |         |
  //    |       *        | T-S     |
  //    |------- T-------|         |
  //    |                     *    |
  //    |                          |
  //    |                          |
  //    |--------------------------|
  //              T_pad

  auto size = T_pad * T_pad;
  auto bf16_attention_mask =
    ryzenai::RyzenMM::NPUAllocator<'ATM2'>().AllocateBuffer(size *
                                                            sizeof(uint16_t));
  uint16_t* uptr = bf16_attention_mask.Data<uint16_t>();
  const uint16_t neg_inf_ui16 = float_to_bfloat16(-3.389e38f);
  __stosw(uptr, neg_inf_ui16, size);

  for (int i = 0; i < S; i++) {
    uint16_t* start = uptr + i * T_pad;
    size_t count = T - S + i + 1;
    memset(start, 0, count * sizeof(uint16_t));
  }

  return bf16_attention_mask;
}

RyzenMM::BufferRef AttenMaskProvider::get_atten_mask(int32_t S) {
  // if S is in aie support list, try to get LUT first.
  auto is_supported = use_lut(S);
  if (is_supported) {
    // MY_LOG(2) << "Use atten_mask LUT for current S: " << S;
    return attn_mask_lut_->getLut(S);
  } else {
    // MY_LOG(2) << "Construct atten_mask on the fly for current S: " << S;
    //  otherwise construct the LUT on the fly.
    //  Todo(ltp): consider case when b != 1;

    auto size = 1 * 1 * S * S;  // B * 1 * S * S
    auto bf16_attention_mask =
      ryzenai::RyzenMM::NPUAllocator<'ATM2'>().AllocateBuffer(size *
                                                              sizeof(uint16_t));

    fill_attn_mask_impl(bf16_attention_mask.Data<uint16_t>(), S);
    return bf16_attention_mask;
  }
}

// TODO: Use same function
static float bfloat16_to_float_single_1(uint16_t v) {
  union {
    uint32_t i;
    float f;
  } u;
  u.i = (uint32_t(v)) << 16;
  return u.f;
}

static std::uint16_t float_to_bfloat(float f) {
  std::uint32_t val = *reinterpret_cast<std::uint32_t*>(&f);

  return val >> 16;
}

// TODO: Use same function
static void float_to_bfloat16_avx512_unrolled_1(const float* v, uint16_t* out,
                                                size_t size) {
  constexpr size_t nelems_in_vector = sizeof(__m512) / sizeof(float);
  constexpr size_t unroll_factor = 4;
  constexpr size_t nelems_per_loop = nelems_in_vector * unroll_factor;

  static const __m512i ones = _mm512_set1_epi32(0x1);            // 1
  static const __m512i round_value = _mm512_set1_epi32(0x7fff);  // 1

  const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v);
  size_t i = 0;
  for (; i < (size / nelems_per_loop) * nelems_per_loop; i += nelems_per_loop) {
    __m512i a0 = _mm512_loadu_epi32(v32 + i + nelems_in_vector * 0);
    __m512i a1 = _mm512_loadu_epi32(v32 + i + nelems_in_vector * 1);
    __m512i a2 = _mm512_loadu_epi32(v32 + i + nelems_in_vector * 2);
    __m512i a3 = _mm512_loadu_epi32(v32 + i + nelems_in_vector * 3);

    _mm_prefetch(
      (const char*)v32 + (i + nelems_in_vector * 0 + nelems_per_loop) * 4,
      _MM_HINT_T0);
    _mm_prefetch(
      (const char*)v32 + (i + nelems_in_vector * 1 + nelems_per_loop) * 4,
      _MM_HINT_T0);
    _mm_prefetch(
      (const char*)v32 + (i + nelems_in_vector * 2 + nelems_per_loop) * 4,
      _MM_HINT_T0);
    _mm_prefetch(
      (const char*)v32 + (i + nelems_in_vector * 3 + nelems_per_loop) * 4,
      _MM_HINT_T0);

    __m512i c0 = _mm512_srli_epi32(a0, 16);
    __m512i c1 = _mm512_srli_epi32(a1, 16);
    __m512i c2 = _mm512_srli_epi32(a2, 16);
    __m512i c3 = _mm512_srli_epi32(a3, 16);

    __m512i lsb0 = _mm512_and_epi32(c0, ones);
    __m512i lsb1 = _mm512_and_epi32(c1, ones);
    __m512i lsb2 = _mm512_and_epi32(c2, ones);
    __m512i lsb3 = _mm512_and_epi32(c3, ones);

    __m512i bias0 = _mm512_add_epi32(lsb0, round_value);
    __m512i bias1 = _mm512_add_epi32(lsb1, round_value);
    __m512i bias2 = _mm512_add_epi32(lsb2, round_value);
    __m512i bias3 = _mm512_add_epi32(lsb3, round_value);

    __m512i d0 = _mm512_add_epi32(a0, bias0);
    __m512i d1 = _mm512_add_epi32(a1, bias1);
    __m512i d2 = _mm512_add_epi32(a2, bias2);
    __m512i d3 = _mm512_add_epi32(a3, bias3);

    __m512i e0 = _mm512_srli_epi32(d0, 16);
    __m512i e1 = _mm512_srli_epi32(d1, 16);
    __m512i e2 = _mm512_srli_epi32(d2, 16);
    __m512i e3 = _mm512_srli_epi32(d3, 16);

    __m256i z0 = _mm512_cvtusepi32_epi16(e0);
    __m256i z1 = _mm512_cvtusepi32_epi16(e1);
    __m256i z2 = _mm512_cvtusepi32_epi16(e2);
    __m256i z3 = _mm512_cvtusepi32_epi16(e3);

    _mm256_stream_si256((__m256i*)(out + i + nelems_in_vector * 0), z0);
    _mm256_stream_si256((__m256i*)(out + i + nelems_in_vector * 1), z1);
    _mm256_stream_si256((__m256i*)(out + i + nelems_in_vector * 2), z2);
    _mm256_stream_si256((__m256i*)(out + i + nelems_in_vector * 3), z3);
  }
  for (; i < size; ++i) {
    out[i] = float_to_bfloat16(v[i]);
  }
  _mm_sfence();
}

void bfloat16_to_float_avx512_unrolled_1(const uint16_t* s, float* d, int n) {
  // __m512 _mm512_cvtpbh_ps (__m256bh a)
  constexpr size_t nelems_in_vector = sizeof(__m256) / sizeof(uint16_t);
  constexpr size_t unroll_factor = 4;
  constexpr size_t nelems_per_loop = nelems_in_vector * unroll_factor;
  size_t i = 0;

  for (; i < (n / nelems_per_loop) * nelems_per_loop; i += nelems_per_loop) {
    __m256bh a0 = _mm256_loadu_ph(s + i + nelems_in_vector * 0);
    __m256bh a1 = _mm256_loadu_ph(s + i + nelems_in_vector * 1);
    __m256bh a2 = _mm256_loadu_ph(s + i + nelems_in_vector * 2);
    __m256bh a3 = _mm256_loadu_ph(s + i + nelems_in_vector * 3);

    _mm_prefetch(
      (const char*)s + (i + nelems_in_vector * 0 + nelems_per_loop) * 4,
      _MM_HINT_T0);
    _mm_prefetch(
      (const char*)s + (i + nelems_in_vector * 1 + nelems_per_loop) * 4,
      _MM_HINT_T0);
    _mm_prefetch(
      (const char*)s + (i + nelems_in_vector * 2 + nelems_per_loop) * 4,
      _MM_HINT_T0);
    _mm_prefetch(
      (const char*)s + (i + nelems_in_vector * 3 + nelems_per_loop) * 4,
      _MM_HINT_T0);

    __m512 b0 = _mm512_cvtpbh_ps(a0);
    __m512 b1 = _mm512_cvtpbh_ps(a1);
    __m512 b2 = _mm512_cvtpbh_ps(a2);
    __m512 b3 = _mm512_cvtpbh_ps(a3);

    _mm512_storeu_ps(d + i + nelems_in_vector * 0, b0);
    _mm512_storeu_ps(d + i + nelems_in_vector * 1, b1);
    _mm512_storeu_ps(d + i + nelems_in_vector * 2, b2);
    _mm512_storeu_ps(d + i + nelems_in_vector * 3, b3);
  }

  for (; i < n; ++i) {
    d[i] = bfloat16_to_float_single_1(s[i]);
  }
  _mm_sfence();
}

static void vec_float32_to_bf16(uint16_t* dest, const float* src, size_t size) {
  assert(src != nullptr);

  assert(dest != nullptr);

  assert(size > 0);
  float_to_bfloat16_avx512_unrolled_1(src, dest, size);
}

static void vec_float32_to_fp16(uint16_t* dest, const float* src, size_t size) {
  assert(src != nullptr);
  assert(dest != nullptr);
  assert(size > 0);
  auto* dst_fp16 = reinterpret_cast<Ort::Float16_t*>(dest);
  for (int i = 0; i < size; i++) {
    dst_fp16[i] = Ort::Float16_t{src[i]};
  }
}

static void vec_bf16_to_float(float* dest, const uint16_t* src, size_t size) {
  assert(src != nullptr);
  assert(dest != nullptr);
  assert(size > 0);
  bfloat16_to_float_avx512_unrolled_1(src, dest, size);
}

static void vec_fp16_to_float(float* dest, const uint16_t* src, size_t size) {
  assert(src != nullptr);
  assert(dest != nullptr);
  assert(size > 0);
  auto* src_fp16 = reinterpret_cast<const Ort::Float16_t*>(src);
  for (int i = 0; i < size; i++) {
    dest[i] = static_cast<float>(src_fp16[i]);
  }
}

static std::string shape2str(const std::vector<int64_t>& v) {
  std::stringstream ss("");
  for (size_t i = 0; i < v.size() - 1; i++) ss << v[i] << "x";
  ss << v[v.size() - 1];
  return ss.str();
}

void AMDGQOKernel::get_rope_cache(Ort::ConstValue& cos_tensor,
                                  Ort::ConstValue& sin_tensor) {
  const Ort::Float16_t* cos_data = cos_tensor.GetTensorData<Ort::Float16_t>();
  auto cos_shape = cos_tensor.GetTensorTypeAndShapeInfo().GetShape();
  int shape_cs_0 = cos_shape[0];
  int shape_cs_1 = cos_shape[1];

  const Ort::Float16_t* sin_data =
    sin_tensor.GetTensorData<Ort::Float16_t>();  // 4096x64

  max_seq_length = shape_cs_0;
  cs_1 = shape_cs_1;
  // kernel expands cos as cos,cos,cos_diff,cos_diff, so K dim should be
  // 4*shape_cs_1, sin is the same as cos.
  if (!cos_sin_cache__) {
    cos_sin_cache__ = allocator_.AllocateBuffer(

      2 * max_seq_length * (shape_cs_1 * ROPE_WTS_EXPAND_FACTOR) *
      sizeof(uint16_t));
  }
  auto cos_element_num = max_seq_length * shape_cs_1;

  auto cos_cache_dest = reinterpret_cast<uint16_t*>(cos_sin_cache__.Data());
  auto sin_cache_dest = reinterpret_cast<uint16_t*>(cos_sin_cache__.Data()) +

                        ROPE_WTS_EXPAND_FACTOR * cos_element_num;

  int M_stride = shape_cs_1 * ROPE_WTS_EXPAND_FACTOR;
  int diff_offset = 2 * shape_cs_1;
  // duplicate second dimention for cos and sin cache
  for (int i = 0; i < shape_cs_0; ++i) {
    auto offset = i * M_stride;
    for (int j = 0; j < shape_cs_1; ++j) {
      float cos_val = cos_data[i * shape_cs_1 + j].ToFloat();
      float sin_val = sin_data[i * shape_cs_1 + j].ToFloat();
      std::uint16_t cos_val_bfloat16 = float_to_bfloat(cos_val);
      std::uint16_t sin_val_bfloat16 = float_to_bfloat(sin_val);
      float trig_cos = bfloat16_to_float_single_1(cos_val_bfloat16);
      float trig_sin = bfloat16_to_float_single_1(sin_val_bfloat16);
      float loss_cos = cos_val - trig_cos;
      float loss_sin = sin_val - trig_sin;
      std::uint16_t cos_val_bfloat16_low = float_to_bfloat(loss_cos);
      std::uint16_t sin_val_bfloat16_low = float_to_bfloat(loss_sin);
      // if 0 keep as is, otherwise flip sign bit
      std::uint16_t neg_sin_val_bfloat16 =
        (sin_val_bfloat16 == 0) ? (0) : (sin_val_bfloat16 ^ (1U << 15));
      std::uint16_t neg_sin_val_bfloat16_low =
        (sin_val_bfloat16 == 0) ? (0) : (sin_val_bfloat16_low ^ (1U << 15));

      // Duplicate the values for second half
      if (!rotary_interleaved_) {
        cos_cache_dest[offset + j] = cos_val_bfloat16;
        cos_cache_dest[offset + shape_cs_1 + j] = cos_val_bfloat16;
        cos_cache_dest[offset + diff_offset + j] = cos_val_bfloat16_low;
        cos_cache_dest[offset + diff_offset + shape_cs_1 + j] =
          cos_val_bfloat16_low;

        sin_cache_dest[offset + j] = sin_val_bfloat16;
        sin_cache_dest[offset + shape_cs_1 + j] = sin_val_bfloat16;
        sin_cache_dest[offset + diff_offset + j] = sin_val_bfloat16_low;
        sin_cache_dest[offset + diff_offset + shape_cs_1 + j] =
          sin_val_bfloat16_low;
      } else {
        cos_cache_dest[offset + (2 * j)] = cos_val_bfloat16;
        cos_cache_dest[offset + (2 * j + 1)] = cos_val_bfloat16;
        cos_cache_dest[offset + diff_offset + (2 * j)] = cos_val_bfloat16_low;
        cos_cache_dest[offset + diff_offset + (2 * j + 1)] =
          cos_val_bfloat16_low;

        sin_cache_dest[offset + (2 * j)] = neg_sin_val_bfloat16;
        sin_cache_dest[offset + (2 * j + 1)] = sin_val_bfloat16;
        sin_cache_dest[offset + diff_offset + (2 * j)] =
          neg_sin_val_bfloat16_low;
        sin_cache_dest[offset + diff_offset + (2 * j + 1)] =
          sin_val_bfloat16_low;
      }
    }
  }
}
// transpose [0, 1, 2, 3] to [0, 2, 1, 3]
void AMDGQOKernel::transpose0213(uint16_t* output_data, uint16_t* input_data,
                                 int D0, int D1, int D2, int D3,
                                 OrtKernelContext* context) {
  int tensor_size = D0 * D1 * D2 * D3;
  int64_t input_shape[4] = {D0, D1, D2, D3};
  int64_t output_shape[4] = {D0, D2, D1, D3};

  Ort::MemoryInfo info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto bf16_enum =
    ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  OrtValue* input = nullptr;
  api_->CreateTensorWithDataAsOrtValue(info, input_data,
                                       tensor_size * sizeof(uint16_t),
                                       input_shape, 4, bf16_enum, &input);
  OrtValue* output = nullptr;
  api_->CreateTensorWithDataAsOrtValue(info, output_data,
                                       tensor_size * sizeof(uint16_t),
                                       output_shape, 4, bf16_enum, &output);
  const OrtValue* inputs[1] = {input};
  OrtValue* outputs[1] = {output};

  transpose0213_built_in.Invoke(context, inputs, 1, outputs, 1);

  api_->ReleaseValue(output);
  api_->ReleaseValue(input);
}

// slice [1, 1, S1, S2] from [1, N, S1, S2]
template <typename T>
static void slice_tensor_loop(ryzenai::ExecutionProviderExtensions& epx,
                              const T* input_tensor, int B, int N, int S1,
                              int S2, T* output_tensor) {
  int slice_size = S1 * S2;
  for (int b = 0; b < B; b++) {
    epx.MemCpy(output_tensor + b * slice_size,
               input_tensor + b * N * slice_size, slice_size * sizeof(T));
  }
}

inline bool check_prefill(int seq_len) { return (seq_len != 1); }

// free buffer if data_ptr is not null
template <typename T>
void free_buffer(Ort::AllocatorWithDefaultOptions& allocator, T* data_ptr) {
  if (data_ptr != nullptr) {
    allocator.Free(data_ptr);
  }
}

// pad qkv to qkv_padded with 0
void pad_qkv(ryzenai::ExecutionProviderExtensions& epx, uint16_t* t,
             uint16_t* t_padded, int64_t seqlen, int64_t seqlen_padded,
             int64_t num_heads, int64_t head_size) {
  std::memset(t_padded, 0,
              num_heads * seqlen_padded * head_size * sizeof(uint16_t));
  for (int64_t n = 0; n < num_heads; n++) {
    epx.MemCpy(t_padded + n * seqlen_padded * head_size,
               t + n * seqlen * head_size,
               seqlen * head_size * sizeof(uint16_t));
  }
}

/* pad q even in aie_rope mode.
   Because there is the case, that q is padded to 128,
   but k is concatted with content in kvcache then padded to bigger such as 1024
   . So the padded result of q in aie_rope can't be used directly in bmm1, it
   must be repadded as 1024.
 */
void pad_q(ryzenai::ExecutionProviderExtensions& epx, uint16_t* src,
           uint16_t* dst, int64_t seqlen, int64_t S_pad1, int64_t S_pad2,
           int64_t num_heads, int64_t head_size) {
  std::memset(dst, 0, num_heads * S_pad2 * head_size * sizeof(uint16_t));
  for (int64_t n = 0; n < num_heads; n++) {
    epx.MemCpy(dst + n * S_pad2 * head_size, src + n * S_pad1 * head_size,
               seqlen * head_size * sizeof(uint16_t));
  }
}
void try_pad_mask(ryzenai::ExecutionProviderExtensions& epx, uint16_t* dst,
                  uint16_t* src, int64_t S, int64_t S_pad) {
  if (S != S_pad) {
    const uint16_t neg_inf_ui16 = float_to_bfloat16(-3.389e38f);
    for (int64_t s = 0; s < S; s++) {
      epx.MemCpy(dst + s * S_pad, src + s * S, S * sizeof(uint16_t));
      for (int64_t s1 = S; s1 < S_pad; s1++) {
        dst[s * S_pad + s1] = neg_inf_ui16;
      }
    }
    for (int64_t s = S; s < S_pad; s++) {
      for (int64_t s1 = 0; s1 < S_pad; s1++) {
        dst[s * S_pad + s1] = neg_inf_ui16;
      }
    }
  } else {
    epx.MemCpy(dst, src, S * S * sizeof(uint16_t));
  }
}
// pad s to s_padded with neg_inf_ui16
void pad_rpb(ryzenai::ExecutionProviderExtensions& epx, uint16_t* t,
             uint16_t* t_padded, int64_t seqlen, int64_t seqlen_padded) {
  const uint16_t neg_inf_ui16 = float_to_bfloat16(-3.389e38f);
  for (int64_t s = 0; s < seqlen; s++) {
    epx.MemCpy(t_padded + s * seqlen_padded, t + s * seqlen,
               seqlen * sizeof(uint16_t));
    // pad s to s_padded with neg_inf_ui16
    for (int64_t s1 = seqlen; s1 < seqlen_padded; s1++) {
      t_padded[s * seqlen_padded + s1] = neg_inf_ui16;
    }
  }
  for (int64_t s = seqlen; s < seqlen_padded; s++) {
    for (int64_t s1 = 0; s1 < seqlen_padded; s1++) {
      t_padded[s * seqlen_padded + s1] = neg_inf_ui16;
    }
  }
}

// slice the actual output from padded output
void slice_output(ryzenai::ExecutionProviderExtensions& epx,
                  uint16_t* output_padded, uint16_t* output, int64_t seqlen,
                  int64_t seqlen_padded, int64_t num_heads, int64_t head_size,
                  std::string version = "v0") {
  if (version == "v0") {
    for (int64_t n = 0; n < num_heads; n++) {
      epx.MemCpy(output + n * seqlen * head_size,
                 output_padded + n * seqlen_padded * head_size,
                 seqlen * head_size * sizeof(uint16_t));
    }
  } else {
    epx.MemCpy(output, output_padded,
               seqlen * num_heads * head_size * sizeof(uint16_t));
  }
}

/// @brief built in rope
/// @param output_data
/// @param input_data
/// @param B
/// @param N
/// @param S
/// @param H
/// @param context
void AMDGQOKernel::RoPE(float* output_data, float* input_data,
                        int64_t* pos_ids_data, const OrtValue* cos_cache,
                        const OrtValue* sin_cache, int B, int N, int S, int H,
                        OrtKernelContext* context, int iRewindPos) {
  int tensor_size = B * N * S * H;
  std::vector<int64_t> tensor_shape{B, N, S, H};
  std::vector<int64_t> pos_ids_shape{B};
  Ort::MemoryInfo info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
    info, input_data, tensor_size, tensor_shape.data(), tensor_shape.size());
  Ort::Value pos_ids = Ort::Value::CreateTensor<int64_t>(
    info, pos_ids_data, iRewindPos ? S : B, pos_ids_shape.data(),
    pos_ids_shape.size());
  Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
    info, output_data, tensor_size, tensor_shape.data(), tensor_shape.size());
  const OrtValue* inputs[4] = {input_tensor, pos_ids, cos_cache, sin_cache};
  // MY_LOG(2) << "RoPE input init done." << std::endl;
  OrtValue* outputs[1] = {output_tensor};
  try {
    if (N == num_heads_) {
      // MY_LOG(2) << "Invoke rope_built_in_q." << std::endl;
      rope_built_in_q.Invoke(context, inputs, 4, outputs, 1);
    } else {
      // MY_LOG(2) << "Invoke rope_built_in_k." << std::endl;
      rope_built_in_k.Invoke(context, inputs, 4, outputs, 1);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
  }

  // MY_LOG(2) << "RoPE done." << std::endl;
}

/// @brief  pad k/v from [B, N_kv, S, H] to [B, N_q, S, H]
/// @param dst padded k/v
/// @param src k/v to pad
void pad_group_kv(ryzenai::ExecutionProviderExtensions& epx, uint16_t* dst,
                  uint16_t* src, int q_num_head, int kv_num_head, int seq_len,
                  int head_size) {
  int copy_size = seq_len * head_size;
  int num_group = q_num_head / kv_num_head;
  for (int n = 0; n < kv_num_head; n++) {
    for (int g = 0; g < num_group; g++) {
      epx.MemCpy(dst + (n * num_group + g) * copy_size, src + n * copy_size,
                 copy_size * sizeof(uint16_t));
    }
  }
}

void pad_group_kv_BSNH(ryzenai::ExecutionProviderExtensions& epx, uint16_t* dst,
                       uint16_t* src, int q_num_head, int kv_num_head,
                       int seq_len, int head_size) {
  int copy_size = head_size;
  int num_group = q_num_head / kv_num_head;
  for (int s = 0; s < seq_len; s++) {
    for (int n = 0; n < kv_num_head; n++) {
      for (int g = 0; g < num_group; g++) {
        epx.MemCpy(
          dst + s * q_num_head * head_size + (n * num_group + g) * copy_size,
          src + s * kv_num_head * head_size + n * copy_size,
          copy_size * sizeof(uint16_t));
      }
    }
  }
}
void try_pad_qkv(ryzenai::ExecutionProviderExtensions& epx, uint16_t* dst,
                 uint16_t* src, int64_t N, int64_t S, int64_t S_pad,
                 int64_t H) {
  if (S != S_pad) {
    std::memset(dst, 0, N * S_pad * H * sizeof(uint16_t));
    for (int64_t n = 0; n < N; n++) {
      epx.MemCpy(dst + n * S_pad * H, src + n * S * H,
                 S * H * sizeof(uint16_t));
    }
  } else {
    epx.MemCpy(dst, src, N * S * H * sizeof(uint16_t));
  }
}
void AMDGQOKernel::set_params() {
  std::map<std::string, std::any> attr = {{"skip_create_input_a", 1},
                                          {"skip_create_input_b", 1},
                                          {"skip_create_output", 1}};
  std::vector<size_t> a_shape_1 = {(size_t)num_heads_, maxSeqLength(),
                                   (size_t)head_size_};
  std::vector<size_t> w_shape_1 = {(size_t)kv_num_heads_, (size_t)head_size_,
                                   maxSeqLength()};
  bmm1_->set_params("BMM", a_shape_1, w_shape_1, attr);
  std::vector<size_t> a_shape_2 = {(size_t)num_heads_, maxSeqLength(),
                                   maxSeqLength()};
  std::vector<size_t> w_shape_2 = {(size_t)kv_num_heads_, maxSeqLength(),
                                   (size_t)head_size_};

  bmm2_->set_params("BMM", a_shape_2, w_shape_2, attr);
}

void AMDGQOKernel::initializeKernels() {
  if (use_aie_rope_) {
    if (!rope_) {
      std::string transpose_type = "input";
      auto rope_attr = getCommonAttrs();
      rope_attr["transpose"] = transpose_type;
      if (rotary_interleaved_) {
        std::string modelname = "CHATGLM";
        rope_attr["model_name"] = modelname;
      }
      rope_attr["head_dim"] = static_cast<int>(head_size_);

      rope_ = std::make_unique<ryzenai::mha_rope<uint16_t, uint16_t, uint16_t>>(
        "bfloat16", true, rope_attr);
    }
  }
  if (!bmm1_) {
    auto attr = getCommonAttrs();
    attr["head_dim"] = static_cast<int>(head_size_);

    auto attr_softmax = getCommonAttrs();
    attr_softmax.insert({{"skip_create_input", 1},
                         {"skip_create_output", 1},
                         {"headsize", static_cast<int>(head_size_)}});

    bmm1_ = std::make_unique<ryzenai::bmm<uint16_t, uint16_t, uint16_t>>(
      "bfloat16", "bfloat16", "bfloat16", true, true, attr);
    bmm2_ = std::make_unique<ryzenai::bmm<uint16_t, uint16_t, uint16_t>>(
      "bfloat16", "bfloat16", "bfloat16", true, false, attr);
    softmax_ =
      std::make_unique<ryzenai::masked_softmax<uint16_t, uint16_t, uint16_t>>(
        "bfloat16", true, attr_softmax);

    set_params();
    bmm1_->debug(false);
    bmm2_->debug(false);
    softmax_->debug(false);

    bmm1_inputs = bmm1_->get_inputs();
    bmm1_outputs = bmm1_->get_outputs();
    // std::cout<<"+++++==== bmm1_inputs.size == "<<bmm1_inputs.size() <<" &&
    // bmm1_outputs.size == "<<bmm1_outputs.size()<<std::endl;

    // clang-format off
    /*
    skip creating input BO for first input of bmm2 and reuse output BO of bmm1
    this works due to softmax being able to operate in place otherwise output of
    softmax would need to go to bmm2_in[0]
    bmm1_in[0] ---> bmm1 -> bmm1_out[0] -> softmax -> bmm1_out[0] --> bmm2 -> bmm2_out[0]
    bmm1_in[1] --/          mask -------/             bmm2_in[1]----/
    */
    // clang-format on
    bmm2_inputs = bmm2_->get_inputs();
    bmm2_inputs[0] = bmm1_outputs[0];

    bmm2_outputs = bmm2_->get_outputs();
    softmax_mask = softmax_->get_inputs()[1];
    seq_len_ = 0;
  }
}

void AMDGQOKernel::LazyInit_matmul_nbits(std::vector<int8_t> b,
                                         std::vector<int8_t> zeros,
                                         std::vector<float> scales,
                                         std::vector<float> bias) {
  if (!gemm_) {
    auto mm_attrs = getCommonAttrs();
    gemm_ = std::make_unique<
      ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>(
      "bfloat16", "int4", "bfloat16", true, mm_attrs);
  }

  std::vector<size_t> b_shape_dd = {static_cast<size_t>(k_k),
                                    static_cast<size_t>(k_n)};

  Tensor weight_tensor = {b.data(), b_shape_dd, "int4"};
  Tensor bias_tensor = {bias.data(), {(size_t)k_block_size, 0}, "float"};
  Tensor scales_tensor = {scales.data(), {(size_t)k_block_size, 0}, "float"};
  Tensor zeros_tensor = {zeros.data(), b_shape_dd, "int4"};
  std::vector<Tensor> constant_tensors = {weight_tensor, bias_tensor,
                                          scales_tensor, zeros_tensor};
  std::map<std::string, std::any> attrs;
  attrs["default_shape"] = 1;
  attrs["op_version"] = mladfVersion();
  attrs["group_size"] = static_cast<int>(k_block_size);
  attrs["max_m"] = maxSeqLength();
  attrs["skip_create_input"] = 1;
  attrs["skip_create_output"] = 1;
  gemm_->initialize_const_params(constant_tensors, attrs);
}

void AMDGQOKernel::LazyInit_matmul_nbits(const uint8_t* preformat_consts,
                                         size_t size, bool use_shared_buffer) {
  if (instances__ == 0) {
    auto mm_attrs = getCommonAttrs();
    gemm_ = std::make_unique<
      ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>(
      "bfloat16", "int4", "bfloat16", true, mm_attrs);
  }

  std::vector<size_t> consts_shape_dd = {size};

  Tensor packed_const_tensor = {(uint8_t*)preformat_consts, consts_shape_dd,
                                "uint8"};
  Tensor weight_tensor = {
    nullptr, {static_cast<size_t>(k_k), static_cast<size_t>(k_n)}, "int4"};
  std::vector<Tensor> constant_tensors = {weight_tensor, packed_const_tensor};
  std::map<std::string, std::any> attrs;
  attrs["default_shape"] = 1;
  attrs["op_version"] = mladfVersion();
  attrs["group_size"] = static_cast<int>(k_block_size);
  attrs["max_m"] = maxSeqLength();
  attrs["num_preformat_tensors"] = 1;
  attrs["tensor_size"] = use_shared_buffer ? static_cast<int>(size) : 0;
  attrs["use_host_buffer"] = 1;
  attrs["skip_create_input"] = 1;
  attrs["skip_create_output"] = 1;
  gemm_->initialize_const_params(constant_tensors, attrs);
}

AMDGQOKernel::AMDGQOKernel(
  const OrtKernelInfo* k_info, const OrtApi& api,
  const std::unordered_map<std::string, std::string>& session_configs)
  : JitNode(this, session_configs), NpuOp(k_info) {
#ifdef NPU_GQO_PROFILE_EN
  measurements_.resize(EventID::MAX_EVENTS);
  const Clock::time_point config_start = Clock::now();
#endif
  api_ = &api;
  // Get constant info for the node
  Ort::ConstKernelInfo info{k_info};

  auto header = initializeNpuOp(op_type_, session_configs);

  // Get attrs
  auto do_rotary = info.GetAttribute<int64_t>("do_rotary");
  kv_num_heads_ = info.GetAttribute<int64_t>("kv_num_heads");
  num_heads_ = info.GetAttribute<int64_t>("num_heads");
  rotary_interleaved_ = info.GetAttribute<int64_t>("rotary_interleaved");
  scale_ = info.GetAttribute<float>("scale");
  float softcap;
  try {
    softcap = info.GetAttribute<float>("softcap");
  } catch (const Ort::Exception&) {
    softcap = 0.0;
  }
  int64_t rotary_embedding_dim;
  try {
    rotary_embedding_dim = info.GetAttribute<int64_t>("rotary_embedding_dim");
  } catch (const Ort::Exception&) {
    rotary_embedding_dim = 0;
  }
  try {
    head_size_ = info.GetAttribute<int64_t>("head_size");
  } catch (const Ort::Exception&) {
    head_size_ = 0;
  }
  setMladfVersion(info);

  try {
    input_cast_indices_ = info.GetAttributes<int64_t>("hybrid_llm_cast_input");
  } catch (const Ort::Exception&) {
    input_cast_indices_ = {0};
  }

  try {
    output_cast_indices_ =
      info.GetAttributes<int64_t>("hybrid_llm_cast_output");
  } catch (const Ort::Exception&) {
    output_cast_indices_ = {0, 1, 2};
  }

  mha_aie_kernel_info_.set_support_len(mladfVersion());
  //  Get inputs attrs
  setUseAieRope(session_configs);
  int is_cos_const = 0;
  const_cos_ = info.GetTensorConstantInput(5, &is_cos_const);
  int is_sin_const = 0;
  const_sin_ = info.GetTensorConstantInput(6, &is_sin_const);
  // MY_LOG(2) << "is_cos_const: " << is_cos_const << std::endl;
  // MY_LOG(2) << "is_sin_const: " << is_sin_const << std::endl;
  /// check if cos/sin cache is const tensor
  if (is_cos_const == 0 || is_sin_const == 0) {
    is_const_cache = false;
  }
  /// if cos/sin cache is const tensor, then set rotary_embedding_dim to
  /// cos_shape[1] * 2, we need to pass this param to ort RoPE kernel.
  /// if not, set it to defalut value 0.
  if (is_const_cache) {
    auto cos_shape = const_cos_.GetTensorTypeAndShapeInfo().GetShape();
    auto inferred_rotary_embedding_dim = cos_shape[1] * 2;
    if (rotary_embedding_dim != 0 &&
        rotary_embedding_dim != inferred_rotary_embedding_dim) {
      throw std::invalid_argument(
        "Inconsistent value for rotary_embedding_dim");
    }
    if (rotary_embedding_dim == 0) {
      rotary_embedding_dim = inferred_rotary_embedding_dim;
    }
  }

  // AIE rope requires head_size == rotary_embedding_dim
  if (head_size_ != rotary_embedding_dim) {
    use_aie_rope_ = false;
  }

  setUseAieRope(session_configs);

  initializeSharedBuffers(bo_data_);

  // onnx built in transpose op
  // MY_LOG(2) << "initialization for onnx transpose builtin op..." <<
  // std::endl;

  // Create fp16 to bf16 cast
  {
    auto from = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    auto to = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    constexpr size_t type_constraint_count = 1;
    std::array<const char*, type_constraint_count> type_constraint_names = {
      "T1"};
    std::array<ONNXTensorElementDataType, type_constraint_count>
      type_constraint_values = {from};
    std::vector<Ort::OpAttr> attrs1;
    attrs1.reserve(1);
    attrs1.emplace_back("to", &to, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
    cpu_cast_fp16_to_bf16_op_ =
      Ort::Op::Create(info, "Cast", "", 21, type_constraint_names.data(),
                      type_constraint_values.data(), type_constraint_count,
                      attrs1.data(), attrs1.size(), 1, 1);
  }

  // Create fp16 to fp32 cast
  {
    auto from = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    auto to = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    constexpr size_t type_constraint_count = 1;
    std::array<const char*, type_constraint_count> type_constraint_names = {
      "T1"};
    std::array<ONNXTensorElementDataType, type_constraint_count>
      type_constraint_values = {from};
    std::vector<Ort::OpAttr> attrs1;
    attrs1.reserve(1);
    attrs1.emplace_back("to", &to, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
    cpu_cast_fp16_to_fp32_op_ =
      Ort::Op::Create(info, "Cast", "", 21, type_constraint_names.data(),
                      type_constraint_values.data(), type_constraint_count,
                      attrs1.data(), attrs1.size(), 1, 1);
  }
  // Create bf16 to fp16 cast
  {
    auto from = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    auto to = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    constexpr size_t type_constraint_count = 1;
    std::array<const char*, type_constraint_count> type_constraint_names = {
      "T1"};
    std::array<ONNXTensorElementDataType, type_constraint_count>
      type_constraint_values = {from};
    std::vector<Ort::OpAttr> attrs2;
    attrs2.reserve(1);
    attrs2.emplace_back("to", &to, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
    cpu_cast_bf16_to_fp16_op_ =
      Ort::Op::Create(info, "Cast", "", 21, type_constraint_names.data(),
                      type_constraint_values.data(), type_constraint_count,
                      attrs2.data(), attrs2.size(), 1, 1);
  }

  // Create bf16 to fp32 cast
  {
    auto from = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    auto to = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    constexpr size_t type_constraint_count = 1;
    std::array<const char*, type_constraint_count> type_constraint_names = {
      "T1"};
    std::array<ONNXTensorElementDataType, type_constraint_count>
      type_constraint_values = {from};
    std::vector<Ort::OpAttr> attrs2;
    attrs2.reserve(1);
    attrs2.emplace_back("to", &to, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
    cpu_cast_bf16_to_fp32_op_ =
      Ort::Op::Create(info, "Cast", "", 21, type_constraint_names.data(),
                      type_constraint_values.data(), type_constraint_count,
                      attrs2.data(), attrs2.size(), 1, 1);
  }

  const char* transpose_type_constraint_names[1] = {"T"};
  ONNXTensorElementDataType transpose_type_constraint_values[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16};
  std::vector<int64_t> perm_vec{0, 2, 1, 3};
  auto perm = Ort::OpAttr("perm", perm_vec.data(), perm_vec.size(),
                          OrtOpAttrType::ORT_OP_ATTR_INTS);
  Ort::OpAttr transpose_attrs[1] = {std::move(perm)};
  transpose0213_built_in = Ort::Op::Create(
    info.Copy(), "Transpose", "ai.onnx", 21, transpose_type_constraint_names,
    transpose_type_constraint_values, 1, transpose_attrs, 1, 1,
    1);  // 1 attributes, 1 input, 1 output
  // MY_LOG(2) << "initialization for onnx transpose builtin op done..."
  //           << std::endl;

  /// ort built in RotaryEmbedding kernel
  // MY_LOG(2) << "initialization for onnx rope builtin op..." << std::endl;
  const char* rope_type_constraint_names[2] = {"T", "M"};
  ONNXTensorElementDataType rope_type_constraint_values[2] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64};
  // scale
  auto val_scale_rope_q = scale_;
  auto attr_scale_rope_q = Ort::OpAttr("scale", &val_scale_rope_q, 1,
                                       OrtOpAttrType::ORT_OP_ATTR_FLOAT);
  // interleaved
  int64_t val_interleaved_q = rotary_interleaved_;
  auto attr_interleaved_q = Ort::OpAttr("interleaved", &val_interleaved_q, 1,
                                        OrtOpAttrType::ORT_OP_ATTR_INT);

  // num_heads for q
  int64_t val_num_heads_q = num_heads_;
  auto attr_num_heads_q = Ort::OpAttr("num_heads", &val_num_heads_q, 1,
                                      OrtOpAttrType::ORT_OP_ATTR_INT);
  int64_t val_rotary_embedding_dim_q = rotary_embedding_dim;
  auto attr_rotary_embedding_dim_q =
    Ort::OpAttr("rotary_embedding_dim", &val_rotary_embedding_dim_q, 1,
                OrtOpAttrType::ORT_OP_ATTR_INT);
  Ort::OpAttr rope_attrs_q[4] = {
    std::move(attr_scale_rope_q), std::move(attr_interleaved_q),
    std::move(attr_num_heads_q), std::move(attr_rotary_embedding_dim_q)};
  rope_built_in_q =
    Ort::Op::Create(info.Copy(), "RotaryEmbedding", "com.microsoft", 1,
                    rope_type_constraint_names, rope_type_constraint_values, 2,
                    rope_attrs_q, 4, 4,
                    1);  // 4 attributes, 4 inputs, 1 outputs
  // scale
  int64_t val_scale_rope_k = scale_;
  auto attr_scale_rope_k = Ort::OpAttr("scale", &val_scale_rope_k, 1,
                                       OrtOpAttrType::ORT_OP_ATTR_FLOAT);
  // interleaved
  int64_t val_interleaved_k = rotary_interleaved_;
  auto attr_interleaved_k = Ort::OpAttr("interleaved", &val_interleaved_k, 1,
                                        OrtOpAttrType::ORT_OP_ATTR_INT);
  // num_heads for k
  int64_t val_num_heads_k = kv_num_heads_;
  auto attr_num_heads_k = Ort::OpAttr("num_heads", &val_num_heads_k, 1,
                                      OrtOpAttrType::ORT_OP_ATTR_INT);
  int64_t val_rotary_embedding_dim_k = rotary_embedding_dim;
  auto attr_rotary_embedding_dim_k =
    Ort::OpAttr("rotary_embedding_dim", &val_rotary_embedding_dim_k, 1,
                OrtOpAttrType::ORT_OP_ATTR_INT);
  Ort::OpAttr rope_attrs_k[4] = {
    std::move(attr_scale_rope_k), std::move(attr_interleaved_k),
    std::move(attr_num_heads_k), std::move(attr_rotary_embedding_dim_k)};
  rope_built_in_k =
    Ort::Op::Create(info.Copy(), "RotaryEmbedding", "com.microsoft", 1,
                    rope_type_constraint_names, rope_type_constraint_values, 2,
                    rope_attrs_k, 4, 4,
                    1);  // 4 attributes, 4 inputs, 1 outputs
  // MY_LOG(2) << "initialization for onnx rope builtin op done..." <<
  // std::endl;

  // onnx built in gqo op
  // MY_LOG(2) << "initialization for onnx gqo builtin op..." << std::endl;

  const char* gqo_type_constraint_names[1] = {"T"};
  ONNXTensorElementDataType gqo_type_constraint_values[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  int64_t val_kv_num_heads = kv_num_heads_;
  int64_t val_num_heads = num_heads_;
  int64_t val_rotary_interleaved = rotary_interleaved_;
  float val_scale = scale_;
  auto attr_do_rotary =
    Ort::OpAttr("do_rotary", &do_rotary, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
  auto attr_kv_num_heads = Ort::OpAttr("kv_num_heads", &val_kv_num_heads, 1,
                                       OrtOpAttrType::ORT_OP_ATTR_INT);
  auto attr_num_heads =
    Ort::OpAttr("num_heads", &val_num_heads, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
  auto attr_rotary_interleave =
    Ort::OpAttr("rotary_interleaved", &val_rotary_interleaved, 1,
                OrtOpAttrType::ORT_OP_ATTR_INT);
  auto attr_scale =
    Ort::OpAttr("scale", &val_scale, 1, OrtOpAttrType::ORT_OP_ATTR_FLOAT);

  auto attr_softcap =
    Ort::OpAttr("softcap", &softcap, 1, OrtOpAttrType::ORT_OP_ATTR_FLOAT);
  Ort::OpAttr gqo_attrs[6] = {
    std::move(attr_do_rotary), std::move(attr_kv_num_heads),
    std::move(attr_num_heads), std::move(attr_rotary_interleave),
    std::move(attr_scale),     std::move(attr_softcap)};
  gqo_built_in =
    Ort::Op::Create(info.Copy(), "GroupQueryAttention", "com.microsoft", 1,
                    gqo_type_constraint_names, gqo_type_constraint_values, 1,
                    gqo_attrs, 6, 9, 3);  // 6 attributes, 9 inputs, 3 output
  // MY_LOG(2) << "initialization for onnx gqo builtin op done..." <<
  // std::endl;

  // aie mha op from DD
  // MY_LOG(2) << "initialization for mha aie custom-op..." << std::endl;

  if (head_size_ == 0) {
    head_size_ =
      info.GetInputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape().back();
  }

  initializeKernels();

  manageDynamicDpmState();

  // initialize the atten_provider
  atten_mask_provider_ =
    std::make_unique<AttenMaskProvider>(&mha_aie_kernel_info_);
  if (use_aie_rope_ && is_const_cache) {
    // MY_LOG(2) << "Getting cos/sin cache as constant input.\n";
    get_rope_cache(const_cos_, const_sin_);
  }

  // MY_LOG(2) << "initialization for mha aie custom-op done." << std::endl;
  // MY_LOG(2) << "initialization for ROPE aie kernel begin." << std::endl;
  //  Get weights
  int is_constant = 0;
  const_cos_ = info.GetTensorConstantInput(5, &is_constant);  // 4096x64
  const auto* wts_cos = const_cos_.GetTensorData<Ort::Float16_t>();
  auto cos_shape = const_cos_.GetTensorTypeAndShapeInfo().GetShape();
  int shape_cs_0 = cos_shape[0];
  int shape_cs_1 = cos_shape[1];

  is_constant = 0;
  const_sin_ = info.GetTensorConstantInput(6, &is_constant);
  const auto* wts_sin = const_sin_.GetTensorData<Ort::Float16_t>();  // 4096x64

  size_t cos_cache_elm = std::accumulate(cos_shape.begin(), cos_shape.end(),
                                         (size_t)1, std::multiplies<int64_t>());

  // no need to init rope wts here

  /* if (use_aie_rope_) {
    cos_cache_fp32_.reserve(cos_cache_elm);
    for (int i = 0; i < cos_cache_elm; i++) {
      cos_cache_fp32_.push_back(wts_cos[i].ToFloat());
    }
    sin_cache_fp32_.reserve(cos_cache_elm);
    for (int i = 0; i < cos_cache_elm; i++) {
      sin_cache_fp32_.push_back(wts_sin[i].ToFloat());
    }
  } */

  max_seq_length = shape_cs_0;
  cs_1 = shape_cs_1;

  // MY_LOG(2) << "initialization for ROPE aie kernel done." << std::endl;
  // MY_LOG(2) << "initialization for mat mul nbits custom-op..." <<
  // std::endl;
  //  Extracting the attributes for MatMul Nbits
  k_n = info.GetAttribute<int64_t>("o_proj_N");
  k_k = info.GetAttribute<int64_t>("o_proj_K");
  k_bits = info.GetAttribute<int64_t>("o_proj_bits");
  k_block_size = info.GetAttribute<int64_t>("o_proj_block_size");

  const bool packed_consts = (11 == info.GetInputCount());
  // const bool packed_consts = false;
  n_sizes_.push_back({static_cast<int>(k_k), static_cast<int>(k_n)});
  grp_sizes_.push_back(k_block_size);

  if (!packed_consts) {
    // Get weights
    is_constant = 0;
    m_weights = info.GetTensorConstantInput(7, &is_constant);
    if (is_constant) {
      const uint8_t* value = m_weights.GetTensorData<uint8_t>();
      std::stringstream message;
      message << "- Node: " << name() << " Weights[0] = " << int(value[0]);
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO, message.str().c_str());
    }

    // Get scales
    is_constant = 0;
    m_scales = info.GetTensorConstantInput(8, &is_constant);
    if (is_constant) {
      const auto* value = m_scales.GetTensorData<Ort::Float16_t>();
      std::stringstream message;
      // message << "- Node: " << name()
      //         << " Scales[0] = " << std::to_string(value[0]) << "\n";
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO, message.str().c_str());
    }

    // Get zero-points
    is_constant = 0;
    m_zeros = info.GetTensorConstantInput(9, &is_constant);
    if (is_constant) {
      m_asymmetric = true;
      const uint8_t* value = m_zeros.GetTensorData<uint8_t>();
      std::stringstream message;
      message << "- Node: " << name()
              << " Zero-points[0] = " << std::to_string(value[0]) << "\n";
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO, message.str().c_str());
    } else {
      m_asymmetric = false;
      ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_INFO, "No zero-point");
    }

    m_biased = false;
    std::vector<float> scales(k_k * k_n / k_block_size);
    std::vector<int8_t> b(k_k * k_n, 0);
    size_t kblks = k_k / k_block_size;
    // fill this with zeros for Symmetric quantization
    size_t zp_shape = (k_n * std::floor((float)((kblks + 1) * k_bits) / 8.0f));
    // std::vector<int8_t> zeros(k_k * k_n / k_block_size, 0);
    std::vector<int8_t> zeros(zp_shape * 2, 0);

    // Original weights are in NxK/2 packed as uint8
    // Convert to KXN uint8
    // mladf version 2 only support uint input, so no need to correct data to
    // int
    uint8_t wts_type_off = (mladfVersion() == "v2") ? 0 : 8;
    const uint8_t* wts = m_weights.GetTensorData<uint8_t>();
    for (int64_t i = 0; i < k_k; i += 2) {
      for (int64_t j = 0; j < k_n; j++) {
        auto srcv = wts[j * k_k / 2 + i / 2];
        auto src0 = (srcv & 0xf) - wts_type_off;
        auto src1 = ((srcv & 0xf0) >> 4) - wts_type_off;
        b[i * k_n + j] = static_cast<int8_t>(src0);
        b[(i + 1) * k_n + j] = static_cast<int8_t>(src1);
      }
    }

    // Original Scales are in Nx(K/BlockSize) shape
    // Convert to (K/BLOCK_SIZE)xN shape
    const auto* scl = m_scales.GetTensorData<Ort::Float16_t>();
    for (int i = 0; i < k_n; i++) {
      for (int j = 0; j < kblks; j++) {
        scales[j * k_n + i] = scl[i * kblks + j].ToFloat();
      }
    }

    // fill this with zeros for Symmetric quantization
    if (m_asymmetric) {
      const uint8_t* zero_pt = m_zeros.GetTensorData<uint8_t>();
      int kblks_pad = 2 * zp_shape / k_n;
      for (int i = 0; i < k_n; i++) {
        for (int j = 0; j < kblks_pad; j = j + 2) {
          // auto zpv = zero_pt[(i * (kblks / 2)) + (j / 2)];
          auto zpv = zero_pt[(i * kblks_pad) / 2 + j / 2];
          zeros[j * k_n + i] = (zpv & 0xf) - wts_type_off;
          zeros[(j + 1) * k_n + i] = ((zpv & 0xf0) >> 4) - wts_type_off;
        }
      }
    }

    // fill this with zeros for MatMul without bias
    std::vector<float> bias(k_n, 0);  // fill with zeros
    if (m_biased) {
      const float* m_bias_ptr = m_bias.GetTensorData<float>();
      MemCpy(bias.data(), m_bias_ptr, sizeof(float) * k_n);
    }

    LazyInit_matmul_nbits(b, zeros, scales, bias);
  } else {
    int is_constant = 0;
    m_packed_consts = info.GetTensorConstantInput(10, &is_constant);

    if (is_constant) {
      if (m_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount() > 1) {
        const uint8_t* value = m_packed_consts.GetTensorData<uint8_t>();
        LazyInit_matmul_nbits(
          value, m_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount());
      } else {
        if (!useExternalData()) {
          throw std::invalid_argument(
            "No external_data_file specified in session config");
        }

        if (!gemm_) {
          auto mm_attrs = getCommonAttrs();

          // Create operator instance
          gemm_ = std::make_unique<
            ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>(
            "bfloat16", "int4", "bfloat16", true, mm_attrs);
        }

        jit_tensor_info_ = getExternalTensorInfo(header, name(), -1);
        jit_max_bo_size_ = proto::getNpuMaxSize(header, op_type_);
        loadFirstData();
      }
    }
    get_buffer_size(
      getNPUKernelGranularity(getInitPromptSize(session_configs)));
    inter_buffer_update();
  }

  initializeLora();
  cnt = instances__++;
  // MY_LOG(2) << "initialization for matmul nbits custom-op Done..." <<
  // std::endl;
#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point config_end = Clock::now();
  const Duration config_duration = config_end - config_start;
  measurements_.at(EventID::CONFIG_ID) += config_duration;
#endif
}

void AMDGQOKernel::initializeLora() {
  if (lora_.isEnabled()) {
    lora_buffers_.addBo(k_k, k_n, gemm_.get(), allocator_);
  }
}

void AMDGQOKernel::loadLoraData(const proto::Header& header) {
  ExternalTensorInfo jit_tensor_info =
    getExternalTensorInfo(header, name(), -1);
  if (jit_tensor_info.size > 0) {
    loadBin(lora_buffers_.data(0), lora_.data().string(), jit_tensor_info.size,
            jit_tensor_info.offset);
  } else {
    // Need to clean up the previous lora buffers even if no new lora data is
    // loaded
    lora_buffers_.zeroesAllData();
  }
  lora_buffers_.sync();
}

void AMDGQOKernel::readDataImpl(int idx) {
  updateJitBuffer(dynamicJitFactor(), bo_data_[idx], jit_tensor_info_.size,
                  jit_max_bo_size_);
  loadBin(bo_data_[idx].Data(), externalData().string(), jit_tensor_info_.size,
          jit_tensor_info_.offset);
}

void AMDGQOKernel::loadDataImpl(int idx) {
  auto value = (uint8_t*)bo_data_[idx].Data();

  // if we're reading everything, we don't need to use a shared buffer
  const bool use_shared_buffer = isJitEnabled();

  LazyInit_matmul_nbits(value, bo_data_[idx].Size(), use_shared_buffer);
}

AMDGQOKernel::~AMDGQOKernel() {
  if (trig_max_len)
#ifdef _WIN32
    _aligned_free(trig_max_len);
#else
    free(trig_max_len);
  gemm_.reset();
  ryzenai::dynamic_dispatch::xrt_context::destroy_ctx_map();

#endif

#ifdef NPU_GQO_PROFILE_EN
  std::ostringstream os;

  int event_id = 0;

  for (const auto& measurement : measurements_) {
    os << name() << ",NPUGQO," << event_id << ","
       << MillisecondsFp{measurement}.count() << "\n";
    event_id++;
  }

  std::cout << os.str() << std::flush;
#endif

  instances__--;
  if (instances__ == 0) {
    for (auto i = 0; i < readAhead(); ++i) {
      bo_data_[i] = {};
      inter_buffer_release();
    }
    AMDGQOKernel::cos_sin_cache__ = {};
  }
}

uint16_t* AMDGQOKernel::rope_aie_execute(const uint16_t* input, const int N,
                                         const int S, const int H,
                                         const int pad_S, bool b_isK,
                                         int iRewindPos) {
  std::vector<size_t> in_shape{(size_t)N, (size_t)pad_S, (size_t)H};
  rope_->set_params("rope", in_shape);
  rope_inbos_ = rope_->get_inputs();
  rope_outbos_ = rope_->get_outputs();
  // uint16_t* rope_out = rope_outbos_[0].map<uint16_t*>();
  uint16_t* a_bo_map = rope_inbos_[0].map<uint16_t*>();
  MemCpy((void*)a_bo_map, (void*)input, N * S * H * sizeof(uint16_t));
  RecordDuration(Metric::XRTBOSync,
                 [&]() { rope_inbos_[0].sync(XCL_BO_SYNC_BO_TO_DEVICE); });

  uint16_t* b_bo_map = rope_inbos_[1].map<uint16_t*>();
  auto trig_max_len_offset = max_seq_length * cs_1 * ROPE_WTS_EXPAND_FACTOR;

  int b_rewindpos = iRewindPos * cs_1 * ROPE_WTS_EXPAND_FACTOR;
  if (S == pad_S) {
    auto b_bo_map_offset = S * cs_1 * ROPE_WTS_EXPAND_FACTOR;
    MemCpy((void*)b_bo_map,
           (void*)(reinterpret_cast<uint16_t*>(cos_sin_cache__.Data()) +
                   b_rewindpos),
           b_bo_map_offset * sizeof(uint16_t));
    MemCpy((void*)(b_bo_map + b_bo_map_offset),
           (void*)(reinterpret_cast<uint16_t*>(cos_sin_cache__.Data()) +
                   b_rewindpos + trig_max_len_offset),
           b_bo_map_offset * sizeof(uint16_t));
  } else {
    auto b_bo_size = S * cs_1 * ROPE_WTS_EXPAND_FACTOR;
    auto b_bo_map_offset = pad_S * cs_1 * ROPE_WTS_EXPAND_FACTOR;
    MemCpy((void*)b_bo_map,
           (void*)(reinterpret_cast<uint16_t*>(cos_sin_cache__.Data()) +
                   b_rewindpos),
           b_bo_size * sizeof(uint16_t));
    MemCpy((void*)(b_bo_map + b_bo_map_offset),
           (void*)(reinterpret_cast<uint16_t*>(cos_sin_cache__.Data()) +
                   b_rewindpos + trig_max_len_offset),
           b_bo_size * sizeof(uint16_t));
  }
  RecordDuration(Metric::XRTBOSync,
                 [&]() { rope_inbos_[1].sync(XCL_BO_SYNC_BO_TO_DEVICE); });

  if (b_isK) {
    rope_outbos_[0] = bmm1_inputs[1];
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        rope_->execute(rope_inbos_, rope_outbos_, !continueOnException());
      });
    });
    RecordDuration(Metric::XRTBOSync,
                   [&]() { rope_outbos_[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE); });
  } else {  // this is Q
    rope_outbos_[0] = bmm1_inputs[0];
    conditionalTry(
      [&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          rope_->execute(rope_inbos_, rope_outbos_, true);
        });
      },  // false->true! Q need sync now because it need re_pad!
      continueOnException(), name());
    if (iRewindPos) {
      RecordDuration(Metric::XRTBOSync, [&]() {
        rope_outbos_[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      });
    }
  }
  uint16_t* rope_out = rope_outbos_[0].map<uint16_t*>();

  return rope_out;
}

void execute_bmm1_npu(ryzenai::bmm<uint16_t, uint16_t, uint16_t>* bmm,
                      ryzenai::ExecutionProviderExtensions& epx,
                      std::vector<xrt::bo>& bmm1_inputs,
                      std::vector<xrt::bo>& bmm1_outputs, uint16_t* xCasted,
                      size_t x_elements, uint16_t* yCasted, size_t y_elements,
                      bool wait, bool continue_on_exception,
                      const std::string& name, bool use_aie_rope,
                      int iRewindPos) {
  // Get XRT Buffers
  if (!use_aie_rope || iRewindPos) {
    uint16_t* a_bo_map = bmm1_inputs[0].map<uint16_t*>();  // Q
    epx.MemCpy((void*)a_bo_map, (void*)xCasted, x_elements * sizeof(uint16_t));
    uint16_t* b_bo_map = bmm1_inputs[1].map<uint16_t*>();
    epx.MemCpy((void*)b_bo_map, (void*)yCasted, y_elements * sizeof(uint16_t));

    // Sync data
    epx.RecordDuration(Metric::XRTBOSync, [&]() {
      bmm1_inputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      bmm1_inputs[1].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });
    // bmm1_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }

  // Execute QKT MatMul
  conditionalTry(
    [&]() {
      epx.RecordDuration(Metric::KernelExecution, [&]() {
        bmm->execute(bmm1_inputs, bmm1_outputs, wait);
      });
    },
    continue_on_exception, name);
}

/**
 * This is a CPU implementation of BMM1, copied from
 * tests/cpp/include/bmm_helpers.hpp in DynamicDispatch.
 */
template <typename Tx, typename Tw, typename Ty>
void cpu_bmmb1(Tx X, Tw W, Ty Y, bool trans) {
  for (int r = 0; r < Y.num_rows; ++r) {
    for (int c = 0; c < Y.num_cols; ++c) {
      float acc = 0.0;
      for (int k = 0; k < X.num_cols; ++k) {
        float fx = bfloat16_to_float_single_1(X.at(r, k));
        float fw = 0.0;
        if (trans) {
          fw = bfloat16_to_float_single_1(W.at(c, k));
        } else {
          fw = bfloat16_to_float_single_1(W.at(k, c));
        }
        acc += fx * fw;
      }
      Y.at(r, c) = float_to_bfloat16(acc);
    }
  }
}

void execute_bmm1_cpu(uint16_t* x, uint16_t* y, uint16_t* out, int b0, int b1,
                      int m, int k, int n) {
  using matmul_matrix::RowMajorMatrix;
  for (int i = 0; i < b0; i++) {
    RowMajorMatrix<uint16_t> XX(m, k, x + i * m * k);
    int dv = b0 / b1;
    RowMajorMatrix<uint16_t> WW(n, k, y + (i / dv) * k * n);
    RowMajorMatrix<uint16_t> cpu_YY(m, n, out + i * m * n);
    cpu_bmmb1<RowMajorMatrix<uint16_t>, RowMajorMatrix<uint16_t>,
              RowMajorMatrix<uint16_t>>(XX, WW, cpu_YY, true);
  }
}

void execute_bmm1(bool use_cpu, ryzenai::bmm<uint16_t, uint16_t, uint16_t>* bmm,
                  ryzenai::ExecutionProviderExtensions& epx,
                  std::vector<xrt::bo>& bmm1_inputs,
                  std::vector<xrt::bo>& bmm1_outputs, uint16_t* xCasted,
                  uint16_t* yCasted, int batch_size, int num_heads,
                  int seq_query_len, int head_size, int kv_num_heads,
                  int seq_key_len, bool wait, bool continue_on_exception,
                  const std::string& name, bool use_aie_rope, int iRewindPos) {
  if (use_cpu) {
    auto* out = bmm1_outputs[0].map<uint16_t*>();
    execute_bmm1_cpu(xCasted, yCasted, out, num_heads, kv_num_heads,
                     seq_query_len, head_size, seq_key_len);
    epx.RecordDuration(Metric::XRTBOSync, [&]() {
      bmm1_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });
  } else {
    auto x_elements = batch_size * num_heads * seq_query_len * head_size;
    auto y_elements = batch_size * kv_num_heads * seq_key_len * head_size;
    execute_bmm1_npu(bmm, epx, bmm1_inputs, bmm1_outputs, xCasted, x_elements,
                     yCasted, y_elements, wait, continue_on_exception, name,
                     use_aie_rope, iRewindPos);
  }
}

void execute_bmm2_npu(ryzenai::bmm<uint16_t, uint16_t, uint16_t>* bmm,
                      ryzenai::ExecutionProviderExtensions& epx,
                      std::vector<xrt::bo>& bmm2_inputs,
                      std::vector<xrt::bo>& bmm2_outputs, uint16_t* yCasted,
                      size_t y_elements, bool continue_on_exception,
                      const std::string& name) {
  // Get SMV MatMul buffers
  uint16_t* value_bo_map = bmm2_inputs[1].map<uint16_t*>();
  epx.MemCpy((void*)value_bo_map, (void*)yCasted,
             y_elements * sizeof(uint16_t));

  // Sync
  epx.RecordDuration(Metric::XRTBOSync,
                     [&]() { bmm2_inputs[1].sync(XCL_BO_SYNC_BO_TO_DEVICE); });

  // Execute SMV MatMul
  conditionalTry(
    [&]() {
      epx.RecordDuration(Metric::KernelExecution, [&]() {
        bmm->execute(bmm2_inputs, bmm2_outputs, !continue_on_exception);
      });
    },
    continue_on_exception, name);
}

/**
 * This is a CPU implementation of BMM2, copied from
 * tests/cpp/include/bmm_helpers.hpp in DynamicDispatch.
 */
template <typename Tx, typename Tw, typename Ty>
void cpu_bmmb2(Tx X, Tw W, Ty Y, int B0, int B1) {
  // golden computation including transpose of heads in ofm
  int M = Y.num_rows / B0;
  int K = X.num_cols;
  int N = Y.num_cols;
  int dv = B0 / B1;

  for (int b = 0; b < B0; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0;
        for (int k = 0; k < K; ++k) {
          float fx = bfloat16_to_float_single_1(X.at(b * M + m, k));
          float fw = bfloat16_to_float_single_1(W.at((b / dv) * K + k, n));
          acc += fx * fw;
        }
        Y.at(m * B0 + b, n) = float_to_bfloat16(acc);
      }
    }
  }
}

void execute_bmm2_cpu(uint16_t* x, uint16_t* y, uint16_t* out, int b0, int b1,
                      int m, int k, int n) {
  using matmul_matrix::RowMajorMatrix;
  RowMajorMatrix<uint16_t> XX(b0 * m, k, x);
  RowMajorMatrix<uint16_t> WW(b1 * k, n, y);
  RowMajorMatrix<uint16_t> cpu_YY(m * b0, n, out);
  cpu_bmmb2(XX, WW, cpu_YY, b0, b1);
}

void execute_bmm2(bool use_cpu, ryzenai::bmm<uint16_t, uint16_t, uint16_t>* bmm,
                  ryzenai::ExecutionProviderExtensions& epx,
                  std::vector<xrt::bo>& bmm2_inputs,
                  std::vector<xrt::bo>& bmm2_outputs, uint16_t* yCasted,
                  int batch_size, int num_heads, int seq_query_len,
                  int head_size, int kv_num_heads, int seq_key_len,
                  bool continue_on_exception, const std::string& name) {
  if (use_cpu) {
    epx.RecordDuration(Metric::XRTBOSync, [&]() {
      bmm2_inputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      bmm2_inputs[1].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    });
    auto* xCasted = bmm2_inputs[0].map<uint16_t*>();
    auto* out = bmm2_outputs[0].map<uint16_t*>();
    execute_bmm2_cpu(xCasted, yCasted, out, num_heads, kv_num_heads,
                     seq_query_len, seq_key_len, head_size);
    epx.RecordDuration(Metric::XRTBOSync, [&]() {
      bmm2_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });
  } else {
    auto y_elements = batch_size * kv_num_heads * seq_key_len * head_size;
    execute_bmm2_npu(bmm, epx, bmm2_inputs, bmm2_outputs, yCasted, y_elements,
                     continue_on_exception, name);
  }
}

void execute_softmax_npu(
  ryzenai::masked_softmax<uint16_t, uint16_t, uint16_t>* softmax,
  ryzenai::ExecutionProviderExtensions& epx, std::vector<xrt::bo>& bmm1_outputs,
  xrt::bo& softmax_mask, std::vector<xrt::bo>& bmm2_inputs, uint16_t* mCasted,
  int seq_query_len, int seq_key_len, bool wait, bool continue_on_exception,
  const std::string& name, bool sync_mask) {
  if (sync_mask) {
    uint16_t* mask_bo_map = softmax_mask.map<uint16_t*>();
    epx.MemCpy((void*)mask_bo_map, (void*)mCasted,
               seq_query_len * seq_key_len * sizeof(uint16_t));
  }
  // Sync
  epx.RecordDuration(Metric::XRTBOSync,
                     [&]() { softmax_mask.sync(XCL_BO_SYNC_BO_TO_DEVICE); });
  // bmm2_inputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);

  std::vector<xrt::bo> inputs = {bmm1_outputs[0], softmax_mask};
  std::vector<xrt::bo> outputs = {bmm2_inputs[0]};

  // Execute Softmax
  conditionalTry(
    [&]() {
      epx.RecordDuration(Metric::KernelExecution,
                         [&]() { softmax->execute(inputs, outputs, wait); });
    },
    continue_on_exception, name);
}

void execute_softmax_cpu(ryzenai::ExecutionProviderExtensions& epx,
                         std::vector<xrt::bo>& bmm1_outputs, uint16_t* mCasted,
                         std::vector<xrt::bo>& bmm2_inputs, float scale,
                         int seq_query_len, int num_heads) {
  // std::vector<size_t> softmax_shape{(size_t)N, (size_t)S_q, (size_t)S_q};
  //  std::cout << "executing softmax on cpu N = " << N << ", S_q = " << S_q
  //  << ", S_k = " << S_k << "\n";
  std::uint16_t* in_ptr = bmm1_outputs[0].map<std::uint16_t*>();
  std::uint16_t* out_ptr = bmm2_inputs[0].map<std::uint16_t*>();
  std::uint16_t* mask_ptr = mCasted;

  epx.RecordDuration(Metric::XRTBOSync, [&]() {
    bmm1_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  });

  const float d_k_scale = scale;

  size_t dim_2_stride = seq_query_len * seq_query_len;
  size_t dim_1_stride = seq_query_len;

  for (int i = 0; i < num_heads; i++) {
    for (int j = 0; j < seq_query_len; j++) {
      // this is inner most dim, which we will apply softmax on

      // step 1 scale and apply mask
      //        keep track of max

      float curr_max_val = std::numeric_limits<float>::lowest();

      std::vector<float> intermediate_buffer(seq_query_len, 0.0f);
      for (int k = 0; k <= j; k++) {
        int index = i * dim_2_stride + j * dim_1_stride + k;
        std::uint32_t val_int = in_ptr[index] << 16;

        float val = *reinterpret_cast<float*>(&val_int);
        val = d_k_scale * val;

        if (val > curr_max_val) {
          curr_max_val = val;
        }

        intermediate_buffer.at(k) = val;
      }

      // step 2 calculate softmax denominator
      //        exponentiate values with re-bias using max

      float sum_exp = 0.0f;
      for (int k = 0; k <= j; k++) {
        intermediate_buffer.at(k) -= curr_max_val;
        intermediate_buffer.at(k) = std::expf(intermediate_buffer.at(k));
        sum_exp += intermediate_buffer.at(k);
      }

      float recip_sum_exp = 0;

      bool stable = (sum_exp > 5E-6);

      if (stable) {
        __m128 x = _mm_set_ss(sum_exp);
        x = _mm_rcp_ss(x);

        _mm_store_ss(&recip_sum_exp, x);
      } else {
        __m128 x = _mm_set_ss(j + 1.0f);
        x = _mm_rcp_ss(x);

        _mm_store_ss(&recip_sum_exp, x);
      }

      // step 3 apply normalization
      for (int k = 0; k <= j; k++) {
        int index = i * dim_2_stride + j * dim_1_stride + k;

        float val = intermediate_buffer.at(k);

        if (stable) {
          val = val * recip_sum_exp;
        } else {
          val = recip_sum_exp;
        }

        std::uint32_t val_int = *reinterpret_cast<std::uint32_t*>(&val);
        out_ptr[index] = (val_int >> 16) & 0xFFFF;
      }

      for (int k = j + 1; k < seq_query_len; k++) {
        int index = i * dim_2_stride + j * dim_1_stride + k;

        out_ptr[index] = 0;
      }
    }
  }

  epx.RecordDuration(Metric::XRTBOSync,
                     [&]() { bmm2_inputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE); });
}

void execute_softmax(
  bool use_cpu, ryzenai::masked_softmax<uint16_t, uint16_t, uint16_t>* softmax,
  ryzenai::ExecutionProviderExtensions& epx, std::vector<xrt::bo>& bmm1_outputs,
  xrt::bo& softmax_mask, std::vector<xrt::bo>& bmm2_inputs, uint16_t* mCasted,
  int seq_query_len, int seq_key_len, float scale, int num_heads, bool wait,
  bool continue_on_exception, const std::string& name, bool sync_mask) {
  if (use_cpu) {
    // auto* out = bmm1_outputs[0].map<uint16_t*>();
    execute_softmax_cpu(epx, bmm1_outputs, mCasted, bmm2_inputs, scale,
                        seq_query_len, num_heads);
  } else {
    execute_softmax_npu(softmax, epx, bmm1_outputs, softmax_mask, bmm2_inputs,
                        mCasted, seq_query_len, seq_key_len, wait,
                        continue_on_exception, name, sync_mask);
  }
}

void AMDGQOKernel::matmul_nbits_aie_execute1(const uint16_t* input_data,
                                             uint16_t* out,
                                             std::vector<int64_t> input_shape,
                                             std::vector<int> wts_shape,
                                             int grp_size, int run_cnt) {
  int cnt_wts = run_cnt;

  if (wait_for_data_) {
    if (isJitEnabled()) {
      cnt_wts = 0;
    }

    auto ready = weightsReady();
    if (ready < 0) {
      throw std::invalid_argument("Weights not loaded in " + name());
    }

    wait_for_data_ = false;
  }
  // Ryzen-AI implementation
  int M = input_shape[0] * input_shape[1];
  std::vector<size_t> a_shape = {static_cast<size_t>(M),
                                 static_cast<size_t>(wts_shape[0])};

  std::vector<size_t> c_shape = {static_cast<size_t>(M),
                                 static_cast<size_t>(wts_shape[1])};
  std::vector<size_t> wts_shape_dd = {static_cast<size_t>(wts_shape[0]),
                                      static_cast<size_t>(wts_shape[1])};
  gemm_->set_shape(a_shape, wts_shape_dd, grp_size);
  Tensor output_tensor = {out, c_shape, "bfloat16"};
  std::vector<Tensor> output_tensors = {output_tensor};

  auto in_buffer_info = get_tensor_size("gemm_in");
  auto out_buffer_info = get_tensor_size("gemm_out");

  auto curr_gemm_in_bo_size = get_xrt_bo_size(gemm_->get_inputs(M)[0]);
  auto curr_gemm_out_bo_size = get_xrt_bo_size(gemm_->get_outputs(M)[0]);

  if ((curr_gemm_in_bo_size != in_buffer_info.second) ||
      (curr_gemm_out_bo_size != out_buffer_info.second) || rebind_matmul_ ||
      rebind_[op_type_]  // add this incase we have bmm on cpu but gemm on npu
  ) {
    rebind_matmul_ = true;
  }

  if (rebind_matmul_) {
    gemm_->create_bo((void*)((int8_t*)get_fm() + in_buffer_info.first),
                     in_buffer_info.second, 0, M);

    gemm_->create_bo((void*)((int8_t*)get_fm() + out_buffer_info.first),
                     out_buffer_info.second, 1, M);
    if (mladfVersion() == "v2") {
      auto scratch0_buffer_info = get_tensor_size("scratch");
      gemm_->create_bo((void*)((int8_t*)get_fm() + scratch0_buffer_info.first),
                       scratch0_buffer_info.second, 2);
    }
  }

  if (M > 1) {
    // Exec
    // DD Tensors

    Tensor input_tensor = {(int16_t*)input_data, a_shape, "bfloat16"};
    std::vector<Tensor> input_tensors = {input_tensor};
    if (lora_.isEnabled()) {
      std::vector<size_t> shape = {lora_buffers_.getBoSize(0)};
      Tensor lora_tensor = {(int8_t*)lora_buffers_.data(0), shape, "int8"};
      input_tensors.push_back(lora_tensor);
    }
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        gemm_->execute_internal(input_tensors, output_tensors, cnt_wts);
      });
    });
  } else {
    Tensor input_tensor = {(int16_t*)input_data, a_shape, "bfloat16"};
    std::vector<Tensor> input_tensors = {input_tensor};
    if (lora_.isEnabled()) {
      std::vector<size_t> shape = {lora_buffers_.getBoSize(0)};
      Tensor lora_tensor = {(int8_t*)lora_buffers_.data(0), shape, "int8"};
      input_tensors.push_back(lora_tensor);
    }
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        gemm_->execute_internal(input_tensors, output_tensors, cnt_wts);
      });
    });
  }
}

void AMDGQOKernel::matmul_nbits_aie_execute(std::vector<xrt::bo>& inputs,
                                            uint16_t* out,
                                            std::vector<int64_t> output_shape,
                                            std::vector<int> wts_shape,
                                            int grp_size, int run_cnt) {
  int M = output_shape[0] * output_shape[1];

  auto out_buffer_info = get_tensor_size("gemm_out");

  auto curr_gemm_out_bo_size = get_xrt_bo_size(gemm_->get_outputs(M)[0]);

  if ((curr_gemm_out_bo_size != out_buffer_info.second) || rebind_matmul_ ||
      rebind_[op_type_]  // add this incase we have bmm on cpu but gemm on npu
  ) {
    rebind_matmul_ = true;
  }

  if (rebind_matmul_) {
    gemm_->create_bo((void*)((int8_t*)get_fm() + out_buffer_info.first),
                     out_buffer_info.second, 1, M);
    if (mladfVersion() == "v2") {
      auto scratch0_buffer_info = get_tensor_size("scratch");
      gemm_->create_bo((void*)((int8_t*)get_fm() + scratch0_buffer_info.first),
                       scratch0_buffer_info.second, 2);
    }
  }

  std::vector<size_t> a_shape = {static_cast<size_t>(M),
                                 static_cast<size_t>(wts_shape[0])};

  std::vector<size_t> wts_shape_dd = {static_cast<size_t>(wts_shape[0]),
                                      static_cast<size_t>(wts_shape[1])};
  std::vector<size_t> c_shape = {static_cast<size_t>(M),
                                 static_cast<size_t>(wts_shape[1])};

  int cnt_wts = run_cnt;
  if (wait_for_data_) {
    if (isJitEnabled()) {
      cnt_wts = 0;
    }

    auto ready = weightsReady();
    if (ready < 0) {
      throw std::invalid_argument("Weights not loaded in " + name());
    }

    wait_for_data_ = false;
  }
  gemm_->set_shape(a_shape, wts_shape_dd, grp_size);
  auto o_wts = gemm_->get_const();
  if (isAsyncMode())
    mm_outputs = {bo_map_["mm_in"]};
  else
    mm_outputs = gemm_->get_outputs(M);
  std::vector<xrt::bo> o_in = {inputs[0], o_wts[cnt_wts]};
  if (lora_.isEnabled()) o_in.push_back(lora_buffers_.getBo(0));
  // inputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  // mm_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  // MY_LOG(2) << "aie execute." << std::endl;
  tryContinueOnException([&]() {
    RecordDuration(Metric::KernelExecution, [&]() {
      gemm_->execute(o_in, mm_outputs,
                     !isAsyncModeGqo() && !continueOnException());
    });
  });
  if (!isAsyncMode()) {
    RecordDuration(Metric::XRTBOSync,
                   [&]() { mm_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE); });
    uint16_t* mm_out = mm_outputs[0].map<uint16_t*>();
    // MY_LOG(2) << "copy output." << std::endl;
    MemCpy(out, mm_out, M * wts_shape[1] * sizeof(uint16_t));
    // MY_LOG(2) << "aie mm_nbits done." << std::endl;
  }
}

void AMDGQOKernel::rebind_bmm_params() {
  auto buffer_bmm1_out = get_tensor_size("bmm1_out");
  auto buffer_bmm2_in1 = get_tensor_size("bmm2_in1");
  auto buffer_bmm2_out = get_tensor_size("bmm2_out");
  auto buffer_bmm1_in1 = get_tensor_size("bmm1_in1");

  auto curr_bmm1_out_bo_size = get_xrt_bo_size(bmm1_->get_outputs()[0]);
  auto curr_bmm2_in1_bo_size = get_xrt_bo_size(bmm2_->get_inputs()[1]);
  auto curr_bmm2_out_bo_size = get_xrt_bo_size(bmm2_->get_outputs()[0]);

  if ((curr_bmm1_out_bo_size != buffer_bmm1_out.second) ||
      (curr_bmm2_in1_bo_size != buffer_bmm2_in1.second) ||
      (curr_bmm2_out_bo_size != buffer_bmm2_out.second) || rebind_[op_type_]) {
    rebind_bmm_ = true;
    rebind_matmul_ = true;

    bmm1_->create_bo((void*)((int8_t*)get_fm() + buffer_bmm1_out.first),
                     buffer_bmm1_out.second, 2);

    bmm2_->create_bo((void*)((int8_t*)get_fm() + buffer_bmm2_in1.first),
                     buffer_bmm2_in1.second, 1);

    bmm2_->create_bo((void*)((int8_t*)get_fm() + buffer_bmm2_out.first),
                     buffer_bmm2_out.second, 2);

    bmm1_->create_bo((void*)((int8_t*)get_fm() + buffer_bmm1_in1.first),
                     buffer_bmm1_in1.second, 1);
    bmm1_outputs = bmm1_->get_outputs();

    bmm2_inputs = bmm2_->get_inputs();
    bmm2_inputs[0] = bmm1_outputs[0];
    bmm2_outputs = bmm2_->get_outputs();
    // Get data pointers
    bmm1_inputs = {bmm2_outputs[0], bmm1_->get_inputs()[1]};
  }

  return;
}

void AMDGQOKernel::aie_execute(OrtTensor& query_states, OrtTensor& key_states,
                               OrtTensor& value_states,
                               OrtTensor& attention_mask, int iRewindPos) {
  // Code taken from:
  // https://gitenterprise.xilinx.com/VitisAI/transformers/blob/main/ops/torch_cpp/src/mha_npu_torch.cpp#L41

  // Get Shapes
  int B = query_states.shape[0];    // Batch
  int N = query_states.shape[1];    // Number of heads
  int S_q = query_states.shape[2];  // Sequence length of query
  int H = query_states.shape[3];    // Head_size
  int S_k = key_states.shape[2];    // Sequence length of key

  auto xCasted = static_cast<uint16_t*>(query_states.data);
  auto yCasted = static_cast<uint16_t*>(key_states.data);
  auto mCasted = static_cast<uint16_t*>(attention_mask.data);
  auto y2Casted = static_cast<uint16_t*>(value_states.data);

  std::vector<size_t> bmm1_shape{(size_t)N, (size_t)S_q, (size_t)H};
  std::vector<size_t> bmm1_trans_weight_shape{(size_t)kv_num_heads_, (size_t)H,
                                              (size_t)S_q};
  std::vector<size_t> softmax_shape{(size_t)N, (size_t)S_q, (size_t)S_q};
  std::vector<size_t> bmm2_shape{(size_t)N, (size_t)S_q, (size_t)S_q};
  std::vector<size_t> bmm2_weight_shape{(size_t)kv_num_heads_, (size_t)S_q,
                                        (size_t)H};

  bmm1_->set_execute_kernel_shape(bmm1_shape, bmm1_trans_weight_shape);
  bmm2_->set_execute_kernel_shape(bmm2_shape, bmm2_weight_shape);
  softmax_->set_params("softmax", softmax_shape);

  const bool bmm1_cpu_en = false;
  const bool softmax_cpu_en = false;
  const bool bmm2_cpu_en = false;

  execute_bmm1(bmm1_cpu_en, bmm1_.get(), *this, bmm1_inputs, bmm1_outputs,
               xCasted, yCasted, B, N, S_q, H, kv_num_heads_, S_k,
               softmax_cpu_en, continueOnException(), name(), use_aie_rope_,
               iRewindPos);

  execute_softmax(softmax_cpu_en, softmax_.get(), *this, bmm1_outputs,
                  softmax_mask, bmm2_inputs, mCasted, S_q, S_k, scale_, N,
                  bmm2_cpu_en, continueOnException(), name(),
                  (seq_len_ != S_q));
  if (seq_len_ != S_q)  // next time check again, to skip uselss mask bo update
    seq_len_ = S_q;
  execute_bmm2(bmm2_cpu_en, bmm2_.get(), *this, bmm2_inputs, bmm2_outputs,
               y2Casted, B, N, S_q, H, kv_num_heads_, S_k,
               continueOnException(), name());
}

static void GetInputTensorData(DataPtrWrapper& data_ptr, int data_type,
                               Ort::ConstValue& input) {
  if (data_type == 16) {
    data_ptr.T = (void*)input.GetTensorData<uint16_t>();
    data_ptr.dtag = "bf16";
  } else if (data_type == 1) {
    data_ptr.T = (void*)input.GetTensorData<float>();
    data_ptr.dtag = "float32";
  } else if (data_type == 10) {
    data_ptr.T = (void*)input.GetTensorData<uint16_t>();
    data_ptr.dtag = "bf16";
  } else {
    throw std::runtime_error("Not supported data type, tag:" +
                             std::string(std::to_string(data_type)));
  }
}

static void GetOutputTensorMutableData(DataPtrWrapper& data_ptr, int data_type,
                                       Ort::UnownedValue& output) {
  if (data_type == 16) {
    data_ptr.T = (void*)output.GetTensorMutableData<uint16_t>();
    data_ptr.dtag = "bf16";
  } else if (data_type == 1) {
    data_ptr.T = (void*)output.GetTensorMutableData<float>();
    data_ptr.dtag = "float32";
  } else if (data_type == 10) {
    data_ptr.T = (void*)output.GetTensorData<uint16_t>();
    data_ptr.dtag = "bf16";
  } else {
    throw std::runtime_error("Not supported data type, tag:" +
                             std::string(std::to_string(data_type)));
  }
}

bool isBf16Model(const DataPtrWrapper& packed_qkv, DataPtrWrapper& present_key,
                 DataPtrWrapper& present_value) {
  return packed_qkv.is_bf16() && present_key.is_bf16() &&
         present_value.is_bf16();
}

struct KVCacheData {
  /// past/present k
  const uint16_t* past_k_bf16 = {};
  const float* present_k_fp32 = {};
  uint16_t* present_k_bf16 = {};
  /// past/present v
  const uint16_t* past_v_bf16 = {};
  const float* present_v_fp32 = {};
  uint16_t* present_v_bf16 = {};
  /// length
  int past_SxH = 0;
  int present_SxH = 0;
  int head_size = 0;
};

void KV_cache_copy(ryzenai::ExecutionProviderExtensions& epx, void* raw_data,
                   size_t n) {
  auto data = reinterpret_cast<KVCacheData*>(raw_data);
  auto past_offset = n * data->past_SxH;
  auto present_offset = n * data->present_SxH;
  auto copy_size = data->past_SxH;
  auto new_token_offset = data->past_SxH;
  epx.MemCpy(data->present_k_bf16 + present_offset,
             data->past_k_bf16 + past_offset, copy_size * sizeof(uint16_t));
  vec_float32_to_bf16(data->present_k_bf16 + present_offset + new_token_offset,
                      data->present_k_fp32 + present_offset + new_token_offset,
                      data->head_size);
  epx.MemCpy(data->present_v_bf16 + present_offset,
             data->past_v_bf16 + past_offset, copy_size * sizeof(uint16_t));
  vec_float32_to_bf16(data->present_v_bf16 + present_offset + new_token_offset,
                      data->present_v_fp32 + present_offset + new_token_offset,
                      data->head_size);
}

/// @brief save present_k/v[B, N, S, H] to shared buffer[B, N, S_buffer, H].
void AMDGQOKernel::save_present_kv_to_shared_buffer(
  uint16_t* dst_k, uint16_t* dst_v, uint16_t* past_k, uint16_t* past_v,
  int iRewindPos, const uint16_t* src_k, const uint16_t* src_v,
  const int num_heads,       // N_kv==2
  const int num_group,       // 1
  const int buffer_seq_len,  // 4096
  const int seq_len,         //  31
  const int head_size        // 128
) {
  /*                |------ buffer_seq_len==4096 --------|
     past kv cache: |---old_k_0--|-- ................ ---|
                    |---old_k_1--|-- ................ ---|
                    |-iRewindPos-|
     dst  kv cache: |---old_k_0--|--new_k_0--|--- ... ---|
                    |---old_k_1--|--new_k_1--|--- ... ---|
     current kv:    |--new_k_0--|--new_k_1--|
                    |--seq_len--|
     dst  kv cache: |--new_k_0--|----- .............. ---|
                    |--new_k_1--|----- .............. ---|   */

  int copy_size = seq_len * head_size;
  int copy_size_past = iRewindPos * head_size;
  for (int n = 0; n < num_heads; n++) {
    int offset_dst_withrewind = (n * buffer_seq_len + iRewindPos) * head_size;
    int offset_src_k = num_group * n * seq_len * head_size;
    int offset_src_v = n * seq_len * head_size;
    if (iRewindPos) {
      int offset_dst = n * buffer_seq_len * head_size;
      std::memcpy(dst_k + offset_dst, past_k + offset_dst,
                  copy_size_past * sizeof(uint16_t));
      std::memcpy(dst_v + offset_dst, past_v + offset_dst,
                  copy_size_past * sizeof(uint16_t));
      //   std::cout <<"
      //   N/h/of_d_w/of_d/of_s/cp_size/iRewind/buffer_seq_len/seql "
      //      <<num_heads<<" "<<head_size<<" "<<offset_dst_withrewind<<" "<<
      //      offset_dst <<" "<<offset_src<<" "<<copy_size<<" "<<iRewindPos<<"
      //      "<<buffer_seq_len<<" "<<seq_len<<"\n";
      // 32 96 5664=59*96 0 0 960 59 4096 10 //  32 96 398880 393216 960 960 59
      // 4096 10
    }
    std::memcpy(dst_k + offset_dst_withrewind, src_k + offset_src_k,
                copy_size * sizeof(uint16_t));
    std::memcpy(dst_v + offset_dst_withrewind, src_v + offset_src_v,
                copy_size * sizeof(uint16_t));
  }
}

/// get the best num_batch for ctx.ParallelFor
/// based on the TPS on Birman+
int get_best_parallel_batch(int S) {
  int64_t best_batch = 1;
  if ((S - 128) <= 0)
    best_batch = 1;
  else if ((S - 256) <= 0)
    best_batch = 2;
  else if ((S - 512) <= 0)
    best_batch = 4;
  else if ((S - 1024) <= 0)
    best_batch = 8;
  else if ((S - 2048) <= 0)
    best_batch = 16;
  else
    best_batch = 24;
  return best_batch;
}

std::string getCurrentTimeFileName(const std::string& prefix) {
  std::time_t now = std::time(nullptr);
  struct tm timeInfo;
  char buf[20];
#if defined(_WIN32)
  localtime_s(&timeInfo, &now);

#else
  localtime_r(&now, &timeInfo);

#endif
  std::strftime(buf, sizeof(buf), "%Y%m%d%H%M%S", &timeInfo);
  return prefix + std::string(buf) + ".bin";
}

void GetQKVFromPackedQKV(ryzenai::ExecutionProviderExtensions& epx, uint16_t* q,
                         uint16_t* k, uint16_t* v, uint16_t* packed_qkv,
                         int N_q, int N_kv, int S, int H) {
  for (int s = 0; s < S; s++) {
    epx.MemCpy(q, packed_qkv, N_q * H * sizeof(uint16_t));
    epx.MemCpy(k, packed_qkv + N_q * H, N_kv * H * sizeof(uint16_t));
    epx.MemCpy(v, packed_qkv + (N_q + N_kv) * H, N_kv * H * sizeof(uint16_t));
    packed_qkv += (N_q + 2 * N_kv) * H;
    q += N_q * H;
    k += N_kv * H;
    v += N_kv * H;
  }
}

struct SplitQKVData {
  /// qkv
  const uint16_t* packed_qkv = {};
  uint16_t* q = {};
  uint16_t* k = {};
  uint16_t* v = {};
  /// params
  const int N_q = 0;
  const int N_kv = 0;
  const int S = 0;
  const int H = 0;
};

inline void Split_QKV(void* raw_data, size_t n) {
  auto data = reinterpret_cast<SplitQKVData*>(raw_data);
  const int& N_q = data->N_q;
  const int& N_kv = data->N_kv;
  const int& S = data->S;
  const int& H = data->H;
  auto q_src_offset = n * (N_q + 2 * N_kv) * H;
  auto k_src_offset = q_src_offset + N_q * H;
  auto v_src_offset = k_src_offset + N_kv * H;
  auto q_dst_offset = n * N_q * H;
  auto k_dst_offset = n * N_kv * H;
  auto v_dst_offset = n * N_kv * H;
  std::memcpy(data->q + q_dst_offset, data->packed_qkv + q_src_offset,
              N_q * H * sizeof(uint16_t));
  std::memcpy(data->k + k_dst_offset, data->packed_qkv + k_src_offset,
              N_kv * H * sizeof(uint16_t));
  std::memcpy(data->v + v_dst_offset, data->packed_qkv + v_src_offset,
              N_kv * H * sizeof(uint16_t));

  // since this code is parallelized, no nead to performance track memcpys
}

inline void Split_QKV_transV(void* raw_data, size_t n) {
  auto data = reinterpret_cast<SplitQKVData*>(raw_data);
  const int& N_q = data->N_q;
  const int& N_kv = data->N_kv;
  const int& S = data->S;
  const int& H = data->H;
  auto q_src_offset = n * (N_q + 2 * N_kv) * H;
  auto k_src_offset = q_src_offset + N_q * H;
  auto v_src_offset = k_src_offset + N_kv * H;
  auto q_dst_offset = n * N_q * H;
  auto k_dst_offset = n * N_kv * H;

  std::memcpy(data->q + q_dst_offset, data->packed_qkv + q_src_offset,
              N_q * H * sizeof(uint16_t));
  std::memcpy(data->k + k_dst_offset, data->packed_qkv + k_src_offset,
              N_kv * H * sizeof(uint16_t));

  const int& D1 = data->S;
  const int& D2 = data->N_kv;
  const int& D3 = data->H;
  const int& i1 = n;
  for (int i2 = 0; i2 < D2; i2++) {
    std::memcpy((void*)(data->v + i2 * D1 * D3 + i1 * D3),
                (void*)((data->packed_qkv + v_src_offset) + i2 * D3),
                D3 * sizeof(uint16_t));
  }

  // since this code is parallelized, no nead to performance track memcpys
}

void AMDGQOKernel::set_kv_cache(void* k_cache, void* v_cache) {
  shared_k_cache_ = k_cache;
  shared_v_cache_ = v_cache;
}

void AMDGQOKernel::get_buffer_size(size_t kernel_size) {
  std::vector<size_t> a_shape = {static_cast<size_t>(num_heads_),
                                 static_cast<size_t>(kernel_size),
                                 static_cast<size_t>(kernel_size)};
  std::vector<size_t> b_shape = {static_cast<size_t>(kv_num_heads_),
                                 static_cast<size_t>(kernel_size),
                                 static_cast<size_t>(head_size_)};
  NPUTensor input_tensor_0 = {nullptr, a_shape, "bfloat16"};
  NPUTensor input_tensor_1 = {nullptr, b_shape, "bfloat16"};
  std::vector<NPUTensor> inputs = {input_tensor_0, input_tensor_1};
  std::vector<NPUTensor> outputs;
  std::map<std::string, std::any> attrs;
  std::vector<OpArgMap> arg_map =
    bmm2_->get_buffer_reqs(inputs, outputs, attrs);
  auto size_map = get_NPU_tensor_size(arg_map, mladfVersion());
  size_t bmm2_output = size_map["out"];
  size_t bmm1_out_size = size_map["in0"];
  size_t bmm2_input_1 = size_map["in1"];
  auto save_size = get_non_share_size();
  size_t gemm_scratch_size = save_size;

  std::vector<size_t> a_shape_gemm = {1, kernel_size, static_cast<size_t>(k_k)};
  std::vector<size_t> b_shape_gemm = {static_cast<size_t>(k_k),
                                      static_cast<size_t>(k_n)};
  std::vector<size_t> c_shape_gemm = {1, kernel_size, static_cast<size_t>(k_n)};

  NPUTensor input_tensor = {nullptr, a_shape_gemm, "bfloat16"};
  NPUTensor wts_tensor = {nullptr, b_shape_gemm, "bfloat16"};
  NPUTensor out_tensor = {nullptr, c_shape_gemm, "bfloat16"};
  NPUTensor placeholder;
  std::vector<NPUTensor> inputs_gemm = {input_tensor, wts_tensor,  placeholder,
                                        placeholder,  placeholder, out_tensor};
  std::vector<NPUTensor> outputs_gemm;
  std::map<std::string, std::any> attrs_gemm;
  std::vector<int> grp_size = {static_cast<int>(k_block_size)};
  attrs_gemm["group_size"] = grp_size;
  attrs_gemm["mem_opt"] = 1;

  std::vector<OpArgMap> arg_map_gemm =
    gemm_->get_buffer_reqs(inputs_gemm, outputs_gemm, attrs_gemm);
  auto size_map_gemm = get_NPU_tensor_size(arg_map_gemm, mladfVersion());
  if (mladfVersion() == "v2") {
    size_t scratch0_bo_size = size_map_gemm["scratch"];
    auto scratch0_size = alignTo4096(scratch0_bo_size);
    update_buffer_map("scratch", gemm_scratch_size, scratch0_size);
    gemm_scratch_size += scratch0_size;
  }

  buffer_size_ = save_size;
  // clang-format off
  // buffer placed like
  // |[Low---------------------------------------------------------High]
  // |[--------bmm1 out-----------][---bmm2 in1----][---bmm1 in1----][----bmm2 out------]
  // |[---o_proj out------]------------------------------------------[---- o_proj in----]
  // |[-------------------------------------------------------------][---- bmm1 in0-----]
  // clang-format on
  // TODO(gaoyue): pad softmax input1 in the whole buffer.
  auto a_size = alignTo4096(bmm1_out_size);
  update_buffer_map("bmm1_out", buffer_size_, a_size);
  buffer_size_ += a_size;

  auto b_size = alignTo4096(bmm2_input_1);
  update_buffer_map("bmm2_in1", buffer_size_, b_size);

  buffer_size_ += b_size;
  update_buffer_map("bmm1_in1", buffer_size_, b_size);
  buffer_size_ += b_size;

  // overlap BMM2 output with o_proj input
  // NOTE: BFP16 scratch is currently allocated at begining of buffer
  //       make sure these dont overlap with gemm_in, gemm_out
  buffer_size_ = std::max(buffer_size_, gemm_scratch_size);

  auto c_size = alignTo4096(bmm2_output);
  size_t c_bo_size = size_map_gemm["out"];
  size_t a_bo_size = size_map_gemm["in0"];
  auto gemm_in = alignTo4096(a_bo_size);
  update_buffer_map("bmm2_out", buffer_size_, std::max(c_size, gemm_in));
  update_buffer_map("gemm_in", buffer_size_, std::max(c_size, gemm_in));
  buffer_size_ += std::max(gemm_in, c_size);

  auto gemm_out = alignTo4096(c_bo_size);

  if (isAsyncMode())
    update_buffer_map("gemm_out", save_size / 2, gemm_out);
  else {
    update_buffer_map("gemm_out", buffer_size_, gemm_out);
    buffer_size_ += gemm_out;
  }
}

void AMDGQOKernel::Compute(OrtKernelContext* context,
                           bool with_custom_allocator) {
  // MY_LOG(2) << "- AMD GQA compute start ...\n";
  //__TIC__(Compute)
#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point compute_start = Clock::now();
#endif
  if (bmm1_inputs.empty()) {
    initializeKernels();
  }
  rebind_bmm_ = false;
  rebind_matmul_ = false;
  wait_for_data_ = false;

  if (useExternalData()) {
    readData();
    wait_for_data_ = true;
  }

  if (lora_.isEnabled()) {
    const auto& lora_name = lora_.getLoraName();
    if (lora_name != lora_buffers_.getLoraName()) {
      lora_buffers_.setLora(lora_name);
      if (lora_name != "base") {
        auto header = proto::getHeader(lora_.header().string());
        loadLoraData(header);
      } else {
        lora_buffers_.zeroesAllData();
        lora_buffers_.sync();
      }
    }
  }

  Ort::KernelContext ctx(context);
  auto num_inputs = ctx.GetInputCount();
  auto num_outputs = ctx.GetOutputCount();

  // MY_LOG(2) << "num_inputs " << num_inputs << " "
  //            << "num_outputs " << num_outputs << " \n";

  // Prepare input/output tensors
  // Extracting the input and output information
  // MY_LOG(2) << "Getting inputs...\n";
  auto packed_qkv = ctx.GetInput(0);
  auto key = ctx.GetInput(1);
  auto value = ctx.GetInput(2);
  auto past_k = ctx.GetInput(1);
  auto past_v = ctx.GetInput(2);
  auto seqlens_k = ctx.GetInput(3);
  auto total_seqlen = ctx.GetInput(4);
  auto cos_cache_fp16 = ctx.GetInput(5);
  auto sin_cache_fp16 = ctx.GetInput(6);
  const uint16_t* mm_inp = nullptr;
  RyzenMM::BufferRef output_ptr1;

  // Query data / shape
  auto qkv_data_type = packed_qkv.GetTensorTypeAndShapeInfo().GetElementType();
  auto qkv_shape = packed_qkv.GetTensorTypeAndShapeInfo().GetShape();
  auto qkv_size = packed_qkv.GetTensorTypeAndShapeInfo().GetElementCount();

  const int32_t* seq_len_k = seqlens_k.GetTensorData<int32_t>();
  int total_seq_len = seq_len_k[0] + 1;
  const auto npu_kernel_size = getNPUKernelGranularity(total_seq_len);

  get_buffer_size(npu_kernel_size);
  inter_buffer_update();

  // MY_LOG(2) << "Getting inputs shape and data...\n";
  //  bool is_packed_qkv = key == nullptr ? true : false;
  bool is_packed_qkv = true;

  // when RoPE cache is dynamic, we get the cache from input when the first op
  // instance call Compute().
  if (use_aie_rope_ && !is_const_cache && compute_instances__ == 0) {
    // MY_LOG(2) << "Getting cos/sin cache dynamic.\n";
    compute_instances__++;
    get_rope_cache(cos_cache_fp16, sin_cache_fp16);
  }

#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point input_format_start = Clock::now();
#endif

  Ort::MemoryInfo memory_info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  bool input_cast = !input_cast_indices_.empty();

  DataPtrWrapper qkv_data;
  if (input_cast) {
    npu_qkv_input_.resize(qkv_size);

    Ort::Value input_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
      memory_info, npu_qkv_input_.data(), qkv_size, qkv_shape.data(),
      qkv_shape.size());

    RecordDuration(Metric::Casting, [&]() {
      // Cast from fp16 to bf16
      const OrtValue* fp16_input[1] = {packed_qkv};
      OrtValue* packed_qkv_bf16[1] = {input_bf16};
      cpu_cast_fp16_to_bf16_op_.Invoke(context, fp16_input, 1, packed_qkv_bf16,
                                       1);
    });

    GetInputTensorData(qkv_data, qkv_data_type, input_bf16.GetConst());
  } else
    GetInputTensorData(qkv_data, qkv_data_type, packed_qkv);
  int batch_size = qkv_shape[0];
  int seq_len = qkv_shape[1];
  int hidden_size = qkv_shape[2];
  int head_size = is_packed_qkv
                    ? (hidden_size / (num_heads_ + 2 * kv_num_heads_))
                    : (hidden_size / num_heads_);

  // MY_LOG(2) << "packed qkv shape: " << shape2str(qkv_shape) << std::endl;
  // MY_LOG(2) << "packed qkv size: " << qkv_size << std::endl;
  // MY_LOG(2) << "Packed qkv data: " << qkv_data.toString();
  DataPtrWrapper k_data;
  DataPtrWrapper v_data;
  uint16_t* q_data_ptr = nullptr;
  uint16_t* k_data_ptr = nullptr;
  // uint16_t* v_data_ptr = nullptr;
  size_t q_size = batch_size * num_heads_ * seq_len * head_size;
  size_t kv_size = batch_size * kv_num_heads_ * seq_len * head_size;

  int B = batch_size;          // batch
  int S = seq_len;             // sequence length
  int N_q = num_heads_;        // num_heads
  int N_kv = kv_num_heads_;    // kv num_heads
  int group_num = N_q / N_kv;  // group num
  int H = head_size;           // head size
  bool is_prefill = check_prefill(seq_len);
  auto cos_cache_shape = cos_cache_fp16.GetTensorTypeAndShapeInfo().GetShape();
  auto cos_cache_size =
    cos_cache_fp16.GetTensorTypeAndShapeInfo().GetElementCount();
  size_t cos_cache_elm =
    std::accumulate(cos_cache_shape.begin(), cos_cache_shape.end(), (size_t)1,
                    std::multiplies<int64_t>());
  if (!(use_aie_rope_ && is_prefill && USE_AIE_GQO == 1)) {
    sin_cache_fp32_.resize(cos_cache_elm);
    cos_cache_fp32_.resize(cos_cache_elm);
  }
  Ort::Value sine = Ort::Value::CreateTensor<float>(
    memory_info, sin_cache_fp32_.data(), cos_cache_elm, cos_cache_shape.data(),
    cos_cache_shape.size());
  Ort::Value cos = Ort::Value::CreateTensor<float>(
    memory_info, cos_cache_fp32_.data(), cos_cache_elm, cos_cache_shape.data(),
    cos_cache_shape.size());
  if (!(use_aie_rope_ && is_prefill && USE_AIE_GQO == 1)) {
    RecordDuration(Metric::Casting, [&]() {
      const OrtValue* fp16_sin[1] = {sin_cache_fp16};
      OrtValue* sin_fp32[1] = {sine};
      cpu_cast_fp16_to_fp32_op_.Invoke(context, fp16_sin, 1, sin_fp32, 1);

      const OrtValue* fp16_cos[1] = {cos_cache_fp16};
      OrtValue* cos_fp32[1] = {cos};
      cpu_cast_fp16_to_fp32_op_.Invoke(context, fp16_cos, 1, cos_fp32, 1);
    });
  }
  Ort::ConstValue sin_cache = sine.GetConst();
  Ort::ConstValue cos_cache = cos.GetConst();

  auto in_buffer_info_bmm2_in1 = get_tensor_size("bmm2_in1");
  bool aie_supp_seq_flag = mha_aie_kernel_info_.is_seq_aie_supported(S);

  RyzenMM::BufferRef v_data_buffer;
  uint16_t* v_data_ptr = nullptr;
  if (aie_supp_seq_flag)
    v_data_ptr = (uint16_t*)((int8_t*)get_fm() + in_buffer_info_bmm2_in1.first);
  else {
    v_data_buffer = allocator_.AllocateBuffer(kv_size * sizeof(uint16_t));
    v_data_ptr = (uint16_t*)v_data_buffer.Data();
  }

  if (is_packed_qkv) {
    //__TIC__(SplitQKV)
    auto in_buffer_info = get_tensor_size("bmm2_out");
    q_data_ptr = (uint16_t*)((int8_t*)get_fm() + in_buffer_info.first);
    in_buffer_info = get_tensor_size("bmm1_in1");
    k_data_ptr = (uint16_t*)((int8_t*)get_fm() + in_buffer_info.first);

    SplitQKVData split_qkv_data = {qkv_data.cast<uint16_t>(),
                                   q_data_ptr,
                                   k_data_ptr,
                                   v_data_ptr,
                                   static_cast<int>(num_heads_),
                                   static_cast<int>(kv_num_heads_),
                                   seq_len,
                                   head_size};
    RecordDuration(Metric::SplitQKV, [&]() {
      if (is_prefill && USE_AIE_GQO == 1 && S <= maxSeqLength()) {
        // MY_LOG(2) << "ParallelFor Split_QKV.";
        ctx.ParallelFor(Split_QKV_transV, static_cast<size_t>(seq_len), 0,
                        &split_qkv_data);
      } else {  // For Running ORT gqo Op
        ctx.ParallelFor(Split_QKV, static_cast<size_t>(seq_len), 0,
                        &split_qkv_data);
      }
    });
    //__TOC__(SplitQKV)
  } else {
    auto k_data_type = key.GetTensorTypeAndShapeInfo().GetElementType();
    // auto k_shape = key.GetTensorTypeAndShapeInfo().GetShape();
    // auto k_size = key.GetTensorTypeAndShapeInfo().GetElementCount();
    GetInputTensorData(k_data, k_data_type, key);
    auto v_data_type = value.GetTensorTypeAndShapeInfo().GetElementType();
    // auto v_shape = value.GetTensorTypeAndShapeInfo().GetShape();
    // auto v_size = value.GetTensorTypeAndShapeInfo().GetElementCount();
    GetInputTensorData(v_data, v_data_type, value);
    q_data_ptr = qkv_data.cast<uint16_t>();
    k_data_ptr = k_data.cast<uint16_t>();
    if (is_prefill && USE_AIE_GQO == 1 && S <= maxSeqLength()) {
      RecordDuration(Metric::Transpose, [&]() {
        transpose0213(v_data_ptr, v_data.cast<uint16_t>(), B, S, N_kv, H,
                      context);
      });
    } else {  // For Running ORT gqo Op
      v_data_ptr = v_data.cast<uint16_t>();
      v_data_buffer = {};
    }
  }

  // Past Key data / shape
  auto past_k_shape = past_k.GetTensorTypeAndShapeInfo().GetShape();
  auto past_k_size = past_k.GetTensorTypeAndShapeInfo().GetElementCount();
  auto past_k_type = past_k.GetTensorTypeAndShapeInfo().GetElementType();
  DataPtrWrapper past_k_data;
  GetInputTensorData(past_k_data, past_k_type, past_k);
  // MY_LOG(2) << "past k shape: " << shape2str(past_k_shape) << std::endl;
  // MY_LOG(2) << "past k size: " << past_k_size << std::endl;

  // Past Value data / shape
  auto past_v_shape = past_v.GetTensorTypeAndShapeInfo().GetShape();
  auto past_v_size = past_v.GetTensorTypeAndShapeInfo().GetElementCount();
  auto past_v_type = past_v.GetTensorTypeAndShapeInfo().GetElementType();
  DataPtrWrapper past_v_data;
  GetInputTensorData(past_v_data, past_v_type, past_v);
  // MY_LOG(2) << "past v shape: " << shape2str(past_v_shape) << std::endl;
  // MY_LOG(2) << "past v size: " << past_v_size << std::endl;

  // MY_LOG(2) << "k seq len: " << seq_len_k[0] << std::endl;
  // MY_LOG(2) << "total seq len: " << total_seq_len << std::endl;

  //__TIC__(ALLOC_OUTPUT)
  // MY_LOG(2) << "Getting outputs...\n";
  // Allocate output (primary output shape is same as query shape
  // [batch_size, sequence_length, hidden_size])
  std::vector<int64_t> output_shape(
    {static_cast<int64_t>(batch_size), static_cast<int64_t>(seq_len),
     static_cast<int64_t>(head_size * num_heads_)});
  // Convert to xrt bo
  //  auto output = ctx.GetOutput(0, output_shape);
  //  auto output_data_type =
  //  output.GetTensorTypeAndShapeInfo().GetElementType(); auto output_size =
  //  output.GetTensorTypeAndShapeInfo().GetElementCount(); DataPtrWrapper
  //  output_data; GetOutputTensorMutableData(output_data, output_data_type,
  //  output); //MY_LOG(2) << "output shape: " << shape2str(output_shape) <<
  //  std::endl; //MY_LOG(2) << "output size: " << output_size << std::endl;
  //  //MY_LOG(2) << "output data: " << output_data.toString();

  // MY_LOG(2) << "calculate shape for present k/v...\n";
  //  calculate shape for present k/v
  int past_sequence_length = static_cast<int>(past_k_shape[2]);
  int total_sequence_length =
    total_seq_len > past_sequence_length ? total_seq_len : past_sequence_length;
  bool past_present_share_buffer =
    past_sequence_length == total_sequence_length;
  std::vector<int64_t> present_k_shape(
    {static_cast<int64_t>(batch_size), static_cast<int64_t>(kv_num_heads_),
     static_cast<int64_t>(total_sequence_length),
     static_cast<int64_t>(head_size)});
  std::vector<int64_t> present_v_shape(
    {static_cast<int64_t>(batch_size), static_cast<int64_t>(kv_num_heads_),
     static_cast<int64_t>(total_sequence_length),
     static_cast<int64_t>(head_size)});
  // MY_LOG(2) << "present k shape: " << shape2str(present_k_shape) <<
  // std::endl; MY_LOG(2) << "present v shape: " << shape2str(present_v_shape)
  // << std::endl; MY_LOG(2) << "Getting present_key and present_value...\n";
  auto present_k = ctx.GetOutput(0, present_k_shape);
  auto present_k_size = present_k.GetTensorTypeAndShapeInfo().GetElementCount();
  auto present_k_data_type =
    present_k.GetTensorTypeAndShapeInfo().GetElementType();
  DataPtrWrapper present_k_data;
  GetOutputTensorMutableData(present_k_data, present_k_data_type, present_k);
  // MY_LOG(2) << "present_key data: " << present_k_data.toString();

  auto present_v = ctx.GetOutput(1, present_v_shape);
  auto present_v_size = present_v.GetTensorTypeAndShapeInfo().GetElementCount();
  auto present_v_data_type =
    present_v.GetTensorTypeAndShapeInfo().GetElementType();
  DataPtrWrapper present_v_data;
  GetOutputTensorMutableData(present_v_data, present_v_data_type, present_v);
  //__TOC__(ALLOC_OUTPUT)

  // Note(ltp): Using aie kernel when:
  // - prefill phase
  // - USE_AIE_GQO = 1
  // - S <= aie max S length
#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point gqo_compute_start = Clock::now();
#endif
  if (is_prefill && USE_AIE_GQO == 1 && S <= maxSeqLength()) {
    // MY_LOG(2) << "running AIE kernel" << std::endl;
    if (isBf16Model(qkv_data, present_k_data, present_v_data)) {
      auto in_buffer_info = get_tensor_size("bmm1_in1");
      rebind_bmm_params();

      RyzenMM::BufferRef fp32_q_rope_buffer;
      // RyzenMM::BufferRef bf16_q_rope_buffer;
      RyzenMM::BufferRef bf16_k_rope_buffer;
      RyzenMM::BufferRef kv_concat_buf_bf16;
      // RyzenMM::BufferRef bf16_k_rope_padded_buffer;
      uint16_t* bf16_q_rope = nullptr;         // for q buffer padded or not
      uint16_t* bf16_k_rope_padded = nullptr;  // for k buffer padded if needed
      uint16_t* bf16_k_rope_data = nullptr;    // for k buffer no padded

      int iRewindPos = total_seq_len - seq_len;

      uint16_t* k_concat_buf_bf16_p = nullptr;
      uint16_t* v_concat_buf_bf16_p = nullptr;
      std::future<void> init_kv_past_;
      if (iRewindPos) {
        init_kv_past_ = std::async(std::launch::async, [&]() {
          int full_S_padded =
            mha_aie_kernel_info_.try_pad_seq(total_seq_len, maxSeqLength());

          // 1. allocator dest buffer;
          size_t fullkv_size =
            batch_size * kv_num_heads_ * full_S_padded * head_size;
          kv_concat_buf_bf16 = allocator_.AllocateBuffer(
            2 * fullkv_size * sizeof(uint16_t));  // bf16 for K & V
          k_concat_buf_bf16_p = kv_concat_buf_bf16.Data<uint16_t>();
          v_concat_buf_bf16_p =
            kv_concat_buf_bf16.Data<uint16_t>() + fullkv_size;
          memset(k_concat_buf_bf16_p, 0, 2 * fullkv_size * sizeof(uint16_t));

          // |--old(iRewindPos)-----|---new(seq_len)---|--- 0(blank part) -----|
          // |-----------  total_seq_len    -------------|
          // |-------------  full_S_padded   ----------- ------ ----------- ---|

          // 2. convert old kv from fp16 to bf16 and copy to dest buffer
          uint16_t* pask_k_p_base = past_k_data.cast<uint16_t>();
          uint16_t* pask_v_p_base = past_v_data.cast<uint16_t>();
          size_t N1_K_size_old = 1 * 1 * iRewindPos * head_size;
          const std::array<int64_t, 4> N1_K_shape_old = {1, 1, iRewindPos,
                                                         head_size};

          if (present_k_data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
            RyzenMM::BufferRef bf16_buf =
              allocator_.AllocateBuffer(N1_K_size_old * sizeof(uint16_t));

            Ort::BFloat16_t* data_bf16 =
              reinterpret_cast<Ort::BFloat16_t*>(bf16_buf.Data<uint16_t>());
            Ort::Value bf16_kv = Ort::Value::CreateTensor<Ort::BFloat16_t>(
              memory_info, data_bf16, N1_K_size_old, N1_K_shape_old.data(),
              N1_K_shape_old.size());

            // past_sequence_length : 4096
            for (int i = 0; i < N_kv; i++) {
              // convert K
              uint16_t* pask_k_p = pask_k_p_base + i * past_sequence_length *
                                                     head_size;  // i*4096*128
              Ort::Float16_t* data_fp16 =
                reinterpret_cast<Ort::Float16_t*>(pask_k_p);
              Ort::Value fp16_kv = Ort::Value::CreateTensor<Ort::Float16_t>(
                memory_info, data_fp16, N1_K_size_old, N1_K_shape_old.data(),
                N1_K_shape_old.size());

              const OrtValue* kv_inputs[1] = {fp16_kv};
              OrtValue* kv_outputs[1] = {bf16_kv};
              cpu_cast_fp16_to_bf16_op_.Invoke(context, kv_inputs, 1,
                                               kv_outputs, 1);

              // copy converted old k to dest
              size_t offset_old_dst =
                i * full_S_padded * head_size;  // i*full_S_padded*128
              memcpy(k_concat_buf_bf16_p + offset_old_dst,
                     bf16_buf.Data<uint16_t>(),
                     N1_K_size_old * sizeof(uint16_t));

              // next, convert V
              uint16_t* pask_v_p = pask_v_p_base + i * past_sequence_length *
                                                     head_size;  // i*4096*128
              data_fp16 = reinterpret_cast<Ort::Float16_t*>(pask_v_p);
              fp16_kv = Ort::Value::CreateTensor<Ort::Float16_t>(
                memory_info, data_fp16, N1_K_size_old, N1_K_shape_old.data(),
                N1_K_shape_old.size());

              kv_inputs[0] = fp16_kv;
              kv_outputs[0] = bf16_kv;
              cpu_cast_fp16_to_bf16_op_.Invoke(context, kv_inputs, 1,
                                               kv_outputs, 1);

              // copy old v to dest
              memcpy(v_concat_buf_bf16_p + offset_old_dst,
                     bf16_buf.Data<uint16_t>(),
                     N1_K_size_old * sizeof(uint16_t));
            }
          } else {
            for (int i = 0; i < N_kv; i++) {
              // copy converted old k to dest
              size_t offset_old_dst =
                i * full_S_padded * head_size;  // i*full_S_padded*128
              memcpy(k_concat_buf_bf16_p + offset_old_dst,
                     pask_k_p_base + i * past_sequence_length * head_size,
                     N1_K_size_old * sizeof(uint16_t));
              // copy old v to dest
              memcpy(v_concat_buf_bf16_p + offset_old_dst,
                     pask_v_p_base + i * past_sequence_length * head_size,
                     N1_K_size_old * sizeof(uint16_t));
            }
          }
        });
      }

      int S_padded = S;
      if (!aie_supp_seq_flag) {
        S_padded = mha_aie_kernel_info_.try_pad_seq(S, maxSeqLength());
      }

      if (aie_supp_seq_flag)
        bf16_k_rope_data =
          (uint16_t*)((int8_t*)get_fm() + in_buffer_info.first);
      else {
        bf16_k_rope_buffer =
          allocator_.AllocateBuffer(kv_size * sizeof(uint16_t));
        bf16_k_rope_data = (uint16_t*)bf16_k_rope_buffer.Data();
      }

      if (use_aie_rope_) {
        uint16_t* bf16_k_rope_map_ptr = nullptr;
        if (rotary_interleaved_ ||
            mha_aie_kernel_info_.is_nh_aie_supported(N_kv)) {
          //__TIC__(AIERoPEKey)
          bf16_k_rope_map_ptr = rope_aie_execute(k_data_ptr, N_kv, S, H,
                                                 S_padded, true, iRewindPos);
          //__TOC__(AIERoPEKey)
        } else {
          // need to pad and tile for not supported num_head
          // since the supported num_head is enough, just maintain this branch
          //__TIC__(PadKeyToQSize)
          auto bf16_k_rope_or_pad =
            allocator_.AllocateBuffer(q_size * sizeof(uint16_t));
          pad_group_kv_BSNH(*this, (uint16_t*)bf16_k_rope_or_pad.Data(),
                            k_data_ptr, N_q, N_kv, S, H);
          //__TOC__(PadKeyToQSize)
          //__TIC__(AIERoPEKey)
          bf16_k_rope_map_ptr =
            rope_aie_execute((uint16_t*)bf16_k_rope_or_pad.Data(), N_kv, S, H,
                             S_padded, true, iRewindPos);
          //__TOC__(AIERoPEKey)
        }
        // std::cout<<"+++ bf16_k_rope_map_ptr ==
        // 0x"<<std::hex<<bf16_k_rope_map_ptr<<std::dec<<std::endl;

        // maybe copy k data
        if (aie_supp_seq_flag) {
          // no pad, copy all data
          MemCpy(bf16_k_rope_data, bf16_k_rope_map_ptr,
                 kv_size * sizeof(uint16_t));
        } else {
          // backup padded data for k
          /* size_t padded_kv_size = batch_size * kv_num_heads_ * S_padded *
          head_size; bf16_k_rope_padded_buffer =
          allocator_.AllocateBuffer(padded_kv_size * sizeof(uint16_t));
          bf16_k_rope_padded = (uint16_t*)bf16_k_rope_padded_buffer.Data();
          memcpy(bf16_k_rope_padded, bf16_k_rope_map_ptr, padded_kv_size *
          sizeof(uint16_t)); */
          bf16_k_rope_padded = bf16_k_rope_map_ptr;
          // split data for k
          for (auto n = 0; n < N_kv; n++) {
            MemCpy((void*)(bf16_k_rope_data + n * S * H),
                   (void*)(bf16_k_rope_map_ptr + n * S_padded * H),
                   S * H * sizeof(uint16_t));
          }
        }

        // bf16_q_rope_buffer = allocator_.AllocateBuffer(q_size *
        // sizeof(uint16_t)); bf16_q_rope =
        // (uint16_t*)bf16_q_rope_buffer.Data();
        bf16_q_rope =
          rope_aie_execute(q_data_ptr, N_q, S, H, S_padded, false, iRewindPos);
        // false->true? No, must still be false to indicate it's Q!
        // std::cout<<"+++ bf16_q_rope ==
        // 0x"<<std::hex<<bf16_q_rope<<std::dec<<std::endl;
      } else {
        // rope pos ids
        // fix from
        // https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/contrib_ops/cpu/bert/group_query_attention.cc#L146
        std::vector<int64_t> pos_ids(
          iRewindPos ? seq_len : (seq_len == 1 ? batch_size : 1));
        if (iRewindPos) {
          std::iota(pos_ids.begin(), pos_ids.end(), iRewindPos);
        } else {
          if (seq_len == 1) {
            for (int b = 0; b < batch_size; b++) {
              pos_ids[b] = static_cast<int64_t>(seq_len_k[b]);
            }
          } else {
            pos_ids[0] = static_cast<int64_t>(0);
          }
        }

        // shared buffer for q and kv
        auto buffer_size =
          2 * alignTo4096(std::max(q_size, kv_size) * sizeof(uint16_t));

        // process q
        auto buffer_q_buffer = allocator_.AllocateBuffer(buffer_size);
        uint16_t* buffer_q = (uint16_t*)buffer_q_buffer.Data();
        uint16_t* bf16_q_data_transposed =
          buffer_q + buffer_size / (2 * sizeof(uint16_t));
        RecordDuration(Metric::Transpose, [&]() {
          transpose0213(bf16_q_data_transposed, q_data_ptr, B, S, N_q, H,
                        context);
        });
        float* fp32_q_data = reinterpret_cast<float*>(buffer_q);
        RecordDuration(Metric::Casting, [&]() {
          vec_bf16_to_float(fp32_q_data, bf16_q_data_transposed, q_size);
        });
        fp32_q_rope_buffer = allocator_.AllocateBuffer(q_size * sizeof(float));
        auto fp32_q_rope = (float*)fp32_q_rope_buffer.Data();
        RoPE(fp32_q_rope, fp32_q_data, pos_ids.data(), cos_cache, sin_cache, B,
             N_q, S, H, context, iRewindPos);
        // bf16_q_rope_buffer = {};
        bf16_q_rope = (uint16_t*)fp32_q_rope;
        RecordDuration(Metric::Casting, [&]() {
          vec_float32_to_bf16(bf16_q_rope, fp32_q_rope, q_size);
        });

        // process k
        uint16_t* bf16_k_data_transposed =
          buffer_q + buffer_size / (2 * sizeof(uint16_t));
        RecordDuration(Metric::Transpose, [&]() {
          transpose0213(bf16_k_data_transposed, k_data_ptr, B, S, N_kv, H,
                        context);
        });
        float* fp32_k_data = reinterpret_cast<float*>(buffer_q);
        RecordDuration(Metric::Casting, [&]() {
          vec_bf16_to_float(fp32_k_data, bf16_k_data_transposed, kv_size);
        });
        auto fp32_k_rope_buffer =
          allocator_.AllocateBuffer(kv_size * sizeof(float));
        float* fp32_k_rope = (float*)fp32_k_rope_buffer.Data();
        RoPE(fp32_k_rope, fp32_k_data, pos_ids.data(), cos_cache, sin_cache, B,
             N_kv, S, H, context, iRewindPos);
        uint16_t* bf16_k_rope_no_pad = (uint16_t*)bf16_k_rope_data;
        RecordDuration(Metric::Casting, [&]() {
          vec_float32_to_bf16(bf16_k_rope_no_pad, fp32_k_rope, kv_size);
        });
        std::swap(std::vector<float>{}, sin_cache_fp32_);
        std::swap(std::vector<float>{}, cos_cache_fp32_);
      }

      // MY_LOG(2) << "save present k/v." << std::endl;
      /// save present k/v
      //__TIC__(SavePresentKV)
      if (past_present_share_buffer) {
        kv_cache_update_ = std::async(std::launch::async, [=, &memory_info]() {
          size_t K_size = N_kv * seq_len * head_size;

          const std::array<int64_t, 4> K_shape = {1, N_kv, seq_len, head_size};

          // Convert K from BFloat16 to Float16
          Ort::BFloat16_t* curr_k_data_bf16 =
            reinterpret_cast<Ort::BFloat16_t*>(bf16_k_rope_data);
          Ort::BFloat16_t* curr_v_data_bf16 =
            reinterpret_cast<Ort::BFloat16_t*>(v_data_ptr);

          // std::cout << "K : BF16 : ";
          // for (int i = 0; i < 10; ++i) {
          // std::cout << curr_k_data_bf16[i].ToFloat() << " ";
          //  }
          // std::cout << std::endl;
          //  write_to_txt("dump_pref_curr_k_bf16.txt", curr_k_data_bf16,
          //  K_size);

          uint16_t* src_k_data;
          uint16_t* src_v_data;
          RyzenMM::BufferRef cast_buffer_object;

          if (present_k_data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
            // Convert V from BFloat16 to Float16
            size_t V_size = N_kv * seq_len * head_size;
            auto cast_buffer_size =
              K_size * sizeof(Ort::Float16_t) + V_size * sizeof(Ort::Float16_t);
            cast_buffer_object = allocator_.AllocateBuffer(cast_buffer_size);
            uint16_t* cast_buffer = cast_buffer_object.Data<uint16_t>();

            Ort::Float16_t* curr_k_data_fp16 =
              reinterpret_cast<Ort::Float16_t*>(cast_buffer);

            // std::memset(curr_k_data_fp16, 0, K_size *
            // sizeof(Ort::Float16_t));

            Ort::Value curr_k_bf16_v =
              Ort::Value::CreateTensor<Ort::BFloat16_t>(
                memory_info, curr_k_data_bf16, K_size, K_shape.data(),
                K_shape.size());
            Ort::Value curr_k_fp16_v = Ort::Value::CreateTensor<Ort::Float16_t>(
              memory_info, curr_k_data_fp16, K_size, K_shape.data(),
              K_shape.size());

            const OrtValue* k_inputs[1] = {curr_k_bf16_v};
            OrtValue* k_outputs[1] = {curr_k_fp16_v};
            auto k_sync = std::async(std::launch::async, [=]() {
              cpu_cast_bf16_to_fp16_op_.Invoke(context, k_inputs, 1, k_outputs,
                                               1);
            });
            // std::cout << "K : FP16 : ";
            // for (int i = 0; i < 10; ++i) {
            //     std::cout << curr_k_data_fp16[i].ToFloat() << " ";
            // }
            // std::cout << std::endl;
            //  write_to_txt("dump_pref_curr_k_fp16.txt", curr_k_data_fp16,
            //  K_size);
            const std::array<int64_t, 4> V_shape = {1, N_kv, seq_len,
                                                    head_size};

            // std::cout << "V : BF16 : ";
            // for (int i = 0; i < 10; ++i) {
            //     std::cout << curr_v_data_bf16[i].ToFloat() << " ";
            // }
            // std::cout << std::endl;
            //  write_to_txt("dump_pref_curr_v_bf16.txt", curr_v_data_bf16,
            //  V_size);

            Ort::Float16_t* curr_v_data_fp16 =
              reinterpret_cast<Ort::Float16_t*>(&cast_buffer[K_size]);
            // std::memset(curr_v_data_fp16, 0, V_size *
            // sizeof(Ort::Float16_t));

            Ort::Value curr_v_bf16_v =
              Ort::Value::CreateTensor<Ort::BFloat16_t>(
                memory_info, curr_v_data_bf16, V_size, V_shape.data(),
                V_shape.size());
            Ort::Value curr_v_fp16_v = Ort::Value::CreateTensor<Ort::Float16_t>(
              memory_info, curr_v_data_fp16, V_size, V_shape.data(),
              V_shape.size());

            const OrtValue* v_inputs[1] = {curr_v_bf16_v};
            OrtValue* v_outputs[1] = {curr_v_fp16_v};
            cpu_cast_bf16_to_fp16_op_.Invoke(context, v_inputs, 1, v_outputs,
                                             1);
            k_sync.wait();
            // std::cout << "V : FP16 : ";
            // for (int i = 0; i < 10; ++i) {
            //     std::cout << curr_v_data_bf16[i].ToFloat() << " ";
            // }
            // std::cout << std::endl;
            //  write_to_txt("dump_pref_curr_v_fp16.txt", curr_v_data_fp16,
            //  V_size);
            src_k_data = (uint16_t*)curr_k_data_fp16;
            src_v_data = (uint16_t*)curr_v_data_fp16;
          } else {
            src_k_data = (uint16_t*)curr_k_data_bf16;
            src_v_data = (uint16_t*)curr_v_data_bf16;
          }

          // Enable shared kv cache only if custom alloc is unavailable
          // As of now, custom alloc query is not available in gqo, hence
          // reusing the same macro to disable shared kv cache
          bool use_shared_cache = !with_custom_allocator;
#ifndef ONNX_UTILS_ENABLE_PROJECT_SHARED_MEMORY
          use_shared_cache = false;
#endif  // ONNX_UTILS_ENABLE_PROJECT_SHARED_MEMORY
          auto k_cache_src_p = use_shared_cache
                                 ? (uint16_t*)shared_k_cache_
                                 : present_k_data.cast<uint16_t>();
          auto v_cache_src_p = use_shared_cache
                                 ? (uint16_t*)shared_v_cache_
                                 : present_v_data.cast<uint16_t>();
          save_present_kv_to_shared_buffer(
            k_cache_src_p, v_cache_src_p, past_k_data.cast<uint16_t>(),
            past_v_data.cast<uint16_t>(), iRewindPos, src_k_data, src_v_data,
            N_kv, 1, past_k_shape[2], seq_len, head_size);
          // std::cout << "prK : FP16 : ";
          // auto* tmp_k_ptr =
          // (Ort::Float16_t*)present_k_data.cast<uint16_t>(); for (int i = 0;
          // i < 10; ++i) {
          //     std::cout << tmp_k_ptr[i].ToFloat() << " ";
          // }
          // std::cout << std::endl;

          // std::cout << "prV : FP16 : ";
          // auto* tmp_v_ptr =
          // (Ort::Float16_t*)present_v_data.cast<uint16_t>(); for (int i = 0;
          // i < 10; ++i) {
          //     std::cout << tmp_v_ptr[i].ToFloat() << " ";
          // }
          // std::cout << std::endl;
          //  write_to_txt("dump_pref_present_k_fp16.txt",
          //  (Ort::Float16_t*)present_k_data.cast<uint16_t>(),
          //  N_kv*past_k_shape[2]*head_size);
          //  write_to_txt("dump_pref_present_v_fp16.txt",
          //  (Ort::Float16_t*)present_v_data.cast<uint16_t>(), N_kv*
          //  past_k_shape[2] * head_size);
          cast_buffer_object = {};
        });
      } else {
        for (int n = 0; n < N_kv; n++) {
          int offset_dst = n * S * H;
          int offset_src = group_num * n * S * H;
          MemCpy(present_k_data.cast<uint16_t>() + offset_dst,
                 bf16_k_rope_data + offset_src, S * H * sizeof(uint16_t));
        }
        MemCpy(present_v_data.cast<uint16_t>(), v_data_ptr,
               kv_size * sizeof(uint16_t));
      }
      //__TOC__(SavePresentKV)

      if (iRewindPos == 0) {  // original mode
        //__TIC__(AllocFillAttnMask)
        size_t attention_mask_size = B * 1 * S_padded * S_padded;
        assert(atten_mask_provider_ != nullptr);
        auto bf16_attention_mask =
          atten_mask_provider_->get_atten_mask(S_padded);
        //__TOC__(AllocFillAttnMask)

        // any other S in between need pad.
        if (aie_supp_seq_flag) {
          std::vector<int64_t> q_shape_transposed{B, N_q, S, H};
          /// Q K V tensor for aie kernel
          OrtTensor qTensor = {q_shape_transposed, q_size, (void*)bf16_q_rope};
          OrtTensor kTensor = {q_shape_transposed, q_size,
                               (void*)bf16_k_rope_data};
          OrtTensor vTensor = {q_shape_transposed, q_size, (void*)v_data_ptr};

          OrtTensor attention_mask = {{B, 1, S_padded, S_padded},
                                      attention_mask_size,
                                      bf16_attention_mask.Data()};
          //__TIC__(AIECompute)
          const_cast<AMDGQOKernel*>(this)->aie_execute(
            qTensor, kTensor, vTensor, attention_mask, iRewindPos);
          //__TOC__(AIECompute)
        } else {
          //__TIC__(AllocAndPadTensor)
          std::vector<int64_t> io_padded_shape{B, N_q, S_padded, H};
          std::vector<int64_t> rpb_padded_shape{B, 1, S_padded, S_padded};
          size_t io_padded_size = B * N_q * S_padded * H;
          size_t rpb_padded_size = B * S_padded * S_padded;

          const auto v_padded_bf16 =
            allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));
          /* const auto rpb_padded_bf16 =
            allocator_.AllocateBuffer(rpb_padded_size * sizeof(uint16_t)); */
          const auto output_padded_bf16 =
            allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));

          try_pad_qkv(*this, v_padded_bf16.Data<uint16_t>(), v_data_ptr, N_kv,
                      S, S_padded, H);
          // try_pad_mask(rpb_padded_bf16, bf16_attention_mask, S, S_padded);
          // pad_rpb(bf16_attention_mask, rpb_padded_bf16, S, S_padded);

          OrtTensor v_padded_tensor = {io_padded_shape, io_padded_size,
                                       (void*)v_padded_bf16.Data()};
          OrtTensor rpb_padded_tensor = {rpb_padded_shape, rpb_padded_size,
                                         bf16_attention_mask.Data()};
          OrtTensor output_padded_tensor = {io_padded_shape, io_padded_size,
                                            (void*)output_padded_bf16.Data()};

          // no need to pad for q and k when using aie rope
          if (use_aie_rope_) {
            /* const auto q_padded_bf16 =
              allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));
            const auto k_padded_bf16 =
            allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t)); */

            /* pad_qkv(bf16_q_rope, q_padded_bf16.Data<uint16_t>(), S, S_padded,
            N_q, H); try_pad_qkv(k_padded_bf16.Data<uint16_t>(),
            bf16_k_rope_data, N_kv, S, S_padded, H); */

            OrtTensor q_padded_tensor = {io_padded_shape, io_padded_size,
                                         (void*)bf16_q_rope};
            OrtTensor k_padded_tensor = {io_padded_shape, io_padded_size,
                                         (void*)bf16_k_rope_padded};
            //__TOC__(AllocAndPadTensor)

            //__TIC__(AIEComputePad)
            const_cast<AMDGQOKernel*>(this)->aie_execute(
              q_padded_tensor, k_padded_tensor, v_padded_tensor,
              rpb_padded_tensor, iRewindPos);
            //__TOC__(AIEComputePad)
          } else {
            const auto q_padded_bf16 =
              allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));
            const auto k_padded_bf16 =
              allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));

            pad_qkv(*this, bf16_q_rope, q_padded_bf16.Data<uint16_t>(), S,
                    S_padded, N_q, H);
            try_pad_qkv(*this, k_padded_bf16.Data<uint16_t>(), bf16_k_rope_data,
                        N_kv, S, S_padded, H);

            OrtTensor q_padded_tensor = {io_padded_shape, io_padded_size,
                                         (void*)q_padded_bf16.Data()};
            OrtTensor k_padded_tensor = {io_padded_shape, io_padded_size,
                                         (void*)k_padded_bf16.Data()};
            //__TOC__(AllocAndPadTensor)

            //__TIC__(AIEComputePad)
            const_cast<AMDGQOKernel*>(this)->aie_execute(
              q_padded_tensor, k_padded_tensor, v_padded_tensor,
              rpb_padded_tensor, iRewindPos);
            //__TOC__(AIEComputePad)
          }
        }
      } else {  // iRewindPos != 0

        if (init_kv_past_.valid()) {
          init_kv_past_.wait();
        }
        assert(k_concat_buf_bf16_p && v_concat_buf_bf16_p);

        /* still need pad k & q!
           for q, original pad (S->S_Padded) may not be same as current
           (S->total_seq_len_Padded) */

        int old_S_padded = S_padded;
        int full_S_padded =
          mha_aie_kernel_info_.try_pad_seq(total_seq_len, maxSeqLength());
        size_t fullkv_size =
          batch_size * kv_num_heads_ * full_S_padded * head_size;

        // |--old(iRewindPos)-------|---new(seq_len)---|--- 0(blank part) -----|
        // |-----------  total_seq_len    -------------|
        // |-------------  full_S_padded     ----------- ------ ----------- ---|

        // copy new kv in bf16 format to dest buffer;
        size_t N1_K_size_new =
          1 * 1 * seq_len * head_size;  // batch==1, each piece in N_kv =1
        for (int i = 0; i < N_kv; i++) {
          size_t offset_new_dst = (i * full_S_padded + iRewindPos) *
                                  head_size;  // no need *sizeof(uint16_t) here
          size_t offset_new_src = i * seq_len * head_size;
          MemCpy(k_concat_buf_bf16_p + offset_new_dst,
                 bf16_k_rope_data + offset_new_src,
                 N1_K_size_new * sizeof(uint16_t));
          MemCpy(v_concat_buf_bf16_p + offset_new_dst,
                 v_data_ptr + offset_new_src, N1_K_size_new * sizeof(uint16_t));
        }

        size_t attention_mask_size = B * 1 * full_S_padded * full_S_padded;
        assert(atten_mask_provider_ != nullptr);
        auto bf16_attention_mask = atten_mask_provider_->get_atten_mask(
          seq_len, total_seq_len, full_S_padded);
        //__TOC__(AllocFillAttnMask)

        // always need pad in this iRewindPos !=0 case
        //__TIC__(AllocAndPadTensor)
        std::vector<int64_t> io_padded_shape{B, N_q, full_S_padded, H};
        std::vector<int64_t> rpb_padded_shape{B, 1, full_S_padded,
                                              full_S_padded};
        size_t io_padded_size = B * N_q * full_S_padded * H;
        size_t rpb_padded_size = B * full_S_padded * full_S_padded;

        const auto output_padded_bf16 =
          allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));

        OrtTensor k_padded_tensor = {io_padded_shape, io_padded_size,
                                     (void*)k_concat_buf_bf16_p};
        OrtTensor v_padded_tensor = {io_padded_shape, io_padded_size,
                                     (void*)v_concat_buf_bf16_p};
        OrtTensor rpb_padded_tensor = {rpb_padded_shape, rpb_padded_size,
                                       bf16_attention_mask.Data()};
        // only for debug:
        // importKVFull_aie(k_padded_bf16.Data<uint16_t>(),
        // v_padded_bf16.Data<uint16_t>() );

        RyzenMM::BufferRef q_padded_bf16;
        if (!use_aie_rope_ ||
            (use_aie_rope_ && old_S_padded != full_S_padded)) {
          q_padded_bf16 =
            allocator_.AllocateBuffer(io_padded_size * sizeof(uint16_t));
        }

        if (!use_aie_rope_) {
          pad_qkv(*this, bf16_q_rope, q_padded_bf16.Data<uint16_t>(), S,
                  full_S_padded, N_q, H);
        } else if (old_S_padded != full_S_padded) {
          pad_q(*this, bf16_q_rope, q_padded_bf16.Data<uint16_t>(), S,
                old_S_padded, full_S_padded, N_q, H);
        }
        OrtTensor q_padded_tensor = {
          io_padded_shape, io_padded_size,
          (use_aie_rope_ && (old_S_padded == full_S_padded))
            ? (void*)bf16_q_rope
            : q_padded_bf16.Data()};
        const_cast<AMDGQOKernel*>(this)->aie_execute(
          q_padded_tensor, k_padded_tensor, v_padded_tensor, rpb_padded_tensor,
          iRewindPos);
      }
      //__TIC__(TransposeOut)
      //__TOC__(TransposeOut)

      bf16_k_rope_buffer = {};
      kv_concat_buf_bf16 = {};
      // bf16_k_rope_padded_buffer = {};

    } else {
      throw std::runtime_error(
        "Not supported now, only support QKV with bfloat16 as inputs.");
    }

  } else {
    // MY_LOG(2) << "running ORT kernel" << std::endl;
    if (isBf16Model(qkv_data, present_k_data, present_v_data)) {
      //__TIC__(ORTCompute)
      //__TIC__(ORTKernelAllocInput)

      // inputs: q, k, v, past_key and past_value, relative_postion_bias
      auto float_q_data_conveter =
        allocator_.AllocateBuffer(q_size * sizeof(float));
      auto float_k_data_conveter =
        allocator_.AllocateBuffer(kv_size * sizeof(float));
      auto float_v_data_conveter =
        allocator_.AllocateBuffer(kv_size * sizeof(float));
      auto float_pask_k_data_conveter =
        allocator_.AllocateBuffer(past_k_size * sizeof(float));
      auto float_past_v_data_conveter =
        allocator_.AllocateBuffer(past_v_size * sizeof(float));
      //__TOC__(ORTKernelAllocInput)

      //__TIC__(ORTKernelAllocOutput)
      // outputs
      int output_size = N_q * S * H;
      DataPtrWrapper output_data;
      auto float_output_data_conveter =
        allocator_.AllocateBuffer(output_size * sizeof(float));
      auto float_present_k_data_converter =
        allocator_.AllocateBuffer(present_k_size * sizeof(float));
      auto float_present_v_data_converter =
        allocator_.AllocateBuffer(present_v_size * sizeof(float));

      //__TOC__(ORTKernelAllocOutput)
      Ort::MemoryInfo info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      //__TIC__(ORTKernelInputBf16ToFloat32)
      RecordDuration(Metric::Casting, [&]() {
        vec_bf16_to_float(float_q_data_conveter.Data<float>(), q_data_ptr,
                          q_size);
        vec_bf16_to_float(float_k_data_conveter.Data<float>(), k_data_ptr,
                          kv_size);
        vec_bf16_to_float(float_v_data_conveter.Data<float>(), v_data_ptr,
                          kv_size);
      });

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      // In hybrid flow, all tensors are fp16 format, so we need to convert
      // them to fp32
      if (past_present_share_buffer) {
        for (int n = 0; n < N_kv; n++) {
          int offset = n * past_sequence_length * head_size;
          int convert_size = seq_len_k[0] * head_size;
          RecordDuration(Metric::Casting, [&]() {
            if (present_k_data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
              vec_bf16_to_float(
                float_pask_k_data_conveter.Data<float>() + offset,
                past_k_data.cast<uint16_t>() + offset, convert_size);
              vec_bf16_to_float(
                float_past_v_data_conveter.Data<float>() + offset,
                past_v_data.cast<uint16_t>() + offset, convert_size);
            } else {
              vec_fp16_to_float(
                float_pask_k_data_conveter.Data<float>() + offset,
                past_k_data.cast<uint16_t>() + offset, convert_size);
              vec_fp16_to_float(
                float_past_v_data_conveter.Data<float>() + offset,
                past_v_data.cast<uint16_t>() + offset, convert_size);
            }
          });
        }
      } else {
        throw std::runtime_error(
          "In Hybrid Flow, GQO only support past_kv with shared buffer.");
      }
#else
      // Here, all tensors are bf16 format, so we need to convert them to
      // fp32
      vec_bf16_to_float(float_q_data_conveter, q_data_ptr, q_size);
      vec_bf16_to_float(float_k_data_conveter, k_data_ptr, kv_size);
      vec_bf16_to_float(float_v_data_conveter, v_data_ptr, kv_size);
      if (past_present_share_buffer) {
        for (int n = 0; n < N_kv; n++) {
          int offset = n * past_sequence_length * head_size;
          int convert_size = seq_len_k[0] * head_size;
          vec_bf16_to_float(float_pask_k_data_conveter.Data<float>() + offset,
                            past_k_data.cast<uint16_t>() + offset,
                            convert_size);
          vec_bf16_to_float(float_past_v_data_conveter.Data<float>() + offset,
                            past_v_data.cast<uint16_t>() + offset,
                            convert_size);
        }
      } else {
        vec_bf16_to_float(float_pask_k_data_conveter.Data<float>(),
                          past_k_data.cast<uint16_t>(), past_k_size);
        vec_bf16_to_float(float_past_v_data_conveter.Data<float>(),
                          past_v_data.cast<uint16_t>(), past_v_size);
      }
#endif
      //__TOC__(ORTKernelInputBf16ToFloat32)

      // Create single Ort tensors
      //__TIC__(ORTKernelCreateInputOrtTensorValue)
      auto t = ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      std::vector<int64_t> q_shape{B, S, N_q * H};
      std::vector<int64_t> k_shape{B, S, N_kv * H};
      std::vector<int64_t> v_shape{B, S, N_kv * H};
      Ort::Value fp_q = Ort::Value::CreateTensor<float>(
        info, float_q_data_conveter.Data<float>(), q_size, q_shape.data(),
        q_shape.size());
      Ort::Value fp_k = Ort::Value::CreateTensor<float>(
        info, float_k_data_conveter.Data<float>(), kv_size, k_shape.data(),
        k_shape.size());
      Ort::Value fp_v = Ort::Value::CreateTensor<float>(
        info, float_v_data_conveter.Data<float>(), kv_size, v_shape.data(),
        v_shape.size());
      Ort::Value fp_p_k = Ort::Value::CreateTensor<float>(
        info, float_pask_k_data_conveter.Data<float>(), past_k_size,
        past_k_shape.data(), past_k_shape.size());
      Ort::Value fp_p_v = Ort::Value::CreateTensor<float>(
        info, float_past_v_data_conveter.Data<float>(), past_v_size,
        past_v_shape.data(), past_v_shape.size());
      //__TOC__(ORTKernelCreateInputOrtTensorValue)
      const OrtValue* inputs[9] = {fp_q,         fp_k,      fp_v,
                                   fp_p_k,       fp_p_v,    seqlens_k,
                                   total_seqlen, cos_cache, sin_cache};
      //__TIC__(ORTKernelCreateOutputOrtTensorValue)
      Ort::Value fp_out = Ort::Value::CreateTensor<float>(
        info, float_output_data_conveter.Data<float>(), output_size,
        output_shape.data(), output_shape.size());
      Ort::Value fp_present_key = Ort::Value::CreateTensor<float>(
        info, float_present_k_data_converter.Data<float>(), present_k_size,
        present_k_shape.data(), present_k_shape.size());
      Ort::Value fp_present_value = Ort::Value::CreateTensor<float>(
        info, float_present_v_data_converter.Data<float>(), present_v_size,
        present_v_shape.data(), present_v_shape.size());
      //__TOC__(ORTKernelCreateOutputOrtTensorValue)

      OrtValue* outputs[3] = {fp_out, fp_present_key, fp_present_value};

      //__TIC__(ORTBuiltInKernelCompute)
      gqo_built_in.Invoke(context, inputs, 9, outputs, 3);
      //__TOC__(ORTBuiltInKernelCompute)

      if (!use_aie_rope_) {
        std::swap(std::vector<float>{}, sin_cache_fp32_);
        std::swap(std::vector<float>{}, cos_cache_fp32_);
      }

      //__TIC__(ORTOutputFloat32ToBf16)
      /// convert float32 output to bfloat16
      output_ptr1 = allocator_.AllocateBuffer(output_size * sizeof(uint16_t));

      RecordDuration(Metric::Casting, [&]() {
        vec_float32_to_bf16((uint16_t*)output_ptr1.Data(),
                            float_output_data_conveter.Data<float>(),
                            output_size);
      });
      mm_inp = static_cast<const uint16_t*>(output_ptr1.Data());
      /*
            if (ENV_PARAM(USE_AIE_GQO) == 1) {
              int past_seq_len = past_k_shape[2];
              int present_seq_len = present_k_shape[2];
              int num_batch = get_best_parallel_batch(S);
              KVCacheData kv_cache = {past_k_data.cast<uint16_t>(),
                                      float_present_k_data_converter,
                                      present_k_data.cast<uint16_t>(),
                                      past_v_data.cast<uint16_t>(),
                                      float_present_v_data_converter,
                                      present_v_data.cast<uint16_t>(),
                                      past_seq_len * head_size,
                                      present_seq_len * head_size,
                                      head_size};
              ctx.ParallelFor(KV_cache_copy,
         static_cast<size_t>(kv_num_heads_), num_batch, &kv_cache); } else {
      */
#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
      if (past_present_share_buffer) {
        for (int n = 0; n < N_kv; n++) {
          int offset = n * past_sequence_length * head_size;
          int convert_size = total_seq_len * head_size;
          RecordDuration(Metric::Casting, [&]() {
            if (present_k_data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
              vec_float32_to_bf16(
                present_k_data.cast<uint16_t>() + offset,
                float_present_k_data_converter.Data<float>() + offset,
                convert_size);
              vec_float32_to_bf16(
                present_v_data.cast<uint16_t>() + offset,
                float_present_v_data_converter.Data<float>() + offset,
                convert_size);
            } else {
              vec_float32_to_fp16(
                present_k_data.cast<uint16_t>() + offset,
                float_present_k_data_converter.Data<float>() + offset,
                convert_size);
              vec_float32_to_fp16(
                present_v_data.cast<uint16_t>() + offset,
                float_present_v_data_converter.Data<float>() + offset,
                convert_size);
            }
          });
        }
      } else {
        throw std::runtime_error(
          "In Hybrid Flow, GQO only support past_kv with shared buffer.");
      }
#else
      if (past_present_share_buffer) {
        for (int n = 0; n < N_kv; n++) {
          int offset = n * past_sequence_length * head_size;
          int convert_size = total_seq_len * head_size;
          vec_float32_to_bf16(
            present_k_data.cast<uint16_t>() + offset,
            float_present_k_data_converter.Data<float>() + offset,
            convert_size);
          vec_float32_to_bf16(
            present_v_data.cast<uint16_t>() + offset,
            float_present_v_data_converter.Data<float>() + offset,
            convert_size);
        }
      } else {
        vec_float32_to_bf16(present_k_data.cast<uint16_t>(),
                            float_present_k_data_converter.Data<float>(),
                            present_k_size);
        vec_float32_to_bf16(present_v_data.cast<uint16_t>(),
                            float_present_v_data_converter.Data<float>(),
                            present_v_size);
      }
#endif

      //      }
      //__TOC__(ORTOutputFloat32ToBf16)

      //__TIC__(ORTMemoryFree)
      //__TIC__(ORTMemoryFreeInput)
      // place holder
      //__TOC__(ORTMemoryFreeInput)
      //__TOC__(ORTMemoryFree)

      //__TOC__(ORTCompute)
      // MY_LOG(2) << "running ORT kernel^^^^^^^^^^^^^^^^^^^^^" << std::endl;
    } else {
      throw std::runtime_error(
        "Not supported now, only support QKV with bfloat16 as inputs.");
    }
  }

  v_data_ptr = nullptr;
#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point gqo_compute_end = Clock::now();
#endif
  //__TOC__(Compute)
  // MY_LOG(2) << "- AMD GQA compute done ...\n";
  // MY_LOG(2) << "- AMD Matmul nbits compute start ...\n";
  // MatmulNbits inputs
  auto input_w = ctx.GetInput(7);
  auto input_s = ctx.GetInput(8);
  auto dimension_w = input_w.GetTensorTypeAndShapeInfo().GetShape();
  auto dimension_s = input_s.GetTensorTypeAndShapeInfo().GetShape();
  // Matmul Nbits

  // auto dimensions_out = qkv_shape;
  // dimensions_out[2] = k_n;
  // auto output = ctx.GetOutput(0, dimensions_out);
  // const uint8_t* weights = m_weights.GetTensorData<uint8_t>();
  // const float* scales = m_scales.GetTensorData<float>();

  std::vector<int64_t> out_shape;
  for (unsigned i = 0; i < (qkv_shape.size() - 1); i++)
    out_shape.push_back(qkv_shape[i]);

  out_shape.push_back(n_sizes_[cnt][1]);
  auto output_tensor = ctx.GetOutput(2, {out_shape.begin(), out_shape.end()});
  auto out = output_tensor.GetTensorMutableData<uint16_t>();
  auto output_shape1 = output_tensor.GetTensorTypeAndShapeInfo().GetShape();
  auto out_cnt = output_tensor.GetTensorTypeAndShapeInfo().GetElementCount();
  uint16_t* out_ptr;
  bool output_cast =
    !output_cast_indices_.empty() && output_cast_indices_.size() == 3;

  if (output_cast) {
    npu_output_.resize(out_cnt);
    out_ptr = (uint16_t*)npu_output_.data();
    output_cast = true;

  } else
    out_ptr = (uint16_t*)out;

  if (is_prefill && USE_AIE_GQO == 1 && S <= maxSeqLength()) {
    matmul_nbits_aie_execute(bmm2_outputs, out_ptr, output_shape1,
                             n_sizes_[cnt], grp_sizes_[cnt], cnt);
  } else {
    matmul_nbits_aie_execute1(mm_inp, out_ptr, output_shape1, n_sizes_[cnt],
                              grp_sizes_[cnt], cnt);
  }

#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point o_proj_end = Clock::now();
#endif
  if (useExternalData()) {
    loadData();
  }
  if (output_cast) {
    RecordDuration(Metric::Casting, [&]() {
      Ort::Value output_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
        memory_info, npu_output_.data(), out_cnt, output_shape1.data(),
        output_shape1.size());
      const OrtValue* bf16_output[1] = {output_bf16};
      OrtValue* fp16_output[1] = {output_tensor};
      cpu_cast_bf16_to_fp16_op_.Invoke(context, bf16_output, 1, fp16_output, 1);
    });
  }
  // MY_LOG(2) << "- AMD GQO compute done ...\n";
  output_ptr1 = {};
  if (kv_cache_update_.valid()) {
    RecordDuration(Metric::KVCacheUpdate, [&]() { kv_cache_update_.wait(); });
  }

  // releasing this buffers after `kv_cache_update_` because it might have a
  // reference to the buffer
  //
  v_data_buffer = {};

#ifdef NPU_GQO_PROFILE_EN
  const Clock::time_point output_format_end = Clock::now();

  const Duration setup_duration = input_format_start - compute_start;
  const Duration input_format_duration = gqo_compute_start - input_format_start;
  const Duration gqo_execute_duration = gqo_compute_end - gqo_compute_start;
  const Duration oproj_execute_duration = o_proj_end - gqo_compute_end;
  const Duration output_format_duration = output_format_end - o_proj_end;

  measurements_.at(EventID::SETUP_ID) += setup_duration;
  measurements_.at(EventID::INPUT_FORMAT_ID) += input_format_duration;
  measurements_.at(EventID::OUTPUT_FORMAT_ID) += output_format_duration;
  measurements_.at(EventID::GQO_EXECUTE_ID) += gqo_execute_duration;
  measurements_.at(EventID::OPROJ_EXECUTE_ID) += oproj_execute_duration;
#endif
  if (input_cast) std::vector<Ort::BFloat16_t>().swap(npu_qkv_input_);
  if (output_cast) std::vector<Ort::BFloat16_t>().swap(npu_output_);

  if (useExternalData()) {
    unloadData();
  }

  // to avoid unnecessary re-binding
  rebind_[op_type_] = false;
  // rebind_gqo_ = false;

  if (freeAfterPrefill(name())) {
    rope_inbos_.clear();
    rope_outbos_.clear();
    bmm1_inputs.clear();
    bmm1_outputs.clear();
    bmm2_inputs.clear();
    bmm2_outputs.clear();
    rope_.reset();
    bmm1_.reset();
    bmm2_.reset();
    softmax_.reset();
    if (lastNode(name()) && getPrefillBufferRelease(npu_kernel_size)) {
      inter_buffer_release();
    }
  }
}

void AMDGQOKernel::setUseAieRope(
  const std::unordered_map<std::string, std::string>& session_configs) {
  const auto& value = session_configs.at("hybrid_dbg_use_aie_rope");
  if (!value.empty()) {
    use_aie_rope_ = value == "1";
  }
}

}  // namespace ryzenai::onnx_utils
