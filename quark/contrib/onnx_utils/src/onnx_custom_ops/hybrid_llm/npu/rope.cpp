// Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

#include "common.hpp"

#ifdef _WIN32
#include <malloc.h>
#define ALIGNED_MALLOC(size, align) _aligned_malloc(size, align)
#define ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
#include <cstdlib>
#define ALIGNED_MALLOC(size, align) aligned_alloc(align, size)
#define ALIGNED_FREE(ptr) free(ptr)
#endif

namespace ryzenai::onnx_utils {

using bf16 = ryzenai::dynamic_dispatch::meta_types::bfloat16;
using RopeOp = ryzenai::dynamic_dispatch::transformer::RoPE<bf16, bf16, bf16>;
using NPUBufferSpan = ::NPUBufferSpan;

static size_t align_up(size_t val, size_t align) {
  return (val + align - 1) & ~(align - 1);
}

// FP16 ↔ BF16 conversion (single value, bit-level)
static inline uint16_t fp16_to_bf16(uint16_t fp16) {
  float f = Ort::Float16_t::FromBits(fp16).ToFloat();
  return ryzenai::float_to_bfloat16(f);
}

static inline uint16_t bf16_to_fp16(uint16_t bf16_val) {
  float f = ryzenai::bfloat16_to_float(bf16_val);
  return Ort::Float16_t(f).val;
}

// Convert float to the output dtype (BF16 or FP16)
static inline uint16_t float_to_dtype(float f, bool is_bf16) {
  if (is_bf16) return ryzenai::float_to_bfloat16(f);
  return Ort::Float16_t(f).val;
}

// Convert input dtype (BF16 or FP16) to float
static inline float dtype_to_float(uint16_t v, bool is_bf16) {
  if (is_bf16) return ryzenai::bfloat16_to_float(v);
  return Ort::Float16_t::FromBits(v).ToFloat();
}

// [B,M,K] → [M,B,K] in-place
static void yz_transpose(uint16_t* ptr, int B, int M, int K) {
  std::vector<uint16_t> tmp(ptr, ptr + (size_t)B * M * K);
  for (int i = 0; i < B; i++) {
    for (int j = 0; j < M; j++) {
      for (int k = 0; k < K; k++) {
        ptr[j * (B * K) + i * K + k] = tmp[i * (M * K) + j * K + k];
      }
    }
  }
}

void AMDRoPEKernel::extractCosSinFP32(
  const void* cos_data, const void* sin_data, ONNXTensorElementDataType dtype,
  int64_t max_seq, int64_t half_dim
) {
  max_context_size_ = max_seq;
  half_rotary_dim_ = half_dim;

  // Store in the shared cache — another instance with the same cache_name_
  // may have already populated it.
  auto& c = cache();
  if (!c.cos_fp32.empty()) return;

  c.cos_fp32.resize(max_seq * half_dim);
  c.sin_fp32.resize(max_seq * half_dim);
  if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    auto* c16 = static_cast<const Ort::Float16_t*>(cos_data);
    auto* s16 = static_cast<const Ort::Float16_t*>(sin_data);
    for (int64_t i = 0; i < max_seq * half_dim; i++) {
      c.cos_fp32[i] = static_cast<float>(c16[i]);
      c.sin_fp32[i] = static_cast<float>(s16[i]);
    }
  } else {
    auto* cf = static_cast<const float*>(cos_data);
    auto* sf = static_cast<const float*>(sin_data);
    std::copy(cf, cf + max_seq * half_dim, c.cos_fp32.data());
    std::copy(sf, sf + max_seq * half_dim, c.sin_fp32.data());
  }
}

AMDRoPEKernel::AMDRoPEKernel(
  const OrtKernelInfo* k_info,
  const std::unordered_map<std::string, std::string>& session_configs
)
  : NpuOp(k_info, session_configs), ss_(session_configs) {
  Ort::ConstKernelInfo info{k_info};

  setMaxSeqLength(session_configs);
  setContinueOnException(session_configs);
  init_prompt_size_ = getInitPromptSize(session_configs);

  try {
    num_heads_ = info.GetAttribute<int64_t>("num_heads");
  } catch (const Ort::Exception&) {
    num_heads_ = 0;
  }
  try {
    interleaved_ = info.GetAttribute<int64_t>("interleaved") != 0;
  } catch (const Ort::Exception&) {
    interleaved_ = false;
  }
  try {
    rotary_embedding_dim_ = info.GetAttribute<int64_t>("rotary_embedding_dim");
  } catch (const Ort::Exception&) {
    rotary_embedding_dim_ = 0;
  }

  float scale = 1.0f;
  try {
    scale = info.GetAttribute<float>("scale");
  } catch (const Ort::Exception&) {
  }
  if (scale != 1.0f) {
    throw std::invalid_argument(
      "com.ryzenai::RotaryEmbedding does not support scale=" +
      std::to_string(scale) + " (only 1.0)"
    );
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
    output_cast_indices_ = {0};
  }

  // Key for shared cache — all RoPE instances referencing the same cos_cache
  // initializer share one CacheData entry in State::caches.
  cache_name_ = info.GetInputName(2);

  // Read cos/sin cache constants so initHeavyPhase can run without ORT context
  int is_cos_const = 0, is_sin_const = 0;
  auto const_cos = info.GetTensorConstantInput(2, &is_cos_const);
  auto const_sin = info.GetTensorConstantInput(3, &is_sin_const);
  if (is_cos_const && is_sin_const && const_cos && const_sin) {
    auto cos_shape = const_cos.GetTensorTypeAndShapeInfo().GetShape();
    int64_t half_dim = cos_shape[cos_shape.size() - 1];
    if (head_size_ == 0) head_size_ = half_dim * 2;
    if (rotary_embedding_dim_ == 0 || rotary_embedding_dim_ > head_size_)
      rotary_embedding_dim_ = head_size_;
    extractCosSinFP32(
      const_cos.GetTensorRawData(), const_sin.GetTensorRawData(),
      const_cos.GetTensorTypeAndShapeInfo().GetElementType(), cos_shape[0],
      half_dim
    );
  }
}

AMDRoPEKernel::KernelData::~KernelData() {
  rope.reset();
  if (input_host) {
    ALIGNED_FREE(input_host);
    input_host = nullptr;
  }
  if (wts_host) {
    ALIGNED_FREE(wts_host);
    wts_host = nullptr;
  }
  if (output_host) {
    ALIGNED_FREE(output_host);
    output_host = nullptr;
  }
}

// No manual cleanup needed — KernelData has its own destructor and the
// shared_ptr<State> ref-count releases resources when the last session
// holding the state is destroyed.  No race: ORT destroys kernels
// single-threaded within a session, and cross-session isolation is
// handled by shared_ptr ref-counting.
AMDRoPEKernel::~AMDRoPEKernel() = default;

void AMDRoPEKernel::initHeavyPhase() {
  auto& k = kernel();
  if (k.init_done || num_heads_ == 0 || cache().cos_fp32.empty()) return;

  auto& c = cache();
  int64_t N = num_heads_;
  int64_t H = head_size_;
  int64_t max_seq = max_context_size_;
  int64_t half_dim = half_rotary_dim_;

  // Create DD RoPE op for this head_size config.
  std::map<std::string, std::any> attr;
  attr["op_version"] = std::string("v2");
  attr["transpose"] = std::string("input");
  attr["is_interleaved"] = interleaved_;
  attr["max_context_size"] = static_cast<int>(max_seq);
  attr["hidden_dim"] = static_cast<int>(H);
  attr["rotary_embedding_dim"] = static_cast<int>(rotary_embedding_dim_);
  attr["inner_dim_padding"] = true;

  k.rope = std::make_unique<RopeOp>(true, attr);

  // Buffer sized to max of init_prompt_size and 4096.  The DD kernel's
  // transaction binaries require buffers sized for the max supported M
  // (format_input pads to internal block sizes that depend on buf_M).
  k.buf_M = std::max(init_prompt_size_, static_cast<size_t>(4096));
  size_t buf_M = k.buf_M;
  std::vector<size_t> a_shape = {(size_t)N, buf_M, (size_t)H};
  std::vector<size_t> cs_shape = {1, buf_M, (size_t)half_dim};

  ::Tensor act_t = {nullptr, a_shape, "bfloat16"};
  ::Tensor cos_t = {c.cos_fp32.data(), cs_shape, "float32"};
  ::Tensor sin_t = {c.sin_fp32.data(), cs_shape, "float32"};
  ::Tensor out_t = {nullptr, a_shape, "bfloat16"};

  std::vector<::Tensor> buf_inputs = {act_t, cos_t, sin_t};
  std::vector<::Tensor> buf_outputs = {out_t};
  auto arg_map = k.rope->get_buffer_reqs(buf_inputs, buf_outputs);

  for (auto& a : arg_map) {
    if (a.arg_type == OpArgMap::OpArgType::INPUT)
      k.input_buf_bytes = align_up(a.size, kBoAlignment);
    else if (a.arg_type == OpArgMap::OpArgType::CONST_INPUT)
      k.wts_buf_bytes = align_up(a.size, kBoAlignment);
    else if (a.arg_type == OpArgMap::OpArgType::OUTPUT)
      k.output_buf_bytes = align_up(a.size, kBoAlignment);
  }

  k.input_host = (uint16_t*)ALIGNED_MALLOC(k.input_buf_bytes, kBoAlignment);
  k.wts_host = (uint16_t*)ALIGNED_MALLOC(k.wts_buf_bytes, kBoAlignment);
  k.output_host = (uint16_t*)ALIGNED_MALLOC(k.output_buf_bytes, kBoAlignment);

  std::memset(k.input_host, 0, k.input_buf_bytes);
  std::memset(k.wts_host, 0, k.wts_buf_bytes);
  std::memset(k.output_host, 0, k.output_buf_bytes);

  // Pre-reformat the full cos/sin cache for all positions (shared across
  // instances via CacheData).  Skip if another instance already did it.
  if (!c.reformatted) {
    size_t row_stride = half_dim * ROPE_WTS_EXPAND_FACTOR;
    size_t full_block_elems = max_seq * row_stride;
    c.full_cache.resize(2 * full_block_elems, 0);
    c.full_cache_row_stride = row_stride;
    c.full_cache_sin_offset = full_block_elems;

    uint16_t* cos_dest = c.full_cache.data();
    uint16_t* sin_dest = c.full_cache.data() + full_block_elems;
    int64_t diff_offset = half_dim * (ROPE_WTS_EXPAND_FACTOR / 2);

    for (int64_t i = 0; i < max_seq; i++) {
      int64_t offset = i * row_stride;
      for (int64_t j = 0; j < half_dim; j++) {
        float cos_val = c.cos_fp32[i * half_dim + j];
        float sin_val = c.sin_fp32[i * half_dim + j];

        uint16_t cos_bf16 = float_to_bfloat16_2(cos_val);
        uint16_t sin_bf16 = float_to_bfloat16_2(sin_val);

        float cos_q = bfloat16_to_float_single(cos_bf16);
        float sin_q = bfloat16_to_float_single(sin_bf16);

        uint16_t cos_low = float_to_bfloat16_2(cos_val - cos_q);
        uint16_t sin_low = float_to_bfloat16_2(sin_val - sin_q);

        cos_dest[offset + j] = cos_bf16;
        cos_dest[offset + half_dim + j] = cos_bf16;
        cos_dest[offset + diff_offset + j] = cos_low;
        cos_dest[offset + diff_offset + half_dim + j] = cos_low;

        sin_dest[offset + j] = sin_bf16;
        sin_dest[offset + half_dim + j] = sin_bf16;
        sin_dest[offset + diff_offset + j] = sin_low;
        sin_dest[offset + diff_offset + half_dim + j] = sin_low;
      }
    }
    c.reformatted = true;
  }
  k.init_done = true;
}

static bool needsCast(const std::vector<int64_t>& indices, int64_t idx) {
  return std::find(indices.begin(), indices.end(), idx) != indices.end();
}

void AMDRoPEKernel::Compute(OrtKernelContext* context) {
  Ort::KernelContext ctx(context);

  auto input = ctx.GetInput(0);
  auto pos_ids = ctx.GetInput(1);
  auto cos_cache = ctx.GetInput(2);
  auto sin_cache = ctx.GetInput(3);

  auto in_shape = input.GetTensorTypeAndShapeInfo().GetShape();
  auto in_count = input.GetTensorTypeAndShapeInfo().GetElementCount();
  auto in_dtype = input.GetTensorTypeAndShapeInfo().GetElementType();

  // Attribute + runtime dtype check (same pattern as GQO::needsCast):
  // Cast when the attribute lists this index AND the tensor is actually FP16.
  bool needs_input_cast = needsCast(input_cast_indices_, 0) &&
                          in_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  bool needs_output_cast = needsCast(output_cast_indices_, 0) &&
                           in_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

  if (num_heads_ == 0 && in_shape.size() >= 3) {
    auto cs = cos_cache.GetTensorTypeAndShapeInfo().GetShape();
    head_size_ = cs[cs.size() - 1] * 2;
    num_heads_ = in_shape.back() / head_size_;
    if (rotary_embedding_dim_ == 0 || rotary_embedding_dim_ > head_size_)
      rotary_embedding_dim_ = head_size_;
    half_rotary_dim_ = head_size_ / 2;
    max_context_size_ = cs[0];
  }

  int64_t seq_len = in_shape[1];

  // Lazy init fallback: the constructor reads cos/sin via
  // GetTensorConstantInput and calls initHeavyPhase via DeferredInitPool.
  // But GetTensorConstantInput can fail when constants are in external
  // data or not yet materialized.  In that case init_done_ is still false
  // here, and we extract cos/sin from the runtime tensors instead.
  // This path runs at most once (guarded by init_done_).
  if (!kernel().init_done && !cache().cos_fp32.empty()) initHeavyPhase();
  if (!kernel().init_done && num_heads_ > 0) {
    auto cs = cos_cache.GetTensorTypeAndShapeInfo().GetShape();
    extractCosSinFP32(
      cos_cache.GetTensorRawData(), sin_cache.GetTensorRawData(),
      cos_cache.GetTensorTypeAndShapeInfo().GetElementType(), cs[0],
      cs[cs.size() - 1]
    );
    initHeavyPhase();
  }

  int64_t N = num_heads_;
  int64_t H = head_size_;

  auto output = ctx.GetOutput(0, in_shape);
  auto* out_data = output.GetTensorMutableData<uint16_t>();
  auto* in_ptr = input.GetTensorData<uint16_t>();
  auto* pos_data = pos_ids.GetTensorData<int64_t>();
  int position_id = static_cast<int>(pos_data[0]);

  auto& k = kernel();
  // CPU fallback for: no DD kernel, token gen (S=1), or seq_len exceeding
  // the DD kernel's buffer capacity (sized to init_prompt_size at init).
  bool use_cpu_fallback =
    (!k.rope || seq_len <= 1 || static_cast<size_t>(seq_len) > k.buf_M);

  if (TracingEnabled()) {
    std::cerr << "[RoPE NPU] " << (use_cpu_fallback ? "cpu_fallback" : "npu_dd")
              << " seq_len=" << seq_len << " N=" << N << " H=" << H << "\n";
  }

  if (use_cpu_fallback) {
    int64_t half_dim = H / 2;
    auto cos_dtype = cos_cache.GetTensorTypeAndShapeInfo().GetElementType();
    auto* cos_fp16 = cos_cache.GetTensorData<Ort::Float16_t>();
    auto* sin_fp16 = sin_cache.GetTensorData<Ort::Float16_t>();
    auto cs = cos_cache.GetTensorTypeAndShapeInfo().GetShape();
    int64_t cache_half = cs[cs.size() - 1];
    for (int64_t s = 0; s < seq_len; s++) {
      int64_t pos = pos_data[s];
      for (int64_t n = 0; n < N; n++) {
        int64_t base = s * N * H + n * H;
        for (int64_t j = 0; j < half_dim; j++) {
          float cv = (cos_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                       ? static_cast<float>(cos_fp16[pos * cache_half + j])
                       : cos_cache.GetTensorData<float>()[pos * cache_half + j];
          float sv = (cos_dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                       ? static_cast<float>(sin_fp16[pos * cache_half + j])
                       : sin_cache.GetTensorData<float>()[pos * cache_half + j];
          float x0 = dtype_to_float(in_ptr[base + j], !needs_input_cast);
          float x1 =
            dtype_to_float(in_ptr[base + half_dim + j], !needs_input_cast);
          out_data[base + j] =
            float_to_dtype(x0 * cv - x1 * sv, !needs_output_cast);
          out_data[base + half_dim + j] =
            float_to_dtype(x1 * cv + x0 * sv, !needs_output_cast);
        }
      }
    }
    return;
  }

  // --- NPU path (seq_len <= buf_M guaranteed by fallback check above) ---

  // 1. Reshape [1, S, N*H] → [N, S, H] with FP16→BF16 conversion if needed
  //    DD kernel always operates on BF16. In hybrid mode, input is FP16.
  std::memset(k.input_host, 0, k.input_buf_bytes);
  for (int64_t s = 0; s < seq_len; s++) {
    for (int64_t n = 0; n < N; n++) {
      auto* src = in_ptr + s * N * H + n * H;
      auto* dst = k.input_host + n * seq_len * H + s * H;
      if (needs_input_cast) {
        for (int64_t h = 0; h < H; h++) {
          dst[h] = fp16_to_bf16(src[h]);
        }
      } else {
        std::memcpy(dst, src, H * sizeof(uint16_t));
      }
    }
  }
  // Now input_host is [N, S, H] in BF16. Apply yz_transpose → [S, N, H]
  yz_transpose(k.input_host, (int)N, (int)seq_len, (int)H);

  // 2. set_tensor_shape + format_input (handles M-padding)
  std::vector<size_t> a_shape = {(size_t)N, (size_t)seq_len, (size_t)H};
  std::vector<size_t> cs_shape = {1, (size_t)seq_len, (size_t)half_rotary_dim_};

  ::Tensor act_t = {k.input_host, a_shape, "bfloat16"};
  auto& c = cache();
  ::Tensor cos_t = {
    c.cos_fp32.data() + position_id * half_rotary_dim_, cs_shape, "float32"
  };
  ::Tensor sin_t = {
    c.sin_fp32.data() + position_id * half_rotary_dim_, cs_shape, "float32"
  };
  ::Tensor out_t = {nullptr, a_shape, "bfloat16"};

  std::vector<::Tensor> inp_tensors = {act_t, cos_t, sin_t};
  std::vector<::Tensor> out_tensors = {out_t};

  k.rope->set_tensor_shape(inp_tensors, out_tensors);

  std::map<std::string, std::any> empty_attr;
  k.rope->format_input(act_t, k.input_host, 0, 0, empty_attr);

  // 3. Reformat cos/sin cache for this position range via DD's reformat_const
  BoConst boconst(k.wts_host);
  std::map<std::string, std::any> const_attr;
  const_attr["position_id"] = position_id;
  k.rope->initialize_const_params(boconst, {cos_t, sin_t}, const_attr);

  // 4. Bind BOs, sync to device, and run
  auto input_bo = k.rope->bind_bo(k.input_host, k.input_buf_bytes);
  auto wts_bo = k.rope->bind_bo(k.wts_host, k.wts_buf_bytes);
  auto output_bo = k.rope->bind_bo(k.output_host, k.output_buf_bytes);

  input_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  wts_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  std::vector<NPUBufferSpan> npu_in = {
    {input_bo, 0, input_bo.size()}, {wts_bo, 0, wts_bo.size()}
  };
  std::vector<NPUBufferSpan> npu_out = {{output_bo, 0, output_bo.size()}};

  k.rope->run(npu_in, npu_out);

  output_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // 5. format_output + reshape [N, S, H] → [1, S, N*H] with BF16→FP16 if needed
  out_t.data = k.output_host;
  k.rope->format_output(out_t, k.output_host, 0, 0, empty_attr);

  for (int64_t s = 0; s < seq_len; s++) {
    for (int64_t n = 0; n < N; n++) {
      auto* src = k.output_host + n * seq_len * H + s * H;
      auto* dst = out_data + s * N * H + n * H;
      if (needs_output_cast) {
        for (int64_t h = 0; h < H; h++) {
          float f = ryzenai::bfloat16_to_float(src[h]);
          dst[h] = Ort::Float16_t(f).val;
        }
      } else {
        std::memcpy(dst, src, H * sizeof(uint16_t));
      }
    }
  }
}

}  // namespace ryzenai::onnx_utils
