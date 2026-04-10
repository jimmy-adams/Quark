// Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once
#include <onnxruntime_cxx_api.h>
#include <ryzenai/ryzen_mm.h>

#include <vector>

#include "hybrid_llm/ort/cast.hpp"
#include "npu_op.hpp"
#include "npu_utils.hpp"
#include "ops/op_const_io.hpp"
#include "ops/transformer/RoPE.hpp"
#include "types/data_meta_types.hpp"

namespace ryzenai::onnx_utils {

/// NPU/CPU implementation of com.ryzenai::RotaryEmbedding.
///
/// For prefill (S>1): dispatches to DD transformer::RoPE on the NPU.
///   Data is transposed [1,S,N*H] → [N,S,H], passed through the DD kernel
///   in BF16, then untransposed back.  FP16↔BF16 conversion is done in-place
///   during the transpose step for hybrid mode.
///
/// For token gen (S=1): CPU fallback with dtype-agnostic scalar math.
///   Detects FP16 vs BF16 via GetElementType() and converts around the
///   FP32 RoPE computation.  ~128 float ops per head — negligible.
class AMDRoPEKernel : public NpuOp {
 public:
  AMDRoPEKernel(
    const OrtKernelInfo* info,
    const std::unordered_map<std::string, std::string>& session_configs
  );
  ~AMDRoPEKernel();

  void initHeavyPhase();
  void Compute(OrtKernelContext* context);

  void UpdateSharedBuffer(size_t) override {}

 private:
  void initializeKernels() override {}
  void extractCosSinFP32(
    const void* cos_data, const void* sin_data, ONNXTensorElementDataType dtype,
    int64_t max_seq, int64_t half_dim
  );

  int64_t num_heads_{0};
  int64_t head_size_{0};
  int64_t rotary_embedding_dim_{0};
  bool interleaved_{false};
  std::string cache_name_;  // cos_cache input name — used as shared cache key

  // Which inputs/outputs need FP16↔BF16 conversion (from hybrid_llm_cast_*
  // attributes).  Empty = no cast (data is already BF16, NPU-only mode).
  // Non-empty = FP16 input, kernel converts (hybrid mode).
  std::vector<int64_t> input_cast_indices_;
  std::vector<int64_t> output_cast_indices_;
  size_t init_prompt_size_{128};

  inline static const char* const op_type_ = "RoPE";

  static constexpr int kBoAlignment = 4096;
  static constexpr size_t ROPE_WTS_EXPAND_FACTOR = 4;

  int64_t max_context_size_{0};
  int64_t half_rotary_dim_{0};

  /// Cos/sin cache data shared across all RoPE instances that reference the
  /// same cos_cache initializer.  Keyed by input name in State::caches so
  /// a 32-layer model stores the data once, not 64 times.
  struct CacheData {
    std::vector<float> cos_fp32;
    std::vector<float> sin_fp32;
    // Pre-reformatted BF16 cache for DD kernel.
    // Layout: [cos_block | sin_block], each row = half_dim * EXPAND_FACTOR.
    std::vector<uint16_t> full_cache;
    size_t full_cache_row_stride{0};
    size_t full_cache_sin_offset{0};
    bool reformatted{false};
  };

  /// DD kernel + host buffers for one head_size configuration.
  /// Multiple RoPE instances with the same head_size share one KernelData.
  /// Different head_sizes (e.g. Q-projection vs K-projection in GQA) get
  /// separate DD kernels and buffers.
  struct KernelData {
    using bf16 = ryzenai::dynamic_dispatch::meta_types::bfloat16;
    bool init_done{false};
    std::unique_ptr<
      ryzenai::dynamic_dispatch::transformer::RoPE<bf16, bf16, bf16> >
      rope{nullptr};

    uint16_t* input_host{nullptr};
    uint16_t* wts_host{nullptr};
    uint16_t* output_host{nullptr};
    size_t input_buf_bytes{0};
    size_t wts_buf_bytes{0};
    size_t output_buf_bytes{0};
    size_t buf_M{0};  // current buffer capacity (max seq_len without realloc)

    ~KernelData();
    KernelData() = default;
    KernelData(KernelData&&) = default;
    KernelData& operator=(KernelData&&) = default;
    KernelData(const KernelData&) = delete;
    KernelData& operator=(const KernelData&) = delete;
  };

  /// Per-session state shared across all RoPE kernel instances.
  struct State {
    // DD kernels keyed by head_size — different head_sizes get separate
    // kernels and host buffers.  Same head_size shares one kernel.
    std::unordered_map<int64_t, KernelData> kernels;

    // Shared cos/sin caches keyed by initializer name.
    std::unordered_map<std::string, CacheData> caches;
  };

  CacheData& cache() { return ss_->caches[cache_name_]; }
  KernelData& kernel() { return ss_->kernels[head_size_]; }

  SessionState<State> ss_;
};

}  // namespace ryzenai::onnx_utils
