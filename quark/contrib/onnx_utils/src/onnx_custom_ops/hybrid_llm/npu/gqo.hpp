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
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#include <ryzenai/ryzen_mm.h>
#include <xrt/xrt_bo.h>

#include <algorithm>
#include <cassert>
#include <future>
#include <mutex>
#include <ops/bmm/bmm.hpp>
#include <ops/maskedsoftmax/maskedsoftmax.hpp>
#include <ops/mladfmatmulbias/mladfmatmulbias.hpp>
#include <ops/mladfmharope/mladfmharope.hpp>
#include <string>

#include "gpa_attention_mask.hpp"
#include "hybrid_llm/external_data.hpp"
#include "jit_node.hpp"
#include "npu_op.hpp"
#include "npu_utils.hpp"
#include "profile.h"

namespace ryzenai::onnx_utils {

// #define NPU_GQO_PROFILE

#if defined(ONNX_UTILS_ENABLE_CUSTOM_OP_PROFILING) && defined(NPU_GQO_PROFILE)
#define NPU_GQO_PROFILE_EN
#endif

struct DataPtrWrapper {
  DataPtrWrapper() : T(nullptr), dtag("") {}

  void* T{nullptr};
  std::string dtag;

  bool is_float32() const { return dtag == "float32"; }

  bool is_bf16() const { return dtag == "bf16"; }
  std::string toString() {
    return dtag + ": " + std::to_string(reinterpret_cast<uintptr_t>(T)) + "\n";
  }

  template <typename U>
  U* cast() const {
    assert(dtag != "");
    if (is_type<U>()) {
      return static_cast<U*>(T);
    } else {
      throw std::runtime_error(
        "Type mismatch: cannot cast to the specified type.");
    }
  }

 private:
  template <typename U>
  bool is_type() const {
    if constexpr (std::is_same<U, float>::value) {
      return is_float32();
    } else if constexpr (std::is_same<U, uint16_t>::value) {
      return is_bf16();
    } else {
      return false;
    }
  }
};

struct GQOAIEKernelInfo {
  GQOAIEKernelInfo() = default;

  int64_t try_pad_seq(int64_t S, size_t max_seq_len) const {
    assert(S >= 0 && S <= max_seq_len);

    auto it = supported_seqlen.lower_bound(S);
    return (it != supported_seqlen.end()) ? *it : max_seq_len;
  }

  // check if the seq_len is supported by aie
  bool is_seq_aie_supported(int seq_len) const {
    return (supported_seqlen.find(seq_len) != supported_seqlen.end());
  }

  // check if the num_head is supported by aie
  bool is_nh_aie_supported(int num_head) const {
    return (supported_numhead.find(num_head) != supported_numhead.end());
  }
  void set_support_len(const std::string& version) {
    if (version == "v2") {
      supported_seqlen = supported_seqlen_v2;
    } else {
      supported_seqlen = supported_seqlen_v1;
    }
  }

 private:
  const static inline std::set<int> supported_seqlen_v1{128,  256,  512, 1024,
                                                        2048, 3072, 4096};
  const static inline std::set<int> supported_seqlen_v2{
    128,  256,  512,  640,  1024, 1152, 1280, 1536,
    1664, 2048, 2176, 2304, 2560, 2816, 3072, 4096};
  const static inline std::set<int> supported_numhead{2,  4,  8,  12,
                                                      16, 24, 28, 32};

  std::set<int> supported_seqlen;
};

struct AttenMaskProvider {
  AttenMaskProvider(const GQOAIEKernelInfo* aie_kernel_info)
    : aie_kernel_info_(aie_kernel_info) {
    // this will trigger LUT construction
    attn_mask_lut_ = AttnMaskLUTSingleton::getInstance();
  }

  ~AttenMaskProvider() = default;

  // define in cpp since we need to use log utility.
  RyzenMM::BufferRef get_atten_mask(int32_t S);
  RyzenMM::BufferRef get_atten_mask(int32_t S, int32_t T, int32_t T_pad);

 private:
  bool use_lut(int32_t S) {
    return aie_kernel_info_->is_seq_aie_supported(S) &&
           attn_mask_lut_->hasLut(S);
  }
  const GQOAIEKernelInfo* aie_kernel_info_{nullptr};
  std::shared_ptr<AttnMaskLUTSingleton> attn_mask_lut_;
};

class AMDGQOKernel : public JitNode<AMDGQOKernel>, public NpuOp {
 public:
  AMDGQOKernel(
    const OrtKernelInfo* info, const OrtApi& api,
    const std::unordered_map<std::string, std::string>& session_configs);
  void set_kv_cache(void* shared_k_cache, void* shared_v_cache);
  void set_params();
  void rebind_bmm_params();
  void LazyInit_matmul_nbits(std::vector<int8_t> b, std::vector<int8_t> zeros,
                             std::vector<float> scales,
                             std::vector<float> bias);
  void LazyInit_matmul_nbits(const uint8_t* preformat_consts, size_t size,
                             bool use_shared_buffer = false);
  // void initialize_matmul_nbits(const OrtKernelInfo* k_info);
  uint16_t* AMDGQOKernel::rope_aie_execute(const uint16_t* input, const int N,
                                           const int S, const int H,
                                           const int pad_S, bool b_isK,
                                           int iRewindPos);
  void AMDGQOKernel::matmul_nbits_aie_execute1(const uint16_t* input_data,
                                               uint16_t* out,
                                               std::vector<int64_t> input_shape,
                                               std::vector<int> wts_shape,
                                               int grp_size, int run_cnt);
  void AMDGQOKernel::matmul_nbits_aie_execute(std::vector<xrt::bo>& inputs,
                                              uint16_t* out,
                                              std::vector<int64_t> output_shape,
                                              std::vector<int> wts_shape,
                                              int grp_size, int run_cnt);
  void aie_execute(OrtTensor& query_states, OrtTensor& key_states,
                   OrtTensor& value_states, OrtTensor& attention_mask,
                   int iRewindPos);
  void transpose0213(uint16_t* output_data, uint16_t* input_data, int D0,
                     int D1, int D2, int D3, OrtKernelContext* context);
  void get_rope_cache(Ort::ConstValue& cos_tensor, Ort::ConstValue& sin_tensor);
  void RoPE(float* output_data, float* input_data, int64_t* pos_ids,
            const OrtValue* cos_cache, const OrtValue* sin_cache, int B, int N,
            int S, int H, OrtKernelContext* context, int iRewindPos);
  void Compute(OrtKernelContext* context, bool with_custom_allocator);
  AMDGQOKernel::~AMDGQOKernel();

  void readDataImpl(int idx) override;
  void loadDataImpl(int idx) override;
  void unloadDataImpl(int idx) override {};
  void get_buffer_size(size_t kernel_size) override final;

  void initializeLora();
  void loadLoraData(const proto::Header& header);

 private:
  void initializeKernels() final;
  void setUseAieRope(
    const std::unordered_map<std::string, std::string>& session_configs);

  void save_present_kv_to_shared_buffer(
    uint16_t* dst_k, uint16_t* dst_v, uint16_t* past_k, uint16_t* past_v,
    int irewindpos, const uint16_t* src_k, const uint16_t* src_v,
    const int num_heads, const int num_group, const int buffer_seq_len,
    const int seq_len, const int head_size);

  const OrtApi* api_;
  int64_t kv_num_heads_;
  int64_t num_heads_;
  int64_t rotary_interleaved_;
  float scale_;
  int64_t head_size_ = 0;
  Ort::Op gqo_built_in{nullptr};
  Ort::Op transpose0213_built_in{nullptr};
  Ort::Op rope_built_in_q{nullptr};
  Ort::Op rope_built_in_k{nullptr};
  Ort::Logger m_logger{nullptr};
  static std::once_flag initFlag;

  void* shared_k_cache_{nullptr};
  void* shared_v_cache_{nullptr};

  // aie kernels from DD
  inline static std::unique_ptr<ryzenai::bmm<uint16_t, uint16_t, uint16_t>>
    bmm1_{nullptr};
  inline static std::unique_ptr<
    ryzenai::masked_softmax<uint16_t, uint16_t, uint16_t>>
    softmax_{nullptr};
  inline static std::unique_ptr<ryzenai::bmm<uint16_t, uint16_t, uint16_t>>
    bmm2_{nullptr};
  inline static std::unique_ptr<ryzenai::mha_rope<uint16_t, uint16_t, uint16_t>>
    rope_{nullptr};
  // aie kernel bos
  inline static std::vector<xrt::bo> rope_inbos_{};
  inline static std::vector<xrt::bo> rope_outbos_{};
  inline static std::vector<xrt::bo> bmm1_inputs{};
  inline static std::vector<xrt::bo> bmm1_outputs{};
  inline static std::vector<xrt::bo> bmm2_inputs{};
  inline static std::vector<xrt::bo> bmm2_outputs{};
  std::vector<xrt::bo> mm_outputs{};
  inline static xrt::bo softmax_mask{};
  /// RoPE
  static int compute_instances__;
  static bool is_const_cache;
  uint16_t* sin_ = nullptr;
  uint16_t* cos_ = nullptr;
  static RyzenMM::BufferRef cos_sin_cache__;
  uint16_t* trig_max_len = nullptr;
  size_t max_seq_length = 0;
  size_t cs_1 = 0;
  Ort::ConstValue const_cos_, const_sin_;
  // mha aie kernel info
  GQOAIEKernelInfo mha_aie_kernel_info_;
  static int run_instances__;
  static int seq_len_;
  static int64_t jit_max_bo_size_;
  // this matches the bit width in external_data.proto
  ExternalTensorInfo jit_tensor_info_;
  inline static std::vector<RyzenMM::BufferRef> bo_data_{};
  // Matmul Nbits  variables for output projection
  inline static std::unique_ptr<
    ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>
    gemm_{nullptr};

  static int instances__;
  int requantize_in_scale_;
  int requantize_out_scale_;
  int k_k, k_n, k_bits, k_block_size;
  int k_asymmetric = 0;
  std::tuple<int, int> wts_shape_;
  std::vector<int32_t> wts_sum_;
  std::string impl_;
  std::string quant_mode_;
  bool m_asymmetric, m_biased;
  Ort::ConstValue m_weights, m_scales, m_zeros, m_bias, m_packed_consts;
  Ort::Op op_k{nullptr};

  bool use_aie_rope_ = true;

  bool rebind_bmm_;
  bool rebind_matmul_;
  bool wait_for_data_;
  int cnt;
  Ort::Op cpu_cast_fp16_to_bf16_op_{nullptr};
  Ort::Op cpu_cast_bf16_to_fp16_op_{nullptr};
  Ort::Op cpu_cast_bf16_to_fp32_op_{nullptr};
  Ort::Op cpu_cast_fp16_to_fp32_op_{nullptr};
  std::vector<float> cos_cache_fp32_;
  std::vector<float> sin_cache_fp32_;

  // attention provider
  std::unique_ptr<AttenMaskProvider> atten_mask_provider_;

  std::vector<int64_t> input_cast_indices_;
  std::vector<int64_t> output_cast_indices_;

  std::future<void> kv_cache_update_;
  std::vector<Ort::BFloat16_t> npu_qkv_input_;
  std::vector<Ort::BFloat16_t> npu_output_;

  LoraBuffer lora_buffers_;

  inline static const char* op_type_ = "GQO";

#ifdef NPU_GQO_PROFILE_EN
  std::vector<Duration> measurements_;
#endif

  RyzenMM::NPUAllocator<'GQO1'> allocator_;
};

extern template class JitNode<AMDGQOKernel>;

}  // namespace ryzenai::onnx_utils
