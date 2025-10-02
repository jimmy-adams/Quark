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
#pragma once
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#include <algorithm>
#include <mutex>

// #include <ops/bmm/bmm.hpp>
#include <ryzenai/ryzen_mm.h>

#include <filesystem>

#include "external_data.hpp"
#include "hybrid_llm/ort/cast.hpp"
#include "hybrid_llm/ort/skip_simplified_layer_norm.hpp"
#include "jit_node.hpp"
#include "npu_op.hpp"
#include "npu_utils.hpp"
#include "ops/elwmul/elwmul.hpp"
#include "ops/mladfadd/mladfadd.hpp"
#include "ops/mladfmatmulbias/mladfmatmulbias.hpp"
#include "ops/mladfrmsnorm/mladfrmsnorm.hpp"
#include "ops/silu/silu.hpp"
#include "profile.h"

namespace ryzenai::onnx_utils {

// #define NPU_SS_MLP_PROFILE

#if defined(ONNX_UTILS_ENABLE_CUSTOM_OP_PROFILING) && \
  defined(NPU_SS_MLP_PROFILE)
#define NPU_SS_MLP_PROFILE_EN
#endif
namespace fs = std::filesystem;

class AMDSSMLPKernel : public JitNode<AMDSSMLPKernel>, public NpuOp {
  using MatmulKernelPtr = std::shared_ptr<
    ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>;

 public:
  AMDSSMLPKernel(
    const OrtKernelInfo* info,
    const std::unordered_map<std::string, std::string>& session_configs
  );
  ~AMDSSMLPKernel();
  void initialize(
    const uint8_t* preformat_consts, size_t size, int block_size,
    ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>* ptr, int k,
    int n, int bo_size, bool skip_input, bool use_shared_buffer = false
  );
  void initializeLora();
  void Compute(OrtKernelContext* context);
  void readDataImpl(int idx) override;
  void loadDataImpl(int idx) override;
  void unloadDataImpl(int idx) override {};
  void loadLoraData(const proto::Header& header);

 private:
  void initializeKernels() final;
  void loadOneLoraData(const proto::Header& header, int idx);

  bool sslrn_cpu_out = false;
  static int instances__;
  static int seq_len_;
  int cnt_;
  size_t num_el, num_el2, num_el_bo, num_el_bo2;

  Ort::Logger m_logger{nullptr};
  static std::once_flag initFlag;
  float epsilon_;
  OrtSkipSimplifiedLayerNorm ort_sslrn_;

  // aie kernels from DD
  inline static std::unique_ptr<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>
    rms_norm_{nullptr};
  inline static std::unique_ptr<
    ryzenai::mladf_add<uint16_t, uint16_t, uint16_t>>
    add_{nullptr};
  inline static std::unique_ptr<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>
    rms_norm2_{nullptr};

  static std::shared_ptr<void> ewmul_;
  static std::shared_ptr<void> silu_;
  inline static MatmulKernelPtr gate_proj_{nullptr};
  inline static MatmulKernelPtr up_proj_{nullptr};
  inline static MatmulKernelPtr down_proj_{nullptr};

  inline static void* gemm_last_scratch_ptr_{nullptr};
  inline static size_t gemm_last_scratch_len_{0};

  static int run_instances__;
  inline static int64_t jit_max_bo_size_up_ = 0;
  inline static int64_t jit_max_bo_size_gate_ = 0;
  inline static int64_t jit_max_bo_size_down_ = 0;
  ExternalTensorInfo jit_tensor_gate_;
  ExternalTensorInfo jit_tensor_up_;
  ExternalTensorInfo jit_tensor_down_;
  inline static std::vector<RyzenMM::BufferRef> bo_data_gate_{};
  inline static std::vector<RyzenMM::BufferRef> bo_data_up_{};
  inline static std::vector<RyzenMM::BufferRef> bo_data_down_{};
  std::vector<size_t> supported_lengths{4096, 3072, 2048, 1920, 1792, 1664,
                                        1536, 1408, 1280, 1152, 1024, 768,
                                        640,  512,  384,  256,  128};

  std::vector<uint8_t> wts_, wts2_;

  Ort::ConstValue m_weights;
  Ort::ConstValue m2_weights;

  std::vector<float> wts_data_;
  std::vector<float> wts2_data_;

  int64_t gp_k, gp_n, gp_bits;
  int gp_block_size;
  int64_t up_k, up_n, up_bits;
  int up_block_size;
  int64_t dp_k, dp_n, dp_bits;
  int dp_block_size;
  OrtCast<Ort::BFloat16_t, Ort::Float16_t> ort_cast_bf16_to_fp16_;
  OrtCast<Ort::Float16_t, Ort::BFloat16_t> ort_cast_fp16_to_bf16_;
  OrtCast<float, Ort::Float16_t> ort_cast_fp32_to_fp16_;

  LoraBuffer lora_buffers_;

  std::vector<int64_t> input_cast_indices_;
  std::vector<int64_t> output_cast_indices_;
  std::vector<Ort::BFloat16_t> npu_skip_buffer_;
  void UpdateSharedBuffer(size_t kernel_size) override final;

  inline static const char* op_type_ = "SSMLP";

#ifdef NPU_SS_MLP_PROFILE_EN
  std::vector<Duration> measurements_;
#endif

  RyzenMM::NPUAllocator<'NPSS'> allocator_;
};

extern template class JitNode<AMDSSMLPKernel>;
}  // namespace ryzenai::onnx_utils
