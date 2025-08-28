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

#include "slrn.hpp"

#if defined(_WIN32)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <immintrin.h>
#include <mmintrin.h>
#include <xmmintrin.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#include "common.hpp"
#include "external_data.pb.h"
#include "jit_node_impl.hpp"

namespace ryzenai::onnx_utils {

template class JitNode<AMDSLRNKernel>;
using NPUTensor = ::Tensor;

int AMDSLRNKernel::run_instances__ = 0;
int AMDSLRNKernel::seq_len_ = 0;

// Custom Op Domain
std::once_flag AMDSLRNKernel::initFlag_;

void AMDSLRNKernel::initializeKernels() {
  if (mladfVersion() != "v1" && mladfVersion() != "v2") {
    std::cerr << "Invalid version: " << mladfVersion() << std::endl;
  }

  if (!rms_norm_) {
    std::map<std::string, std::any> attr_rmsnorm = {
      {"op_version", mladfVersion()}};

    if ((epsilon_ < 1e-05) && (epsilon_ > 1e-07)) {
      attr_rmsnorm["eps_version"] = std::string("eps6");
    }

    rms_norm_ =
      std::make_unique<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>(
        "bfloat16", true, attr_rmsnorm);

    seq_len_ = 0;

    std::vector<Tensor> const_Tensor;
    rms_norm_->initialize_const_params(const_Tensor);
  }
}

void AMDSLRNKernel::initialize(
  const uint8_t* preformat_consts, size_t size, int block_size,
  ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>* ptr, int k,
  int n, int bo_size, bool skip_input, bool use_shared_buffer) {
  // Weights shape
  std::vector<size_t> consts_shape_dd = {size};
  // Constant tensors
  Tensor packed_const_tensor = {(uint8_t*)preformat_consts, consts_shape_dd,
                                "uint8"};
  Tensor weight_tensor = {
    nullptr, {static_cast<size_t>(k), static_cast<size_t>(n)}, "int4"};
  std::vector<Tensor> constant_tensors = {weight_tensor, packed_const_tensor};

  // Initialize constant tensors (setting up XRT BOs)
  std::map<std::string, std::any> attrs;
  attrs["default_shape"] = 1;
  attrs["op_version"] = mladfVersion();
  attrs["max_m"] = maxSeqLength();
  attrs["group_size"] = static_cast<int>(block_size);
  attrs["num_preformat_tensors"] = 1;
  // attrs["tensor_size"] = use_shared_buffer ? static_cast<int>(size) : 0;
  // attrs["use_host_buffer"] = 1;
  // attrs["skip_create_input"] = 1;
  // attrs["skip_create_output"] = 1;

  ptr->initialize_const_params(constant_tensors, attrs);
}

AMDSLRNKernel::AMDSLRNKernel(
  const OrtKernelInfo* k_info,
  const std::unordered_map<std::string, std::string>& session_configs)
  : JitNode(this, session_configs), NpuOp(k_info) {
#ifdef NPU_SLRN_PROFILE_EN
  measurements_.resize(EventID::MAX_EVENTS);
  const Clock::time_point config_start = Clock::now();
#endif

  // Get constant info for the node
  Ort::ConstKernelInfo info{k_info};

  auto header = initializeNpuOp(op_type_, session_configs);

  // Get Logger
  logger_ = info.GetLogger();

  shape_in_ = info.GetAttributes<int64_t>("shape_in");

  // Create fp16 to bf16 cast
  {
    RecordDuration(Metric::Casting, [&]() {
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
    });
  }

  // Create bf16 to fp16 cast
  {
    RecordDuration(Metric::Casting, [&]() {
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
    });
  }

  // Create fp32 to fp16 cast
  {
    auto from = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    auto to = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    constexpr size_t type_constraint_count = 1;
    std::array<const char*, type_constraint_count> type_constraint_names = {
      "T1"};
    std::array<ONNXTensorElementDataType, type_constraint_count>
      type_constraint_values = {from};
    std::vector<Ort::OpAttr> attrs2;
    attrs2.reserve(1);
    attrs2.emplace_back("to", &to, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
    cpu_cast_fp32_to_fp16_op_ =
      Ort::Op::Create(info, "Cast", "", 21, type_constraint_names.data(),
                      type_constraint_values.data(), type_constraint_count,
                      attrs2.data(), attrs2.size(), 1, 1);
  }

  const char* add_type_constraint_names[2] = {"T"};
  ONNXTensorElementDataType add_type_constraint_values[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  // Get attributes
  epsilon_ = info.GetAttribute<float>("epsilon");
  axis_ = info.GetAttribute<int64_t>("axis");
  stash_type_ = info.GetAttribute<int64_t>("stash_type");
  setMladfVersion(info);

  initializeKernels();

  try {
    input_cast_indices_ = info.GetAttributes<int64_t>("hybrid_llm_cast_input");
  } catch (const Ort::Exception&) {
    // cast input activations by default
    input_cast_indices_ = {0, 1};
  }

  try {
    output_cast_indices_ =
      info.GetAttributes<int64_t>("hybrid_llm_cast_output");
  } catch (const Ort::Exception&) {
    // cast output activations by default
    output_cast_indices_ = {0};
  }

  float epsilon = epsilon_;
  int64_t axis = axis_;
  int64_t stash_type = stash_type_;

  auto attr_epsilon =
    Ort::OpAttr("epsilon", &epsilon, 1, OrtOpAttrType::ORT_OP_ATTR_FLOAT);
  auto attr_axis =
    Ort::OpAttr("axis", &axis, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
  auto attr_stash_type =
    Ort::OpAttr("stash_type", &stash_type, 1, OrtOpAttrType::ORT_OP_ATTR_INT);

  Ort::OpAttr k_attrs[3] = {std::move(attr_axis), std::move(attr_epsilon),
                            std::move(attr_stash_type)};

  // Create OP to call the appropriate built in operator
  // In this use case, we are using an ONNX Contrib OP from Microsoft

  op_k = Ort::Op::Create(info.Copy(), "SimplifiedLayerNormalization", "ai.onnx",
                         1, add_type_constraint_names,
                         add_type_constraint_values, 1, k_attrs, 3, 2,
                         1);  // 3 attributes, 2 inputs, 1 outputs

  manageDynamicDpmState();

  int is_constant = 0;
  m_weights = info.GetTensorConstantInput(1, &is_constant);
  const auto* wts_data_ort = m_weights.GetTensorData<Ort::Float16_t>();

  auto dimensions_wts = m_weights.GetTensorTypeAndShapeInfo().GetShape();

  num_el = std::accumulate(dimensions_wts.begin(), dimensions_wts.end(),
                           (size_t)1, std::multiplies<int64_t>());
  wts_data_.reserve(num_el);
  for (int i = 0; i < num_el; i++) {
    wts_data_.push_back(wts_data_ort[i].ToFloat());
  }
  wts_ = allocator_.AllocateBuffer(num_el * sizeof(uint16_t));
  // Convert floating point to bfloat16 using avx512
  float_to_bfloat16_2_avx512_unrolled_2(wts_data_.data(), wts_.Data<uint16_t>(),
                                        num_el);  // K

  //  packed_consts=true load weights after all BO sizes set
  // loadFirstData();

  // get_buffer_size(getNPUKernelGranularity(getInitPromptSize(session_configs)));
  // inter_buffer_update();

  // MY_LOG(2) << "SLRN- Init MLP done";
#ifdef NPU_SLRN_PROFILE_EN
  const Clock::time_point config_end = Clock::now();
  const Duration config_duration = config_end - config_start;
  measurements_.at(EventID::CONFIG_ID) += config_duration;
#endif
}

AMDSLRNKernel::~AMDSLRNKernel() {
  inter_buffer_release();

#ifdef NPU_SLRN_PROFILE_EN
  std::ostringstream os;

  int event_id = 0;

  for (const auto& measurement : measurements_) {
    os << name() << ",NPUSLRN," << event_id << ","
       << MillisecondsFp{measurement}.count() << "\n";

    event_id++;
  }

  std::cout << os.str() << std::flush;
#endif
  rms_norm_.reset();
}

static void rmsnorm_cpu(std::uint16_t* in_ptr, std::uint16_t* const_ptr,
                        std::uint16_t* out_ptr, int M, int K, float epsilon) {
  for (int i = 0; i < M; i++) {
    // step 1 calculate root mean square of row

    float avg_sqaure = 0.0;
    const float scale = 1.0f / K;
    for (int j = 0; j < K; j++) {
      std::uint32_t val_int = (in_ptr[i * K + j] << 16);
      float val = *reinterpret_cast<float*>(&val_int);

      avg_sqaure += val * (val * scale);
    }

    // this is from model, to make sure non-zero
    avg_sqaure += epsilon;

    // step 2 calculate norm_scale = 1/sqrt(x)

    __m128 x = _mm_set_ss(avg_sqaure);
    x = _mm_rsqrt_ss(x);

    float avg_square_recip_root = 0;

    _mm_store_ss(&avg_square_recip_root, x);

    // step 3 apply scale of gamma_i * norm_scale
    //        and write to output

    for (int j = 0; j < K; j++) {
      std::uint32_t val_int = (in_ptr[i * K + j] << 16);
      float val = *reinterpret_cast<float*>(&val_int);

      val_int = const_ptr[j] << 16;
      float gamma = *reinterpret_cast<float*>(&val_int);

      val = val * gamma * avg_square_recip_root;

      val_int = *reinterpret_cast<std::uint32_t*>(&val);

      out_ptr[i * K + j] = (val_int >> 16) & 0xFFFF;
    }
  }
}

void AMDSLRNKernel::Compute(OrtKernelContext* context) {
#ifdef NPU_SLRN_PROFILE_EN
  const Clock::time_point compute_start = Clock::now();
#endif

  initializeKernels();  // reinitialize kernel??

  manageDynamicDpmState();

  Ort::KernelContext ctx(context);

  auto num_inputs = ctx.GetInputCount();
  auto num_outputs = ctx.GetOutputCount();

  // passing true to execute causes it to wait
  const bool execute_sync = !continueOnException();
  const bool execute_async = false;

  // MY_LOG(2) << "num_inputs " << num_inputs << " "
  //           << "num_outputs " << num_outputs << " ";

  auto input_tensor = ctx.GetInput(0);  // Input
  auto input_shape = input_tensor.GetTensorTypeAndShapeInfo().GetShape();
  auto input_elem_cnt =
    input_tensor.GetTensorTypeAndShapeInfo().GetElementCount();
  auto input_data = input_tensor.GetTensorData<uint16_t>();

  auto wts_tensor = ctx.GetInput(1);  // wts
  auto wts_shape = wts_tensor.GetTensorTypeAndShapeInfo().GetShape();
  auto wts_data = wts_tensor.GetTensorData<uint16_t>();

  size_t B = input_shape[0];  // Batch
  size_t K =
    wts_shape[wts_shape.size() - 1];    // Hidden size = Num_heads * Head_size
  size_t M = input_elem_cnt / (K * B);  // Seq len

  auto output_tensor = ctx.GetOutput(0, input_shape);  // Output activation
  auto slrn_out_data_token = output_tensor.GetTensorMutableData<uint16_t>();
  auto slrn_cnt = output_tensor.GetTensorTypeAndShapeInfo().GetElementCount();

  Ort::MemoryInfo memory_info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  std::vector<bool> input_cast = {false, false};
  bool output_cast = false;

  if (!input_cast_indices_.empty()) {
    for (int i = 0; i < input_cast_indices_.size(); i++) input_cast[i] = true;
  }

  uint16_t* in_data_ptr = nullptr;
  uint16_t* wts_data_ptr = nullptr;

  bool need_op0_copy = true;

  auto rms_norm_ip0 = rms_norm_->get_inputs()[0];
  uint16_t* rms_norm_input_0_map = rms_norm_ip0.map<uint16_t*>();
  if (input_cast[0]) {
    RecordDuration(Metric::Casting, [&]() {
      Ort::Value input_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
        memory_info, (Ort::BFloat16_t*)rms_norm_input_0_map, input_elem_cnt,
        input_shape.data(), input_shape.size());

      // Cast from fp16 to bf16
      const OrtValue* fp16_input[1] = {input_tensor};
      OrtValue* bf16_input[1] = {input_bf16};
      cpu_cast_fp16_to_bf16_op_.Invoke(context, fp16_input, 1, bf16_input, 1);
    });

    in_data_ptr = rms_norm_input_0_map;
    need_op0_copy = false;
    RecordDuration(Metric::XRTBOSync,
                   [&]() { rms_norm_ip0.sync(XCL_BO_SYNC_BO_TO_DEVICE); });

  } else {
    in_data_ptr = (uint16_t*)input_data;
  }

  std::vector<size_t> a_shape = {M, K};
  std::vector<size_t> w_shape = {K};
  std::string dtype = "bfloat16";
  RyzenMM::BufferRef input_a, wts_a, output_1;

  if ((M > 1) || (std::find(supported_lengths.begin(), supported_lengths.end(),
                            M) != supported_lengths.end())) {
    // auto output = ctx.GetOutput(0, input_shape);  // Output activation
    std::vector<xrt::bo> rms_norm_inputs_ = rms_norm_->get_inputs();
    std::vector<xrt::bo> rms_norm_outputs_ = rms_norm_->get_outputs();
    const auto add_operand_size_in_bytes =
      a_shape[0] * a_shape[1] * sizeof(uint16_t);

    if (need_op0_copy) {
      uint16_t* rms_norm_input_0_map = rms_norm_inputs_[0].map<uint16_t*>();
      MemCpy((void*)rms_norm_input_0_map, (uint16_t*)in_data_ptr,
             add_operand_size_in_bytes);
    }
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm_inputs_[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });

    auto rms_norm_wt_inputs = rms_norm_->get_inputs()[1];

    if (seq_len_ != M) {
      tryContinueOnException([&]() { rms_norm_->set_kernel_shape(a_shape); });
      seq_len_ = M;
    }

    uint16_t* rms_wt_map = rms_norm_wt_inputs.map<uint16_t*>();
    MemCpy((void*)rms_wt_map, wts_.Data(), num_el * sizeof(uint16_t));
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });

    // Execute RMS Norm
    constexpr bool rmsnorm_cpu_en = false;
    std::uint16_t* out_ptr = rms_norm_outputs_[0].map<std::uint16_t*>();
    if constexpr (!rmsnorm_cpu_en) {
      std::vector<xrt::bo> rms_in = {rms_norm_inputs_[0], rms_norm_wt_inputs};

      // Execute RMS Norm
      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          rms_norm_->execute(rms_in, rms_norm_outputs_, true);
        });
      });

      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm_outputs_[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      });
    } else {
      std::uint16_t* in_ptr = rms_norm_inputs_[0].map<std::uint16_t*>();
      std::uint16_t* const_ptr = rms_wt_map;

      rmsnorm_cpu(in_ptr, const_ptr, out_ptr, M, K, epsilon_);
    }

    // MY_LOG(2) << "- AMD SLRN Prefile phase ...\n";

    auto slrn_cnt = output_tensor.GetTensorTypeAndShapeInfo().GetElementCount();

    if (!output_cast_indices_.empty()) {
      RecordDuration(Metric::Casting, [&]() {
        Ort::Value output_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
          memory_info, (Ort::BFloat16_t*)out_ptr, slrn_cnt, input_shape.data(),
          input_shape.size());
        const OrtValue* bf16_output[1] = {output_bf16};
        OrtValue* fp16_output[1] = {output_tensor};
        cpu_cast_bf16_to_fp16_op_.Invoke(context, bf16_output, 1, fp16_output,
                                         1);
      });
    } else {
      MemCpy(slrn_out_data_token, out_ptr, slrn_cnt * sizeof(uint16_t));
    }

  } else {
    // ORT CPU
    auto dimensions_out = input_shape;
    auto output = ctx.GetOutput(0, dimensions_out);  // Output activation

    // MY_LOG(2) << "- AMD SLRN Token phase ...\n";

    size_t num_elements = B * M * K;

    auto rms_norm_wt_inputs = rms_norm_->get_inputs()[1];

    uint16_t* rms_wt_map = rms_norm_wt_inputs.map<uint16_t*>();
    MemCpy((void*)rms_wt_map, wts_.Data(), num_el * sizeof(uint16_t));
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });

    if (input_cast[1]) {
      // Create NPU skip tensor
      auto wts_count = wts_tensor.GetTensorTypeAndShapeInfo().GetElementCount();

      RecordDuration(Metric::Casting, [&]() {
        Ort::Value wts_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
          memory_info, (Ort::BFloat16_t*)rms_wt_map, wts_count,
          wts_shape.data(), wts_shape.size());

        // Cast from fp16 to bf16
        const OrtValue* fp16_wts[1] = {wts_tensor};
        OrtValue* bf16_wts[1] = {wts_bf16};
        cpu_cast_fp16_to_bf16_op_.Invoke(context, fp16_wts, 1, bf16_wts, 1);
      });
      wts_data_ptr = rms_wt_map;
      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });

    } else {
      wts_data_ptr = (uint16_t*)rms_wt_map;
    }

    if (!input_a)
      input_a = allocator_.AllocateBuffer(num_elements * sizeof(float));
    if (!wts_a) wts_a = allocator_.AllocateBuffer(num_elements * sizeof(float));
    if (!output_1)
      output_1 = allocator_.AllocateBuffer(num_elements * sizeof(float));

    RecordDuration(Metric::Casting, [&]() {
      bfloat16_to_float_avx512_unrolled((uint16_t*)in_data_ptr,
                                        input_a.Data<float>(),
                                        num_elements);  // M x K
      bfloat16_to_float_avx512_unrolled((uint16_t*)wts_data_ptr,
                                        wts_a.Data<float>(), num_elements);
    });

    std::vector<int64_t> input_shape = {
      (int64_t)B, (int64_t)M,
      (int64_t)K};  // Replace with your actual input shape

    // Create memory info
    Ort::MemoryInfo memory_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // Create input tensor
    Ort::Value input_tensor_a = Ort::Value::CreateTensor<float>(
      memory_info, input_a.Data<float>(), num_elements, input_shape.data(),
      input_shape.size());

    Ort::Value wts_tensor_a = Ort::Value::CreateTensor<float>(
      memory_info, wts_a.Data<float>(), num_elements, wts_shape.data(),
      wts_shape.size());

    Ort::Value output_tensor_1 = Ort::Value::CreateTensor<float>(
      memory_info, output_1.Data<float>(), num_elements, input_shape.data(),
      input_shape.size());

    const OrtValue* inputs[2] = {input_tensor_a, wts_tensor_a};

    OrtValue* outputs[1] = {output_tensor_1};
    op_k.Invoke(context, inputs, 2, outputs, 1);

    RecordDuration(Metric::Casting, [&]() {
      if (!output_cast_indices_.empty()) {
        Ort::Value output_fp32 = Ort::Value::CreateTensor<float>(
          memory_info, output_1.Data<float>(), slrn_cnt, input_shape.data(),
          input_shape.size());
        const OrtValue* fp32_tensor[1] = {output_fp32};
        OrtValue* fp16_output[1] = {output_tensor};
        cpu_cast_fp32_to_fp16_op_.Invoke(context, fp32_tensor, 1, fp16_output,
                                         1);
      } else
        float_to_bfloat16_2_avx512_unrolled_2(output_1.Data<float>(),
                                              slrn_out_data_token,
                                              M * K);  // M x K
    });
  }
  //  MY_LOG(2) << "- AMD SLRN compute done ...\n";

}  // end of compute

}  // namespace ryzenai::onnx_utils
