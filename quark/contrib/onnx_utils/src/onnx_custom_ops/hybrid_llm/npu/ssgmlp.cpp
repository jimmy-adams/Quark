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

#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#include <unsupported/Eigen/CXX11/Tensor>
#include <utility>
#include <vector>
// #include "vitis/ai/profiling.hpp"
#include <fstream>
// #include <glog/logging.h>

#include "common.hpp"
#include "hybrid_llm/external_data.hpp"
#include "jit_node_impl.hpp"
#include "ssgmlp.hpp"

#define DEBUG_SSGMLP_CUSTOM_OP 0
#define USE_AIE_SSLRN 1
#define USE_AIE_SSMLP 1

// DEF_ENV_PARAM(DEBUG_SSGMLP_CUSTOM_OP, "0")
// DEF_ENV_PARAM(USE_AIE_SSLRN, "1")
// DEF_ENV_PARAM(USE_AIE_SSMLP, "1")
// #define //MY_LOG(n) LOG_IF(INFO, ENV_PARAM(DEBUG_SSGMLP_CUSTOM_OP) >= n)

namespace ryzenai::onnx_utils {
template class JitNode<AMDSSGMLPKernel>;
using NPUTensor = ::Tensor;

int AMDSSGMLPKernel::instances__ = 0;
int AMDSSGMLPKernel::seq_len_ = 0;

std::shared_ptr<void> AMDSSGMLPKernel::ewmul_ = nullptr;
std::shared_ptr<void> AMDSSGMLPKernel::silu_ = nullptr;
std::shared_ptr<void> AMDSSGMLPKernel::gate_proj_ = nullptr;
std::shared_ptr<void> AMDSSGMLPKernel::up_proj_ = nullptr;
std::shared_ptr<void> AMDSSGMLPKernel::down_proj_ = nullptr;
int AMDSSGMLPKernel::run_instances__ = 0;

// Custom Op Domain
std::once_flag AMDSSGMLPKernel::initFlag;

void AMDSSGMLPKernel::initializeKernels() {
  /*
    these are 2 skipsimplifiedlayernorm that are at
    beginning and end

    x_0 -> add -> x2 -> rmsnorm -> x3
    x_1           w0

    x2, x3 are global states

    x3 fed to up/gate
    x2 fed to second layer

    x2 -> add -> x4 -> rmsnorm -> x5
    dp           w1

    x4/x5 are ouputs

    For buffer space optimization, translate to

    x_0 -> add -> x0 -> rmsnorm -> x1
    x_1           w0

    x0, x1 are global states

    x1 fed to up/gate
    x0 fed to second layer

    x0 -> add -> x0 -> rmsnorm -> x2
    dp           w1

    x0/x1 are input buffers for add
    w0/w1 are const buffers of rmsnorm
    x2 is output buffer for rmsnorm

    use op attributes to skip creating buffers for DD operators
  */

  if (mladfVersion() != "v1" && mladfVersion() != "v2") {
    std::cerr << "Invalid version: " << mladfVersion() << std::endl;
  }

  // ssgmlp - gemma specific ssmlp
  if (has_gelu) {
    if (mladfVersion() != "v2") {
      std::cerr << "Only v2 supported for ssgmlp: " << mladfVersion()
                << std::endl;
    }
  }

  if (!rms_norm_) {
    // for Gemma2, need to use eps6 to fix accuracy issue
    std::map<std::string, std::any> attr_rmsnorm_1 = {
      {"op_version", mladfVersion()},
      {"eps_version", std::string("eps6")},
      {"skip_create_input_a", 1},
      {"skip_create_output", 1}};

    std::map<std::string, std::any> attr_add_1 = {
      {"op_version", mladfVersion()},
      {"skip_create_output", 1},
      {"skip_create_input", 1}};

    // SSLRN1
    rms_norm_ =
      std::make_unique<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>(
        "bfloat16", true, attr_rmsnorm_1);
    add_ = std::make_unique<ryzenai::mladf_add<uint16_t, uint16_t, uint16_t>>(
      "bfloat16", true, attr_add_1);
    seq_len_ = 0;

    std::vector<Tensor> const_Tensor;
    rms_norm_->initialize_const_params(const_Tensor);

    // SSLRN2
    // for Gemma2, need to use eps6 to fix accuracy issue
    std::map<std::string, std::any> attr_rmsnorm_2 = {
      {"op_version", mladfVersion()},
      {"eps_version", std::string("eps6")},
      {"skip_create_input_a", 1},
      {"skip_create_output", 1}};

    rms_norm2_ =
      std::make_unique<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>(
        "bfloat16", true, attr_rmsnorm_2);

    std::vector<Tensor> const_Tensor2;
    rms_norm2_->initialize_const_params(const_Tensor2);
    if (has_gelu) {
      // ssgmlp gemma ssmlp first additional simplified layer norm

      // for Gemma2, need to use eps6 to fix accuracy issue
      std::map<std::string, std::any> attr_rmsnorm_3 = {
        {"op_version", mladfVersion()}, {"eps_version", std::string("eps6")}};
      rms_norm3_ =
        std::make_unique<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>(
          "bfloat16", true, attr_rmsnorm_3);

      std::vector<Tensor> const_Tensor3;
      rms_norm3_->initialize_const_params(const_Tensor3);

      // ssgmlp gemma ssmlp second additional simplified layer norm
      // for Gemma2, need to use eps6 to fix accuracy issue
      std::map<std::string, std::any> attr_rmsnorm_4 = {
        {"op_version", mladfVersion()}, {"eps_version", std::string("eps6")}};
      rms_norm4_ =
        std::make_unique<ryzenai::rms_norm<uint16_t, uint16_t, uint16_t>>(
          "bfloat16", true, attr_rmsnorm_4);

      std::vector<Tensor> const_Tensor4;
      rms_norm4_->initialize_const_params(const_Tensor4);
    }
    inter_buffer_update();
  }
}

void AMDSSGMLPKernel::initialize(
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
  attrs["tensor_size"] = use_shared_buffer ? static_cast<int>(size) : 0;
  attrs["use_host_buffer"] = 1;
  attrs["skip_create_output"] = 1;
  if (skip_input) {
    attrs["skip_create_input"] = 1;
  }

  ptr->initialize_const_params(constant_tensors, attrs);
}

AMDSSGMLPKernel::AMDSSGMLPKernel(
  const OrtKernelInfo* k_info,
  const std::unordered_map<std::string, std::string>& session_configs)
  : JitNode(this, session_configs), NpuOp(k_info) {
#ifdef NPU_SS_MLP_PROFILE_EN
  measurements_.resize(EventID::MAX_EVENTS);
  const Clock::time_point config_start = Clock::now();
#endif

  std::string node_name;
  // Get constant info for the node
  //  const OrtApi& api = Ort::GetApi();
  // char buffer[256];
  // size_t buffer_size = sizeof(buffer);

  // OrtStatus* status = api.KernelInfo_GetNodeName(k_info, buffer,
  // &buffer_size); if (status != nullptr) {
  //   const char* error_msg = api.GetErrorMessage(status);
  //   api.ReleaseStatus(status);
  //   throw std::runtime_error(std::string("Failed to get node name: ") +
  //                            error_msg);
  // }

  // node_name_ = (buffer_size > 0) ? std::string(buffer, buffer_size) :
  // "(null)";
  Ort::ConstKernelInfo info{k_info};

  auto header = initializeNpuOp(op_type_, session_configs);
  // info.GetInputName(9) + ".bin";

  initializeSharedBuffers(bo_data_gate_);
  initializeSharedBuffers(bo_data_up_);
  initializeSharedBuffers(bo_data_down_);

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

  // onnx built in sslrn op
  // MY_LOG(2) << "initialization for onnx SkipSimplifiedLayerNormalization "
  //             "builtin op..."
  //          << std::endl;

  const char* add_type_constraint_names[2] = {"T"};
  ONNXTensorElementDataType add_type_constraint_values[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
  // Create attributes
  epsilon_ = info.GetAttribute<float>("epsilon");
  float epsilon = epsilon_;
  Ort::OpAttr attr_epsilon("epsilon", &epsilon, 1,
                           OrtOpAttrType::ORT_OP_ATTR_FLOAT);
  Ort::OpAttr k_attrs[1] = {std::move(attr_epsilon)};
  // Create OP to call the appropriate built in operator
  // In this use case, we are using an ONNX Contrib OP from Microsoft
  op_k = Ort::Op::Create(info.Copy(), "SkipSimplifiedLayerNormalization",
                         "com.microsoft", 1, add_type_constraint_names,
                         add_type_constraint_values, 1, k_attrs, 1, 3,
                         4);  // 1 attributes, 3 inputs, 2 outputs

  // sln
#if 1
  /*epsilon_ = info.GetAttribute<float>("epsilon");
  axis_ = info.GetAttribute<int64_t>("axis");
  stash_type_ = info.GetAttribute<int64_t>("stash_type");

  float epsilon = epsilon_;*/
  int64_t axis = -1;       // axis_;
  int64_t stash_type = 1;  // stash_type_;

  const char* add_type_constraint_names1[2] = {"T"};
  ONNXTensorElementDataType add_type_constraint_values1[1] = {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  Ort::OpAttr attr_epsilon2("epsilon", &epsilon, 1,
                            OrtOpAttrType::ORT_OP_ATTR_FLOAT);
  Ort::OpAttr attr_axis("axis", &axis, 1, OrtOpAttrType::ORT_OP_ATTR_INT);
  Ort::OpAttr attr_stash_type("stash_type", &stash_type, 1,
                              OrtOpAttrType::ORT_OP_ATTR_INT);

  std::vector<Ort::OpAttr> sln_attrs;
  sln_attrs.reserve(3);
  sln_attrs.emplace_back(std::move(attr_axis));
  sln_attrs.emplace_back(std::move(attr_epsilon2));
  sln_attrs.emplace_back(std::move(attr_stash_type));
  op_sln_ =
    Ort::Op::Create(info.Copy(), "SimplifiedLayerNormalization", "ai.onnx", 1,
                    add_type_constraint_names1, add_type_constraint_values1, 1,
                    sln_attrs.data(), sln_attrs.size(), 2,
                    1);  // 2 inputs, 1 outputs
  op_sln2_ =
    Ort::Op::Create(info.Copy(), "SimplifiedLayerNormalization", "ai.onnx", 1,
                    add_type_constraint_names1, add_type_constraint_values1, 1,
                    sln_attrs.data(), sln_attrs.size(), 2,
                    1);  // 2 inputs, 1 outputs
#endif
  setMladfVersion(info);

  // kernel objects for sslrn 1 and 2
  initializeKernels();
  manageDynamicDpmState();

  int is_constant = 0;
  int ssln1_wts_idx = has_gelu ? 3 : 2;
  m_weights = info.GetTensorConstantInput(ssln1_wts_idx, &is_constant);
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
  is_constant = 0;
  if (has_gelu) {
    m2_weights =
      info.GetTensorConstantInput(14, &is_constant);  // ssgmlp gemma pattern
  } else {
    m2_weights =
      info.GetTensorConstantInput(12, &is_constant);  // ssgmlp gemma pattern
  }
  const auto* wts2_data_ort = m2_weights.GetTensorData<Ort::Float16_t>();

  auto dimensions_wts2 = m2_weights.GetTensorTypeAndShapeInfo().GetShape();

  num_el2 = m2_weights.GetTensorTypeAndShapeInfo().GetElementCount();
  wts2_data_.reserve(num_el2);
  for (int i = 0; i < num_el2; i++) {
    wts2_data_.push_back(wts2_data_ort[i].ToFloat());
  }
  wts2_ = allocator_.AllocateBuffer(num_el2 * sizeof(uint16_t));
  // Convert floating point to bfloat16 using avx512
  float_to_bfloat16_2_avx512_unrolled_2(wts2_data_.data(),
                                        wts2_.Data<uint16_t>(),
                                        num_el2);  // K
  if (has_gelu) {
    // ssgmlp gemma ssmlp first additional simplified layer norm
    is_constant = 0;
    m3_weights = info.GetTensorConstantInput(2, &is_constant);
    const auto* wts3_data_ort = m3_weights.GetTensorData<Ort::Float16_t>();

    auto dimensions_wts3 = m3_weights.GetTensorTypeAndShapeInfo().GetShape();

    num_el3 = m3_weights.GetTensorTypeAndShapeInfo().GetElementCount();
    wts3_data_.reserve(num_el3);
    for (int i = 0; i < num_el3; i++) {
      wts3_data_.push_back(wts3_data_ort[i].ToFloat());
    }
    wts3_ = allocator_.AllocateBuffer(num_el3 * sizeof(uint16_t));
    // Convert floating point to bfloat16 using avx512
    float_to_bfloat16_2_avx512_unrolled_2(wts3_data_.data(),
                                          wts3_.Data<uint16_t>(),
                                          num_el3);  // K

    // ssgmlp gemma ssmlp second additional simplified layer norm
    is_constant = 0;
    m4_weights = info.GetTensorConstantInput(13, &is_constant);
    const auto* wts4_data_ort = m4_weights.GetTensorData<Ort::Float16_t>();

    auto dimensions_wts4 = m4_weights.GetTensorTypeAndShapeInfo().GetShape();
    num_el4 = m4_weights.GetTensorTypeAndShapeInfo().GetElementCount();
    wts4_data_.reserve(num_el4);
    for (int i = 0; i < num_el4; i++) {
      wts4_data_.push_back(wts4_data_ort[i].ToFloat());
    }

    wts4_ = allocator_.AllocateBuffer(num_el4 * sizeof(uint16_t));
    // Convert floating point to bfloat16 using avx512
    float_to_bfloat16_2_avx512_unrolled_2(wts4_data_.data(),
                                          wts4_.Data<uint16_t>(),
                                          num_el4);  // K
  }
  // MY_LOG(2) << "initialization for SSLRN done." << std::endl;

  // MLP
  //  Extracting the attribute information
  //  Gate proj
  // MY_LOG(2) << "initialization for MLP begin" << std::endl;
  gp_k = info.GetAttribute<int64_t>("gate_K");
  gp_n = info.GetAttribute<int64_t>("gate_N");
  gp_bits = info.GetAttribute<int64_t>("gate_bits");
  gp_block_size = info.GetAttribute<int64_t>("gate_block_size");
  // Up proj
  up_k = info.GetAttribute<int64_t>("up_K");
  up_n = info.GetAttribute<int64_t>("up_N");
  up_bits = info.GetAttribute<int64_t>("up_bits");
  up_block_size = info.GetAttribute<int64_t>("up_block_size");
  // Down proj
  dp_k = info.GetAttribute<int64_t>("down_K");
  dp_n = info.GetAttribute<int64_t>("down_N");
  dp_bits = info.GetAttribute<int64_t>("down_bits");
  dp_block_size = info.GetAttribute<int64_t>("down_block_size");

  try {
    input_cast_indices_ = info.GetAttributes<int64_t>("hybrid_llm_cast_input");
  } catch (const Ort::Exception&) {
    input_cast_indices_ = {0, 1};
  }

  try {
    output_cast_indices_ =
      info.GetAttributes<int64_t>("hybrid_llm_cast_output");
  } catch (const Ort::Exception&) {
    output_cast_indices_ = {0, 1};
  }

  // mladfmatmulbias operator handles

  std::map<std::string, std::any> attrs;
  attrs["op_version"] = mladfVersion();

  if (instances__ == 0) {
    // Create qlinear-2 handle
    gate_proj_ = std::make_shared<
      ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>(
      "bfloat16", "int4", "bfloat16", true, attrs);
  }
  auto gp_ptr =
    (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
      gate_proj_.get();

  if (instances__ == 0) {
    // Create qlinear-2 handle
    up_proj_ = std::make_shared<
      ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>(
      "bfloat16", "int4", "bfloat16", true, attrs);
  }
  auto up_ptr =
    (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
      up_proj_.get();

  if (instances__ == 0) {
    // Create qlinear-2 handle
    down_proj_ = std::make_shared<
      ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>>(
      "bfloat16", "int4", "bfloat16", true, attrs);
  }
  auto dp_ptr =
    (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
      down_proj_.get();

  int total_input_num = info.GetInputCount();
  is_constant = 0;
  Ort::ConstValue& last_input_tensor =
    info.GetTensorConstantInput(total_input_num - 1, &is_constant);
  const bool packed_consts = (18 == info.GetInputCount());
  // const bool packed_consts = false;
  if (!packed_consts) {
    is_constant = 0;
    int base_idx = 3;
    if (has_gelu) base_idx = 4;

    Ort::ConstValue& gp_weights_tensor =
      info.GetTensorConstantInput(base_idx, &is_constant);
    ;
    const int8_t* gp_wts = (gp_weights_tensor.GetTensorData<int8_t>());

    is_constant = 0;
    Ort::ConstValue& gp_scales_tensor =
      info.GetTensorConstantInput(base_idx + 1, &is_constant);
    const auto* gp_scl = gp_scales_tensor.GetTensorData<Ort::Float16_t>();

    int is_gpz_constant = 0;
    Ort::ConstValue& gp_zeros =
      info.GetTensorConstantInput(base_idx + 2, &is_gpz_constant);
    const int8_t* gp_zps = gp_zeros.GetTensorData<int8_t>();

    is_constant = 0;
    Ort::ConstValue& up_weights_tensor =
      info.GetTensorConstantInput(base_idx + 3, &is_constant);
    const int8_t* up_wts = (up_weights_tensor.GetTensorData<int8_t>());
    is_constant = 0;
    Ort::ConstValue& up_scales_tensor =
      info.GetTensorConstantInput(base_idx + 4, &is_constant);
    const auto* up_scl = up_scales_tensor.GetTensorData<Ort::Float16_t>();
    int is_upz_constant = 0;
    Ort::ConstValue& up_zeros =
      info.GetTensorConstantInput(base_idx + 5, &is_upz_constant);
    const int8_t* up_zps = up_zeros.GetTensorData<int8_t>();

    is_constant = 0;
    Ort::ConstValue& dp_weights_tensor =
      info.GetTensorConstantInput(base_idx + 6, &is_constant);
    const int8_t* dp_wts = (dp_weights_tensor.GetTensorData<int8_t>());
    is_constant = 0;
    Ort::ConstValue& dp_scales_tensor =
      info.GetTensorConstantInput(base_idx + 7, &is_constant);
    const auto* dp_scl = dp_scales_tensor.GetTensorData<Ort::Float16_t>();
    int is_dpz_constant = 0;
    Ort::ConstValue& dp_zeros =
      info.GetTensorConstantInput(base_idx + 8, &is_dpz_constant);
    const int8_t* dp_zps = dp_zeros.GetTensorData<int8_t>();
    // MY_LOG(2) << "Got attributes for MLP" << std::endl;

    /////////////////////////// Gate /////////////////////////////////
    std::vector<float> gp_bias(gp_n, 0);  // fill with zeros
    std::vector<float> gp_scales(gp_k * gp_n / gp_block_size);
    std::vector<int8_t> gp_weights(gp_k * gp_n, 0);
    // fill this with zeros for Symmetric quantization
    std::vector<int8_t> gp_zpoints(
      gp_zeros.GetTensorTypeAndShapeInfo().GetElementCount() * 2, 0);

    size_t gp_kblks = gp_k / gp_block_size;

    // Original weights are in NxK/2 packed as uint8
    // Convert to KXN uint8
    // mladf version 2 only support uint input, so no need to correct data to
    // int
    uint8_t wts_type_off = (mladfVersion() == "v2") ? 0 : 8;
    for (int64_t i = 0; i < gp_k; i += 2) {
      for (int64_t j = 0; j < gp_n; j++) {
        auto srcv = gp_wts[j * gp_k / 2 + i / 2];
        auto src0 = (srcv & 0xf) - wts_type_off;
        auto src1 = ((srcv & 0xf0) >> 4) - wts_type_off;
        gp_weights[i * gp_n + j] = static_cast<int8_t>(src0);
        gp_weights[(i + 1) * gp_n + j] = static_cast<int8_t>(src1);
      }
    }

    // Original Scales are in Nx(K/BlockSize) shape
    // Convert to (K/BLOCK_SIZE)xN shape
    for (int i = 0; i < gp_n; i++) {
      for (int j = 0; j < gp_kblks; j++) {
        gp_scales[j * gp_n + i] = gp_scl[i * gp_kblks + j].ToFloat();
      }
    }

    int64_t gzp_shape =
      (gp_n * std::floor((float)((gp_kblks + 1) * gp_bits) / 8.0f));
    // fill this with zeros for Symmetric quantization
    if (is_gpz_constant) {
      int gp_kblks_pad = 2 * gzp_shape / gp_n;
      for (int i = 0; i < gp_n; i++) {
        for (int j = 0; j < gp_kblks_pad; j = j + 2) {
          auto zpv = gp_zps[((i * gp_kblks_pad) / 2) + (j / 2)];
          gp_zpoints[j * gp_n + i] = (zpv & 0xf) - wts_type_off;
          gp_zpoints[(j + 1) * gp_n + i] = ((zpv & 0xf0) >> 4) - wts_type_off;
        }
      }
    }

    /////////////////////////// Up /////////////////////////////////
    std::vector<float> up_bias(up_n, 0);  // fill with zeros
    std::vector<float> up_scales(up_k * up_n / up_block_size);
    std::vector<int8_t> up_weights(up_k * up_n, 0);
    // fill this with zeros for Symmetric quantization
    std::vector<int8_t> up_zpoints(
      up_zeros.GetTensorTypeAndShapeInfo().GetElementCount() * 2, 0);

    size_t up_kblks = up_k / up_block_size;

    // Original weights are in NxK/2 packed as uint8
    // Convert to KXN uint8
    for (int64_t i = 0; i < up_k; i += 2) {
      for (int64_t j = 0; j < up_n; j++) {
        auto srcv = up_wts[j * up_k / 2 + i / 2];
        auto src0 = (srcv & 0xf) - wts_type_off;
        auto src1 = ((srcv & 0xf0) >> 4) - wts_type_off;
        up_weights[i * up_n + j] = static_cast<int8_t>(src0);
        up_weights[(i + 1) * up_n + j] = static_cast<int8_t>(src1);
      }
    }

    // Original Scales are in Nx(K/BlockSize) shape
    // Convert to (K/BLOCK_SIZE)xN shape
    for (int i = 0; i < up_n; i++) {
      for (int j = 0; j < up_kblks; j++) {
        up_scales[j * up_n + i] = up_scl[i * up_kblks + j].ToFloat();
      }
    }

    int64_t uzp_shape =
      (up_n * std::floor((float)((up_kblks + 1) * up_bits) / 8.0f));
    // fill this with zeros for Symmetric quantization
    if (is_upz_constant) {
      int up_kblks_pad = 2 * uzp_shape / up_n;
      for (int i = 0; i < up_n; i++) {
        for (int j = 0; j < up_kblks_pad; j = j + 2) {
          auto zpv = up_zps[((i * up_kblks_pad) / 2) + (j / 2)];
          up_zpoints[j * up_n + i] = (zpv & 0xf) - wts_type_off;
          up_zpoints[(j + 1) * up_n + i] = ((zpv & 0xf0) >> 4) - wts_type_off;
        }
      }
    }

    /////////////////////////// Down /////////////////////////////////
    std::vector<float> dp_bias(dp_n, 0);  // fill with zeros
    std::vector<float> dp_scales(dp_k * dp_n / dp_block_size);
    std::vector<int8_t> dp_weights(dp_k * dp_n, 0);
    // fill this with zeros for Symmetric quantization
    std::vector<int8_t> dp_zpoints(
      dp_zeros.GetTensorTypeAndShapeInfo().GetElementCount() * 2, 0);

    size_t dp_kblks = dp_k / dp_block_size;
    int64_t zp_shape =
      (dp_n * std::floor((float)((dp_kblks + 1) * dp_bits) / 8.0f));

    // Original weights are in NxK/2 packed as uint8
    // Convert to KXN uint8
    for (int64_t i = 0; i < dp_k; i += 2) {
      for (int64_t j = 0; j < dp_n; j++) {
        auto srcv = dp_wts[j * dp_k / 2 + i / 2];
        auto src0 = (srcv & 0xf) - wts_type_off;
        auto src1 = ((srcv & 0xf0) >> 4) - wts_type_off;
        dp_weights[i * dp_n + j] = static_cast<int8_t>(src0);
        dp_weights[(i + 1) * dp_n + j] = static_cast<int8_t>(src1);
      }
    }

    // Original Scales are in Nx(K/BlockSize) shape
    // Convert to (K/BLOCK_SIZE)xN shape
    for (int i = 0; i < dp_n; i++) {
      for (int j = 0; j < dp_kblks; j++) {
        dp_scales[j * dp_n + i] = dp_scl[i * dp_kblks + j].ToFloat();
      }
    }

    // fill this with zeros for Symmetric quantization
    if (is_dpz_constant) {
      int dp_kblks_pad = 2 * zp_shape / dp_n;
      for (int i = 0; i < dp_n; i++) {
        for (int j = 0; j < dp_kblks_pad; j = j + 2) {
          // auto zpv = dp_zps[((i * dp_kblks) / 2) + (j / 2)];
          auto zpv = dp_zps[((i * dp_kblks_pad) / 2 + j / 2)];
          dp_zpoints[j * dp_n + i] = (zpv & 0xf) - wts_type_off;
          dp_zpoints[(j + 1) * dp_n + i] = ((zpv & 0xf0) >> 4) - wts_type_off;
        }
      }
    }

    //////////////// Init Gate //////////////////
    // weights
    std::tuple<int, int> gp_wts_shape = {static_cast<int>(gp_k),
                                         static_cast<int>(gp_n)};
    std::vector<size_t> gp_wts_shape_dd = {static_cast<size_t>(gp_k),
                                           static_cast<size_t>(gp_n)};

    Tensor gp_wts_tensor = {gp_weights.data(), gp_wts_shape_dd, "int4"};
    Tensor gp_scl_tensor = {
      gp_scales.data(), {(size_t)gp_block_size, 1}, "float"};
    Tensor gp_zps_tensor = {gp_zpoints.data(), gp_wts_shape_dd, "int4"};
    Tensor gp_bias_tensor = {
      gp_bias.data(), {(size_t)gp_block_size, 1}, "float"};

    std::vector<Tensor> gp_const_tensors = {gp_wts_tensor, gp_bias_tensor,
                                            gp_scl_tensor, gp_zps_tensor};

    std::map<std::string, std::any> gp_attrs;
    gp_attrs["default_shape"] = 1;
    gp_attrs["op_version"] = mladfVersion();
    gp_attrs["group_size"] = gp_block_size;
    gp_attrs["max_m"] = maxSeqLength();
    gp_attrs["skip_create_output"] = 1;
    gp_ptr->initialize_const_params(gp_const_tensors, gp_attrs);

    //////////////// Init Up //////////////////
    // weights
    std::tuple<int, int> up_wts_shape = {static_cast<int>(up_k),
                                         static_cast<int>(up_n)};
    std::vector<size_t> up_wts_shape_dd = {static_cast<size_t>(up_k),
                                           static_cast<size_t>(up_n)};

    Tensor up_wts_tensor = {up_weights.data(), up_wts_shape_dd, "int4"};
    Tensor up_scl_tensor = {
      up_scales.data(), {(size_t)up_block_size, 1}, "float"};
    Tensor up_zps_tensor = {up_zpoints.data(), up_wts_shape_dd, "int4"};
    Tensor up_bias_tensor = {
      up_bias.data(), {(size_t)up_block_size, 1}, "float"};

    std::vector<Tensor> up_const_tensors = {up_wts_tensor, up_bias_tensor,
                                            up_scl_tensor, up_zps_tensor};

    std::map<std::string, std::any> up_attrs;
    up_attrs["default_shape"] = 1;
    up_attrs["op_version"] = mladfVersion();
    up_attrs["group_size"] = up_block_size;
    up_attrs["max_m"] = maxSeqLength();
    up_attrs["skip_create_output"] = 1;
    up_ptr->initialize_const_params(up_const_tensors, up_attrs);

    //////////////// Init Down //////////////////
    // weights
    std::tuple<int, int> dp_wts_shape = {static_cast<int>(dp_k),
                                         static_cast<int>(dp_n)};
    std::vector<size_t> dp_wts_shape_dd = {static_cast<size_t>(dp_k),
                                           static_cast<size_t>(dp_n)};

    Tensor dp_wts_tensor = {dp_weights.data(), dp_wts_shape_dd, "int4"};
    Tensor dp_scl_tensor = {
      dp_scales.data(), {(size_t)dp_block_size, 1}, "float"};
    Tensor dp_zps_tensor = {dp_zpoints.data(), dp_wts_shape_dd, "int4"};
    Tensor dp_bias_tensor = {
      dp_bias.data(), {(size_t)dp_block_size, 1}, "float"};

    std::vector<Tensor> dp_const_tensors = {dp_wts_tensor, dp_bias_tensor,
                                            dp_scl_tensor, dp_zps_tensor};

    std::map<std::string, std::any> dp_attrs;
    dp_attrs["default_shape"] = 1;
    dp_attrs["op_version"] = mladfVersion();
    dp_attrs["group_size"] = dp_block_size;
    dp_attrs["max_m"] = maxSeqLength();
    dp_attrs["skip_create_output"] = 1;
    dp_ptr->initialize_const_params(dp_const_tensors, dp_attrs);
  } else  // packed_consts = true
  {
    int is_constant = 0;
    Ort::ConstValue gp_packed_consts =
      info.GetTensorConstantInput(total_input_num - 3, &is_constant);
    if (is_constant) {
      if (gp_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount() > 1) {
        const uint8_t* value = gp_packed_consts.GetTensorData<uint8_t>();
        initialize(
          value, gp_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount(),
          gp_block_size, gp_ptr, gp_k, gp_n, 0, true);
      } else {
        if (!useExternalData()) {
          throw std::invalid_argument(
            "No external_data_file specified in session config");
        }

        jit_tensor_gate_ = getExternalTensorInfo(header, name(), -3);
        jit_max_bo_size_gate_ = proto::getNpuMaxSize(header, op_type_);
      }
    }

    is_constant = 0;
    Ort::ConstValue up_packed_consts =
      info.GetTensorConstantInput(total_input_num - 2, &is_constant);
    if (is_constant) {
      if (up_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount() > 1) {
        const uint8_t* value = up_packed_consts.GetTensorData<uint8_t>();
        initialize(
          value, up_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount(),
          up_block_size, up_ptr, up_k, up_n, 0, true);
      } else {
        if (!useExternalData()) {
          throw std::invalid_argument(
            "No external_data_file specified in session config");
        }

        jit_tensor_up_ = getExternalTensorInfo(header, name(), -2);
        jit_max_bo_size_up_ = proto::getNpuMaxSize(header, op_type_);
      }
    }

    is_constant = 0;
    Ort::ConstValue dp_packed_consts =
      info.GetTensorConstantInput(total_input_num - 1, &is_constant);
    if (is_constant) {
      if (dp_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount() > 1) {
        const uint8_t* value = dp_packed_consts.GetTensorData<uint8_t>();
        initialize(
          value, dp_packed_consts.GetTensorTypeAndShapeInfo().GetElementCount(),
          dp_block_size, dp_ptr, dp_k, dp_n, 0, true);
      } else {
        if (!useExternalData()) {
          throw std::invalid_argument(
            "No external_data_file specified in session config");
        }

        jit_tensor_down_ = getExternalTensorInfo(header, name(), -1);
        jit_max_bo_size_down_ = proto::getNpuMaxSize(header, op_type_);

        // load weights after all BO sizes set
        loadFirstData();
      }
    }
  }

  if (instances__ == 0) {
    std::map<std::string, std::any> attr_mul = {{"skip_create_input", 1},
                                                {"skip_create_output", 1},
                                                {"op_version", mladfVersion()}};
    // ElwMul
    ewmul_ = std::make_shared<ryzenai::elw_mul<uint16_t, uint16_t, uint16_t>>(
      "bfloat16", true, attr_mul);
    if (has_gelu) {
      attr_mul["op_name"] = std::string("gelu");
    }
    // Silu
    silu_ = std::make_shared<ryzenai::silu<uint16_t, uint16_t>>("bfloat16",
                                                                true, attr_mul);
  }

  get_buffer_size(getNPUKernelGranularity(getInitPromptSize(session_configs)));
  inter_buffer_update();

  cnt_ = instances__++;
  // MY_LOG(2) << "SSMLP- Init MLP done";
#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point config_end = Clock::now();
  const Duration config_duration = config_end - config_start;
  measurements_.at(EventID::CONFIG_ID) += config_duration;
#endif
}

AMDSSGMLPKernel::~AMDSSGMLPKernel() {
  inter_buffer_release();

#ifdef NPU_SS_MLP_PROFILE_EN
  std::ostringstream os;

  int event_id = 0;

  for (const auto& measurement : measurements_) {
    os << name() << ",NPUSSMLP," << event_id << ","
       << MillisecondsFp{measurement}.count() << "\n";

    event_id++;
  }

  std::cout << os.str() << std::flush;
#endif

  instances__--;
  if (instances__ == 0) {
    for (int i = 0; i < readAhead(); i++) {
      bo_data_down_[i] = {};
      bo_data_gate_[i] = {};
      bo_data_up_[i] = {};
    }
  }
}

void AMDSSGMLPKernel::readDataImpl(int idx) {
  updateJitBuffer(dynamicJitFactor(), bo_data_gate_[idx], jit_tensor_gate_.size,
                  jit_max_bo_size_gate_);
  updateJitBuffer(dynamicJitFactor(), bo_data_up_[idx], jit_tensor_up_.size,
                  jit_max_bo_size_up_);
  updateJitBuffer(dynamicJitFactor(), bo_data_down_[idx], jit_tensor_down_.size,
                  jit_max_bo_size_down_);
  const auto external_data = externalData().string();
  loadBin(bo_data_gate_[idx].Data(), external_data, jit_tensor_gate_.size,
          jit_tensor_gate_.offset);
  loadBin(bo_data_up_[idx].Data(), external_data, jit_tensor_up_.size,
          jit_tensor_up_.offset);
  loadBin(bo_data_down_[idx].Data(), external_data, jit_tensor_down_.size,
          jit_tensor_down_.offset);
}

void AMDSSGMLPKernel::loadDataImpl(int idx) {
  // if we're reading everything, we don't need to use a shared buffer
  const bool use_shared_buffer = isJitEnabled();

  auto gate_ptr =
    (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
      gate_proj_.get();
  initialize((const uint8_t*)bo_data_gate_[idx].Data(), jit_tensor_gate_.size,
             gp_block_size, gate_ptr, gp_k, gp_n, bo_data_gate_[idx].Size(),
             true, use_shared_buffer);
  auto up_ptr =
    (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
      up_proj_.get();

  initialize((const uint8_t*)bo_data_up_[idx].Data(), jit_tensor_up_.size,
             up_block_size, up_ptr, up_k, up_n, bo_data_up_[idx].Size(), true,
             use_shared_buffer);

  auto down_ptr =
    (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
      down_proj_.get();
  initialize((const uint8_t*)bo_data_down_[idx].Data(), jit_tensor_down_.size,
             dp_block_size, down_ptr, dp_k, dp_n, bo_data_down_[idx].Size(),
             true, use_shared_buffer);
}
void AMDSSGMLPKernel::get_buffer_size(size_t kernel_size) {
  // clang-format off
  // memory layout
  // |[--down output--][--down in/elwmul out--][--up output--][--gate output--][--add in0--][--add in1--]
  // clang-format on
  // TODO pad rmsnorm input
  auto gp_ = (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
               gate_proj_.get();
  // Up projection
  auto up_ = (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
               up_proj_.get();
  // Down projection
  auto dp_ = (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
               down_proj_.get();

  auto elwmul = (ryzenai::elw_mul<uint16_t, uint16_t, uint16_t>*)ewmul_.get();
  std::vector<size_t> a_shape_g = {1, kernel_size, static_cast<size_t>(gp_k)};
  std::vector<size_t> b_shape_g = {static_cast<size_t>(gp_k),
                                   static_cast<size_t>(gp_n)};
  std::vector<size_t> c_shape_g = {1, kernel_size, static_cast<size_t>(gp_n)};
  std::vector<size_t> b_shape_u = {static_cast<size_t>(up_k),
                                   static_cast<size_t>(up_n)};
  std::vector<size_t> c_shape_u = {1, kernel_size, static_cast<size_t>(up_n)};
  std::vector<size_t> a_shape_d = {1, kernel_size, static_cast<size_t>(dp_k)};
  std::vector<size_t> b_shape_d = {static_cast<size_t>(dp_k),
                                   static_cast<size_t>(dp_n)};
  std::vector<size_t> c_shape_d = {1, kernel_size, static_cast<size_t>(dp_n)};
  NPUTensor input_tensor_g = {nullptr, a_shape_g, "bfloat16"};
  NPUTensor wts_tensor_g = {nullptr, b_shape_g, "bfloat16"};
  NPUTensor out_tensor_g = {nullptr, c_shape_g, "bfloat16"};
  NPUTensor wts_tensor_u = {nullptr, b_shape_u, "bfloat16"};
  NPUTensor out_tensor_u = {nullptr, c_shape_u, "bfloat16"};
  NPUTensor input_tensor_d = {nullptr, a_shape_d, "bfloat16"};
  NPUTensor wts_tensor_d = {nullptr, b_shape_d, "bfloat16"};
  NPUTensor out_tensor_d = {nullptr, c_shape_d, "bfloat16"};
  NPUTensor placeholder;
  std::vector<NPUTensor> inputs_g = {input_tensor_g, wts_tensor_g,
                                     placeholder,    placeholder,
                                     placeholder,    out_tensor_g};
  std::vector<NPUTensor> inputs_u = {input_tensor_g, wts_tensor_u,
                                     placeholder,    placeholder,
                                     placeholder,    out_tensor_u};
  std::vector<NPUTensor> inputs_d = {input_tensor_d, wts_tensor_d,
                                     placeholder,    placeholder,
                                     placeholder,    out_tensor_d};

  std::vector<NPUTensor> inputs_add = {input_tensor_g, input_tensor_g};
  std::vector<NPUTensor> outputs_add = {input_tensor_g};

  std::vector<NPUTensor> inputs_mul = {input_tensor_d, input_tensor_d};
  std::vector<NPUTensor> outputs_mul = {input_tensor_d};

  std::vector<NPUTensor> outputs;
  std::map<std::string, std::any> attrs;
  std::vector<int> grp_size = {static_cast<int>(gp_block_size)};
  attrs["group_size"] = grp_size;
  std::vector<OpArgMap> arg_map_g =
    gp_->get_buffer_reqs(inputs_g, outputs, attrs);
  grp_size = {static_cast<int>(up_block_size)};
  attrs["group_size"] = grp_size;
  std::vector<OpArgMap> arg_map_u =
    up_->get_buffer_reqs(inputs_u, outputs, attrs);
  grp_size = {static_cast<int>(dp_block_size)};
  attrs["group_size"] = grp_size;
  std::vector<OpArgMap> arg_map_d =
    dp_->get_buffer_reqs(inputs_d, outputs, attrs);
  auto size_map = get_NPU_tensor_size(arg_map_d, mladfVersion());
  size_t d_bo_in_size = size_map["in0"];
  size_t d_bo_size = size_map["out"];
  size_t scratch0_bo_size = 0;
  buffer_size_ = 0;

  if (mladfVersion() == "v2") {
    scratch0_bo_size = size_map["scratch"];
  }
  size_map = get_NPU_tensor_size(arg_map_u, mladfVersion());
  size_t u_bo_size = size_map["out"];
  if (mladfVersion() == "v2") {
    if (scratch0_bo_size < size_map["scratch"])
      scratch0_bo_size = size_map["scratch"];
  }
  size_map = get_NPU_tensor_size(arg_map_g, mladfVersion());
  size_t g_bo_size = size_map["out"];
  if (mladfVersion() == "v2") {
    if (scratch0_bo_size < size_map["scratch"])
      scratch0_bo_size = size_map["scratch"];
  }

  // add
  std::vector<OpArgMap> arg_map_add =
    add_->get_buffer_reqs(inputs_add, outputs_add);
  size_map = get_NPU_tensor_size(arg_map_add, mladfVersion());
  auto add_bo_size = size_map["in0"];
  auto add_size = alignTo4096(add_bo_size);
  update_buffer_map("add", buffer_size_, add_size);
  buffer_size_ += add_size;
  update_buffer_map("add1", buffer_size_, add_size);
  buffer_size_ += add_size;
  // mul
  std::vector<OpArgMap> arg_map_mul =
    elwmul->get_buffer_reqs(inputs_mul, outputs_mul);
  size_map = get_NPU_tensor_size(arg_map_mul, mladfVersion());
  auto mul_out_bo_size = size_map["out"];
  // MLP block - match order they are executed
  auto gp_size = alignTo4096(g_bo_size);
  update_buffer_map("gp", buffer_size_, gp_size);
  buffer_size_ += gp_size;
  auto up_size = alignTo4096(u_bo_size);
  update_buffer_map("up", buffer_size_, up_size);
  buffer_size_ += up_size;
  auto dp_in_size = alignTo4096(std::max(d_bo_in_size, mul_out_bo_size));
  update_buffer_map("elwmul_out", buffer_size_, dp_in_size);
  buffer_size_ += dp_in_size;
  auto dp_size = alignTo4096(d_bo_size);
  update_buffer_map("dp", buffer_size_, dp_size);
  buffer_size_ += dp_size;
  if (mladfVersion() == "v2") {
    auto scratch0_size = alignTo4096(scratch0_bo_size);
    update_buffer_map("scratch", buffer_size_, scratch0_size);
    buffer_size_ += scratch0_size;
  }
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
#define M_PI 3.14159265358979323846

static float gelu(float x) {
  // float sigmoid = 1 / (std::exp(-x * 1.702) + 1);
  // float fSilu = x * sigmoid;
  // return fSilu;
  constexpr float B = 0.7978845608028654f;  // sqrt(2.0 / M_PI)
  constexpr float C = 0.035677408136300125f;
  return 0.5 * (1 + std::tanh(x * (C * x * x + B))) * x;
  // const float sqrt2_over_pi = std::sqrt(2.0f / static_cast<float>(M_PI));
  // return 0.5f * x * (1.0f + std::tanh(sqrt2_over_pi * (x +
  // 0.035677408136300125f * x * x * x)));
}

// Function to apply GELU element-wise to an array (using pointers)
static void apply_gelu(float* input, float* output, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    output[i] = gelu(input[i]);
  }
}

template <bool accurate>
static void gelu_cpu(std::uint16_t* in_ptr, std::uint16_t* out_ptr, int M,
                     int K) {
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      std::uint32_t val_int = in_ptr[i * K + j] << 16;
      float val = *reinterpret_cast<float*>(&val_int);

      // SiLU(x) = x * Sigmoid(x)
      // Sigmoid(x) = 1/(1 + e^-x) = e^x / (1 + e^x)
      //                           = 1 - 1 / (1 + e^x)
      // for numerical stability use following
      //  x >= 0  : 1/(1 + e^-x)
      //  x < 0   : 1 - 1 / (1 + e^x)

      if constexpr (accurate) {
        bool is_neg = val < 0;
        float val_abs = is_neg ? -val : val;
        __m128 x = _mm_set_ss(1.0f + std::expf(-val_abs * 1.702));
        x = _mm_rcp_ss(x);

        float recip = 0;

        _mm_store_ss(&recip, x);

        float sigmoid_val = is_neg ? (1 - recip) : (recip);

        val = val * sigmoid_val;
      } else {
        val = val * (1.0f / (1.0f + std::expf(-val * 1.702)));
      }

      val_int = *reinterpret_cast<std::uint32_t*>(&val);

      out_ptr[i * K + j] = (val_int >> 16) & 0xFFFF;
    }
  }
}

template <typename T>
static void writeToFile(std::string filename, const T* data, size_t size) {
  std::ofstream file(filename, std::ios::binary);

  if (!file) {
    throw std::ios_base::failure("Failed to open file");
  }
  file.write((char*)(data), size * sizeof(T));

  if (!file) {
    throw std::ios_base::failure("Failed to write data to file");
  }
  file.close();
}

void AMDSSGMLPKernel::sln_ort_cpu_2(OrtKernelContext* context, float* in_data,
                                    size_t B, size_t M, size_t K,
                                    float* out_data) {
  size_t num_elements = B * M * K;
  float* input_a = (float*)_aligned_malloc(num_elements * sizeof(float), 64);
  float* output_1 = (float*)_aligned_malloc(num_elements * sizeof(float), 64);
  MemCpy(input_a, in_data, num_elements * sizeof(float));
  // Define input shape
  std::vector<int64_t> input_shape = {
    (int64_t)B, (int64_t)M,
    (int64_t)K};  // Replace with your actual input shape

  // Create memory info
  Ort::MemoryInfo memory_info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Create input tensor
  Ort::Value input_tensor_a = Ort::Value::CreateTensor<float>(
    memory_info, input_a, num_elements, input_shape.data(), input_shape.size());

  Ort::Value output_tensor_1 =
    Ort::Value::CreateTensor<float>(memory_info, output_1, num_elements,
                                    input_shape.data(), input_shape.size());

  std::vector<int64_t> wts_shape = {(int64_t)K};
  Ort::Value wts = Ort::Value::CreateTensor<float>(
    memory_info, wts4_data_.data(), K, wts_shape.data(), wts_shape.size());
  const OrtValue* inputs[2] = {input_tensor_a, wts};

  OrtValue* outputs[1] = {output_tensor_1};
  op_sln2_.Invoke(context, inputs, 2, outputs, 1);
  MemCpy(out_data, output_1, num_elements * sizeof(float));

  _aligned_free(input_a);
  _aligned_free(output_1);
}

void AMDSSGMLPKernel::sln_ort_cpu(OrtKernelContext* context, uint16_t* in_data,
                                  size_t B, size_t M, size_t K,
                                  uint16_t* out_data) {
  size_t num_elements = B * M * K;
  float* input_a = (float*)_aligned_malloc(num_elements * sizeof(float), 64);
  float* output_1 = (float*)_aligned_malloc(num_elements * sizeof(float), 64);

  bfloat16_to_float_avx512_unrolled(in_data, input_a, num_elements);  // M x K
  // Define input shape
  std::vector<int64_t> input_shape = {
    (int64_t)B, (int64_t)M,
    (int64_t)K};  // Replace with your actual input shape

  // Create memory info
  Ort::MemoryInfo memory_info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // Create input tensor
  Ort::Value input_tensor_a = Ort::Value::CreateTensor<float>(
    memory_info, input_a, num_elements, input_shape.data(), input_shape.size());

  Ort::Value output_tensor_1 =
    Ort::Value::CreateTensor<float>(memory_info, output_1, num_elements,
                                    input_shape.data(), input_shape.size());

  std::vector<int64_t> wts_shape = {(int64_t)K};
  Ort::Value wts = Ort::Value::CreateTensor<float>(
    memory_info, wts3_data_.data(), K, wts_shape.data(), wts_shape.size());
  const OrtValue* inputs[2] = {input_tensor_a, wts};

  OrtValue* outputs[1] = {output_tensor_1};
  op_sln_.Invoke(context, inputs, 2, outputs, 1);

  float_to_bfloat16_avx512_unrolled(output_1, out_data,
                                    M * K);  // M x K

  _aligned_free(input_a);
  _aligned_free(output_1);
}

void AMDSSGMLPKernel::Compute(OrtKernelContext* context) {
  // to dump to file
  // MY_LOG(2) << "\n\n- AMD SSLRN compute start ...\n";

#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point compute_start = Clock::now();
#endif

  int cnt = cnt_;
  bool wait_for_data = false;
  if (useExternalData()) {
    auto t1 = std::chrono::high_resolution_clock::now();

    readData();
    wait_for_data = true;
  }

  Ort::KernelContext ctx(context);
  auto num_inputs = ctx.GetInputCount();
  auto num_outputs = ctx.GetOutputCount();

  initializeKernels();

  // passing true to execute causes it to wait
  const bool execute_sync = !continueOnException();
  const bool execute_async = false;

  // MY_LOG(2) << "num_inputs " << num_inputs << " "
  //           << "num_outputs " << num_outputs << " ";

  auto input = ctx.GetInput(0);  // Input
  auto skip = ctx.GetInput(1);   // skip

  auto dimensions_input = input.GetTensorTypeAndShapeInfo().GetShape();
  auto dimensions_skip = skip.GetTensorTypeAndShapeInfo().GetShape();

  size_t B = dimensions_input[0];  // Batch
  size_t M = dimensions_input[1];  // Seq len
  size_t K = dimensions_input[2];  // Hidden size = Num_heads * Head_size
  size_t num_elements = B * M * K;

  auto npu_kernel_size = getNPUKernelGranularity(M);

  get_buffer_size(npu_kernel_size);
  inter_buffer_update();

  auto in_data = input.GetTensorData<uint16_t>();
  auto skip_data = skip.GetTensorData<uint16_t>();

  Ort::MemoryInfo memory_info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  std::vector<bool> input_cast = {false, false};
  bool output_cast = false;

  uint16_t* input_ptr = nullptr;
  uint16_t* skip_ptr = nullptr;
  if (!input_cast_indices_.empty()) {
    for (int i = 0; i < input_cast_indices_.size(); i++) input_cast[i] = true;
  }

  auto add_op0_info = get_tensor_size("add");

  auto curr_add_input_bo_size = get_xrt_bo_size(add_->get_inputs()[0]);

  bool rebind_add = false;
  bool rebind_mlp = false;

  // NOTE: this assumes buffer layout is
  //[add_op0|add_op1|gate|up|down]
  if ((curr_add_input_bo_size != add_op0_info.second) || rebind_[op_type_]) {
    rebind_add = true;
    rebind_mlp = true;
  }

  if (rebind_add) {
    auto buffer_add = get_tensor_size("add");

    add_->create_bo((void*)((int8_t*)get_fm() + buffer_add.first),
                    buffer_add.second, 0);
    auto buffer_add_1 = get_tensor_size("add1");
    add_->create_bo((void*)((int8_t*)get_fm() + buffer_add_1.first),
                    buffer_add_1.second, 1);
  }

  bool need_op0_copy = true;

  // Create NPU input tensor
  auto input_count = input.GetTensorTypeAndShapeInfo().GetElementCount();
  if (input_cast[0]) {
    RecordDuration(Metric::Casting, [&]() {
      auto add_op0 = add_->get_inputs()[0];

      uint16_t* add_input_0_map = add_op0.map<uint16_t*>();

      Ort::Value input_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
        memory_info, (Ort::BFloat16_t*)add_input_0_map, input_count,
        dimensions_input.data(), dimensions_input.size());
      // Cast from fp16 to bf16
      const OrtValue* fp16_input[1] = {input};
      OrtValue* bf16_input[1] = {input_bf16};
      cpu_cast_fp16_to_bf16_op_.Invoke(context, fp16_input, 1, bf16_input, 1);
      input_ptr = add_input_0_map;
      need_op0_copy = false;
      RecordDuration(Metric::XRTBOSync,
                     [&]() { add_op0.sync(XCL_BO_SYNC_BO_TO_DEVICE); });
    });
  } else
    input_ptr = (uint16_t*)in_data;

  if (input_cast[1]) {
    // Create NPU skip tensor
    RecordDuration(Metric::Casting, [&]() {
      auto input_count_skip =
        skip.GetTensorTypeAndShapeInfo().GetElementCount();
      npu_skip_buffer_.resize(input_count_skip);

      Ort::Value input_skip_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
        memory_info, npu_skip_buffer_.data(), input_count_skip,
        dimensions_skip.data(), dimensions_skip.size());

      // Cast from fp16 to bf16
      const OrtValue* fp16_input_skip[1] = {skip};
      OrtValue* bf16_input_skip[1] = {input_skip_bf16};
      cpu_cast_fp16_to_bf16_op_.Invoke(context, fp16_input_skip, 1,
                                       bf16_input_skip, 1);
      skip_ptr = (uint16_t*)npu_skip_buffer_.data();
    });
  } else
    skip_ptr = (uint16_t*)skip_data;

#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point input_format_start = Clock::now();
#endif

#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point input_format_end = Clock::now();
#endif
  std::vector<size_t> a_shape = {M, K};
  if (seq_len_ != M) {
    tryContinueOnException([&]() {
      RecordDuration(Metric::Tiling,
                     [&]() { rms_norm3_->set_kernel_shape(a_shape); });
    });
    tryContinueOnException([&]() {
      RecordDuration(Metric::Tiling,
                     [&]() { add_->set_kernel_shape(a_shape); });
    });
    tryContinueOnException([&]() {
      RecordDuration(Metric::Tiling,
                     [&]() { rms_norm_->set_kernel_shape(a_shape); });
    });
  }

  std::vector<xrt::bo> rms_norm3_outputs_;
  if (has_gelu) {
    // ssgmlp - gemma ssmlp first additional simplified layer norm
    //  SLN
    static bool sln_cpu = false;  // true;
    rms_norm3_outputs_ = {rms_norm3_->get_outputs()[0]};
    if (!sln_cpu) {
      const auto rms_norm_operand_size_in_bytes =
        a_shape[0] * a_shape[1] * sizeof(uint16_t);
      auto rms_norm3_inputs = rms_norm3_->get_inputs();
      uint16_t* rms_norm3_input_0_map = rms_norm3_inputs[0].map<uint16_t*>();
      MemCpy((void*)rms_norm3_input_0_map, (uint16_t*)skip_ptr,
             rms_norm_operand_size_in_bytes);

      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm3_inputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });

      auto rms_norm3_wt_inputs = rms_norm3_->get_inputs()[1];
      uint16_t* rms_wt3_map = rms_norm3_wt_inputs.map<uint16_t*>();
      MemCpy((void*)rms_wt3_map, wts3_.Data(), num_el3 * sizeof(uint16_t));
      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm3_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });
      std::vector<xrt::bo> rms_in3 = {rms_norm3_inputs[0], rms_norm3_wt_inputs};

      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          rms_norm3_->execute(rms_in3, rms_norm3_outputs_, execute_sync);
        });
      });
      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm3_outputs_[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      });
      skip_ptr = rms_norm3_outputs_[0].map<uint16_t*>();

    } else {
      uint16_t* out_ptr = rms_norm3_outputs_[0].map<uint16_t*>();
      sln_ort_cpu(context, (uint16_t*)skip_ptr, B, M, K, skip_ptr);
      // rms_norm3_outputs_[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
  }

  // sslrn1 aie kernel bos
  std::vector<xrt::bo> rms_norm1_outputs_;
  std::vector<xrt::bo> add1_outputs_;
  const bool supported_shapes =
    (M > 1) || (std::find(supported_lengths.begin(), supported_lengths.end(),
                          M) != supported_lengths.end());

  RyzenMM::BufferRef input_a, input_b, output_1, output_2;

  // for cpu
  sslrn_cpu_out = false;
  RyzenMM::BufferRef sslrn_out_data_token1;

  if (supported_shapes) {
    auto add_inputs = add_->get_inputs();
    std::vector<xrt::bo> add0_in;
    const auto add_operand_size_in_bytes =
      a_shape[0] * a_shape[1] * sizeof(uint16_t);
    if (has_gelu) {
      add0_in = {add_inputs[0], rms_norm3_outputs_[0]};
    } else {
      uint16_t* add_input_1_map = add_inputs[1].map<uint16_t*>();
      MemCpy((void*)add_input_1_map, (uint16_t*)skip_ptr,
             add_operand_size_in_bytes);
      add_inputs[1].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    // do add in-place
    add1_outputs_ = {add_inputs[0]};

    auto rms_norm_wt_inputs = rms_norm_->get_inputs()[1];
    rms_norm1_outputs_ = {add_inputs[1]};

    // Input BO
    if (need_op0_copy) {
      uint16_t* add_input_0_map = add_inputs[0].map<uint16_t*>();
      MemCpy((void*)add_input_0_map, (uint16_t*)input_ptr,
             add_operand_size_in_bytes);
    }

    RecordDuration(Metric::XRTBOSync,
                   [&]() { add_inputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE); });

    constexpr bool rmsnorm_cpu_en = false;
    if (has_gelu) {
      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution,
                       [&]() { add_->execute(add0_in, add1_outputs_, true); });
      });
    } else {
      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          add_->execute(add_inputs, add1_outputs_, true);
        });
      });
    }

    uint16_t* rms_wt_map = rms_norm_wt_inputs.map<uint16_t*>();
    MemCpy((void*)rms_wt_map, wts_.Data(), num_el * sizeof(uint16_t));
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });

    if constexpr (!rmsnorm_cpu_en) {
      std::vector<xrt::bo> rms_in = {add1_outputs_[0], rms_norm_wt_inputs};
      // Execute RMS Norm
      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          rms_norm_->execute(rms_in, rms_norm1_outputs_, execute_async);
        });
      });
    } else {
      // std::cout << "rmsnorm1 on cpu M = " << M << ", K = " << K << "\n";

      std::uint16_t* in_ptr = add1_outputs_[0].map<std::uint16_t*>();
      std::uint16_t* const_ptr = rms_wt_map;
      std::uint16_t* out_ptr = rms_norm1_outputs_[0].map<std::uint16_t*>();

      RecordDuration(Metric::XRTBOSync, [&]() {
        add1_outputs_[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      });

      rmsnorm_cpu(in_ptr, const_ptr, out_ptr, M, K, epsilon_);

      // make sure to sync back to NPU
      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm1_outputs_[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });
    }

    // MY_LOG(2) << "- SSLRN 1 AIE done ...\n";

  } else {
    // MY_LOG(2) << "- AMD SSLRN CPU ...\n";
    sslrn_cpu_out =
      true;  // set flag to notify MLP and next SSLRN to memcopy and sync
             // outputs of SSLRN 1 with input of MLP and SSLRN2
    sslrn_out_data_token1 = allocator_.AllocateBuffer(M * K * sizeof(uint16_t));
    // Define input shape
    std::vector<int64_t> input_shape = {(int64_t)B, (int64_t)M, (int64_t)K};
    // sln_ort_cpu(
    //   context, (uint16_t*)skip_ptr,
    //   B, M, K, skip_ptr);
    RecordDuration(Metric::Casting, [&]() {
      if (!input_a)
        input_a = allocator_.AllocateBuffer(num_elements * sizeof(float));
      if (!input_b)
        input_b = allocator_.AllocateBuffer(num_elements * sizeof(float));
      if (!output_1)
        output_1 = allocator_.AllocateBuffer(num_elements * sizeof(float));
      if (!output_2)
        output_2 = allocator_.AllocateBuffer(num_elements * sizeof(float));

      bfloat16_to_float_avx512_unrolled((uint16_t*)input_ptr,
                                        input_a.Data<float>(),
                                        num_elements);  // M x K
      bfloat16_to_float_avx512_unrolled((uint16_t*)skip_ptr,
                                        input_b.Data<float>(), num_elements);
    });

    // Create memory info
    Ort::MemoryInfo memory_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto dimensions_wts = m_weights.GetTensorTypeAndShapeInfo().GetShape();

    // Create input tensor

    {
      Ort::Value input_tensor_a = Ort::Value::CreateTensor<float>(
        memory_info, input_a.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value input_tensor_b = Ort::Value::CreateTensor<float>(
        memory_info, input_b.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value output_tensor_1 = Ort::Value::CreateTensor<float>(
        memory_info, output_1.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value output_tensor_2 = Ort::Value::CreateTensor<float>(
        memory_info, output_2.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value ort_wts_val = Ort::Value::CreateTensor<float>(
        memory_info, wts_data_.data(), num_el, dimensions_wts.data(),
        dimensions_wts.size());
      const OrtValue* inputs[3] = {input_tensor_a, input_tensor_b,
                                   ort_wts_val.GetConst()};

      OrtValue* outputs[4] = {output_tensor_1, nullptr, nullptr,
                              output_tensor_2};

      op_k.Invoke(context, inputs, 3, outputs, 4);
    }

    float_to_bfloat16_2_avx512_unrolled_2(
      output_1.Data<float>(), sslrn_out_data_token1.Data<uint16_t>(),
      M * K);  // M x K
  }

#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point add_rms_0_end = Clock::now();
#endif
  // MY_LOG(2) << "- AMD SSLRN1 compute done ...\n";
  ///////////////////////////////////////////////////////////
  // MY_LOG(2) << "- MLP compute start ...";
  auto input_shape = dimensions_input;

  // Gate projection
  auto gp_ = (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
               gate_proj_.get();
  // Up projection
  auto up_ = (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
               up_proj_.get();
  // Down projection
  auto dp_ = (ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>*)
               down_proj_.get();

  if (wait_for_data) {
    auto ready = weightsReady();
    if (ready < 0) {
      throw std::invalid_argument("Weights not loaded in " + name());
    }
    if (isJitEnabled()) {
      cnt = 0;
    }
  }

  // ElwMul
  auto ewmul = (ryzenai::elw_mul<uint16_t, uint16_t, uint16_t>*)ewmul_.get();

  // Silu
  auto silu = (ryzenai::silu<uint16_t, uint16_t>*)silu_.get();
  // Ryzen-AI implementation
  int gp_M = input_shape[0] * input_shape[1];
  std::vector<size_t> gp_a_shape = {static_cast<size_t>(gp_M),
                                    static_cast<size_t>(input_shape[2])};

  std::vector<size_t> gp_c_shape = {static_cast<size_t>(gp_M),
                                    static_cast<size_t>(gp_n)};

  std::vector<size_t> gp_wts_shape = {static_cast<size_t>(gp_k),
                                      static_cast<size_t>(gp_n)};

  std::vector<size_t> up_wts_shape = {static_cast<size_t>(up_k),
                                      static_cast<size_t>(up_n)};

  std::vector<size_t> dp_wts_shape = {static_cast<size_t>(dp_k),
                                      static_cast<size_t>(dp_n)};

  std::vector<size_t> dp_a_shape = {static_cast<size_t>(gp_M),
                                    static_cast<size_t>(dp_k)};

  std::vector<size_t> dp_c_shape = {static_cast<size_t>(gp_M),
                                    static_cast<size_t>(dp_n)};

  // NOT: this assumes buffer layout is
  //[add_op0|add_op1|gate|up|down]

  auto gp_buffer_info = get_tensor_size("gp");
  auto up_buffer_info = get_tensor_size("up");
  auto dp_buffer_info = get_tensor_size("dp");
  auto elwmul_buffer_info = get_tensor_size("elwmul_out");

  auto curr_gate_output_bo_size = get_xrt_bo_size(gp_->get_outputs(gp_M)[0]);
  auto curr_up_output_bo_size = get_xrt_bo_size(up_->get_outputs(gp_M)[0]);
  auto curr_down_output_bo_size = get_xrt_bo_size(dp_->get_outputs(gp_M)[0]);
  auto curr_elwmul_output_bo_size = get_xrt_bo_size(ewmul->get_outputs()[0]);

  if ((curr_gate_output_bo_size != gp_buffer_info.second) ||
      (curr_up_output_bo_size != up_buffer_info.second) ||
      (curr_down_output_bo_size != dp_buffer_info.second) ||
      (curr_elwmul_output_bo_size != elwmul_buffer_info.second) ||
      rebind_mlp ||      // this is in case add block rebinded
      rebind_[op_type_]  // this is if add block doesnt run on npu
  ) {
    rebind_mlp = true;
  }

  if (rebind_mlp) {
    gp_->create_bo((void*)((int8_t*)get_fm() + gp_buffer_info.first),
                   gp_buffer_info.second, 1, gp_M);

    up_->create_bo((void*)((int8_t*)get_fm() + up_buffer_info.first),
                   up_buffer_info.second, 1, gp_M);

    dp_->create_bo((void*)((int8_t*)get_fm() + dp_buffer_info.first),
                   dp_buffer_info.second, 1, gp_M);
    if (mladfVersion() == "v2") {
      auto scratch0_buffer_info = get_tensor_size("scratch");
      gp_->create_bo((void*)((int8_t*)get_fm() + scratch0_buffer_info.first),
                     scratch0_buffer_info.second, 2, gp_M);
      up_->create_bo((void*)((int8_t*)get_fm() + scratch0_buffer_info.first),
                     scratch0_buffer_info.second, 2, gp_M);
      dp_->create_bo((void*)((int8_t*)get_fm() + scratch0_buffer_info.first),
                     scratch0_buffer_info.second, 2, gp_M);
    }
    ewmul->create_bo((void*)((int8_t*)get_fm() + elwmul_buffer_info.first),
                     elwmul_buffer_info.second, 2);
  }

  std::vector<xrt::bo> gate_inputs = {add_->get_inputs()[1]};
  auto gate_outputs = gp_->get_outputs(gp_M);
  auto up_outputs = up_->get_outputs(gp_M);
  auto dp_outputs = dp_->get_outputs(gp_M);

  gp_->set_shape(gp_a_shape, gp_wts_shape, gp_block_size);
  up_->set_shape(gp_a_shape, up_wts_shape, up_block_size);
  dp_->set_shape(dp_a_shape, dp_wts_shape, dp_block_size);

  auto gate_const = gp_->get_const();
  auto up_const = up_->get_const();
  auto down_const = dp_->get_const();
  if (gp_M > 1) {
    // MY_LOG(2) << "gp_M>1...  PROMPT PHASE, cnt=" << cnt_ << std::endl;

    std::vector<xrt::bo> gate_in;
    std::vector<xrt::bo> up_in;

    if (sslrn_cpu_out) {  // M>1 but unsupported shapes for sslrn
      // Input BO
      uint16_t* in_map = gate_inputs.at(0).map<uint16_t*>();
      MemCpy((void*)in_map, (void*)sslrn_out_data_token1.Data(),
             gp_M * input_shape[2] * sizeof(uint16_t));
      RecordDuration(Metric::XRTBOSync, [&]() {
        gate_inputs.at(0).sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });
      gate_in = {gate_inputs.at(0), gate_const[cnt]};
      up_in = {gate_inputs.at(0), up_const[cnt]};
    } else {
      gate_in = {rms_norm1_outputs_[0], gate_const[cnt]};
      up_in = {rms_norm1_outputs_[0], up_const[cnt]};
    }

    constexpr bool gelu_cpu_en = false;
    // true;
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        gp_->execute(gate_in, gate_outputs, gelu_cpu_en || execute_async);
      });
    });

    // MY_LOG(2) << "exec gp...";
    //  Up proj
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        up_->execute(up_in, up_outputs, gelu_cpu_en || execute_async);
      });
    });
    // Silu
    // MY_LOG(2) << "exec up...";
    // TODO: Fixed M size for Silu for prefill phase
    std::vector<size_t> a_shape_silu = {static_cast<size_t>(gp_M),
                                        static_cast<size_t>(gp_n)};

    if constexpr (!gelu_cpu_en) {
      tryContinueOnException([&]() {
        RecordDuration(Metric::Tiling,
                       [&]() { silu->set_kernel_shape(a_shape_silu); });
      });
      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          silu->execute(gate_outputs, gate_outputs, execute_async);
        });
      });

      /*if (DEBUG_SSGMLP_CUSTOM_OP && (run_instances__ == 0)) {
        gate_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        writeToFile<uint16_t>("gelu_npu.txt", gate_outputs[0].map<uint16_t*>(),
      gp_M * gp_n);
      }*/
    } else {
      // std::cout << "running silu on cpu M = " << gp_M << ", K = " << gp_n <<
      // "\n";
      RecordDuration(Metric::XRTBOSync, [&]() {
        gate_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      });
      std::uint16_t* in_ptr = gate_outputs[0].map<std::uint16_t*>();
      std::uint16_t* out_ptr = gate_outputs[0].map<std::uint16_t*>();
      auto input = allocator_.AllocateBuffer(gp_M * gp_n * sizeof(float));
      auto output = allocator_.AllocateBuffer(gp_M * gp_n * sizeof(float));
      RecordDuration(Metric::Casting, [&]() {
        bfloat16_to_float_avx512_unrolled(in_ptr, input.Data<float>(),
                                          gp_M * gp_n);
      });
      apply_gelu((float*)input.Data<float>(), (float*)output.Data<float>(),
                 gp_M * gp_n);

      std::uint16_t* out_ptr_mul =
        ewmul->get_outputs()[0].map<std::uint16_t*>();
      auto output_mul = allocator_.AllocateBuffer(gp_M * gp_n * sizeof(float));

      RecordDuration(Metric::XRTBOSync,
                     [&]() { up_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE); });
      std::uint16_t* in_ptr_2 = up_outputs[0].map<std::uint16_t*>();
      auto input2 = allocator_.AllocateBuffer(gp_M * gp_n * sizeof(float));

      RecordDuration(Metric::Casting, [&]() {
        bfloat16_to_float_avx512_unrolled(in_ptr_2, input2.Data<float>(),
                                          gp_M * gp_n);
      });
      float* res = (float*)output_mul.Data<float>();
      for (int it = 0; it < gp_M * gp_n; it++)
        res[it] = input2.Data<float>()[it] * output.Data<float>()[it];
      // constexpr bool accurate = true;
      // gelu_cpu<false>(input.Data<float>(), output.Data<float>(), gp_M, gp_n);
      RecordDuration(Metric::Casting, [&]() {
        float_to_bfloat16_2_avx512_unrolled_2(
          output_mul.Data<float>(), out_ptr_mul, gp_M * gp_n);  // M x K
      });
      RecordDuration(Metric::XRTBOSync, [&]() {
        ewmul->get_outputs()[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });

      // gate_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      //_aligned_free(input);
      //_aligned_free(output);
    }

    // MY_LOG(2) << "execute silu...";
    tryContinueOnException([&]() {
      RecordDuration(Metric::Tiling,
                     [&]() { ewmul->set_kernel_shape(a_shape_silu); });
    });
    std::vector<xrt::bo> ewmul_inputs = {gate_outputs[0], up_outputs[0]};
    std::vector<xrt::bo> ewmul_outputs = ewmul->get_outputs();

    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        ewmul->execute(ewmul_inputs, ewmul_outputs, execute_async);
      });
    });

    // MY_LOG(2) << "exec mul...";
    std::vector<xrt::bo> dp_inputs = {ewmul_outputs[0], down_const[cnt]};

    // will go next to CPU sslrn, so must wait
    bool wait = !supported_shapes && !continueOnException();
    // Don't wait if M=supported shape; i.e. NPU sslrn2

    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution,
                     [&]() { dp_->execute(dp_inputs, dp_outputs, wait); });
    });

  } else {
    // MY_LOG(2) << "gp_M==1..."; // token phase
    std::vector<xrt::bo> gate_in;
    std::vector<xrt::bo> up_in;

    if (sslrn_cpu_out) {
      // Input BO
      uint16_t* in_map = gate_inputs.at(0).map<uint16_t*>();
      MemCpy((void*)in_map, (void*)sslrn_out_data_token1.Data(),
             gp_k * sizeof(uint16_t));
      RecordDuration(Metric::XRTBOSync, [&]() {
        gate_inputs.at(0).sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });
      gate_in = {gate_inputs.at(0), gate_const[cnt]};
      up_in = {gate_inputs.at(0), up_const[cnt]};
    } else {
      gate_in = {rms_norm1_outputs_[0], gate_const[cnt]};
      up_in = {rms_norm1_outputs_[0], up_const[cnt]};
    }

    // Exec
    // Gate proj
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        gp_->execute(gate_in, gate_outputs, execute_async);
      });
    });

    // Up proj
    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution,
                     [&]() { up_->execute(up_in, up_outputs, execute_async); });
    });

    // Silu
    std::vector<size_t> a_shape_silu = {static_cast<size_t>(gp_M),
                                        static_cast<size_t>(gp_n)};
    tryContinueOnException([&]() {
      RecordDuration(Metric::Tiling,
                     [&]() { silu->set_kernel_shape(a_shape_silu); });
    });

    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        silu->execute(gate_outputs, gate_outputs, execute_async);
      });
    });

    tryContinueOnException([&]() {
      RecordDuration(Metric::Tiling,
                     [&]() { ewmul->set_kernel_shape(a_shape_silu); });
    });
    std::vector<xrt::bo> ewmul_inputs = {gate_outputs[0], up_outputs[0]};
    std::vector<xrt::bo> ewmul_outputs = ewmul->get_outputs();

    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        ewmul->execute(ewmul_inputs, ewmul_outputs, execute_async);
      });
    });

    std::vector<xrt::bo> dp_inputs = {ewmul_outputs[0], down_const[cnt]};

    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        dp_->execute(dp_inputs, dp_outputs, execute_sync);
      });
    });
  }

  if (useExternalData()) {
    loadData();
  }

#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point mlp_0_end = Clock::now();
#endif
  // MY_LOG(2) << "- MLP compute done ...";
  static bool sln2_cpu = false;
  std::vector<xrt::bo> rms_norm4_outputs_;
  uint16_t* sln2_output_bo;
  if (has_gelu && !sln2_cpu) {
    // ssgmlp - gemma ssmlp second additional simplified layer norm
    RecordDuration(Metric::Tiling,
                   [&]() { rms_norm4_->set_kernel_shape(a_shape); });
    rms_norm4_outputs_ = {rms_norm4_->get_outputs()[0]};
    auto rms_norm4_wt_inputs = rms_norm4_->get_inputs()[1];
    uint16_t* rms_wt4_map = rms_norm4_wt_inputs.map<uint16_t*>();
    MemCpy((void*)rms_wt4_map, wts4_.Data(), num_el4 * sizeof(uint16_t));
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm4_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    });
    std::vector<xrt::bo> rms_in4 = {dp_outputs[0], rms_norm4_wt_inputs};

    tryContinueOnException([&]() {
      RecordDuration(Metric::KernelExecution, [&]() {
        rms_norm4_->execute(rms_in4, rms_norm4_outputs_,
                            true /* execute_sync*/);
      });
    });
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm4_outputs_[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    });
    sln2_output_bo = rms_norm4_outputs_[0].map<uint16_t*>();  // dp_output
  }
  if (supported_shapes) {
    // MY_LOG(2) << "- AMD SSLRN 2 AIE...";
    std::vector<xrt::bo> add2_outputs = {add1_outputs_[0]};
    auto rms_norm2_wt_inputs = rms_norm2_->get_inputs()[1];
    std::vector<xrt::bo> rms_norm2_outputs = {add_->get_inputs()[1]};

    auto output = ctx.GetOutput(0, dimensions_input);  // Output activation
    auto ssmlp_out_data = output.GetTensorMutableData<uint16_t>();
    auto output_count = output.GetTensorTypeAndShapeInfo().GetElementCount();

    // rms_norm2_->set_kernel_shape(a_shape);
    constexpr bool rmsnorm_cpu_en = false;
    if (num_outputs == 2) {
      // Input BO
      std::vector<xrt::bo> add_in;
      if (has_gelu) {
        add_in = {add1_outputs_[0],
                  rms_norm4_outputs_[0]};  // ssgmlp gemma specific pattern
      } else {
        add_in = {add1_outputs_[0], dp_outputs[0]};
      }

      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          add_->execute(add_in, add2_outputs, rmsnorm_cpu_en || execute_async);
        });
      });

      auto skip_input_bias_add_output =
        ctx.GetOutput(1, dimensions_input);  // Output activation

      auto skip_out_data =
        skip_input_bias_add_output.GetTensorMutableData<uint16_t>();

      uint16_t* rms_wt2_map = rms_norm2_wt_inputs.map<uint16_t*>();
      MemCpy((void*)rms_wt2_map, wts2_.Data(), num_el2 * sizeof(uint16_t));
      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm2_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });
      std::vector<xrt::bo> rms_in = {add2_outputs[0], rms_norm2_wt_inputs};

      if constexpr (!rmsnorm_cpu_en) {
        tryContinueOnException([&]() {
          RecordDuration(Metric::KernelExecution, [&]() {
            rms_norm_->execute(rms_in, rms_norm2_outputs, execute_sync);
          });
        });
      } else {
        // std::cout <<"rmsnorm2 on cpu M = " << M << ", K = " << K << "\n";
        std::uint16_t* in_ptr = add2_outputs[0].map<std::uint16_t*>();
        std::uint16_t* out_ptr = rms_norm2_outputs[0].map<std::uint16_t*>();
        std::uint16_t* const_ptr = rms_wt2_map;

        RecordDuration(Metric::XRTBOSync, [&]() {
          add2_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        });

        rmsnorm_cpu(in_ptr, const_ptr, out_ptr, M, K, epsilon_);

        RecordDuration(Metric::XRTBOSync, [&]() {
          rms_norm2_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        });
      }

      RecordDuration(Metric::XRTBOSync, [&]() {
        add2_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      });

      uint16_t* output_data_1 = add2_outputs[0].map<uint16_t*>();
      // Create NPU output tensor

      if (!output_cast_indices_.empty()) {
        RecordDuration(Metric::Casting, [&]() {
          Ort::Value output_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
            memory_info, (Ort::BFloat16_t*)output_data_1, output_count,
            dimensions_input.data(), dimensions_input.size());
          const OrtValue* bf16_output[1] = {output_bf16};
          OrtValue* fp16_output[1] = {skip_input_bias_add_output};
          cpu_cast_bf16_to_fp16_op_.Invoke(context, bf16_output, 1, fp16_output,
                                           1);
        });
      } else
        MemCpy(skip_out_data, output_data_1, B * M * K * sizeof(uint16_t));

    } else {
      std::vector<xrt::bo> add_in = {add1_outputs_[0], dp_outputs[0]};

      tryContinueOnException([&]() {
        RecordDuration(Metric::KernelExecution, [&]() {
          add_->execute(add_in, add2_outputs, rmsnorm_cpu_en || execute_async);
        });
      });
      uint16_t* rms_wt2_map = rms_norm2_wt_inputs.map<uint16_t*>();
      MemCpy((void*)rms_wt2_map, wts2_.Data(), num_el2 * sizeof(uint16_t));
      RecordDuration(Metric::XRTBOSync, [&]() {
        rms_norm2_wt_inputs.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      });

      // Execute RMS Norm
      if constexpr (!rmsnorm_cpu_en) {
        std::vector<xrt::bo> rms_in = {add2_outputs[0], rms_norm2_wt_inputs};

        tryContinueOnException([&]() {
          RecordDuration(Metric::KernelExecution, [&]() {
            rms_norm_->execute(rms_in, rms_norm2_outputs, execute_sync);
          });
        });
      } else {
        // std::cout <<"rmsnorm2 on cpu M = " << M << ", K = " << K << "\n";

        std::uint16_t* in_ptr = add2_outputs[0].map<std::uint16_t*>();
        std::uint16_t* out_ptr = rms_norm2_outputs[0].map<std::uint16_t*>();
        std::uint16_t* const_ptr = rms_wt2_map;

        RecordDuration(Metric::XRTBOSync, [&]() {
          add2_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        });

        rmsnorm_cpu(in_ptr, const_ptr, out_ptr, M, K, epsilon_);

        RecordDuration(Metric::XRTBOSync, [&]() {
          rms_norm2_outputs[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        });
      }
    }
    // copy and sync rms_norm_outputs
    RecordDuration(Metric::XRTBOSync, [&]() {
      rms_norm2_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    });
    uint16_t* output_data_ = rms_norm2_outputs[0].map<uint16_t*>();
    if (!output_cast_indices_.empty()) {
      RecordDuration(Metric::Casting, [&]() {
        Ort::Value output_bf16 = Ort::Value::CreateTensor<Ort::BFloat16_t>(
          memory_info, (Ort::BFloat16_t*)output_data_, output_count,
          dimensions_input.data(), dimensions_input.size());
        const OrtValue* bf16_output[1] = {output_bf16};
        OrtValue* fp16_output[1] = {output};
        cpu_cast_bf16_to_fp16_op_.Invoke(context, bf16_output, 1, fp16_output,
                                         1);
      });
    } else
      MemCpy(ssmlp_out_data, output_data_, B * M * K * sizeof(uint16_t));

  } else {
    // MY_LOG(2) << "- AMD SSLRN 2 CPU ...\n";
    // std::cout<< "- AMD SSLRN 2 CPU ...\n";
    size_t num_elements = B * M * K;

    // syncing DP OUTPUT from MLP
    // dp_outputs[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);           // dp_output
    // uint16_t* dp_output_bo = dp_outputs[0].map<uint16_t*>();  // dp_output

    {
      if (!input_a)
        input_a = allocator_.AllocateBuffer(num_elements * sizeof(float));
      if (!input_b)
        input_b = allocator_.AllocateBuffer(num_elements * sizeof(float));
      if (!output_1)
        output_1 = allocator_.AllocateBuffer(num_elements * sizeof(float));
      if (!output_2)
        output_2 = allocator_.AllocateBuffer(num_elements * sizeof(float));

      RecordDuration(Metric::Casting, [&]() {
        bfloat16_to_float_avx512_unrolled(sln2_output_bo, input_b.Data<float>(),
                                          num_elements);
      });
    }
    /* std::cout << "Executing SLN2 CPU" << std::endl;
    sln_ort_cpu_2(
      context, input_b.Data<float>(),
      B, M, K, input_b.Data<float>());*/
    // Define input shape
    std::vector<int64_t> input_shape = {
      (int64_t)B, (int64_t)M,
      (int64_t)K};  // Replace with your actual input shape

    // Create memory info
    Ort::MemoryInfo memory_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto dimensions_wts2 = m2_weights.GetTensorTypeAndShapeInfo().GetShape();

    // Create input tensor

    {
      Ort::Value input_tensor_a = Ort::Value::CreateTensor<float>(
        memory_info, output_2.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value input_tensor_b = Ort::Value::CreateTensor<float>(
        memory_info, input_b.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value output_tensor_1 = Ort::Value::CreateTensor<float>(
        memory_info, output_1.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());
      Ort::Value output_tensor_2 = Ort::Value::CreateTensor<float>(
        memory_info, input_a.Data<float>(), num_elements, input_shape.data(),
        input_shape.size());

      Ort::Value ort_wts2_val = Ort::Value::CreateTensor<float>(
        memory_info, wts2_data_.data(), num_el2, dimensions_wts2.data(),
        dimensions_wts2.size());
      const OrtValue* inputs[3] = {input_tensor_a, input_tensor_b,
                                   ort_wts2_val.GetConst()};

      OrtValue* outputs[4] = {output_tensor_1, nullptr, nullptr,
                              output_tensor_2};

      op_k.Invoke(context, inputs, 3, outputs, 4);
    }

    auto output_token_tensor =
      ctx.GetOutput(0, dimensions_input);  // Output activation
    auto sslrn_out_data_token =
      output_token_tensor.GetTensorMutableData<uint16_t>();

    auto sslrn_cnt =
      output_token_tensor.GetTensorTypeAndShapeInfo().GetElementCount();

    RecordDuration(Metric::Casting, [&]() {
      if (!output_cast_indices_.empty()) {
        Ort::Value output_fp32 = Ort::Value::CreateTensor<float>(
          memory_info, output_1.Data<float>(), sslrn_cnt,
          dimensions_input.data(), dimensions_input.size());
        const OrtValue* fp32_tensor[1] = {output_fp32};
        OrtValue* fp16_output[1] = {output_token_tensor};
        cpu_cast_fp32_to_fp16_op_.Invoke(context, fp32_tensor, 1, fp16_output,
                                         1);
      } else
        float_to_bfloat16_2_avx512_unrolled_2(output_1.Data<float>(),
                                              sslrn_out_data_token,
                                              M * K);  // M x K
    });

    if (num_outputs == 2) {
      auto skip_input_bias_add_output_token =
        ctx.GetOutput(1, dimensions_input);  // Output activation
      auto skip_cnt =
        skip_input_bias_add_output_token.GetTensorTypeAndShapeInfo()
          .GetElementCount();
      auto skip_out_data_token =
        skip_input_bias_add_output_token.GetTensorMutableData<uint16_t>();

      RecordDuration(Metric::Casting, [&]() {
        if (!output_cast_indices_.empty()) {
          Ort::Value output_fp32 = Ort::Value::CreateTensor<float>(
            memory_info, input_a.Data<float>(), skip_cnt,
            dimensions_input.data(), dimensions_input.size());
          const OrtValue* bf16_output[1] = {output_fp32};
          OrtValue* fp16_output[1] = {skip_input_bias_add_output_token};
          cpu_cast_fp32_to_fp16_op_.Invoke(context, bf16_output, 1, fp16_output,
                                           1);
        } else
          float_to_bfloat16_2_avx512_unrolled_2(input_a.Data<float>(),
                                                skip_out_data_token,
                                                M * K);  // M x K
      });
    }

    // MY_LOG(2) << "- AMD SSLRN2 CPU done ...\n";
  }

  if (input_cast[1]) std::vector<Ort::BFloat16_t>().swap(npu_skip_buffer_);

  if (useExternalData()) {
    unloadData();
  }

  rebind_[op_type_] = false;

  if (freeAfterPrefill(name())) {
    rms_norm_.reset();
    add_.reset();
    rms_norm2_.reset();
    if (lastNode(name()) && getPrefillBufferRelease(npu_kernel_size)) {
      inter_buffer_release();
    }
  }
  seq_len_ = M;
  run_instances__++;

#ifdef NPU_SS_MLP_PROFILE_EN
  const Clock::time_point compute_end = Clock::now();

  const Duration setup_duration = input_format_start - compute_start;
  const Duration input_format_duration = input_format_end - input_format_start;
  const Duration add_rms_0_duration = add_rms_0_end - input_format_end;
  const Duration mlp_0_duration = mlp_0_end - add_rms_0_end;
  const Duration add_rms_1_duration = compute_end - mlp_0_end;

  measurements_.at(EventID::SETUP_ID) += setup_duration;
  measurements_.at(EventID::INPUT_FORMAT_ID) += input_format_duration;
  measurements_.at(EventID::LRN0_EXECUTE_ID) += add_rms_0_duration;
  measurements_.at(EventID::MLP_EXECUTE_ID) += mlp_0_duration;
  measurements_.at(EventID::LRN1_EXECUTE_ID) += add_rms_1_duration;
#endif
  // MY_LOG(2) << "- AMD SSMLP compute done ...\n";

}  // end of compute

}  // namespace ryzenai::onnx_utils
