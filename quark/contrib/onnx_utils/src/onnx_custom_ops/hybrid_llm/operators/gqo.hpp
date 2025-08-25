// Copyright (c) 2024 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_GQO
#define GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_GQO

#include <memory>
#include <string>
#include <unordered_map>

#include "hybrid_kernel.hpp"
#include "hybrid_operator.hpp"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

// #define ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
// #define ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
#include "../gpu/opInterface.h"
#endif  // ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU

namespace ryzenai::onnx_utils {

class AMDGQOKernel;
// forward-declaring these classes gave linker errors for some reason
// class OnnxTensorInfo;
// namespace DML_Ops {
//   class DMLOps;
// } // namespace DML_Ops

class GQOKernel : public HybridKernel {
 public:
  GQOKernel(
    const OrtApi& ort_api, const OrtKernelInfo* info,
    const std::unordered_map<std::string, std::string>& session_configs);

  ~GQOKernel();

  void Compute(OrtKernelContext* context);
  void CreateSharedKVCache(size_t resourceSize);
  std::pair<void*, void*> GetCpuMappedMemSharedKVCache() const;
  std::pair<void*, void*> GetD3DResourceSharedKVCache() const;
  bool RebuildSharedKVCache(const Ort::KernelContext& ctx);

 private:
  bool isKVShapeChanged_ = false;
  bool isFirstRun_ = true;

  std::vector<std::pair<void*, size_t>> mapped_output_tensors_;

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_CPU
  Ort::Op cpu_op_{nullptr};
#endif

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
#ifdef ONNX_UTILS_ENABLE_PROJECT_SHARED_MEMORY
  RyzenMM::BufferRef shared_k_cache_;
  RyzenMM::BufferRef shared_v_cache_;
#endif

#ifdef ONNX_UTILS_ENABLE_CUSTOM_OP_GPU_PROFILING
  // added here since current GQO doesnt follow regular donwload flow
  Duration download_duration_{};
#endif

  RyzenMM::GPUAllocator<'GQO1'> gpuAllocator_;
#endif

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
  std::unique_ptr<AMDGQOKernel> npu_instance_;
#endif
};

static const char kGQO[] = "GQO";

struct GQO : HybridOperator<GQOKernel, kGQO> {
  explicit GQO(const Ort::ConstSessionOptions& session_options)
    : HybridOperator(session_options, GetSessionConfigKeys()) {}

  std::unordered_set<std::string> GetSessionConfigKeys() const {
    return {
      "hybrid_dbg_use_aie_rope",
      "hybrid_dbg_use_aie_gqa",
      "hybrid_opt_execution_mode",
    };
  }
};

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_MATMULNBITS
