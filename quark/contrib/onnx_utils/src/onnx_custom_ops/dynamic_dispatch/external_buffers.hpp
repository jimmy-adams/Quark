// Copyright (c) 2025 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_EXTERNAL_BUFFERS
#define GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_EXTERNAL_BUFFERS

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "../lora.hpp"
#include "onnxruntime_cxx_api.h"
#include "op_fuser/fusion_rt.hpp"

namespace ryzenai::onnx_utils {

// this should be kept in sync with the Python version in passes/dd/__init__.py
enum class ModelType {
  Unet,
  Decoder,
  Unet_Bfp,
  Decoder_Bfp,
  Sd15_Unet,
  Sd15_Decoder,
  Sd30_Mmdit,
  Sd30_VAE,
  Llm_Prefill,
  Llm_Token,
  Unknown
};

class ExternalBuffers : public LoraInterface {
 public:
  ~ExternalBuffers();
  void construct(
    const Ort::ConstKernelInfo& info, const OpsFusion::Metadata& meta,
    ModelType model_type, const std::string& skip_ext_buf_copy,
    bool legacy_llm_prefill, bool io_bind_kv_cache
  );
  void initialize(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes
  );

  void copyKvCacheToOrtTensors(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& output_shapes,
    int64_t seq_len_index
  );
  bool hasExternalBuffers() const;

  std::vector<size_t> getInputIndices() const;
  std::vector<size_t> getOutputIndices() const;
  std::vector<size_t> getExternalOutputIndices() const;
  std::vector<::Tensor> getExternalBuffers() const;
  std::vector<xrt::bo> getExternalBuffersBO() const;
  bool bindKvCache() const;
  size_t getAttentionMaskIndex() const;

  void syncForHost(OpsFusion::FusionRuntime* rt) const;
  void syncForDevice(OpsFusion::FusionRuntime* rt) const;

  void zeroesAllLoraData() const;
  void loadLoraBin(
    std::string tensor_name, std::string bin_path, int bin_offset, int bin_size,
    const OpsFusion::Metadata& meta
  );
  void syncLora(void* rt);

 private:
  std::vector<std::pair<void*, size_t>> external_buffers_;
  // map of the external tensor name to the <external buffer index, offset>
  std::unordered_map<std::string, std::pair<size_t, size_t>>
    external_buffer_addresses_;
  // map of the input index to external tensor name
  std::unordered_map<size_t, std::string> external_input_indices_;
  // map of the output index to external tensor name
  std::unordered_map<size_t, std::string> external_output_indices_;
  std::vector<size_t> input_indices_;
  std::vector<size_t> output_indices_;
  std::vector<bool> skip_ext_buf_copy_;
  std::string kv_cache_base_tensor_name_;
  static constexpr size_t kKvCacheTensorIndex = 0;
  static constexpr size_t kLoraBufIndex_ = 1;
  int lora_ext_buf_offset_ = 0;
  int lora_ext_buf_size_ = 0;

  size_t attention_mask_index_ = std::numeric_limits<size_t>::max();
};

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_EXTERNAL_BUFFERS
