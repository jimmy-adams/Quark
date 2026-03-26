// Copyright (c) 2025 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_EXTERNAL_BUFFERS
#define GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_EXTERNAL_BUFFERS

#include <limits>
#include <regex>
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
  Llm_Vision,
  Unknown
};

// forward declaration
class ExternalBuffers;

class ExternalBufferInterface {
 public:
  bool isExternal(const std::string& tensor_name) const;
  virtual bool match(const std::string& tensor_name) const = 0;
  virtual size_t addOffset(
    const std::string& tensor_name, std::pair<void*, size_t> external_buffer,
    size_t buffer_index, size_t buffer_size, size_t offset, bool skip_copy
  );
  virtual void addToInputMap(size_t index, const std::string& tensor_name);
  void addToOutputMap(size_t index, const std::string& tensor_name);
  virtual void setModelType(ModelType model_type);
  virtual void initialize(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    bool copy_const_inputs, const std::vector<bool>& is_const_input
  );
  /**
   * @brief Indicates whether the external buffer is owned by the operator or
   * not. If owned, we assume that we have taken full control of the buffer
   * contents and it doesn't need to be synced on every iteration.
   */
  virtual bool isOwned() const;
  bool inExternalBuffer(size_t buffer_index) const;

 protected:
  // Multiple external buffers: different tensors can use different buffers
  std::vector<std::pair<void*, size_t>> external_buffers_;
  std::vector<int> external_buffer_indices_;
  // tensor_name -> (index into external_buffers_, offset within that buffer)
  std::unordered_map<std::string, std::pair<size_t, size_t>>
    external_buffer_offsets_;
  // map of the input index to external tensor name
  std::unordered_map<size_t, std::string> external_input_indices_;
  // map of the output index to external tensor name
  std::unordered_map<size_t, std::string> external_output_indices_;

  std::vector<bool> skip_copies_;
};

class GenericExternalBuffer : public ExternalBufferInterface {
  friend class ExternalBuffers;

 private:
  bool match(const std::string& tensor_name) const override;
};

class KvCacheExternalBuffer : public ExternalBufferInterface {
  friend class ExternalBuffers;

 public:
  std::pair<std::vector<xrt::bo>, int> getBO() const;
  void setBound(bool bound);
  bool isBound() const;
  /**
   * @brief Copy the KV Cache from the external buffers to the ORT tensors.
   * For prefill fusion, we have to copy the KV cache to the ORT buffers so
   * token phase can use them. For token fusion, we need to copy in case the
   * context cache is being used.
   *
   * The seq_len_arg is either the seq_len_index (for prefill) or the
   * past_seq_len (for token). In prefill phase, the seq_len is an argument to
   * the custom op so we need the index to read from and past_seq_len is 0. In
   * token phase, the seq_len is always 1 and past_seq_len is needed.
   *
   * @param ctx ORT context
   * @param output_shapes the output shapes of the ORT tensors
   * @param seq_len_arg seq_len_index for prefill, past_seq_len for token
   * @param is_prefill true if prefill phase, false if token phase
   */
  void copyToOrtTensors(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& output_shapes, int64_t seq_len_arg,
    bool is_prefill
  ) const;
  bool isOwned() const override;

 private:
  bool match(const std::string& tensor_name) const override;
  void initialize(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    bool copy_const_inputs, const std::vector<bool>& is_const_input
  ) override;

  void setModelType(ModelType model_type) override;

  bool bound_ = false;
  static constexpr const char* kv_cache_pattern_ =
    R"(^\w*past\w*\.\d+\.key$|^\w*past\w*\.\d+\.value$|^\w*present\w*\.\d+\.key$|^\w*present\w*\.\d+\.value$)";
  inline static std::regex matcher_{kv_cache_pattern_};
  ModelType model_type_ = ModelType::Unknown;
};

class ConvCacheExternalBuffer : public ExternalBufferInterface {
  friend class ExternalBuffers;

 public:
  bool isOwned() const override;

 private:
  bool match(const std::string& tensor_name) const override;

  static constexpr const char* conv_cache_pattern_ =
    R"(^past_conv\.\d+$|^present_conv\.\d+$)";
  inline static std::regex matcher_{conv_cache_pattern_};
};

class LoraExternalBuffer : public ExternalBufferInterface,
                           public LoraInterface {
  friend class ExternalBuffers;

 public:
  void zeroesAllLoraData() const;
  void loadLoraBin(
    std::string tensor_name, int bin_offset, int bin_size,
    const OpsFusion::Metadata& meta
  );
  void syncLora(void* rt);
  bool isOwned() const override;

 private:
  bool match(const std::string& tensor_name) const override;
  void setModelType(ModelType model_type) override;
  size_t addOffset(
    const std::string& tensor_name, std::pair<void*, size_t> external_buffer,
    size_t external_buffer_index, size_t external_tensor_size, size_t offset,
    bool skip_copy
  ) override;

  void initialize(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    bool copy_const_inputs, const std::vector<bool>& is_const_input
  ) override;

  int lora_ext_buf_offset_ = 0;
  int lora_ext_buf_size_ = 0;
  LoraDataType lora_data_type_;
};

class ExternalBuffers {
 public:
  ExternalBuffers();
  ~ExternalBuffers();
  void construct(
    const Ort::ConstKernelInfo& info, const OpsFusion::Metadata& meta,
    ModelType model_type, const std::string& skip_ext_buf_copy,
    bool legacy_llm_prefill
  );
  void initialize(
    const Ort::KernelContext& ctx,
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::vector<int64_t>>& output_shapes,
    bool copy_const_inputs, const std::vector<bool>& is_const_input
  );

  bool hasExternalBuffers() const;

  const std::vector<size_t>& getInputIndices() const;
  const std::vector<size_t>& getOutputIndices() const;
  const std::vector<size_t>& getExternalOutputIndices() const;
  std::vector<::Tensor> getExternalBuffers(bool include_kv_cache) const;

  void syncForHost(OpsFusion::FusionRuntime* rt) const;
  void syncForDevice(OpsFusion::FusionRuntime* rt) const;

  LoraExternalBuffer* getLoraBuffer() const;
  KvCacheExternalBuffer* getKvCacheBuffer() const;

 private:
  /**
   * @brief This enum defines the order in which the ExternalBufferInterfaces
   * should be initialized and checked for matches. The order matters because
   * generic buffer has to be last as a catch-all for any tensor that doesn't
   * match the other types. We also use this enum value to retrieve the correct
   * interface.
   */
  enum class ExternalBufferType {
    KvCache,
    ConvCache,
    Lora,
    Generic,
  };

  std::vector<std::pair<void*, size_t>> external_buffers_;
  std::vector<std::unique_ptr<ExternalBufferInterface>>
    external_buffer_interfaces_;
  std::vector<size_t> input_indices_;
  std::vector<size_t> output_indices_;
  std::vector<size_t> external_output_indices_;
  /**
   * @brief Whether to skip copying each external buffer.
   */
  std::vector<bool> skip_copy_;

  ModelType model_type_;

  void addOffset(
    const std::string& tensor_name, size_t external_buffer_index,
    size_t external_buffer_size, size_t offset
  );
  bool isExternal(const std::string& tensor_name) const;
  void addToInputMap(size_t index, const std::string& tensor_name);
  void addToOutputMap(size_t index, const std::string& tensor_name);
  void setModelType(ModelType model_type);
  void initializeSkipCopy(
    const std::vector<OpsFusion::Metadata::TensorInfo>& external_tensors,
    const std::string& skip_ext_buf_copy
  );
};

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_DYNAMIC_DISPATCH_EXTERNAL_BUFFERS
