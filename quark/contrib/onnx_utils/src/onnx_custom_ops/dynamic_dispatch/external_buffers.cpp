// Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#include "external_buffers.hpp"

#include <ryzenai/ryzen_mm.h>

#include <algorithm>
#include <sstream>

#include "external_data.hpp"
#include "lora.hpp"
#include "onnx.hpp"
#include "ops/ops_common/dtype_utils.h"

namespace {
/**
 * @brief Get the external tensors from the fusion metadata.
 *
 * @param meta the fusion metadata
 * @return a vector of TensorInfo for the external tensors
 */
std::vector<OpsFusion::Metadata::TensorInfo> getExternalTensors(
  const OpsFusion::Metadata& meta
) {
  std::vector<OpsFusion::Metadata::TensorInfo> external_buffers;

  // read external buffers until we don't find one in the metadata, to allow for
  // models with varying number of external buffers
  auto i = 0;
  do {
    auto ext_buf_name = "ext_buf_" + std::to_string(i);
    auto it = meta.fused_tensors.find(ext_buf_name);
    if (it == meta.fused_tensors.end()) {
      break;
    }
    external_buffers.push_back(it->second);
    i++;
  } while (true);

  return external_buffers;
}

bool fillSkipExtBufCopy(
  const std::string& session_option, std::vector<bool>& skip_ext_buf_copy
) {
  std::string token;
  std::istringstream tokenStream(session_option);

  bool assigned = false;
  while (std::getline(tokenStream, token, ',')) {
    int value = std::stoi(token);
    if (value < skip_ext_buf_copy.size()) {
      skip_ext_buf_copy[value] = true;
      assigned = true;
    }
  }
  return assigned;
}
}  // namespace

namespace ryzenai::onnx_utils {

// =========================
// ExternalBufferInterface
// =========================

size_t ExternalBufferInterface::addOffset(
  const std::string& tensor_name, std::pair<void*, size_t> external_buffer,
  size_t external_buffer_index, size_t external_buffer_size, size_t offset,
  bool skip_copy
) {
  // Support multiple external buffers
  // If this buffer index is new, add it to the vectors
  auto it = std::find(
    external_buffer_indices_.begin(), external_buffer_indices_.end(),
    static_cast<int>(external_buffer_index)
  );
  size_t buf_idx = 0;
  if (it == external_buffer_indices_.end()) {
    buf_idx = external_buffers_.size();
    external_buffers_.push_back(external_buffer);
    skip_copies_.push_back(skip_copy);
    external_buffer_indices_.push_back(static_cast<int>(external_buffer_index));
  } else {
    buf_idx = static_cast<size_t>(it - external_buffer_indices_.begin());
    if (external_buffers_[buf_idx].first != external_buffer.first ||
        external_buffers_[buf_idx].second != external_buffer.second) {
      throw std::runtime_error(
        "Mismatched external buffer address or size for tensor: " +
        tensor_name + ". Expected address: " +
        std::to_string((uintptr_t)external_buffers_[buf_idx].first) +
        ", Got address: " + std::to_string((uintptr_t)external_buffer.first) +
        ". Expected size: " +
        std::to_string(external_buffers_[buf_idx].second) +
        ", Got size: " + std::to_string(external_buffer.second)
      );
    }
  }

  // Map tensor_name to (buffer index, offset)
  external_buffer_offsets_.try_emplace(
    tensor_name, std::make_pair(buf_idx, offset)
  );
  return buf_idx;
}

void ExternalBufferInterface::addToInputMap(
  size_t index, const std::string& tensor_name
) {
  external_input_indices_.try_emplace(index, tensor_name);
}

bool ExternalBufferInterface::isExternal(const std::string& tensor_name) const {
  return external_buffer_offsets_.count(tensor_name) > 0;
}

void ExternalBufferInterface::addToOutputMap(
  size_t index, const std::string& tensor_name
) {
  external_output_indices_.try_emplace(index, tensor_name);
}

void ExternalBufferInterface::setModelType(ModelType model_type) {}

bool ExternalBufferInterface::isOwned() const { return false; }

void ExternalBufferInterface::initialize(
  const Ort::KernelContext& ctx,
  const std::vector<std::vector<int64_t>>& input_shapes,
  const std::vector<std::vector<int64_t>>& output_shapes,
  bool copy_const_inputs, const std::vector<bool>& is_const_input
) {
  for (const auto& [index, name] : external_input_indices_) {
    auto external_tensor = getInputTensor(ctx, index, input_shapes.at(index));
    auto buf_offset_it = external_buffer_offsets_.find(name);
    if (buf_offset_it == external_buffer_offsets_.end()) {
      continue;
    }
    const auto [buf_idx, offset] = buf_offset_it->second;
    // skip copying const inputs if set since they won't change.
    if (!copy_const_inputs && (is_const_input.at(index) || isOwned())) {
      continue;
    }

    auto size = std::accumulate(
                  input_shapes.at(index).begin(), input_shapes.at(index).end(),
                  1ULL, std::multiplies<>()
                ) *
                Utils::get_size_of_type(external_tensor.dtype);
    if (skip_copies_[buf_idx]) {
      // get the base address of the tensor data since that's the address
      // allocated by RMM that's known.
      if (offset == 0) {
        external_buffers_[buf_idx].first =
          static_cast<void*>(static_cast<std::byte*>(external_tensor.data));
      }
    } else {
      std::memcpy(
        static_cast<std::byte*>(external_buffers_[buf_idx].first) + offset,
        external_tensor.data, size
      );
    }
  }
}

bool ExternalBufferInterface::inExternalBuffer(size_t buffer_index) const {
  return std::find(
           external_buffer_indices_.begin(), external_buffer_indices_.end(),
           static_cast<int>(buffer_index)
         ) != external_buffer_indices_.end();
}

// =========================
// GenericExternalBuffer
// =========================

bool GenericExternalBuffer::match(const std::string& tensor_name) const {
  // std::cout << "GenericExternalBuffer matching tensor: " << tensor_name
  //           << std::endl;
  return true;
}

// =========================
// LoraExternalBuffer
// =========================

bool LoraExternalBuffer::match(const std::string& tensor_name) const {
  return tensor_name.find("lora") != std::string::npos;
}

size_t LoraExternalBuffer::addOffset(
  const std::string& tensor_name, std::pair<void*, size_t> external_buffer,
  size_t external_buffer_index, size_t external_tensor_size, size_t offset,
  bool skip_copy
) {
  auto buf_index = ExternalBufferInterface::addOffset(
    tensor_name, external_buffer, external_buffer_index, external_tensor_size,
    offset, skip_copy
  );

  if (buf_index != 0) {
    throw std::runtime_error(
      "Currently only support one external buffer for LoRA data, but tensor " +
      tensor_name + " is mapped to buffer index " + std::to_string(buf_index)
    );
  }

  // this assumes that the LoRA data will share the external buffer with other
  // data and will be located at the end of the external buffer, so we can
  // calculate the total size of the LoRA data
  if (lora_ext_buf_size_ == 0) {
    lora_ext_buf_offset_ = offset;
    lora_ext_buf_size_ = external_tensor_size - lora_ext_buf_offset_;
  }

  return buf_index;
}

void LoraExternalBuffer::setModelType(ModelType model_type) {
  lora_data_type_ = model_type == ModelType::Llm_Prefill ? LoraDataType::Prefill
                                                         : LoraDataType::Token;
}

bool LoraExternalBuffer::isOwned() const { return true; }

void LoraExternalBuffer::zeroesAllLoraData() const {
  // Zero all LoRA data in all associated external buffers
  for (size_t i = 0; i < external_buffers_.size(); ++i) {
    memset(
      static_cast<int8_t*>(external_buffers_[i].first) + lora_ext_buf_offset_,
      0, lora_ext_buf_size_
    );
  }
}

void LoraExternalBuffer::loadLoraBin(
  const std::string tensor_name, int bin_offset, int bin_size,
  const OpsFusion::Metadata& meta
) {
  if (bin_size != meta.tensor_map.at(tensor_name).size_in_bytes) {
    throw std::runtime_error(
      "Invalid bin size for loading LoRA data into external buffer for "
      "tensor: " +
      tensor_name
    );
  }
  // Find which buffer this tensor belongs to
  auto it = external_buffer_offsets_.find(tensor_name);
  if (it == external_buffer_offsets_.end()) {
    throw std::runtime_error(
      "Tensor name " + tensor_name +
      " not found in external_buffer_offsets_ for LoRA"
    );
  }
  const auto [buf_idx, offset] = it->second;
  Lora::loadBinData(
    static_cast<int8_t*>(external_buffers_[buf_idx].first) + offset, bin_size,
    bin_offset, lora_data_type_
  );
}

void LoraExternalBuffer::initialize(
  const Ort::KernelContext& ctx,
  const std::vector<std::vector<int64_t>>& input_shapes,
  const std::vector<std::vector<int64_t>>& output_shapes,
  bool copy_const_inputs, const std::vector<bool>& is_const_input
) {
  // as compared to the default implementation, intentionally skip initializing
  // inputs since they'll be loaded during LoRA loading.
}

void LoraExternalBuffer::syncLora(void* rt) {
  // Sync all LoRA external buffers
  for (int buf_idx : external_buffer_indices_) {
    static_cast<OpsFusion::FusionRuntime*>(rt)->sync_external_tensor_for_device(
      buf_idx
    );
  }
}

// =========================
// KvCacheExternalBuffer
// =========================

bool KvCacheExternalBuffer::match(const std::string& tensor_name) const {
  return std::regex_match(tensor_name, matcher_);
}

void KvCacheExternalBuffer::setModelType(ModelType model_type) {
  model_type_ = model_type;
}

bool KvCacheExternalBuffer::isOwned() const { return true; }

void KvCacheExternalBuffer::initialize(
  const Ort::KernelContext& ctx,
  const std::vector<std::vector<int64_t>>& input_shapes,
  const std::vector<std::vector<int64_t>>& output_shapes,
  bool copy_const_inputs, const std::vector<bool>& is_const_input
) {
  ExternalBufferInterface::initialize(
    ctx, input_shapes, output_shapes, copy_const_inputs, is_const_input
  );

  // initialize the KV cache pointer from the outputs because LLM Prefill does
  // not have KV cache inputs, only outputs. Assuming past and present caches
  // are shared in OGA, this is not a problem.
  if (model_type_ == ModelType::Llm_Prefill && isBound() &&
      !external_buffers_.empty()) {
    for (const auto& [index, name] : external_output_indices_) {
      auto [buf_idx, offset] = external_buffer_offsets_.at(name);
      if (offset == 0) {
        auto external_tensor =
          getOutputTensor(ctx, index, output_shapes.at(index));
        external_buffers_[buf_idx].first = external_tensor.data;
      }
    }
  }
}

std::pair<std::vector<xrt::bo>, int> KvCacheExternalBuffer::getBO() const {
  std::vector<xrt::bo> external_bufs_bo;
  external_bufs_bo.reserve(external_buffers_.size());
  for (const auto& [ptr, size] : external_buffers_) {
    if (ptr != nullptr) {
      external_bufs_bo.push_back(
        ryzenai::RyzenMM::Platform::XRT::GetUnderlyingBO(
          ryzenai::RyzenMM::UnmanagedBufferPtr(ptr)
        )
      );
    }
  }
  auto starting_index = *std::min_element(
    external_buffer_indices_.begin(), external_buffer_indices_.end()
  );
  return {external_bufs_bo, starting_index};
}

void KvCacheExternalBuffer::setBound(bool bound) { bound_ = bound; }
bool KvCacheExternalBuffer::isBound() const { return bound_; }

void KvCacheExternalBuffer::copyToOrtTensors(
  const Ort::KernelContext& ctx,
  const std::vector<std::vector<int64_t>>& output_shapes, int64_t seq_len_arg,
  bool is_prefill
) const {
  const int64_t seq_len =
    is_prefill ? *(ctx.GetInput(seq_len_arg).GetTensorData<int64_t>()) : 1;
  const int64_t past_seq_len = is_prefill ? 0 : seq_len_arg;

  for (const auto& [index, name] : external_output_indices_) {
    auto it = external_buffer_offsets_.find(name);
    if (it == external_buffer_offsets_.end()) {
      continue;
    }
    const auto [buffer_idx, offset] = it->second;
    const bool skip_copy = skip_copies_[buffer_idx];
    const void* src = external_buffers_[buffer_idx].first;

    auto external_tensor = getOutputTensor(ctx, index, output_shapes[index]);
    if (skip_copy && !isBound()) {
      auto i = reinterpret_cast<std::uintptr_t>(src);
      std::memcpy(external_tensor.data, &i, sizeof(std::uintptr_t));
      continue;
    }

    const auto kv_num_heads = output_shapes[index][1];
    void* dst = external_tensor.data;
    auto total_size = std::accumulate(
      output_shapes[index].begin(), output_shapes[index].end(), 1ULL,
      std::multiplies<>()
    );
    if (!isBound() && is_prefill) {
      std::memset(dst, 0, total_size);
    }

    for (auto i = 0; i < kv_num_heads; ++i) {
      auto size = seq_len * output_shapes[index][3];
      auto new_offset =
        ((i * output_shapes[index][2] + past_seq_len) *
         output_shapes[index][3] * sizeof(uint16_t));

      if (is_prefill && (external_tensor.dtype != "bfloat16")) {
        ryzenai::bfloat16_buffer_to_float16(
          (const uint16_t*)(static_cast<const std::byte*>(src) + offset +
                            new_offset),
          size, (uint16_t*)(static_cast<std::byte*>(dst) + new_offset)
        );
      } else {
        memcpy(
          (static_cast<std::byte*>(dst) + new_offset),
          (static_cast<const std::byte*>(src) + offset + new_offset),
          size * sizeof(uint16_t)
        );
      }
    }
  }
}

// =========================
// ConvCacheExternalBuffer
// =========================

bool ConvCacheExternalBuffer::match(const std::string& tensor_name) const {
  return std::regex_match(tensor_name, matcher_);
}

bool ConvCacheExternalBuffer::isOwned() const { return true; }

// =========================
// ExternalBuffers
// =========================

ExternalBuffers::ExternalBuffers() {
  // the order of these buffers must match the ExternalBufferType enum
  external_buffer_interfaces_.push_back(
    std::make_unique<KvCacheExternalBuffer>()
  );
  external_buffer_interfaces_.push_back(
    std::make_unique<ConvCacheExternalBuffer>()
  );
  external_buffer_interfaces_.push_back(std::make_unique<LoraExternalBuffer>());
  external_buffer_interfaces_.push_back(
    std::make_unique<GenericExternalBuffer>()
  );
};

void ExternalBuffers::addOffset(
  const std::string& tensor_name, size_t external_buffer_index,
  size_t external_tensor_size, size_t offset
) {
  for (const auto& buffer_interface : external_buffer_interfaces_) {
    if (buffer_interface->match(tensor_name)) {
      buffer_interface->addOffset(
        tensor_name, external_buffers_[external_buffer_index],
        external_buffer_index, external_tensor_size, offset,
        skip_copy_[external_buffer_index]
      );
      return;
    }
  }
}

bool ExternalBuffers::isExternal(const std::string& tensor_name) const {
  return std::any_of(
    external_buffer_interfaces_.begin(), external_buffer_interfaces_.end(),
    [&tensor_name](
      const std::unique_ptr<ExternalBufferInterface>& buffer_interface
    ) { return buffer_interface->isExternal(tensor_name); }
  );
}

void ExternalBuffers::addToInputMap(
  size_t index, const std::string& tensor_name
) {
  for (const auto& buffer_interface : external_buffer_interfaces_) {
    if (buffer_interface->isExternal(tensor_name)) {
      buffer_interface->addToInputMap(index, tensor_name);
      return;
    }
  }
  // if it's not an external input, save it as a regular input index
  input_indices_.push_back(index);
}

void ExternalBuffers::addToOutputMap(
  size_t index, const std::string& tensor_name
) {
  bool external_output = true;
  for (const auto& buffer_interface : external_buffer_interfaces_) {
    if (buffer_interface->isExternal(tensor_name)) {
      buffer_interface->addToOutputMap(index, tensor_name);
      external_output_indices_.push_back(index);
      return;
    }
  }
  output_indices_.push_back(index);
}

void ExternalBuffers::setModelType(ModelType model_type) {
  for (const auto& buffer_interface : external_buffer_interfaces_) {
    buffer_interface->setModelType(model_type);
  }
}

void ExternalBuffers::initializeSkipCopy(
  const std::vector<OpsFusion::Metadata::TensorInfo>& external_tensors,
  const std::string& skip_ext_buf_copy
) {
  skip_copy_.resize(external_tensors.size(), false);
  auto assigned = fillSkipExtBufCopy(skip_ext_buf_copy, skip_copy_);
  if (assigned) {
    // if skip_ext_buf_copy is provided and parsed successfully, we let that
    // override the automatic assignment below.
    return;
  }

  auto* kv_cache = getKvCacheBuffer();
  auto tensor_index = 0;
  for (const auto& tensor_info : external_tensors) {
    for (const auto& tensor_name : tensor_info.packed_tensors) {
      // this assumes that KV cache tensors will not share external buffers with
      // other data, so if any tensor in this external buffer is a KV cache
      // tensor, we can skip copying it if it's bound.
      if (kv_cache->isBound() and kv_cache->match(tensor_name)) {
        skip_copy_[tensor_index] = true;
        break;
      }
    }
    tensor_index++;
  }
}

void ExternalBuffers::construct(
  const Ort::ConstKernelInfo& info, const OpsFusion::Metadata& meta,
  ModelType model_type, const std::string& skip_ext_buf_copy,
  bool legacy_llm_prefill
) {
  auto external_tensors = getExternalTensors(meta);
  setModelType(model_type);
  initializeSkipCopy(external_tensors, skip_ext_buf_copy);

  auto tensor_index = 0;
  for (const auto& tensor_info : external_tensors) {
    if (skip_copy_[tensor_index]) {
      external_buffers_.emplace_back(nullptr, tensor_info.size);
    } else {
#ifdef _WIN32
      auto* buffer = _aligned_malloc(tensor_info.size, 4096);
#else
      auto* buffer = aligned_alloc(4096, tensor_info.size);
#endif
      external_buffers_.emplace_back(buffer, tensor_info.size);
      // memset(external_buffers_.back().first, 0, tensor_info.size);
    }

    for (const auto& tensor_name : tensor_info.packed_tensors) {
      auto offset = meta.tensor_map.at(tensor_name).offset;
      addOffset(tensor_name, tensor_index, tensor_info.size, offset);
    }
    tensor_index++;
  }

  size_t input_num;
  try {
    input_num = info.GetAttribute<int64_t>("input_num");
  } catch (const Ort::Exception&) {
    input_num =
      legacy_llm_prefill ? info.GetInputCount() - 1 : info.GetInputCount();
  }

  for (int i = 0U; i < input_num; ++i) {
    const auto name = info.GetInputName(i);
    addToInputMap(i, name);
  }

  const auto output_num = info.GetOutputCount();
  for (int i = 0U; i < output_num; ++i) {
    const auto name = info.GetOutputName(i);
    addToOutputMap(i, name);
  }
}

void ExternalBuffers::initialize(
  const Ort::KernelContext& ctx,
  const std::vector<std::vector<int64_t>>& input_shapes,
  const std::vector<std::vector<int64_t>>& output_shapes,
  bool copy_const_inputs, const std::vector<bool>& is_const_input
) {
  for (const auto& buffer_interface : external_buffer_interfaces_) {
    buffer_interface->initialize(
      ctx, input_shapes, output_shapes, copy_const_inputs, is_const_input
    );
  }
}

const std::vector<size_t>& ExternalBuffers::getInputIndices() const {
  return input_indices_;
}

const std::vector<size_t>& ExternalBuffers::getOutputIndices() const {
  return output_indices_;
}

const std::vector<size_t>& ExternalBuffers::getExternalOutputIndices() const {
  return external_output_indices_;
}

std::vector<::Tensor> ExternalBuffers::getExternalBuffers(
  bool include_kv_cache
) const {
  std::vector<::Tensor> external_bufs;
  for (auto i = 0U; i < external_buffers_.size(); i++) {
    const auto& [ptr, size] = external_buffers_[i];
    if ((!include_kv_cache) && external_buffer_interfaces_
                                 [static_cast<int>(ExternalBufferType::KvCache)]
                                   ->inExternalBuffer(i)) {
      continue;
    }
    external_bufs.push_back(::Tensor{ptr, {size}, "uint8"});
  }
  return external_bufs;
}

bool ExternalBuffers::hasExternalBuffers() const {
  return !external_buffers_.empty();
}

void ExternalBuffers::syncForHost(OpsFusion::FusionRuntime* rt) const {
  for (auto i = 0U; i < external_buffers_.size(); ++i) {
    rt->sync_external_tensor_for_host(i);
  }
}

void ExternalBuffers::syncForDevice(OpsFusion::FusionRuntime* rt) const {
  for (auto i = 0U; i < external_buffers_.size(); ++i) {
    rt->sync_external_tensor_for_device(i);
  }
}

LoraExternalBuffer* ExternalBuffers::getLoraBuffer() const {
  return dynamic_cast<LoraExternalBuffer*>(
    external_buffer_interfaces_[static_cast<int>(ExternalBufferType::Lora)]
      .get()
  );
}

KvCacheExternalBuffer* ExternalBuffers::getKvCacheBuffer() const {
  return dynamic_cast<KvCacheExternalBuffer*>(
    external_buffer_interfaces_[static_cast<int>(ExternalBufferType::KvCache)]
      .get()
  );
}

ExternalBuffers::~ExternalBuffers() {
  auto tensor_index = 0;

  for (auto skip_copy : skip_copy_) {
    if (!skip_copy) {
#ifdef _WIN32
      _aligned_free(external_buffers_.at(tensor_index).first);
#else
      free(external_buffers_.at(tensor_index).first);
#endif
    }

    tensor_index++;
  }
}

}  // namespace ryzenai::onnx_utils
