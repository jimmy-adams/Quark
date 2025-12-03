// Copyright (c) 2025 Advanced Micro Devices, Inc.

#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>

#include "dynamic_dispatch/dynamic_dispatch_interface.hpp"
#include "external_data.hpp"
#include "ops/mladfmatmulbias/mladfmatmulbias.hpp"

using DDKernel = ryzenai::onnx_utils::DynamicDispatchKernelInterface;
extern std::vector<DDKernel*> custom_dd_ops;

namespace ryzenai::RyzenMM {
struct Allocator;
struct BufferRef;
}  // namespace ryzenai::RyzenMM

namespace ryzenai::onnx_utils {

class Lora {
 public:
  static void enableLora(
    const std::unordered_map<std::string, std::string>& session_configs
  );
  static bool isEnabled();
  static std::filesystem::path header(const std::string& type = "prefill");
  static std::filesystem::path data(const std::string& type = "prefill");

  static const proto::Header* prefillHeader();
  static const proto::Header* tokenHeader();
  static void releasePrefillHeader();
  static void releaseTokenHeader();

  static void setLoraAdapter(const std::string& lora_name);
  static const std::string& getLoraName();

 private:
  inline static bool enable_ = false;
  inline static std::string lora_name_ = "base";
  inline static std::filesystem::path model_dir_;
  inline static std::shared_ptr<proto::Header> prefill_header_{nullptr};
  inline static std::shared_ptr<proto::Header> token_header_{nullptr};
};

class LoraInterface {
 public:
  virtual void zeroesAllLoraData() const = 0;
  virtual void syncLora(void* rt = nullptr) = 0;
  void setLora(const std::string& prefix);
  const std::string& getLoraName() const;
  static const size_t getMaxRank();

 private:
  std::string lora_name_ = "base";
  inline static size_t kMaxRank_ = 128;
};

class LoraBuffer : public LoraInterface {
 public:
  LoraBuffer() = default;
  virtual ~LoraBuffer();
  void addBo(
    size_t k, size_t n,
    ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>* gemm,
    RyzenMM::Allocator allocator
  );
  void* data(int index) const;
  void zeroesLoraData(int index = 0) const;
  void zeroesAllLoraData() const;
  void syncLora(void* rt = nullptr);
  const xrt::bo& getBo(int index) const;
  size_t getBoSize(int index) const;

 private:
  std::vector<void*> buffers_;
  std::vector<xrt::bo> xrt_bos_;
  std::vector<size_t> bo_sizes_;
};

}  // namespace ryzenai::onnx_utils
