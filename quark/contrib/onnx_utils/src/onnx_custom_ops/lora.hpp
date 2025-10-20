// Copyright (c) 2025 Advanced Micro Devices, Inc.

#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>

#include "ops/mladfmatmulbias/mladfmatmulbias.hpp"

namespace ryzenai::RyzenMM {
struct Allocator;
struct BufferRef;
}  // namespace ryzenai::RyzenMM

namespace ryzenai::onnx_utils {

class Lora {
 public:
  void enableLora(
    const std::unordered_map<std::string, std::string>& session_configs
  );
  bool isEnabled() const;
  std::filesystem::path header(const std::string& type = "prefill") const;
  std::filesystem::path data(const std::string& type = "prefill") const;

  static void setLoraAdapter(const std::string& lora_name);
  const std::string& getLoraName() const;

 private:
  bool enable_ = false;
  inline static std::string lora_name_ = "base";
  inline static std::filesystem::path model_dir_;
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
