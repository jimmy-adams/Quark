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
  std::filesystem::path header() const;
  std::filesystem::path data() const;

  static void setLoraAdapter(const std::string& lora_name);
  const std::string& getLoraName() const;

 private:
  bool enable_ = false;
  inline static std::string lora_name_ = "base";
  inline static std::filesystem::path model_dir_;
};

class LoraBuffer {
 public:
  void addBo(
    size_t k, size_t n,
    ryzenai::mladfmatmulbias<uint16_t, int8_t, uint16_t, uint16_t>* gemm,
    RyzenMM::Allocator allocator
  );
  void* data(int index) const;
  void zeroesData(size_t index) const;
  void zeroesAllData() const;
  void sync();
  void setLora(const std::string& prefix);

  const xrt::bo& getBo(int index) const;
  size_t getBoSize(int index) const;
  const std::string& getLoraName() const;

 private:
  std::vector<RyzenMM::BufferRef> buffers_;
  std::vector<xrt::bo> xrt_bos_;
  std::vector<size_t> bo_sizes_;
  std::string lora_name_ = "base";
};

}  // namespace ryzenai::onnx_utils
