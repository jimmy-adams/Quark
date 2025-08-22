// Copyright (c) 2025 Advanced Micro Devices, Inc.

#include "external_data.hpp"

#include <fstream>

namespace ryzenai::onnx_utils::proto {

Header getHeader(
  const std::unordered_map<std::string, std::string>& session_configs) {
  const auto& external_data_file = session_configs.at("external_data_file");

  // Used for 2 purposes
  // 1. load external header file if needed
  // 2. get parent path to find where JIT weights are
  if (external_data_file.empty()) {
    throw std::invalid_argument(
      "external_data_file not specified in the session options");
  }

  const auto& external_data_blob_size_str =
    session_configs.at("external_data_blob_size");

  Header header;
  size_t external_data_blob_size = 0;

  if (!external_data_blob_size_str.empty()) {
    external_data_blob_size = std::stoull(external_data_blob_size_str);
  }

  if (external_data_blob_size) {
    const void* external_data_blob =
      (const void*)std::stoull(session_configs.at("external_data_blob"));

    return getHeader(external_data_blob, external_data_blob_size);
  }
  return getHeader(external_data_file);
}

Header getHeader(std::string_view external_data_path) {
  Header header;

  if (std::fstream header_stream(external_data_path.data(),
                                 std::ios::in | std::ios::binary);
      !header.ParseFromIstream(&header_stream)) {
    throw std::invalid_argument("Cannot read header from " +
                                std::string{external_data_path});
  }

  return header;
}

Header getHeader(const void* header_addr, size_t header_size) {
  Header header;
  if (!header.ParseFromArray(header_addr, header_size)) {
    throw std::invalid_argument("Cannot read in-memory header");
  }
  return header;
}

void saveHeader(const Header& header, std::string_view path) {
  std::fstream fout(path.data(),
                    std::ios::out | std::ios::trunc | std::ios::binary);
  if (!fout.is_open()) {
    throw std::invalid_argument("Cannot open " + std::string{path});
  }
  header.SerializeToOstream(&fout);
}

uint64_t getNpuMaxSize(const Header& header, std::string_view op_type) {
  return header.op_metadata().at(op_type).max_npu_buffer_size();
}

}  // namespace ryzenai::onnx_utils::proto
