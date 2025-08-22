// Copyright (c) 2025 Advanced Micro Devices, Inc.

#include "jit_node.hpp"

#include "external_data.pb.h"

namespace ryzenai::onnx_utils {

ExternalTensorInfo getExternalTensorInfo(const proto::Header& header,
                                         const std::string& node_name,
                                         int tensor_index) {
  if (header.operators().find(node_name) == header.operators().end()) {
    return {0, 0};
  }
  if (tensor_index < 0) {
    auto size = header.operators().at(node_name).data().size();
    tensor_index = size + tensor_index;
  }

  const auto& tensor = header.operators().at(node_name).data().at(tensor_index);
  return {tensor.size(), tensor.offset()};
}

}  // namespace ryzenai::onnx_utils
