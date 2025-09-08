/* Copyright (c) 2024 Advanced Micro Devices, Inc. All rights reserved. */

#pragma once

#ifndef GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_NPU_UTIL
#define GUARD_ONNX_CUSTOM_OPS_HYBRID_LLM_NPU_UTIL
#include <ops/op_interface.hpp>

constexpr auto kSeqLengthDefault = 3072;

inline std::size_t alignTo4096(std::size_t size) {
  constexpr std::size_t alignment = 4096;
  return (size + alignment - 1) & ~(alignment - 1);
}

inline std::map<std::string, size_t> get_NPU_tensor_size(
  const std::vector<OpArgMap>& arg_map, std::string op_version
) {
  std::map<std::string, size_t> size_map;
  size_t pad_bo_size = 0;
  size_t c_bo_size = 0;
  for (auto arg : arg_map) {
    if (arg.arg_type == OpArgMap::OpArgType::INPUT) {
      size_map["in" + std::to_string(arg.xrt_arg_idx)] = arg.size;
    }
    if (op_version == "v1") {
      if (arg.arg_type == OpArgMap::OpArgType::SCRATCH_PAD) {
        pad_bo_size = arg.size;
      }
    } else {
      if (arg.arg_type == OpArgMap::OpArgType::SCRATCH_PAD) {
        size_map["scratch"] = arg.size;
      }
    }
    if (arg.arg_type == OpArgMap::OpArgType::OUTPUT) {
      c_bo_size = arg.size;
    }
  }
  c_bo_size = std::max(c_bo_size, pad_bo_size);
  size_map["out"] = c_bo_size;
  return size_map;
}

static inline size_t get_xrt_bo_size(const xrt::bo& bo) {
  // right now, if you query default constructed bo for size
  // it will crash
  // add helper function so we have a safe way to query
  if (!bo) {
    return 0;
  }

  return bo.size();
}

#endif
