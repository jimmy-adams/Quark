// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#ifndef GUARD_ONNX_CUSTOM_OPS_INIT_PROFILER
#define GUARD_ONNX_CUSTOM_OPS_INIT_PROFILER

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace ryzenai::onnx_utils {

inline bool ddProfileInit() {
  static const bool kEnabled = []() {
    const auto* val = std::getenv("RYZENAI_LLM_PROFILE_INIT");
    return val && std::string(val) == "1";
  }();
  return kEnabled;
}

inline void printInitProfileHeader() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    std::fprintf(stderr, "level,location,node,step,elapsed_ms,cumulative_ms\n");
  });
}

// Analogous to RecordDuration() but for init-time profiling gated by
// RYZENAI_LLM_PROFILE_INIT.  When profiling is disabled the lambda is invoked
// with zero overhead.
template <typename Func>
void RecordInitDuration(
  int level, const char* location, const char* node, const char* step,
  Func&& func
) {
  if (!ddProfileInit()) {
    func();
    return;
  }
  printInitProfileHeader();
  const auto start = std::chrono::steady_clock::now();
  func();
  auto ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start
  )
              .count();
  std::fprintf(stderr, "%d,%s,%s,%s,%.3f,\n", level, location, node, step, ms);
}

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_INIT_PROFILER
