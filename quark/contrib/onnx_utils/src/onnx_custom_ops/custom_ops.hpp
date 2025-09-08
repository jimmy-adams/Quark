// Copyright (c) 2024 Advanced Micro Devices, Inc.

#ifndef GUARD_ONNX_CUSTOM_OPS_CUSTOM_OPS
#define GUARD_ONNX_CUSTOM_OPS_CUSTOM_OPS

#include <onnxruntime_c_api.h>

#ifndef ONNX_UTILS_EXPORT
#ifdef _WIN32
#define ONNX_UTILS_EXPORT __declspec(dllexport)
#else
#define ONNX_UTILS_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

ONNX_UTILS_EXPORT OrtStatus* ORT_API_CALL
RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base);

ONNX_UTILS_EXPORT
void LoraCompute(const char* bin_path_prefix);

ONNX_UTILS_EXPORT OrtStatus* ORT_API_CALL RyzenAI_RegisterCustomOps(
  OrtSessionOptions* options, const OrtApiBase* api_base
);

#ifdef __cplusplus
}
#endif

#endif  // GUARD_ONNX_CUSTOM_OPS_CUSTOM_OPS
