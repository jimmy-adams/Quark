// Copyright (c) 2025 Advanced Micro Devices, Inc.

#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <memory>

#include "core/session/onnxruntime_cxx_api.h"
#include "execution_provider.hpp"
#include "execution_provider_cpugate.hpp"
#include "onnxruntime/core/providers/shared_library/provider_api.h"

namespace ryzenai {

struct MemcpyKernel : public onnxruntime::OpKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  MemcpyKernel(const onnxruntime::OpKernelInfo& info);

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;
};

struct ProxyKernel : public onnxruntime::OpKernel {
  ProxyKernel(const onnxruntime::OpKernelInfo& info);

 protected:
  ryzenai::IExecutionProvider& ep_;
  std::shared_ptr<ryzenai::CPUGate::Op> cpu_op_;
};

struct CastProxyKernel : public ProxyKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  CastProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType from
  );

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;

 private:
  const ONNXTensorElementDataType type_;
  const int64_t to_;
};

struct TransposeProxyKernel : public ProxyKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  TransposeProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType type
  );

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;

 private:
  const ONNXTensorElementDataType type_;
  const std::vector<int64_t> perm_;
};

struct RotaryEmbeddingProxyKernel : public ProxyKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  RotaryEmbeddingProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType T_type,
    ONNX_NAMESPACE::TensorProto_DataType M_type
  );

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;

 private:
  const ONNXTensorElementDataType T_type_, M_type_;
  const float scale_;
  const int64_t interleaved_, rotary_dim_, num_heads_;
};

struct GroupQueryAttentionProxyKernel : public ProxyKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  GroupQueryAttentionProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType type
  );

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;

 private:
  const ONNXTensorElementDataType type_;
  const int64_t do_rotary_, kv_num_heads_, num_heads_, rotary_interleaved_;
  const float scale_, softcap_;
};

struct SkipSimplifiedLayerNormalizationProxyKernel : public ProxyKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  SkipSimplifiedLayerNormalizationProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType type, int rank
  );

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;

 private:
  const ONNXTensorElementDataType type_;
  const int rank_;
  const float epsilon_;
};

struct SimplifiedLayerNormalizationProxyKernel : public ProxyKernel {
  static void Register(
    ONNX_NAMESPACE::KernelRegistry& kr, const std::string& eptype
  );

  SimplifiedLayerNormalizationProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType type, int rank
  );

  Status Compute(onnxruntime::OpKernelContext* ctx) const override;

 private:
  const ONNXTensorElementDataType type_;
  const int rank_;
  const float epsilon_;
  const int64_t axis_;
  const int64_t stash_type_;
};
}  // namespace ryzenai
