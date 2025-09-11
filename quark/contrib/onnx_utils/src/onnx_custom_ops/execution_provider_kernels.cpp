// Copyright (c) 2025 Advanced Micro Devices, Inc.

#include "execution_provider_kernels.hpp"

using namespace ONNX_NAMESPACE;

namespace ryzenai {
template <typename T>
struct _TensorInfo {
  _TensorInfo(T* t)
    : tensor(t),
      type(tensor->DataType()->AsPrimitiveDataType()->GetDataType()),
      dims(tensor->Shape().GetDims()) {}

  T* tensor;
  int32_t type;
  gsl::span<const int64_t> dims;

  Ort::Value MakeOrtValue() const {
    static const auto cpu_mem =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    void* ptr = nullptr;

    if constexpr (std::is_const_v<T>)
      ptr = const_cast<void*>(tensor->DataRaw());
    else
      ptr = tensor->MutableDataRaw();

    return Ort::Value::CreateTensor(
      cpu_mem, ptr, tensor->SizeInBytes(), dims.data(), dims.size(),
      static_cast<ONNXTensorElementDataType>(type)
    );
  }
};

static inline _TensorInfo<const onnxruntime::Tensor> _GetInput(
  onnxruntime::OpKernelContext* ctx, int idx
) {
  return ctx->Input<onnxruntime::Tensor>(idx);
}

static inline _TensorInfo<onnxruntime::Tensor> _GetOutput(
  onnxruntime::OpKernelContext* ctx, int idx, onnxruntime::TensorShape shape
) {
  return ctx->Output(idx, shape);
}

template <typename T>
static inline T _GetAttr(
  const onnxruntime::OpKernelInfo& info, const char* key
) {
  T val;
  ORT_THROW_IF_ERROR(info.GetAttr<T>(key, &val));
  return val;
}

template <typename T>
static inline std::vector<T> _GetAttrs(
  const onnxruntime::OpKernelInfo& info, const char* key
) {
  gsl::span<const T> val;
  ORT_THROW_IF_ERROR(info.GetAttrsAsSpan<T>(key, val));
  return {val.begin(), val.end()};
}
}  // namespace ryzenai

void ryzenai::MemcpyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  ORT_THROW_IF_ERROR(kr.Register(
    {KernelDefBuilder::Create()
       ->SetName("MemcpyFromHost")
       .Provider(eptype.c_str())
       .SinceVersion(1)
       .TypeConstraint("T", DataTypeImpl::AllTensorTypes())
       .Build(),
     [](
       FuncManager& func_mgr, const OpKernelInfo& info,
       std::unique_ptr<OpKernel>& out
     ) -> Status {
       out = std::make_unique<MemcpyKernel>(info);
       return Status::OK();
     }}
  ));
  ORT_THROW_IF_ERROR(kr.Register(
    {KernelDefBuilder::Create()
       ->SetName("MemcpyToHost")
       .Provider(eptype.c_str())
       .SinceVersion(1)
       .TypeConstraint("T", DataTypeImpl::AllTensorTypes())
       .Build(),
     [](
       FuncManager& func_mgr, const OpKernelInfo& info,
       std::unique_ptr<OpKernel>& out
     ) -> Status {
       out = std::make_unique<MemcpyKernel>(info);
       return Status::OK();
     }}
  ));
}

ryzenai::MemcpyKernel::MemcpyKernel(const onnxruntime::OpKernelInfo& info)
  : OpKernel(info) {}

Status ryzenai::MemcpyKernel::Compute(onnxruntime::OpKernelContext* ctx) const {
  const onnxruntime::Tensor& src = *ctx->Input<onnxruntime::Tensor>(0);
  onnxruntime::Tensor& dst = *ctx->Output(0, src.Shape());

  const size_t bytes = src.SizeInBytes();
  const void* src_p = src.DataRaw();
  void* dst_p = dst.MutableDataRaw();

  memcpy(dst_p, src_p, bytes);
  NotifyAboutUnnecessaryMemCpy();

  return Status::OK();
}

ryzenai::ProxyKernel::ProxyKernel(const onnxruntime::OpKernelInfo& info)
  : onnxruntime::OpKernel(info),
    ep_(*dynamic_cast<ryzenai::IExecutionProvider*>(
      const_cast<onnxruntime::IExecutionProvider*>(info.GetExecutionProvider())
    )) {}

void ryzenai::CastProxyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  for (const auto from :
       {TensorProto_DataType_FLOAT16, TensorProto_DataType_BFLOAT16,
        TensorProto_DataType_FLOAT})
    ORT_THROW_IF_ERROR(kr.Register(
      {KernelDefBuilder::Create()
         ->SetName("Cast")
         .Provider(eptype.c_str())
         .SinceVersion(21)
         .TypeConstraint("T1", DataTypeImpl::GetTensorTypeFromOnnxType(from))
         .Build(),
       [from](
         FuncManager& func_mgr, const OpKernelInfo& info,
         std::unique_ptr<OpKernel>& out
       ) -> Status {
         out = std::make_unique<CastProxyKernel>(info, from);
         return Status::OK();
       }}
    ));
}

ryzenai::CastProxyKernel::CastProxyKernel(
  const onnxruntime::OpKernelInfo& info,
  ONNX_NAMESPACE::TensorProto_DataType from
)
  : ProxyKernel(info),
    type_(ONNXTensorElementDataType(from)),
    to_(_GetAttr<int64_t>(info, "to")) {
  std::vector<Ort::OpAttr> attrs;

  attrs.reserve(1);
  attrs.emplace_back(
    "to", &to_, (int)sizeof(to_), OrtOpAttrType::ORT_OP_ATTR_INT
  );

  cpu_op_ = ep_.GetCPUGate().CreateOp(
    {"Cast", "", 21, {{"T1", type_}}, std::move(attrs), 1, 1}
  );
}

onnxruntime::Status ryzenai::CastProxyKernel::Compute(
  onnxruntime::OpKernelContext* ctx
) const {
  const auto I = _GetInput(ctx, 0);
  const auto O = _GetOutput(ctx, 0, I.tensor->Shape());

  cpu_op_->Invoke({I.MakeOrtValue()}, {O.MakeOrtValue()});

  return Status::OK();
}

void ryzenai::TransposeProxyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  for (const auto type : {ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16})
    ORT_THROW_IF_ERROR(kr.Register(
      {KernelDefBuilder::Create()
         ->SetName("Transpose")
         .Provider(eptype.c_str())
         .SinceVersion(21)
         .TypeConstraint("T", DataTypeImpl::GetTensorTypeFromOnnxType(type))
         .Build(),
       [type](
         FuncManager& func_mgr, const OpKernelInfo& info,
         std::unique_ptr<OpKernel>& out
       ) -> Status {
         out = std::make_unique<TransposeProxyKernel>(info, type);
         return Status::OK();
       }}
    ));
}

ryzenai::TransposeProxyKernel::TransposeProxyKernel(
  const onnxruntime::OpKernelInfo& info,
  ONNX_NAMESPACE::TensorProto_DataType type
)
  : ProxyKernel(info),
    type_(ONNXTensorElementDataType(type)),
    perm_(_GetAttrs<int64_t>(info, "perm")) {
  std::vector<Ort::OpAttr> attrs;

  attrs.reserve(1);
  attrs.emplace_back(
    "perm", perm_.data(), (int)perm_.size(), OrtOpAttrType::ORT_OP_ATTR_INTS
  );

  cpu_op_ = ep_.GetCPUGate().CreateOp(
    {"Transpose", "ai.onnx", 21, {{"T", type_}}, std::move(attrs), 1, 1}
  );
}

Status ryzenai::TransposeProxyKernel::Compute(
  onnxruntime::OpKernelContext* ctx
) const {
  const auto I = _GetInput(ctx, 0);
  const auto I_dims = I.tensor->Shape().GetDims();

  std::vector<int64_t> O_dims(perm_.size());

  for (size_t i = 0; i < perm_.size(); ++i) O_dims[i] = I_dims[perm_[i]];

  const auto O =
    _GetOutput(ctx, 0, onnxruntime::TensorShape(O_dims.data(), O_dims.size()));

  cpu_op_->Invoke({I.MakeOrtValue()}, {O.MakeOrtValue()});

  return Status::OK();
}

void ryzenai::RotaryEmbeddingProxyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  for (const auto& [T, M] : {std::make_pair(
         ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
         ONNX_NAMESPACE::TensorProto_DataType_INT64
       )})
    ORT_THROW_IF_ERROR(kr.Register(
      {KernelDefBuilder::Create()
         ->SetName("RotaryEmbedding")
         .Provider(eptype.c_str())
         .SetDomain("com.microsoft")
         .SinceVersion(1)
         .TypeConstraint("T", DataTypeImpl::GetTensorTypeFromOnnxType(T))
         .TypeConstraint("M", DataTypeImpl::GetTensorTypeFromOnnxType(M))
         .Build(),
       [T, M](
         FuncManager& func_mgr, const OpKernelInfo& info,
         std::unique_ptr<OpKernel>& out
       ) -> Status {
         out = std::make_unique<RotaryEmbeddingProxyKernel>(info, T, M);
         return Status::OK();
       }}
    ));
}

ryzenai::RotaryEmbeddingProxyKernel::RotaryEmbeddingProxyKernel(
  const onnxruntime::OpKernelInfo& info,
  ONNX_NAMESPACE::TensorProto_DataType T_type,
  ONNX_NAMESPACE::TensorProto_DataType M_type
)
  : ProxyKernel(info),
    T_type_(ONNXTensorElementDataType(T_type)),
    M_type_(ONNXTensorElementDataType(M_type)),
    scale_(_GetAttr<float>(info, "scale")),
    interleaved_(_GetAttr<int64_t>(info, "interleaved")),
    rotary_dim_(_GetAttr<int64_t>(info, "rotary_embedding_dim")),
    num_heads_(_GetAttr<int64_t>(info, "num_heads")) {
  std::vector<Ort::OpAttr> attrs;

  attrs.emplace_back("scale", &scale_, (int)sizeof(scale_), ORT_OP_ATTR_FLOAT);
  attrs.emplace_back(
    "interleaved", &interleaved_, (int)sizeof(interleaved_), ORT_OP_ATTR_INT
  );
  attrs.emplace_back(
    "rotary_embedding_dim", &rotary_dim_, (int)sizeof(rotary_dim_),
    ORT_OP_ATTR_INT
  );
  attrs.emplace_back(
    "num_heads", &num_heads_, (int)sizeof(num_heads_), ORT_OP_ATTR_INT
  );

  cpu_op_ = ep_.GetCPUGate().CreateOp(
    {"RotaryEmbedding",
     "com.microsoft",
     1,
     {{"T", T_type_}, {"M", M_type_}},
     std::move(attrs),
     4,
     1}
  );
}

Status ryzenai::RotaryEmbeddingProxyKernel::Compute(
  onnxruntime::OpKernelContext* ctx
) const {
  const auto I = _GetInput(ctx, 0);
  const auto O = _GetOutput(ctx, 0, I.tensor->Shape());

  cpu_op_->Invoke(
    {I.MakeOrtValue(), _GetInput(ctx, 1).MakeOrtValue(),
     _GetInput(ctx, 2).MakeOrtValue(), _GetInput(ctx, 3).MakeOrtValue()},
    {O.MakeOrtValue()}
  );

  return Status::OK();
}

void ryzenai::GroupQueryAttentionProxyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  for (const auto type : {ONNX_NAMESPACE::TensorProto_DataType_FLOAT})
    ORT_THROW_IF_ERROR(kr.Register(
      {KernelDefBuilder::Create()
         ->SetName("GroupQueryAttention")
         .Provider(eptype.c_str())
         .SetDomain("com.microsoft")
         .SinceVersion(1)
         .TypeConstraint("T", DataTypeImpl::GetTensorTypeFromOnnxType(type))
         .Build(),
       [type](
         FuncManager& func_mgr, const OpKernelInfo& info,
         std::unique_ptr<OpKernel>& out
       ) -> Status {
         out = std::make_unique<GroupQueryAttentionProxyKernel>(info, type);
         return Status::OK();
       }}
    ));
}

ryzenai::GroupQueryAttentionProxyKernel::GroupQueryAttentionProxyKernel(
  const onnxruntime::OpKernelInfo& info,
  ONNX_NAMESPACE::TensorProto_DataType type
)
  : ProxyKernel(info),
    type_(ONNXTensorElementDataType(type)),
    do_rotary_(_GetAttr<int64_t>(info, "do_rotary")),
    kv_num_heads_(_GetAttr<int64_t>(info, "kv_num_heads")),
    num_heads_(_GetAttr<int64_t>(info, "num_heads")),
    rotary_interleaved_(_GetAttr<int64_t>(info, "rotary_interleaved")),
    scale_(_GetAttr<float>(info, "scale")),
    softcap_(_GetAttr<float>(info, "softcap")) {
  std::vector<Ort::OpAttr> attrs;

  attrs.emplace_back(
    "do_rotary", &do_rotary_, (int)sizeof(do_rotary_), ORT_OP_ATTR_INT
  );
  attrs.emplace_back(
    "kv_num_heads", &kv_num_heads_, (int)sizeof(kv_num_heads_), ORT_OP_ATTR_INT
  );
  attrs.emplace_back(
    "num_heads", &num_heads_, (int)sizeof(num_heads_), ORT_OP_ATTR_INT
  );
  attrs.emplace_back(
    "rotary_interleaved", &rotary_interleaved_,
    (int)sizeof(rotary_interleaved_), ORT_OP_ATTR_INT
  );
  attrs.emplace_back("scale", &scale_, (int)sizeof(scale_), ORT_OP_ATTR_FLOAT);
  attrs.emplace_back(
    "softcap", &softcap_, (int)sizeof(softcap_), ORT_OP_ATTR_FLOAT
  );

  cpu_op_ = ep_.GetCPUGate().CreateOp(
    {"GroupQueryAttention",
     "com.microsoft",
     1,
     {{"T", type_}},
     std::move(attrs),
     9,
     3}
  );
}

Status ryzenai::GroupQueryAttentionProxyKernel::Compute(
  onnxruntime::OpKernelContext* ctx
) const {
  const auto query = _GetInput(ctx, 0);
  const auto past_k = _GetInput(ctx, 3);
  const auto past_v = _GetInput(ctx, 4);
  const auto output = _GetOutput(ctx, 0, query.tensor->Shape());
  const auto present_k = _GetOutput(ctx, 1, past_k.tensor->Shape());
  const auto present_v = _GetOutput(ctx, 2, past_v.tensor->Shape());

  cpu_op_->Invoke(
    {query.MakeOrtValue(), _GetInput(ctx, 1).MakeOrtValue(),
     _GetInput(ctx, 2).MakeOrtValue(), past_k.MakeOrtValue(),
     past_v.MakeOrtValue(), _GetInput(ctx, 5).MakeOrtValue(),
     _GetInput(ctx, 6).MakeOrtValue(), _GetInput(ctx, 7).MakeOrtValue(),
     _GetInput(ctx, 8).MakeOrtValue()},
    {output.MakeOrtValue(), present_k.MakeOrtValue(), present_v.MakeOrtValue()}
  );

  return Status::OK();
}

void ryzenai::SkipSimplifiedLayerNormalizationProxyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  for (const auto type : {ONNX_NAMESPACE::TensorProto_DataType_FLOAT})
    ORT_THROW_IF_ERROR(kr.Register(
      {KernelDefBuilder::Create()
         ->SetName("SkipSimplifiedLayerNormalization")
         .Provider(eptype.c_str())
         .SetDomain("com.microsoft")
         .SinceVersion(1)
         .TypeConstraint("T", DataTypeImpl::GetTensorTypeFromOnnxType(type))
         .Build(),
       [type](
         FuncManager& func_mgr, const OpKernelInfo& info,
         std::unique_ptr<OpKernel>& out
       ) -> Status {
         out = std::make_unique<SkipSimplifiedLayerNormalizationProxyKernel>(
           info, type, 3 /* hardcoded rank value */
         );
         return Status::OK();
       }}
    ));
}

ryzenai::SkipSimplifiedLayerNormalizationProxyKernel::
  SkipSimplifiedLayerNormalizationProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType type, int rank
  )
  : ProxyKernel(info),
    type_(ONNXTensorElementDataType(type)),
    rank_(rank),
    epsilon_(_GetAttr<float>(info, "epsilon")) {
  std::vector<Ort::OpAttr> attrs;

  attrs.emplace_back(
    "epsilon", &epsilon_, (int)sizeof(epsilon_), ORT_OP_ATTR_FLOAT
  );

  cpu_op_ = ep_.GetCPUGate().CreateOp(
    {"SkipSimplifiedLayerNormalization",
     "com.microsoft",
     1,
     {{"T", type_}},
     std::move(attrs),
     3,
     4}
  );
}

Status ryzenai::SkipSimplifiedLayerNormalizationProxyKernel::Compute(
  onnxruntime::OpKernelContext* ctx
) const {
  const auto I = _GetInput(ctx, 0);
  const auto I_shape = I.tensor->Shape();

  if (I_shape.GetDims().size() != rank_)
    throw std::runtime_error{
      "SkipSimplifiedLayerNormalizationProxyKernel: rank mismatch"
    };

  cpu_op_->Invoke(
    {I.MakeOrtValue(), _GetInput(ctx, 1).MakeOrtValue(),
     _GetInput(ctx, 2).MakeOrtValue()},
    {_GetOutput(ctx, 0, I_shape).MakeOrtValue(), nullptr, nullptr,
     _GetOutput(ctx, 3, I_shape).MakeOrtValue()}
  );

  return Status::OK();
}

void ryzenai::SimplifiedLayerNormalizationProxyKernel::Register(
  KernelRegistry& kr, const std::string& eptype
) {
  for (const auto type : {ONNX_NAMESPACE::TensorProto_DataType_FLOAT})
    ORT_THROW_IF_ERROR(kr.Register(
      {KernelDefBuilder::Create()
         ->SetName("SimplifiedLayerNormalization")
         .Provider(eptype.c_str())
         .SetDomain("ai.onnx")
         .SinceVersion(1)
         .TypeConstraint("T", DataTypeImpl::GetTensorTypeFromOnnxType(type))
         .Build(),
       [type](
         FuncManager& func_mgr, const OpKernelInfo& info,
         std::unique_ptr<OpKernel>& out
       ) -> Status {
         out = std::make_unique<SimplifiedLayerNormalizationProxyKernel>(
           info, type, 3 /* hardcoded rank value */
         );
         return Status::OK();
       }}
    ));
}

ryzenai::SimplifiedLayerNormalizationProxyKernel::
  SimplifiedLayerNormalizationProxyKernel(
    const onnxruntime::OpKernelInfo& info,
    ONNX_NAMESPACE::TensorProto_DataType type, int rank
  )
  : ProxyKernel(info),
    type_(ONNXTensorElementDataType(type)),
    rank_(rank),
    epsilon_(_GetAttr<float>(info, "epsilon")),
    axis_(_GetAttr<int64_t>(info, "axis")),
    stash_type_(_GetAttr<int64_t>(info, "stash_type")) {
  std::vector<Ort::OpAttr> attrs;

  attrs.emplace_back(
    "epsilon", &epsilon_, (int)sizeof(epsilon_), ORT_OP_ATTR_FLOAT
  );
  attrs.emplace_back("axis", &axis_, (int)sizeof(axis_), ORT_OP_ATTR_INT);
  attrs.emplace_back(
    "stash_type", &stash_type_, (int)sizeof(stash_type_), ORT_OP_ATTR_INT
  );

  cpu_op_ = ep_.GetCPUGate().CreateOp(
    {"SimplifiedLayerNormalization",
     "ai.onnx",
     1,
     {{"T", type_}},
     std::move(attrs),
     3,
     4}
  );
}

Status ryzenai::SimplifiedLayerNormalizationProxyKernel::Compute(
  onnxruntime::OpKernelContext* ctx
) const {
  const auto I = _GetInput(ctx, 0);
  const auto I_shape = I.tensor->Shape();

  if (I_shape.GetDims().size() != rank_)
    throw std::runtime_error{
      "SimplifiedLayerNormalizationProxyKernel: rank mismatch"
    };

  cpu_op_->Invoke(
    {I.MakeOrtValue(), _GetInput(ctx, 1).MakeOrtValue(),
     _GetInput(ctx, 2).MakeOrtValue()},
    {_GetOutput(ctx, 0, I_shape).MakeOrtValue(), nullptr, nullptr,
     _GetOutput(ctx, 3, I_shape).MakeOrtValue()}
  );

  return Status::OK();
}
