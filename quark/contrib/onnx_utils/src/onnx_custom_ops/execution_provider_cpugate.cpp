// Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

#include "execution_provider_cpugate.hpp"

#include <condition_variable>
#include <deque>
#include <thread>

#include "execution_provider.hpp"
#include "onnxruntime/core/providers/shared_library/provider_api.h"

using namespace onnxruntime;

namespace ryzenai::CPUGate {
using InitFunction = std::function<void(const OrtKernelInfo*)>;

struct Manager;

struct RemoteOp : Op {
  RemoteOp(Manager* m, OpParams p);

  void Invoke(
    std::vector<const OrtValue*> input, std::vector<OrtValue*> output
  ) override;

  Manager* manager = nullptr;
  OpParams params;

  std::vector<const char*> type_constraint_names;
  std::vector<ONNXTensorElementDataType> type_constraint_values;

  Ort::Op ort_op;
};

struct Manager : Interface {
  ~Manager() {
    {
      std::unique_lock<std::mutex> lock(guard_);
      stopping_ = true;
    }

    cv_.notify_all();

    if (thread_.joinable()) thread_.join();
  }

  std::shared_ptr<Op> CreateOp(OpParams params) override {
    auto op = std::make_shared<RemoteOp>(this, std::move(params));

    RunOnKernelConstruction([op](const OrtKernelInfo* info) {
      op->ort_op = Ort::Op::Create(
        info, op->params.op_name.c_str(), op->params.domain.c_str(),
        op->params.version, op->type_constraint_names.data(),
        op->type_constraint_values.data(), op->params.type_constraint.size(),
        op->params.attrs.data(), op->params.attrs.size(),
        op->params.input_count, op->params.output_count
      );
    });

    return op;
  }

  void RunOnKernelConstruction(InitFunction init) {
    std::lock_guard<std::mutex> lock(guard_);
    init_functions_.emplace_back(init);
  }

  void Initialize() override {
    std::unique_lock<std::mutex> lock(guard_);

    if (session_ || init_functions_.size() == 0) return;

    Ort::SessionOptions so;

    so.AddConfigEntry(
      "manager", std::to_string(reinterpret_cast<std::uintptr_t>(this)).c_str()
    );

    so.DisableCpuMemArena();
    so.DisableMemPattern();
    so.RegisterCustomOpsUsingFunction("RyzenAI_RegisterCPUGateCustomOps");
    so.AddConfigEntry("session.inter_op.allow_spinning", "0");
    so.AddConfigEntry("session.intra_op.allow_spinning", "0");

    session_ =
      std::make_shared<Ort::Session>(env_, model_.data(), model_.size(), so);

    // At this point OnKernelConstructed has been called by the Gate kernel. So,
    // all cpu Ort::Op objects are constructed.

    // Now we need to find OrtKernelContext* from cpu session, that we're gonna
    // use to invoke already constructed Ort::Op objects. To do so we're gonna
    // create a thread that runs our model, main kernel of which is going to
    // call our OnKernelComputeCalled. The method is going to store the context
    // and block the thread to keep context object alive. It's important because
    // the context object is stack allocated and gets destroyed once,
    // Kernel::Compute exits.

    thread_ = std::thread{[session = session_] {
      constexpr int64_t zero = 0;
      constexpr const char* input_names[] = {"i"};
      constexpr const char* output_names[] = {"o"};
      Ort::Value tensors[1] = {Ort::Value::CreateTensor(
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault),
        nullptr, 0, &zero, 1,
        static_cast<ONNXTensorElementDataType>(
          ONNX_NAMESPACE::TensorProto_DataType_UINT8
        )
      )};

      session->Run({}, input_names, tensors, 1, output_names, tensors, 1);
    }};

    // OnKernelComputeCalled is expected to notify us when kernel_ctx_ is set
    // and it's safe to proceed.
    if (std::cv_status::timeout == cv_.wait_for(lock, std::chrono::seconds(5)))
      throw std::runtime_error{"CPU Gate failed to initialize"};
  }

  void OnKernelConstructed(const OrtKernelInfo* info) {
    if (guard_.try_lock())
      throw std::runtime_error{
        "Was supposed to be locked in Manager::Initialize()"
      };
    for (const auto& init : init_functions_) init(info);
    init_functions_.clear();
  }

  void OnKernelComputeCalled(OrtKernelContext* context) {
    std::unique_lock<std::mutex> lock(guard_);
    kernel_ctx_ = context;
    cv_.notify_one();
    while (!stopping_) cv_.wait(lock);
    kernel_ctx_ = nullptr;
  }

  void InvokeOrtOp(
    Ort::Op& op, std::vector<const OrtValue*> input,
    std::vector<OrtValue*> output
  ) {
    std::lock_guard<std::mutex> lock(guard_);

    op.Invoke(
      kernel_ctx_, input.data(), input.size(), output.data(), output.size()
    );
  }

 private:
  static const std::string& GetModel() {
    static std::string model = []() {
      auto mdl = ONNX_NAMESPACE::Model::Create("RyzenCPUGate", false, {});
      auto& gr = mdl->MainGraph();

      const auto uint8 = ONNX_NAMESPACE::TypeProto::Create();

      uint8->mutable_tensor_type()->set_elem_type(
        ONNX_NAMESPACE::TensorProto_DataType_UINT8
      );

      NodeArg* const i = &gr.GetOrCreateNodeArg("i", uint8.get());
      NodeArg* const o = &gr.GetOrCreateNodeArg("o", uint8.get());

      gr.AddNode(
        "theGate", "Gate", "", {&i, 1}, {&o, 1}, {}, "com.ryzenai.cpu"
      );

      gr.SetInputs({&i, 1});
      gr.SetOutputs({&o, 1});

      auto proto = mdl->ToProto();
      auto op_imp = proto->add_opset_import();

      *op_imp->mutable_domain() = "com.ryzenai.cpu";
      op_imp->set_version(1);

      return proto->SerializeAsString();
    }();

    return model;
  }

 private:
  const std::string& model_ = GetModel();

  Ort::Env env_{ORT_LOGGING_LEVEL_ERROR, "RyzenAICpuGateEnv"};

  std::shared_ptr<Ort::Session> session_;
  std::deque<InitFunction> init_functions_;
  std::thread thread_;
  std::condition_variable cv_;
  bool stopping_{false};
  OrtKernelContext* kernel_ctx_ = nullptr;
  std::mutex guard_;
};

RemoteOp::RemoteOp(Manager* m, OpParams p) : manager(m), params(std::move(p)) {
  type_constraint_names.reserve(params.type_constraint.size());
  type_constraint_values.reserve(params.type_constraint.size());

  for (const auto& [key, val] : params.type_constraint) {
    type_constraint_names.push_back(key.c_str());
    type_constraint_values.push_back(val);
  }
}

void RemoteOp::Invoke(
  std::vector<const OrtValue*> input, std::vector<OrtValue*> output
) {
  manager->InvokeOrtOp(ort_op, std::move(input), std::move(output));
}

std::shared_ptr<Interface> CreateInstance() {
  return std::make_shared<Manager>();
}

struct Kernel {
  Kernel(const OrtApi&, const OrtKernelInfo* info, Manager* manager)
    : manager_(manager) {
    manager_->OnKernelConstructed(info);
  }

  void Compute(OrtKernelContext* context) {
    manager_->OnKernelComputeCalled(context);
  }

 private:
  Manager* manager_;
};

struct CustomOperator
  : Ort::CustomOpBase<CustomOperator, ryzenai::CPUGate::Kernel> {
  void* CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const {
    const auto str = last_session_options.GetConfigEntry("manager");
    const auto ptr =
      reinterpret_cast<Manager*>(uintptr_t(std::atoll(str.c_str())));

    return new ryzenai::CPUGate::Kernel(api, info, ptr);
  };

  const char* GetName() const noexcept { return "Gate"; }
  const char* GetExecutionProviderType() const noexcept {
    return "CPUExecutionProvider";
  }

  size_t GetInputTypeCount() const noexcept { return 1; }
  size_t GetOutputTypeCount() const noexcept { return 1; }

  ONNXTensorElementDataType GetInputType(size_t) const noexcept {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  }
  ONNXTensorElementDataType GetOutputType(size_t) const noexcept {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  }

  OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(
    size_t
  ) const noexcept {
    return INPUT_OUTPUT_VARIADIC;
  }
  OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(
    size_t
  ) const noexcept {
    return INPUT_OUTPUT_VARIADIC;
  }

  bool GetVariadicInputHomogeneity() const noexcept { return false; }
  bool GetVariadicOutputHomogeneity() const noexcept { return false; }

  Ort::ConstSessionOptions last_session_options;
};
}  // namespace ryzenai::CPUGate

extern "C" {
RYZENAI_EP_EXPORT_API OrtStatus* ORT_API_CALL RyzenAI_RegisterCPUGateCustomOps(
  OrtSessionOptions* options, const OrtApiBase* api_base
) {
  static Ort::CustomOpDomain domain{"com.ryzenai.cpu"};
  static ryzenai::CPUGate::CustomOperator cpu_gate_op;

  cpu_gate_op.last_session_options = Ort::ConstSessionOptions{options};

  OrtStatus* result = nullptr;

  try {
    Ort::UnownedSessionOptions session_options(options);
    domain.Add(&cpu_gate_op);
    session_options.Add(domain);
  } catch (const std::exception& e) {
    Ort::Status status{e};
    result = status.release();
  }

  return nullptr;
}
}
