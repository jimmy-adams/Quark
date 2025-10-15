// Copyright (c) 2025 Advanced Micro Devices, Inc.

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <ryzenai/ryzen_mm.h>

#include "core/session/onnxruntime_cxx_api.h"
#include "execution_provider.hpp"
#include "execution_provider_cpugate.hpp"
#include "execution_provider_kernels.hpp"
#include "onnxruntime/core/providers/shared_library/provider_api.h"
#include "onnxruntime/core/providers/shared_library/provider_bridge_provider.cc"
#include "ryzenai/onnx_utils/custom_ops_options.hpp"

static_assert(
  ORT_API_VERSION == 23,
  "RyzenAI EP requires ORT 1.23: Upgrade ORT or disable the EP"
);

using namespace onnxruntime;

namespace onnxruntime {
// ORT 1.22: for some reasons it's not exported as should
// since we override the method and never invoke the base,
// it's safe to put abort() here.
common::Status IExternalDataLoader::LoadTensor(
  const Env& env, const std::filesystem::path& data_file_path,
  FileOffsetType data_offset, SafeInt<size_t> data_length, Tensor& tensor
) const {
  abort();
}
}  // namespace onnxruntime

namespace ryzenai {

static constexpr auto performance_counters_env_key_ =
  "RYZENAI_EP_PERFORMANCE_COUNTERS";

static const OrtApi* api_ = nullptr;
static thread_local std::atomic<IExecutionProvider*> current_ep_ = nullptr;

template <typename T>
struct Allocator : IAllocator, T {
  using IAllocator::IAllocator;

  void* Alloc(size_t size) override {
    return (0 == size) ? nullptr
                       : T::AllocateBuffer(size).CreateUnmanagedBuffer();
  }

  void Free(void* p) override {
    if (nullptr != p) ryzenai::RyzenMM::FreeUnmanagedBuffer(p);
  }
};

struct ExecutionProvider : onnxruntime::IExecutionProvider,
                           ryzenai::IExecutionProvider {
  ExecutionProvider(
    const ProviderOptions& provider_options,
    const OrtSessionOptions& session_options
  )
    : onnxruntime::IExecutionProvider(ONNX_UTILS_RYZENAI_EP_NAME),
      provider_options_(provider_options),
      session_options_(session_options.GetConfigOptionsMap()),
      kernel_registry_(BuildKernelRegistry(Type())) {
    if (const auto key = "memory_limit_mb"; provider_options_.count(key)) {
      const auto val = std::atol(provider_options_.at(key).c_str());

      RyzenMM::Config::SetMemoryLimit(static_cast<size_t>(val) * 1024 * 1024);
    }

    current_ep_.store(this, std::memory_order_relaxed);
  }

  ~ExecutionProvider() {
    current_ep_.store(nullptr, std::memory_order_relaxed);
  }

  int GetDeviceId() const override { return 0; };
  bool ConcurrentRunSupported() const override { return false; }
  DataLayout GetPreferredLayout() const override { return DataLayout::NCHW; }
  FusionStyle GetFusionStyle() const override {
    return FusionStyle::FilteredGraphViewer;
  }

  std::shared_ptr<KernelRegistry> GetKernelRegistry() const override {
    return kernel_registry_;
  }

  std::vector<std::unique_ptr<ComputeCapability>> GetCapability(
    const onnxruntime::GraphViewer& gv, const IKernelLookup& kernel_lookup,
    const GraphOptimizerRegistry& graph_optimizer_registry,
    IResourceAccountant* resource_accountant = nullptr
  ) const override {
    auto& snap = *snapshot_;

    std::vector<std::unique_ptr<ComputeCapability>> caps;

    for (const auto& node : gv.Nodes()) {
      auto& ni = snap.nodes[node.Name()];

      ni.index = node.Index();
      ni.op_type = node.OpType();
      ni.domain = node.Domain();

      for (auto e = node.InputEdgesBegin(); e != node.InputEdgesEnd(); ++e)
        ni.inputs[e->GetNode().Name()] =
          std::make_pair(e->GetSrcArgIndex(), e->GetDstArgIndex());

      for (auto e = node.OutputEdgesBegin(); e != node.OutputEdgesEnd(); ++e)
        ni.outputs[e->GetNode().Name()] =
          std::make_pair(e->GetSrcArgIndex(), e->GetDstArgIndex());

      if ("com.ryzenai" == ni.domain) {
        auto sub = IndexedSubGraph::Create();
        sub->Nodes().push_back(node.Index());
        caps.emplace_back(ComputeCapability::Create(std::move(sub)));
      }
    }

    return caps;
  }

  OrtDevice GetOrtDeviceByMemType(OrtMemType mem_type) const override {
    return onnxruntime::IExecutionProvider::GetOrtDeviceByMemType(mem_type);
  }

  std::vector<AllocatorPtr> CreatePreferredAllocators() override {
    AllocatorPtr allocator;

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_NPU
    bool gpu_prefill = false;
#else
    bool gpu_prefill = true;
#endif

#ifdef ONNX_UTILS_ENABLE_PROJECT_HYBRID_LLM_GPU
    bool gpu_token = true;

    if (const auto key = "hybrid_opt_token_backend";
        provider_options_.count(key)) {
      const auto val = provider_options_.at(key);

      if ("npu" == val) gpu_token = false;
    }
#else
    bool gpu_token = false;
#endif

    OrtMemoryInfo mi{"RMM", OrtAllocatorType::OrtDeviceAllocator};

    if (gpu_prefill || gpu_token)
      allocator =
        std::make_shared<Allocator<ryzenai::RyzenMM::GPUAllocator<'REPG'>>>(mi);
    else
      allocator =
        std::make_shared<Allocator<ryzenai::RyzenMM::NPUAllocator<'REPN'>>>(mi);

    return {std::move(allocator)};
  };

  std::unique_ptr<onnxruntime::IDataTransfer> GetDataTransfer() const override {
    struct DataTransfer : onnxruntime::IDataTransfer {
      bool CanCopy(const OrtDevice&, const OrtDevice&) const override {
        return true;
      }

      onnxruntime::common::Status CopyTensor(
        const onnxruntime::Tensor& src, onnxruntime::Tensor& dst
      ) const override {
        const size_t bytes = src.SizeInBytes();
        const void* src_p = src.DataRaw();
        void* dst_p = dst.MutableDataRaw();

        memcpy(dst_p, src_p, bytes);
        NotifyAboutUnnecessaryMemCpy();

        return onnxruntime::common::Status::OK();
      }
    };

    return std::make_unique<DataTransfer>();
  }

  void RegisterStreamHandlers(
    IStreamCommandHandleRegistry& /*stream_handle_registry*/, AllocatorMap&
  ) const override {}

  std::unique_ptr<onnxruntime::IExternalDataLoader>
  GetExternalDataLoader() const override {
    struct ExternalDataLoader : onnxruntime::IExternalDataLoader {
      bool CanLoad(const OrtMemoryInfo&) const override { return true; }

      common::Status LoadTensor(
        const Env& env, const std::filesystem::path& data_file_path,
        FileOffsetType data_offset, SafeInt<size_t> data_length, Tensor& tensor
      ) const override {
        return env.ReadFileIntoBuffer(
          data_file_path.native().c_str(), data_offset, data_length,
          gsl::make_span((char*)tensor.MutableDataRaw(), tensor.SizeInBytes())
        );
      }
    };

    return std::make_unique<ExternalDataLoader>();
  }

  ProviderOptions GetProviderOptions() const override {
    return {{"session_id", "SESSION_ID_PLACEHOLDER"}};
  }

  common::Status Sync() const override { return Status::OK(); }

  common::Status OnSessionInitializationEnd() override {
    std::lock_guard<std::mutex> lock(cpu_gate_guard_);
    if (cpu_gate_) cpu_gate_->Initialize();
    return Status::OK();
  }

  common::Status
  OnRunStart(const onnxruntime::RunOptions& /*run_options*/) override {
    return Status::OK();
  }

  common::Status OnRunEnd(
    bool /*sync_stream*/, const onnxruntime::RunOptions& /*run_options*/
  ) override {
    return Status::OK();
  }

  std::unique_ptr<profiling::EpProfiler> GetProfiler() override { return {}; }

  ITuningContext* GetTuningContext() const override { return nullptr; }

  static std::shared_ptr<KernelRegistry> BuildKernelRegistry(
    const std::string& eptype
  ) {
    std::shared_ptr<KernelRegistry> kr = KernelRegistry::Create();

    MemcpyKernel::Register(*kr, eptype);
    CastProxyKernel::Register(*kr, eptype);
    TransposeProxyKernel::Register(*kr, eptype);
    RotaryEmbeddingProxyKernel::Register(*kr, eptype);
    GroupQueryAttentionProxyKernel::Register(*kr, eptype);
    SkipSimplifiedLayerNormalizationProxyKernel::Register(*kr, eptype);
    SimplifiedLayerNormalizationProxyKernel::Register(*kr, eptype);

    return kr;
  }

  CPUGate::Interface& GetCPUGate() override {
    std::lock_guard<std::mutex> lock(cpu_gate_guard_);

    if (!cpu_gate_) cpu_gate_ = CPUGate::CreateInstance();

    return *cpu_gate_;
  }

  static std::string _GetEnvString(const char* key) {
    const auto* val = std::getenv(key);
    return val == nullptr ? "" : std::string{val};
  }

  static bool _IsFeatureEnabledViaEnvironment(const char* key) {
    auto value = _GetEnvString(key);
    // this will not work for encodings with multi-byte characters
    std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return std::tolower(c); }
    );

    if (value.empty() || value == "no" || value == "false" || value == "0") {
      return false;
    }

    return true;
  }

  bool IsPerformanceCountersEnabled() override {
    static const bool enabled =
      _IsFeatureEnabledViaEnvironment(performance_counters_env_key_);
    return enabled;
  }

  void RecordDuration(Metric m, Clock::duration d) override {
    const auto ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();

    performance_metrics_[size_t(m)].fetch_add(ns, std::memory_order_relaxed);
  }

  void QueryPerformanceCounters(
    const char* const** names, uint32_t* count, uint64_t* values
  ) const override {
    if (names) *names = (const char* const*)MetricNames;
    if (count) *count = uint32_t(Metric::Max);
    if (values)
      for (auto i = 0; i < uint32_t(Metric::Max); i++)
        values[i] = performance_metrics_[i].load(std::memory_order_relaxed);
  }

 private:
  const std::unordered_map<std::string, std::string> provider_options_,
    session_options_;
  const std::shared_ptr<KernelRegistry> kernel_registry_;

  std::shared_ptr<CPUGate::Interface> cpu_gate_;
  std::mutex cpu_gate_guard_;

  std::array<std::atomic_uint64_t, size_t(Metric::Max)> performance_metrics_;

  friend struct CPUGateKernel;

 private:
  struct Snapshot {
    struct NodeInfo {
      size_t index;
      std::string op_type, domain;
      std::unordered_map<std::string, std::pair<int, int>> inputs, outputs;
    };

    std::unordered_map<std::string, NodeInfo> nodes;
  };

  mutable std::shared_ptr<Snapshot> snapshot_ = std::make_shared<Snapshot>();
};

IExecutionProvider* GetCurrentExecutionProvider() {
  return current_ep_.load(std::memory_order_relaxed);
}

void NotifyAboutUnnecessaryMemCpy() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::cerr << ONNX_UTILS_RYZENAI_EP_NAME
      ": To avoid unnecessary memory copying, please switch to at least ORT "
      "1.23.1."
              << std::endl;
  });
}

struct Provider : onnxruntime::Provider {
  void Initialize() override {}

  void Shutdown() override { ryzenai::RyzenMM::Cleanup(); }

  Status CreateIExecutionProvider(
    const OrtHardwareDevice* const* devices,
    const OrtKeyValuePairs* const* ep_metadata, size_t num_devices,
    ProviderOptions& provider_options, const OrtSessionOptions& session_options,
    const OrtLogger& logger,
    std::unique_ptr<onnxruntime::IExecutionProvider>& ep
  ) override {
    ep = std::make_unique<ExecutionProvider>(provider_options, session_options);
    return Status::OK();
  }
};

struct Ep : OrtEp, ExecutionProvider {
  Ep(const OrtSessionOptions& session_options)
    : ExecutionProvider({}, session_options) {
    static_cast<OrtEp&>(*this) = {ORT_API_VERSION};
    OrtEp::CreateAllocator = &Ep::CreateAllocator;
  }

  struct Allocator : OrtAllocator {
    Allocator(onnxruntime::AllocatorPtr allocator)
      : allocator_(std::move(allocator)) {
      static_cast<OrtAllocator&>(*this) = {ORT_API_VERSION};
      OrtAllocator::Alloc = &Allocator::Alloc;
      OrtAllocator::Free = &Allocator::Free;
      OrtAllocator::Info = &Allocator::Info;
      OrtAllocator::Reserve = &Allocator::Reserve;
    }

    static void* Alloc(struct OrtAllocator* this_ptr, size_t size) {
      return static_cast<Ep::Allocator*>(this_ptr)->allocator_->Alloc(size);
    }

    static void Free(struct OrtAllocator* this_ptr, void* ptr) {
      static_cast<Ep::Allocator*>(this_ptr)->allocator_->Free(ptr);
    };

    static const struct OrtMemoryInfo* Info(
      const struct OrtAllocator* this_ptr
    ) {
      return &static_cast<const Ep::Allocator*>(this_ptr)->allocator_->Info();
    }

    static void* Reserve(struct OrtAllocator* this_ptr, size_t size) {
      return static_cast<Ep::Allocator*>(this_ptr)->allocator_->Reserve(size);
    }

   private:
    onnxruntime::AllocatorPtr allocator_;
  };

  static OrtStatus* CreateAllocator(
    OrtEp* this_ptr, const OrtMemoryInfo*, OrtAllocator** allocator
  ) noexcept {
    *allocator = new Allocator(
      static_cast<Ep*>(this_ptr)->CreatePreferredAllocators().front()
    );
    return nullptr;
  }
};

static Provider provider_;
static OrtEpFactory factory_{
  /* .ort_version_supported = */ ORT_API_VERSION,
  /* .GetName = */
  [](const OrtEpFactory*) noexcept -> const char* {
    return ONNX_UTILS_RYZENAI_EP_NAME;
  },
  /* .GetVendor = */
  [](const OrtEpFactory*) noexcept -> const char* { return "AMD"; },
  /* .GetSupportedDevices = */
  [](
    _In_ OrtEpFactory* self,
    _In_reads_(num_devices) const OrtHardwareDevice* const* devices,
    _In_ size_t num_devices, _Inout_ OrtEpDevice** ep_devices,
    _In_ size_t max_ep_devices, _Out_ size_t* num_ep_devices
  ) noexcept -> OrtStatus* {
    const auto epapi = api_->GetEpApi();
    size_t out_count = 0;

    for (auto i = 0; i < num_devices; i++) {
      const OrtHardwareDevice* hw = devices[i];
      const auto typ = api_->HardwareDevice_Type(hw);
      const auto vid = api_->HardwareDevice_VendorId(hw);

      const auto supported =
        (OrtHardwareDeviceType::OrtHardwareDeviceType_GPU == typ &&
         0x1002 == vid)  // AMD
        || (OrtHardwareDeviceType::OrtHardwareDeviceType_NPU == typ &&
            0x1022 == vid)  // AMD-Xilinx
        ;

      if (!supported) continue;

      if (out_count == max_ep_devices)
        return api_->CreateStatus(
          ORT_FAIL, "GetSupportedDevices: output buffer too small"
        );

      OrtEpDevice* ep_dev = nullptr;

      if (auto st = epapi->CreateEpDevice(self, hw, nullptr, nullptr, &ep_dev))
        return st;

      ep_devices[out_count++] = ep_dev;
    }

    *num_ep_devices = out_count;
    return nullptr;
  },
  /* .CreateEp = */
  [](
    OrtEpFactory*, const OrtHardwareDevice* const*,
    const OrtKeyValuePairs* const*, size_t,
    const OrtSessionOptions* session_options, const OrtLogger*, OrtEp** ep
  ) noexcept -> OrtStatus* {
    *ep = new Ep(*session_options);
    return nullptr;
  },
  /* .ReleaseEp = */
  [](OrtEpFactory* this_ptr, struct OrtEp* ep) noexcept {
    delete static_cast<Ep*>(ep);
  },
  /* .GetVendorId = */
  [](const OrtEpFactory*) noexcept -> uint32_t {
    return 0x1002;  // AMD
  },
  /* .GetVersion = */
  [](const OrtEpFactory*) noexcept -> const char* { return "1.6.0"; },
  /* .ValidateCompiledModelCompatibilityInfo = */ nullptr,
  /* .CreateAllocator = */ nullptr,
  /* .ReleaseAllocator = */
  [](OrtEpFactory*, OrtAllocator* allocator) noexcept {
    delete static_cast<Ep::Allocator*>(allocator);
  },
  /* .CreateDataTransfer = */
  [](
    OrtEpFactory*, OrtDataTransferImpl** data_transfer
  ) noexcept -> OrtStatus* { return nullptr; },
  /* .IsStreamAware = */
  [](const OrtEpFactory*) noexcept -> bool { return false; },
  /* .CreateSyncStreamForDevice = */ nullptr,
};

}  // namespace ryzenai

namespace ryzenai::onnx_utils {
extern const char* ExecutionProvider;
}  // namespace ryzenai::onnx_utils

extern "C" {
RYZENAI_EP_EXPORT_API const onnxruntime::Provider* ORT_API_CALL
GetProvider(void) {
  // this method is called only in EP mode,
  // so it's the right place to switch EP name
  ryzenai::onnx_utils::ExecutionProvider = ONNX_UTILS_RYZENAI_EP_NAME;
  return &ryzenai::provider_;
}

RYZENAI_EP_EXPORT_API OrtStatus* ORT_API_CALL CreateEpFactories(
  _In_ const char* registered_name, _In_ const OrtApiBase* ort_api_base,
  _In_ const OrtLogger* ort_logger, _Inout_ OrtEpFactory** factories,
  _In_ size_t max_factories, _Out_ size_t* num_factories
) {
  ryzenai::api_ = ort_api_base->GetApi(ORT_API_VERSION);
  *factories = &ryzenai::factory_;
  *num_factories = 1;
  return nullptr;
}

RYZENAI_EP_EXPORT_API OrtStatus* ORT_API_CALL
ReleaseEpFactory(OrtEpFactory**, size_t) {
  return nullptr;
}

RYZENAI_EP_EXPORT_API void RyzenAI_SetSessionOptions(
  OrtSessionOptions* options
) {
  ryzenai::api_->DisableMemPattern(options);
  ryzenai::api_->DisableCpuMemArena(options);

  ryzenai::api_->AddSessionConfigEntry(
    options, "session.use_device_allocator_for_initializers", "1"
  );
  ryzenai::api_->AddSessionConfigEntry(
    options, "session.inter_op.allow_spinning", "0"
  );
  ryzenai::api_->AddSessionConfigEntry(
    options, "session.intra_op.allow_spinning", "0"
  );
  ryzenai::api_->AddSessionConfigEntry(options, "custom_allocator", "RMM");
}

RYZENAI_EP_EXPORT_API void RyzenAI_Shutdown() { ryzenai::provider_.Shutdown(); }

RYZENAI_EP_EXPORT_API bool
RyzenAI_QueryCurrentExecutionProviderPerformanceCounters(
  const char* const** names, uint32_t* count, uint64_t* values
) {
  if (const auto ep = ryzenai::current_ep_.load(std::memory_order_relaxed)) {
    ep->QueryPerformanceCounters(names, count, values);
    return true;
  }

  return false;
}
}
