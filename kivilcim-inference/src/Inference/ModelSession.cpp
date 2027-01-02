#include "Inference/ModelSession.h"

#include "Platform/Locale.h"

#include <iostream>

using Kcore::tr;

#ifdef KIVILCIM_YAPAY_ZEKA

#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>

#include <atomic>
#include <mutex>

namespace Kinfer {

namespace {

std::filesystem::path runtimeFile() {
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    buffer.resize(length);
    return std::filesystem::path(buffer).parent_path() / L"onnxruntime.dll";
}

// DLL ilk kullanımda ve tam yoluyla yüklenir: Windows'un System32'deki eski sürümü karışmaz.
const OrtApi* runtimeApi(std::string& error) {
    static std::mutex mutex;
    static const OrtApi* api = nullptr;
    std::lock_guard lock(mutex);
    if (api != nullptr) return api;
    const HMODULE module = LoadLibraryExW(runtimeFile().c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    using GetBase = const OrtApiBase*(ORT_API_CALL*)();
    const auto base = module != nullptr ? reinterpret_cast<GetBase>(GetProcAddress(module, "OrtGetApiBase")) : nullptr;
    api = base != nullptr ? base()->GetApi(ORT_API_VERSION) : nullptr;
    if (api == nullptr) {
        error = tr("Yapay zekâ çalıştırıcısı yüklenemedi (onnxruntime.dll).");
        return nullptr;
    }
    Ort::InitApi(api);
    return api;
}

// En çok kendi belleği olan kart (dizüstünde harici kart). Yoksa -1.
int strongestAdapter() {
    if (const wchar_t* processor = _wgetenv(L"KIVILCIM_YZ_ISLEMCI"); processor != nullptr && *processor == L'1') return -1;   // sınama
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return -1;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    int best = -1;
    SIZE_T memory = 0;
    for (UINT i = 0; factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 description{};
        if (FAILED(adapter->GetDesc1(&description)) || (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;
        if (best >= 0 && description.DedicatedVideoMemory <= memory) continue;
        best = static_cast<int>(i);
        memory = description.DedicatedVideoMemory;
    }
    return best;
}

Ort::Env& environment() {
    static Ort::Env instance(ORT_LOGGING_LEVEL_ERROR, "Sirca");
    return instance;
}

} // namespace

struct ModelSession::Impl {
    std::unique_ptr<Ort::Session> session;
    std::mutex runMutex;                    // running göstergesini korur
    Ort::RunOptions* running = nullptr;
    std::atomic<bool> stopped{false};
    bool processor = false;
};

ModelSession::ModelSession() : impl(std::make_unique<Impl>()) {}
ModelSession::~ModelSession() = default;

bool ModelSession::available() {
    static const bool found = [] {
        std::error_code error;
        return std::filesystem::exists(runtimeFile(), error);
    }();
    return found;
}

bool ModelSession::load(const std::filesystem::path& file, bool onProcessor, std::string& error) {
    const OrtApi* api = runtimeApi(error);
    if (api == nullptr) return false;
    try {
        Ort::SessionOptions options;
        const int adapter = onProcessor ? -1 : strongestAdapter();
        if (!onProcessor) {
            if (adapter < 0) {
                error = tr("Uygun ekran kartı bulunamadı.");
                return false;
            }
            options.DisableMemPattern();
            options.SetExecutionMode(ORT_SEQUENTIAL);
            // Açıkken bütün ara sonuçlar aynı anda bellekte durur (BiRefNet_lite: 11,3 GB); kapalıyken 5,2 GB, sonuç aynı.
            options.AddConfigEntry("ep.dml.disable_graph_fusion", "1");
            const OrtDmlApi* dml = nullptr;
            Ort::ThrowOnError(api->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dml)));
            Ort::ThrowOnError(dml->SessionOptionsAppendExecutionProvider_DML(options, adapter));
        }
        impl->session.reset();
        try {
            impl->session = std::make_unique<Ort::Session>(environment(), file.c_str(), options);
        } catch (const Ort::Exception&) {
            if (!onProcessor) throw;
            // ONNX Runtime 1.24'ün katman birleştirmesi 16 bitlik Depth Anything'i işlemcide bozuyor; birleştirmesiz açılır.
            options.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
            impl->session = std::make_unique<Ort::Session>(environment(), file.c_str(), options);
        }
        impl->processor = onProcessor;
        return true;
    } catch (const std::exception& exception) {
        std::cerr << "[YapayZeka] Model yuklenemedi: " << exception.what() << "\n";
        error = tr("Model yüklenemedi.");
        return false;
    }
}

bool ModelSession::run(const std::vector<float>& input, const std::vector<std::int64_t>& shape, std::vector<float>& output, std::string& error) {
    if (!impl->session) return false;
    try {
        Ort::AllocatorWithDefaultOptions allocator;
        const Ort::AllocatedStringPtr inputName = impl->session->GetInputNameAllocated(0, allocator);
        const Ort::AllocatedStringPtr outputName = impl->session->GetOutputNameAllocated(impl->session->GetOutputCount() - 1, allocator);
        const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        const bool half = impl->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        std::vector<Ort::Float16_t> halves;
        Ort::Value tensor{nullptr};
        if (half) {
            halves.reserve(input.size());
            for (const float value : input) halves.emplace_back(value);
            tensor = Ort::Value::CreateTensor(memory, halves.data(), halves.size(), shape.data(), shape.size());
        } else {
            tensor = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input.data()), input.size(), shape.data(), shape.size());
        }

        Ort::RunOptions options;
        {
            std::lock_guard lock(impl->runMutex);
            if (impl->stopped) return false;
            impl->running = &options;
        }
        struct Finished {
            Impl& impl;
            ~Finished() {
                std::lock_guard lock(impl.runMutex);
                impl.running = nullptr;
            }
        } finished{*impl};
        const char* inputNames[] = {inputName.get()};
        const char* outputNames[] = {outputName.get()};
        const std::vector<Ort::Value> results = impl->session->Run(options, inputNames, &tensor, 1, outputNames, 1);

        const auto info = results[0].GetTensorTypeAndShapeInfo();
        output.resize(info.GetElementCount());
        if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const auto* values = results[0].GetTensorData<Ort::Float16_t>();
            for (std::size_t i = 0; i < output.size(); ++i) output[i] = values[i].ToFloat();
        } else {
            const auto* values = results[0].GetTensorData<float>();
            output.assign(values, values + output.size());
        }
        return !impl->stopped;
    } catch (const std::exception& exception) {
        if (!impl->stopped) {
            std::cerr << "[YapayZeka] Model calismadi: " << exception.what() << "\n";
            error = tr("Model çalıştırılamadı. Ekran kartı belleği yetmemiş olabilir.");
        }
        return false;
    }
}

void ModelSession::stop() {
    std::lock_guard lock(impl->runMutex);
    impl->stopped = true;
    if (impl->running != nullptr) impl->running->SetTerminate();
}

bool ModelSession::usesProcessor() const { return impl->processor; }

} // namespace Kinfer

#else

namespace Kinfer {

struct ModelSession::Impl {};
ModelSession::ModelSession() = default;
ModelSession::~ModelSession() = default;
bool ModelSession::available() { return false; }
bool ModelSession::load(const std::filesystem::path&, bool, std::string& error) {
    error = tr("Yapay zekâ çalıştırıcısı bu derlemede yok.");
    return false;
}
bool ModelSession::run(const std::vector<float>&, const std::vector<std::int64_t>&, std::vector<float>&, std::string&) { return false; }
void ModelSession::stop() {}
bool ModelSession::usesProcessor() const { return false; }

} // namespace Kinfer

#endif
