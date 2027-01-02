#include "KernelProgram.h"

#include "Cuda/GpuMemory.h"
#include "EngineFactory/EngineFactory.cuh"
#include "Plugin/PluginRegistry.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

namespace Krender {

namespace {

constexpr unsigned BLOCK = 16;
constexpr const char* HEADER_NAME = "kivilcim_eklenti.cuh";

constexpr const char* HEADER_SOURCE = R"CUDA(#pragma once
// Sırça çekirdek eklentisi sözleşmesi (motor API 1).
// AYAR çekirdeği: extern "C" __global__ void <GIRIS>(KvImage image, KvParams params)

struct KvImage {
    float* data;           // yazılacak görüntü: float RGB, satır 0 alt kenar, 0-1 (sınırlanmamış)
    const float* source;   // çekirdek başlamadan önceki kopya: komşu pikselleri buradan okuyun
    int width;
    int height;
    int channels;          // 3
};

struct KvParams {
    float values[32];      // manifestteki parametre sırasıyla (eğri, renk ve LUT'un sayısı 0'dır)
    int count;
    int offsets[32];       // eğri / renk / LUT tablosunun yeri; -1: etkisiz (doğrudan kullanmayın)
    const float* tables;
};

// Bu iş parçacığının pikseli; görüntü dışındaysa false.
__device__ inline bool kvPixel(const KvImage& image, int& x, int& y) {
    x = blockIdx.x * blockDim.x + threadIdx.x;
    y = blockIdx.y * blockDim.y + threadIdx.y;
    return x < image.width && y < image.height;
}

// Kaynaktan okur (kenarda sınırlanır).
__device__ inline float3 kvLoad(const KvImage& image, int x, int y) {
    x = min(max(x, 0), image.width - 1);
    y = min(max(y, 0), image.height - 1);
    const float* p = image.source + (static_cast<long long>(y) * image.width + x) * image.channels;
    return make_float3(p[0], p[1], p[2]);
}

__device__ inline void kvStore(const KvImage& image, int x, int y, float3 color) {
    float* p = image.data + (static_cast<long long>(y) * image.width + x) * image.channels;
    p[0] = color.x;
    p[1] = color.y;
    p[2] = color.z;
}

__device__ inline float kvLuma(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

// Konumdan türetilen sözde rastgele sayı (0-1); tohumla değişir.
__device__ inline float kvHash(int x, int y, unsigned seed) {
    unsigned h = static_cast<unsigned>(x) * 374761393u + static_cast<unsigned>(y) * 668265263u + seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (h & 0x00FFFFFFu) / 16777216.0f;
}

// ---- Eğri, renk ve LUT parametreleri ----
// index: parametrenin manifestteki sırası (0'dan başlar).

// Parametre etkisiz değil mi (eğri düz değil, LUT seçili ve okunabildi).
__device__ inline bool kvHas(const KvParams& params, int index) { return params.offsets[index] >= 0; }

// EGRI: x (0-1) için eğrinin değeri. Etkisiz eğri: "ton" türünde x, diğerlerinde 0.5 beklenir; bu yüzden
// fallback verilir. Uçların dışı sınırlanır.
__device__ inline float kvCurve(const KvParams& params, int index, float x, float fallback) {
    if (params.offsets[index] < 0) return fallback;
    const float* table = params.tables + params.offsets[index];
    const float position = fminf(fmaxf(x, 0.0f), 1.0f) * 1023.0f;
    const int low = min(static_cast<int>(position), 1022);
    const float amount = position - low;
    return table[low] + (table[low + 1] - table[low]) * amount;
}
__device__ inline float kvCurve(const KvParams& params, int index, float x) { return kvCurve(params, index, x, x); }

// RENK: 0-1 RGB.
__device__ inline float3 kvColor(const KvParams& params, int index) {
    if (params.offsets[index] < 0) return make_float3(0.0f, 0.0f, 0.0f);
    const float* color = params.tables + params.offsets[index];
    return make_float3(color[0], color[1], color[2]);
}

// LUT: rengin tablodaki karşılığı (dört yüzlü ara değer: gri eksen gri kalır). LUT yoksa renk aynen döner.
__device__ inline float3 kvLut(const KvParams& params, int index, float3 c) {
    if (params.offsets[index] < 0) return c;
    const float* head = params.tables + params.offsets[index];
    const int size = static_cast<int>(head[0]);
    const float* cube = head + 7;
    const float in[3] = {c.x, c.y, c.z};
    int cell[3];
    float f[3];
    for (int i = 0; i < 3; ++i) {
        const float t = fminf(fmaxf((in[i] - head[1 + i]) / (head[4 + i] - head[1 + i]), 0.0f), 1.0f) * (size - 1);
        cell[i] = min(static_cast<int>(t), size - 2);
        f[i] = t - cell[i];
    }
    const int step[3] = {3, 3 * size, 3 * size * size};
    const float* corner = cube + cell[0] * step[0] + cell[1] * step[1] + cell[2] * step[2];
    // Kesirler büyükten küçüğe: köşeden köşeye bu sırayla yürünür.
    int a = 0, b = 1, d = 2;
    if (f[a] < f[b]) { const int s = a; a = b; b = s; }
    if (f[b] < f[d]) { const int s = b; b = d; d = s; }
    if (f[a] < f[b]) { const int s = a; a = b; b = s; }
    const float* p1 = corner + step[a];
    const float* p2 = p1 + step[b];
    const float* p3 = p2 + step[d];
    const float w0 = 1.0f - f[a], w1 = f[a] - f[b], w2 = f[b] - f[d], w3 = f[d];
    return make_float3(corner[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3,
                       corner[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3,
                       corner[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3);
}

// ---- Sayfa geçişi (GECIS) ----
// Çekirdek: extern "C" __global__ void <GIRIS>(KvTransition t, KvParams params)
// Koordinatlar normalize: u soldan sağa, v aşağıdan yukarı (0-1). progress 0 iken eski sayfa,
// 1 iken yeni sayfa aynen görünmelidir.
struct KvTransition {
    cudaTextureObject_t from;
    cudaTextureObject_t to;
    cudaSurfaceObject_t out;
    int width;
    int height;
    float fromFrame[4];    // sayfanın karedeki yeri ve dokudaki bölgesi (kvFrom / kvTo kullanır)
    float fromSource[4];
    float toFrame[4];
    float toSource[4];
    float progress;        // 0-1, doğrusal
    float seconds;         // geçişin başından beri
    int direction;         // 0 sol, 1 sağ, 2 yukarı, 3 aşağı
};

__device__ inline bool kvPixel(const KvTransition& t, int& x, int& y, float& u, float& v) {
    x = blockIdx.x * blockDim.x + threadIdx.x;
    y = blockIdx.y * blockDim.y + threadIdx.y;
    u = (x + 0.5f) / t.width;
    v = (y + 0.5f) / t.height;
    return x < t.width && y < t.height;
}

__device__ inline float3 kvSampleFit(cudaTextureObject_t texture, const float* frame, const float* source, float u, float v) {
    const float s = (u - frame[0]) / (frame[2] - frame[0]);
    const float r = (v - frame[1]) / (frame[3] - frame[1]);
    if (s < 0.0f || s > 1.0f || r < 0.0f || r > 1.0f) return make_float3(0.0f, 0.0f, 0.0f);
    const float4 c = tex2D<float4>(texture, source[0] + (source[2] - source[0]) * s, source[1] + (source[3] - source[1]) * r);
    return make_float3(c.x, c.y, c.z);
}

// Eski / yeni sayfanın rengi; sayfa kareye sığdırılmıştır, dışı siyahtır.
__device__ inline float3 kvFrom(const KvTransition& t, float u, float v) { return kvSampleFit(t.from, t.fromFrame, t.fromSource, u, v); }
__device__ inline float3 kvTo(const KvTransition& t, float u, float v) { return kvSampleFit(t.to, t.toFrame, t.toSource, u, v); }

__device__ inline void kvStore(const KvTransition& t, int x, int y, float3 c) {
    surf2Dwrite(make_float4(c.x, c.y, c.z, 1.0f), t.out, x * static_cast<int>(sizeof(float4)), y);
}

// Hareket yönü birim vektörü (v yukarı).
__device__ inline float2 kvDirection(const KvTransition& t) {
    return make_float2(t.direction == 0 ? -1.0f : t.direction == 1 ? 1.0f : 0.0f,
                       t.direction == 2 ? 1.0f : t.direction == 3 ? -1.0f : 0.0f);
}

__device__ inline float kvClamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }
__device__ inline float kvSmooth(float a, float b, float x) {
    const float s = kvClamp01((x - a) / (b - a));
    return s * s * (3.0f - 2.0f * s);
}
__device__ inline float3 kvMix(float3 a, float3 b, float s) {
    return make_float3(a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * s, a.z + (b.z - a.z) * s);
}
)CUDA";

// Sunucu tarafındaki eş yapılar (cihazdaki düzenle birebir).
struct KvImageHost {
    float* data;
    const float* source;
    int width;
    int height;
    int channels;
};

static_assert(MAX_ADJUSTMENT_PARAMETERS == 32 && ToneCurve::SAMPLES == 1024, "HEADER_SOURCE ile aynı olmalı");

// "#rrggbb" ya da "rrggbb".
bool parseColor(const std::string& text, float* rgb) {
    const std::size_t start = !text.empty() && text.front() == '#' ? 1 : 0;
    if (text.size() != start + 6) return false;
    unsigned value = 0;
    const auto result = std::from_chars(text.data() + start, text.data() + text.size(), value, 16);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size()) return false;
    rgb[0] = static_cast<float>((value >> 16) & 0xFF) / 255.0f;
    rgb[1] = static_cast<float>((value >> 8) & 0xFF) / 255.0f;
    rgb[2] = static_cast<float>(value & 0xFF) / 255.0f;
    return true;
}

std::string utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

bool compile(const std::string& source, const std::string& name, const std::string& architecture, bool cubin,
             std::vector<char>& binary, std::string& log) {
    const char* headers[] = {HEADER_SOURCE};
    const char* headerNames[] = {HEADER_NAME};
    nvrtcProgram program = nullptr;
    if (nvrtcCreateProgram(&program, source.c_str(), name.c_str(), 1, headers, headerNames) != NVRTC_SUCCESS) {
        log = "NVRTC programı oluşturulamadı";
        return false;
    }
    const std::string archOption = "--gpu-architecture=" + architecture;
    const std::string includeOption = "--pre-include=" + std::string(HEADER_NAME);
    const char* options[] = {"--std=c++17", archOption.c_str(), includeOption.c_str()};
    const nvrtcResult status = nvrtcCompileProgram(program, 3, options);

    std::size_t logSize = 0;
    nvrtcGetProgramLogSize(program, &logSize);
    log.assign(logSize, '\0');
    if (logSize > 0) nvrtcGetProgramLog(program, log.data());
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n')) log.pop_back();

    bool ok = status == NVRTC_SUCCESS;
    if (ok) {
        std::size_t size = 0;
        ok = (cubin ? nvrtcGetCUBINSize(program, &size) : nvrtcGetPTXSize(program, &size)) == NVRTC_SUCCESS;
        binary.resize(size);
        if (ok) ok = (cubin ? nvrtcGetCUBIN(program, binary.data()) : nvrtcGetPTX(program, binary.data())) == NVRTC_SUCCESS;
    } else if (log.empty()) {
        log = nvrtcGetErrorString(status);
    }
    nvrtcDestroyProgram(&program);
    return ok;
}

// Cihazın mimarisine CUBIN; NVRTC o mimariyi tanımıyorsa en yeni desteklenen mimariye PTX.
bool compileForDevice(const std::string& source, const std::string& name, int device, std::vector<char>& binary, std::string& log) {
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        log = "CUDA aygıtı okunamadı";
        return false;
    }
    int count = 0;
    nvrtcGetNumSupportedArchs(&count);
    std::vector<int> architectures(static_cast<std::size_t>(std::max(count, 0)));
    if (count > 0) nvrtcGetSupportedArchs(architectures.data());
    const int wanted = major * 10 + minor;
    bool supported = false;
    int newest = 0;
    for (const int architecture : architectures) {
        supported = supported || architecture == wanted;
        if (architecture <= wanted) newest = std::max(newest, architecture);
    }
    if (supported) return compile(source, name, "sm_" + std::to_string(wanted), true, binary, log);
    if (newest > 0) return compile(source, name, "compute_" + std::to_string(newest), false, binary, log);
    log = "bu GPU'nun mimarisi (sm_" + std::to_string(wanted) + ") NVRTC tarafından desteklenmiyor";
    return false;
}

std::string driverError(CUresult result) {
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    return name != nullptr ? name : "bilinmeyen CUDA hatası";
}

// NVRTC günlüğünün ilk satırları (eklenti listesinde gösterilecek kısa ileti).
std::string firstLines(const std::string& text, int lines) {
    std::size_t from = 0;
    for (int i = 0; i < lines; ++i) {
        const std::size_t position = text.find('\n', from);
        if (position == std::string::npos) return text;
        from = position + 1;
    }
    return text.substr(0, from - 1);
}

} // namespace

const char* KernelProgram::headerSource() {
    return HEADER_SOURCE;
}

KernelProgram::KernelProgram(std::string pluginId, std::string adjustmentId, std::filesystem::path source, std::string entry)
    : pluginId(std::move(pluginId)), adjustmentId(std::move(adjustmentId)), source(std::move(source)), entry(std::move(entry)) {}

KernelProgram::KernelProgram(std::string name, std::vector<char> binary, std::string entry)
    : adjustmentId(std::move(name)), entry(std::move(entry)), compiled(std::move(binary)) {}

bool KernelProgram::compileSource(const std::string& source, const std::string& name, int device, std::vector<char>& binary, std::string& log) {
    return compileForDevice(source, name, device, binary, log);
}

void KernelProgram::fail(const std::string& message) {
    error = message;
    if (!pluginId.empty()) Kplugin::PluginRegistry::markFailed(pluginId, message);
}

KernelProgram::~KernelProgram() {
    // Program kapanırken CUDA bağlamı gitmiş olabilir; hatalar yok sayılır.
    Kcore::GpuMemory::release(scratch, scratchCount * sizeof(float), scratchOnHost);
    if (tables != nullptr) cudaFree(tables);
    if (module != nullptr) cuModuleUnload(static_cast<CUmodule>(module));
}

bool KernelProgram::ensureLoaded() {
    if (attempted) return ready;
    attempted = true;
    if (!compiled.empty()) {
        const bool loaded = loadBinary(compiled);
        compiled = {};
        return loaded;
    }

    std::ifstream file(source, std::ios::binary);
    if (!file) {
        fail("çekirdek kaynağı okunamadı: " + utf8(source.filename()));
        return false;
    }
    std::ostringstream text;
    text << file.rdbuf();

    const auto start = std::chrono::steady_clock::now();
    std::vector<char> binary;
    std::string log;
    int device = 0;
    cudaGetDevice(&device);
    if (!compileForDevice(text.str(), utf8(source.filename()), device, binary, log)) {
        std::cerr << "[Eklenti] " << adjustmentId << " derlenemedi:\n" << log << "\n";
        fail("çekirdek derlenemedi: " + firstLines(log, 3));
        return false;
    }

    if (!loadBinary(binary)) return false;
    const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[Eklenti] " << adjustmentId << " derlendi (" << static_cast<int>(milliseconds) << " ms)\n";
    return true;
}

bool KernelProgram::loadBinary(const std::vector<char>& binary) {
    // Çalışma zamanı API'si birincil bağlamı bu iş parçacığında etkinleştirir; sürücü API'si onu kullanır.
    cudaFree(nullptr);
    CUresult result = cuInit(0);
    CUmodule loadedModule = nullptr;
    if (result == CUDA_SUCCESS) result = cuModuleLoadData(&loadedModule, binary.data());
    if (result != CUDA_SUCCESS) {
        fail("çekirdek yüklenemedi: " + driverError(result));
        return false;
    }
    CUfunction loadedFunction = nullptr;
    result = cuModuleGetFunction(&loadedFunction, loadedModule, entry.c_str());
    if (result != CUDA_SUCCESS) {
        cuModuleUnload(loadedModule);
        fail("GIRIS çekirdeği bulunamadı: " + entry +
                                                      " (extern \"C\" __global__ olmalı)");
        return false;
    }
    module = loadedModule;
    function = loadedFunction;
    ready = true;
    return true;
}

// Metin parametrelerinin tabloları: yalnızca metin (ya da LUT dosyası) değişince yeniden yüklenir.
bool KernelProgram::updateTables(const AdjustmentValues& values, const std::vector<ParameterDefinition>& parameters) {
    std::string key;
    std::vector<std::shared_ptr<const CubeLut>> luts;
    bool any = false;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (!parameters[i].isText()) continue;
        any = true;
        const std::string& text = values.text(i);
        key += text;
        key += '\n';
        if (parameters[i].type == ParameterType::LUT) {
            std::string ignored;   // okunamayan LUT etkisiz geçer; arayüz nedenini gösterir
            luts.push_back(text.empty() ? nullptr : LutLibrary::load(text, ignored));
        }
    }
    if (!any) {
        tableOffsets.fill(-1);
        return true;
    }
    if (tables != nullptr && key == tableKey && luts == tableLuts) return true;

    tableOffsets.fill(-1);
    std::vector<float> data;
    std::size_t lutIndex = 0;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const ParameterDefinition& parameter = parameters[i];
        const std::string& text = values.text(i);
        const int offset = static_cast<int>(data.size());
        std::string ignored;
        if (parameter.type == ParameterType::CURVE) {
            ToneCurve curve;
            if (text.empty() || !ToneCurve::parse(text, parameter.curve, curve, ignored) || curve.isNeutral()) continue;
            const std::vector<float> samples = curve.table();
            data.insert(data.end(), samples.begin(), samples.end());
            tableOffsets[i] = offset;
        } else if (parameter.type == ParameterType::COLOR) {
            float rgb[3];
            if (!parseColor(text, rgb) && !parseColor(parameter.neutralText, rgb)) continue;
            data.insert(data.end(), rgb, rgb + 3);
            tableOffsets[i] = offset;
        } else if (parameter.type == ParameterType::LUT) {
            const std::shared_ptr<const CubeLut>& lut = luts[lutIndex++];
            if (!lut) continue;
            data.push_back(static_cast<float>(lut->size));
            data.insert(data.end(), lut->domainMin, lut->domainMin + 3);
            data.insert(data.end(), lut->domainMax, lut->domainMax + 3);
            data.insert(data.end(), lut->values.begin(), lut->values.end());
            tableOffsets[i] = offset;
        }
    }
    tableKey.clear();
    tableLuts.clear();
    if (tableCount < std::max<std::size_t>(data.size(), 1)) {
        if (tables != nullptr) cudaFree(tables);
        tables = nullptr;
        tableCount = 0;
        const std::size_t wanted = std::max<std::size_t>(data.size(), 1);
        if (cudaMalloc(&tables, wanted * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            tables = nullptr;
            std::cerr << "[Eklenti] " << adjustmentId << ": parametre tablosu ayrılamadı\n";
            return false;
        }
        tableCount = wanted;
    }
    if (!data.empty() && cudaMemcpy(tables, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    tableKey = std::move(key);
    tableLuts = std::move(luts);
    return true;
}

void KernelProgram::run(EngineFactory& engine, const AdjustmentValues& values, const std::vector<ParameterDefinition>& parameters) {
    std::lock_guard lock(mutex);
    if (!ensureLoaded() || !updateTables(values, parameters)) return;

    const int width = engine.getWidth();
    const int height = engine.getHeight();
    const int channels = engine.getChannels();
    if (width <= 0 || height <= 0 || channels < 3) return;

    const std::size_t count = static_cast<std::size_t>(width) * height * channels;
    if (scratchCount < count) {
        Kcore::GpuMemory::release(scratch, scratchCount * sizeof(float), scratchOnHost);
        scratch = nullptr;
        scratchCount = 0;
        try {
            const Kcore::GpuMemory::Block block = Kcore::GpuMemory::allocate(count * sizeof(float));
            scratch = static_cast<float*>(block.pointer);
            scratchOnHost = block.onHost;
        } catch (const std::exception&) {
            std::cerr << "[Eklenti] " << adjustmentId << ": ara tampon ayrılamadı\n";
            return;
        }
        scratchCount = count;
    }
    float* data = engine.getDeviceData();
    cudaMemcpy(scratch, data, count * sizeof(float), cudaMemcpyDefault);   // biri RAM'de olabilir

    KvImageHost image{data, scratch, width, height, channels};
    KvParamsHost params{};
    std::copy(values.numbers.begin(), values.numbers.end(), params.values);
    params.count = static_cast<int>(parameters.size());
    std::copy(tableOffsets.begin(), tableOffsets.end(), params.offsets);
    params.tables = tables;
    void* arguments[] = {&image, &params};
    launchLocked(width, height, arguments);
}

bool KernelProgram::prepare() {
    std::lock_guard lock(mutex);
    return ensureLoaded();
}

bool KernelProgram::launch(int width, int height, void** arguments) {
    std::lock_guard lock(mutex);
    return ensureLoaded() && launchLocked(width, height, arguments);
}

bool KernelProgram::launchLocked(int width, int height, void** arguments) {
    const CUresult result = cuLaunchKernel(static_cast<CUfunction>(function), (width + BLOCK - 1) / BLOCK,
                                           (height + BLOCK - 1) / BLOCK, 1, BLOCK, BLOCK, 1, 0, nullptr, arguments, nullptr);
    if (result != CUDA_SUCCESS) {
        ready = false;
        fail("çekirdek çalıştırılamadı: " + driverError(result));
        return false;
    }
    return true;
}

} // namespace Krender
