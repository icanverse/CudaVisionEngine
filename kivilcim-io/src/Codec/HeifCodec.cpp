#include "Codec/HeifCodec.h"

#include "Platform/Locale.h"

#include <algorithm>
#include <bit>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#endif

namespace Kio {

namespace {

// Dosya başındaki "ftyp" kutusunda bu marka var mı.
bool hasBrand(const std::vector<unsigned char>& bytes, std::initializer_list<const char*> brands) {
    if (bytes.size() < 16 || std::memcmp(&bytes[4], "ftyp", 4) != 0) return false;
    const std::size_t size = (static_cast<std::size_t>(bytes[0]) << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
    const std::size_t end = std::min(size, bytes.size());
    for (std::size_t at = 8; at + 4 <= end; at += at == 8 ? 8 : 4) {       // 12-15: sürüm numarası
        for (const char* brand : brands) {
            if (std::memcmp(&bytes[at], brand, 4) == 0) return true;
        }
    }
    return false;
}

} // namespace

bool HeifCodec::isAvif(const std::vector<unsigned char>& bytes) { return hasBrand(bytes, {"avif", "avis"}); }

bool HeifCodec::isHeif(const std::vector<unsigned char>& bytes) {
    return isAvif(bytes) || hasBrand(bytes, {"heic", "heix", "heim", "heis", "hevc", "hevx", "mif1", "msf1"});
}

#ifdef _WIN32

namespace {

using Microsoft::WRL::ComPtr;

struct ComScope {
    HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);     // arayüz iş parçacığında başka kiple açık olabilir
    ~ComScope() { if (SUCCEEDED(result)) CoUninitialize(); }
};

int bitsPerChannel(IWICImagingFactory* factory, const WICPixelFormatGUID& format) {
    ComPtr<IWICComponentInfo> info;
    ComPtr<IWICPixelFormatInfo> pixel;
    BYTE mask[32] = {};
    UINT size = 0;
    if (FAILED(factory->CreateComponentInfo(format, &info)) || FAILED(info.As(&pixel)) || FAILED(pixel->GetChannelMask(0, sizeof(mask), mask, &size))) return 8;
    int bits = 0;       // 32 bitlik BGR'de bir bayt boştur: kanalın kendi bitleri sayılır
    for (UINT i = 0; i < std::min<UINT>(size, sizeof(mask)); ++i) bits += std::popcount(mask[i]);
    return bits;
}

// Saydamlık HEIF'te ayrı bir görüntüdür; varsa 8 bit gri olarak okunur.
std::vector<unsigned char> alphaOf(IWICImagingFactory* factory, IWICBitmapFrameDecode* frame, UINT width, UINT height) {
    ComPtr<IWICBitmapFrameChainReader> chain;
    ComPtr<IWICBitmapFrameDecode> alpha;
    ComPtr<IWICBitmapScaler> scaler;
    ComPtr<IWICFormatConverter> converter;
    UINT count = 0;
    if (FAILED(frame->QueryInterface(IID_PPV_ARGS(&chain))) || FAILED(chain->GetChainedFrameCount(WICBitmapChainType_AlphaMap, &count)) || count == 0 ||
        FAILED(chain->GetChainedFrame(WICBitmapChainType_AlphaMap, 0, &alpha)) || FAILED(factory->CreateBitmapScaler(&scaler)) ||
        FAILED(scaler->Initialize(alpha.Get(), width, height, WICBitmapInterpolationModeLinear)) || FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(scaler.Get(), GUID_WICPixelFormat8bppGray, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) return {};
    std::vector<unsigned char> result(static_cast<std::size_t>(width) * height);
    if (FAILED(converter->CopyPixels(nullptr, width, static_cast<UINT>(result.size()), result.data()))) return {};
    return result;
}

std::vector<unsigned char> profileOf(IWICImagingFactory* factory, IWICBitmapFrameDecode* frame) {
    UINT count = 0;
    if (FAILED(frame->GetColorContexts(0, nullptr, &count)) || count == 0) return {};
    std::vector<ComPtr<IWICColorContext>> contexts(count);
    std::vector<IWICColorContext*> raw(count);
    for (UINT i = 0; i < count; ++i) {
        if (FAILED(factory->CreateColorContext(&contexts[i]))) return {};
        raw[i] = contexts[i].Get();
    }
    if (FAILED(frame->GetColorContexts(count, raw.data(), &count))) return {};
    for (UINT i = 0; i < count; ++i) {
        WICColorContextType type = WICColorContextUninitialized;
        UINT size = 0;
        if (FAILED(raw[i]->GetType(&type)) || type != WICColorContextProfile || FAILED(raw[i]->GetProfileBytes(0, nullptr, &size)) || size == 0) continue;
        std::vector<unsigned char> profile(size);
        if (SUCCEEDED(raw[i]->GetProfileBytes(size, profile.data(), &size))) return profile;
    }
    return {};
}

} // namespace

bool HeifCodec::decode(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error, bool* codecMissing) {
    const ComScope com;
    const bool avif = isAvif(bytes);
    if (codecMissing != nullptr) *codecMissing = false;
    const auto missing = [&] {
        if (codecMissing != nullptr) *codecMissing = true;
        error = avif ? Kcore::tr("AVIF açmak için Microsoft Store'dan ücretsiz \"AV1 Video Extension\" eklentisini kurun.")
                     : Kcore::tr("HEIC açmak için Microsoft Store'dan \"HEIF Image Extensions\" ve \"HEVC Video Extensions\" eklentilerini kurun.");
        return false;
    };
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICStream> stream;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) || FAILED(factory->CreateStream(&stream)) ||
        FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()), static_cast<DWORD>(bytes.size())))) {
        error = "Windows görüntü bileşeni açılamadı";
        return false;
    }
    ComPtr<IWICBitmapDecoder> decoder;
    HRESULT status = factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (status == WINCODEC_ERR_COMPONENTNOTFOUND || status == WINCODEC_ERR_COMPONENTINITIALIZEFAILURE) return missing();
    ComPtr<IWICBitmapFrameDecode> frame;
    if (SUCCEEDED(status)) status = decoder->GetFrame(0, &frame);
    UINT width = 0, height = 0;
    WICPixelFormatGUID format{};
    if (SUCCEEDED(status)) status = frame->GetSize(&width, &height);
    if (SUCCEEDED(status)) status = frame->GetPixelFormat(&format);
    if (FAILED(status) || width == 0 || height == 0 || width > 65535 || height > 65535) {
        if (status == WINCODEC_ERR_COMPONENTNOTFOUND || status == static_cast<HRESULT>(0xC00D5212)) return missing();   // MF_E_TOPO_CODEC_NOT_FOUND
        error = "bozuk HEIC / AVIF";
        return false;
    }

    const bool deep = bitsPerChannel(factory.Get(), format) > 8;
    ComPtr<IWICFormatConverter> converter;
    status = factory->CreateFormatConverter(&converter);
    if (SUCCEEDED(status)) {
        status = converter->Initialize(frame.Get(), deep ? GUID_WICPixelFormat64bppRGBA : GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0,
                                       WICBitmapPaletteTypeCustom);
    }
    const std::size_t samples = static_cast<std::size_t>(width) * height * 4;
    if (SUCCEEDED(status)) {
        image.samples8.clear();
        image.samples16.clear();
        const UINT stride = width * (deep ? 8 : 4);
        constexpr UINT ROWS = 1024;     // kopyanın boyutu 4 GB'ı aşmasın
        if (deep) image.samples16.resize(samples);
        else image.samples8.resize(samples);
        auto* out = deep ? reinterpret_cast<BYTE*>(image.samples16.data()) : image.samples8.data();
        for (UINT y = 0; y < height && SUCCEEDED(status); y += ROWS) {
            const UINT rows = std::min(ROWS, height - y);
            const WICRect part{0, static_cast<INT>(y), static_cast<INT>(width), static_cast<INT>(rows)};
            status = converter->CopyPixels(&part, stride, stride * rows, out + static_cast<std::size_t>(y) * stride);
        }
    }
    if (FAILED(status)) {
        // Kabı Windows'un HEIF eklentisi açtı ama görüntünün kendisi (HEVC / AV1) çözülemedi.
        if (status == WINCODEC_ERR_COMPONENTNOTFOUND || status == static_cast<HRESULT>(0xC00D5212)) return missing();
        error = "HEIC / AVIF çözülemedi";
        return false;
    }
    if (const std::vector<unsigned char> alpha = alphaOf(factory.Get(), frame.Get(), width, height); !alpha.empty()) {
        for (std::size_t i = 0; i < alpha.size(); ++i) {
            if (deep) image.samples16[i * 4 + 3] = static_cast<std::uint16_t>(alpha[i] * 257);
            else image.samples8[i * 4 + 3] = alpha[i];
        }
    }
    image.width = static_cast<int>(width);
    image.height = static_cast<int>(height);
    image.channels = 4;
    image.bitsPerSample = deep ? 16 : 8;
    image.iccProfile = profileOf(factory.Get(), frame.Get());
    return true;
}

#else

bool HeifCodec::decode(const std::vector<unsigned char>&, RawImage&, std::string& error, bool*) {
    error = "HEIC / AVIF bu sistemde açılamıyor";
    return false;
}

#endif

} // namespace Kio
