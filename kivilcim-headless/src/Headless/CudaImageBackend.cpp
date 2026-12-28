#include "Headless/CudaImageBackend.h"

#include "Headless/MaskRaster.h"

#include "Cuda/CudaBuffer.cuh"
#include "Depth/DepthLayerDocument.h"
#include "Depth/DepthMap.h"
#include "Depth/HeuristicDepthEstimator.h"
#include "EngineFactory/EngineFactory.cuh"
#include "Export/ImageExporter.h"
#include "Import/ImageReader.h"
#include "Import/PhotoInfo.h"
#include "Kernels/BlendModes.cuh"
#include "Lighting/LightingRenderer.h"
#include "OperationWrapper.cuh"
#include "Render/AdjustmentRegistry.h"
#include "Mask/ColorSelection.h"
#include "Plugin/KvlcmText.h"
#include "Render/ColorProfile.h"
#include "Render/ColorRanges.h"
#include "Render/CubeLut.h"
#include "Render/ImageHistogram.h"
#include "Render/LensLibrary.h"
#include "Retouch/ContentFill.h"
#include "Retouch/HealBlend.h"
#include "Text/TextDetail.h"
#include "Text/TextRasterizer.h"
#include "Transform/LayerResampler.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

namespace Kheadless {

namespace {

using Kscript::CommandId;
using Kscript::ImageHandle;
using Kscript::NO_IMAGE;

constexpr int CHANNELS = 3;

std::filesystem::path fromUtf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// Biçim adı; "png16" ve "tiff16" 16 bit yazar (bitDepth), "webp-kayipsiz" kayıpsız (lossless).
Kio::ExportFormat exportFormat(std::string name, int& bitDepth, bool& lossless) {
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    bitDepth = 8;
    if (name == "png16") { bitDepth = 16; return Kio::ExportFormat::PNG; }
    if (name == "tiff16" || name == "tif16") { bitDepth = 16; return Kio::ExportFormat::TIFF; }
    if (name == "tiff" || name == "tif") return Kio::ExportFormat::TIFF;
    if (name == "jpeg" || name == "jpg") return Kio::ExportFormat::JPEG;
    lossless = name == "webp-kayipsiz" || name == "webp-lossless";
    if (name == "webp" || lossless) return Kio::ExportFormat::WEBP;
    if (name == "bmp") return Kio::ExportFormat::BMP;
    if (name == "tga") return Kio::ExportFormat::TGA;
    if (name == "pdf") return Kio::ExportFormat::PDF;
    return Kio::ExportFormat::PNG;
}

// .kdepth başlığı: magic, sürüm (uint32), çalışma genişliği ve yüksekliği (int32).
bool readDepthFileSize(const std::string& bytes, int& width, int& height) {
    if (bytes.size() < 16) return false;
    std::int32_t values[2];
    std::memcpy(values, bytes.data() + 8, sizeof(values));
    width = values[0];
    height = values[1];
    return width > 1 && height > 1 && width <= 8192 && height <= 8192;
}

// Bilineer örnekleme (tek kanal, satır düzeni korunur).
float sampleBilinear(const std::vector<float>& values, int width, int height, float u, float v) {
    const float fx = std::clamp(u * width - 0.5f, 0.0f, static_cast<float>(width - 1));
    const float fy = std::clamp(v * height - 0.5f, 0.0f, static_cast<float>(height - 1));
    const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    const int x1 = std::min(x0 + 1, width - 1), y1 = std::min(y0 + 1, height - 1);
    const float ax = fx - x0, ay = fy - y0;
    const auto at = [&](int x, int y) { return values[static_cast<std::size_t>(y) * width + x]; };
    return (at(x0, y0) * (1 - ax) + at(x1, y0) * ax) * (1 - ay) + (at(x0, y1) * (1 - ax) + at(x1, y1) * ax) * ay;
}

Klight::LightSource toLightSource(const Kscript::LightSpec& spec) {
    Klight::LightSource light;
    light.type = spec.kind == Kscript::LightSpec::Kind::PARALLEL ? Klight::LightType::DIRECTIONAL
                 : spec.kind == Kscript::LightSpec::Kind::SPOT   ? Klight::LightType::SPOT
                                                                 : Klight::LightType::POINT;
    std::copy_n(spec.color, 3, light.color);
    light.intensity = spec.intensity;
    light.x = spec.x;
    light.y = spec.y;
    light.height = spec.height;
    light.radius = spec.radius;
    light.azimuth = spec.azimuth;
    light.elevation = spec.elevation;
    light.targetX = spec.targetX;
    light.targetY = spec.targetY;
    light.coneAngle = spec.coneAngle;
    light.coneSoftness = spec.coneSoftness;
    return light;
}

Kutil::TextStyle toTextStyle(const Kscript::TextSpec& spec) {
    Kutil::TextStyle style;
    style.fontFamily = spec.font;
    style.fontSize = std::max(1, static_cast<int>(std::lround(spec.size)));
    std::copy_n(spec.color, 4, style.color);
    style.alignment = spec.alignment == 1 ? Kutil::TextAlignment::CENTER
                      : spec.alignment == 2 ? Kutil::TextAlignment::RIGHT
                                            : Kutil::TextAlignment::LEFT;
    style.isBold = spec.bold;
    style.isItalic = spec.italic;
    style.hasOutline = spec.outline;
    style.outlineWidth = spec.outlineWidth;
    std::copy_n(spec.outlineColor, 4, style.outlineColor);
    style.hasShadow = spec.shadow;
    style.shadowOffsetX = spec.shadowX;
    style.shadowOffsetY = spec.shadowY;
    style.shadowBlur = spec.shadowBlur;
    std::copy_n(spec.shadowColor, 4, style.shadowColor);
    return style;
}

} // namespace

CudaImageBackend::CudaImageBackend() = default;
CudaImageBackend::~CudaImageBackend() = default;

CudaImageBackend::Image* CudaImageBackend::find(ImageHandle handle) {
    const auto it = images.find(handle);
    return it == images.end() ? nullptr : &it->second;
}

ImageHandle CudaImageBackend::store(Image image) {
    const ImageHandle handle = nextHandle++;
    images.emplace(handle, std::move(image));
    return handle;
}

EngineFactory& CudaImageBackend::engineFor(int width, int height) {
    if (!engine || engineWidth != width || engineHeight != height) {
        engine.reset();
        engine = std::make_unique<EngineFactory>(width, height, CHANNELS);
        engineWidth = width;
        engineHeight = height;
    }
    return *engine;
}

ImageHandle CudaImageBackend::load(const std::string& pathUtf8, std::string& error) {
    // Float okuma (16 bit PNG / TIFF tam hassasiyet); UTF-8 yol.
    Kio::FloatImage decoded;
    if (!Kio::ImageReader::read(pathUtf8, CHANNELS, false, decoded, error)) return NO_IMAGE;
    // Renk yönetimi: gömülü profil çalışma uzayına (sRGB) çevrilir; kayıtta sRGB profili gömülür.
    std::string colorNote;
    Krender::ColorManagement::toWorkingSpace(decoded.pixels.data(), static_cast<std::size_t>(decoded.width) * decoded.height,
                                             CHANNELS, decoded.iccProfile, colorNote);
    Image image;
    image.width = decoded.width;
    image.height = decoded.height;
    image.rgb = std::move(decoded.pixels);
    image.sourcePath = pathUtf8;
    image.icc = Krender::ColorProfile::srgb().iccBytes();
    return store(std::move(image));
}

bool CudaImageBackend::save(ImageHandle handle, const std::string& pathUtf8, const std::string& format, int quality,
                            const std::string& profile, std::string& error) {
    const Image* image = find(handle);
    if (image == nullptr) {
        error = "geçersiz resim";
        return false;
    }
    // Kio::ImageExporter float RGBA, alt satır önce bekler.
    std::vector<float> rgba(static_cast<std::size_t>(image->width) * image->height * 4);
    for (int y = 0; y < image->height; ++y) {
        const float* in = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
        float* out = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
        for (int x = 0; x < image->width; ++x) {
            out[x * 4 + 0] = in[x * 3 + 0];
            out[x * 4 + 1] = in[x * 3 + 1];
            out[x * 4 + 2] = in[x * 3 + 2];
            out[x * 4 + 3] = 1.0f;
        }
    }
    std::error_code ignored;
    std::filesystem::create_directories(fromUtf8(pathUtf8).parent_path(), ignored);
    int bitDepth = 8;
    bool lossless = false;
    const Kio::ExportFormat target = exportFormat(format, bitDepth, lossless);

    // Renk: çalışma uzayından (sRGB) istenen profile; ICC taşımayan biçimler sRGB kalır.
    std::string profileName = profile;
    for (char& c : profileName) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    using Output = Krender::ColorManagement::OutputProfile;
    Output output = Output::SRGB;
    if (profileName == "p3" || profileName == "displayp3") output = Output::DISPLAY_P3;
    else if (profileName == "adobergb" || profileName == "adobe") output = Output::ADOBE_RGB;
    else if (!profileName.empty() && profileName != "srgb") {
        error = "bilinmeyen profil: " + profile + " (srgb, p3, adobergb)";
        return false;
    }
    if (!Kio::ImageExporter::supportsIcc(target)) output = Output::SRGB;
    Krender::ColorManagement::toOutput(rgba.data(), static_cast<std::size_t>(image->width) * image->height, 4, output);
    const Krender::ColorProfile outputColor = Krender::ColorManagement::output(output);
    return Kio::ImageExporter::exportImage(rgba, image->width, image->height, {}, target, image->width,
                                           image->height, quality, false, 72, pathUtf8, error, bitDepth, outputColor.iccBytes(), lossless);
}

ImageHandle CudaImageBackend::copy(ImageHandle handle) {
    const Image* image = find(handle);
    return image == nullptr ? NO_IMAGE : store(*image);
}

ImageHandle CudaImageBackend::createLutImage(int size, std::string&) {
    Image image;
    image.width = size * size;
    image.height = size;
    image.rgb = Krender::CubeLut::latticeImage(size);
    image.icc = Krender::ColorProfile::srgb().iccBytes();
    return store(std::move(image));
}

bool CudaImageBackend::saveLut(ImageHandle handle, const std::string& pathUtf8, const std::string& title, std::string& error) {
    const Image* image = find(handle);
    if (image == nullptr) {
        error = "geçersiz resim";
        return false;
    }
    Krender::CubeLut lut;
    if (!Krender::CubeLut::fromLattice(image->rgb, image->width, image->height, lut, error)) return false;
    lut.title = title;
    return lut.save(fromUtf8(pathUtf8), error);
}

void CudaImageBackend::release(ImageHandle handle) {
    images.erase(handle);
}

namespace {

bool hasCubeExtension(const std::string& path) {
    std::string extension = path.size() >= 5 ? path.substr(path.size() - 5) : std::string();
    for (char& c : extension) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return extension == ".cube";
}

// Metin parametresi (eğri, renk, LUT): biçimi denetler; LUT'un okunabildiğine de bakar.
bool setText(const Krender::AdjustmentDefinition& definition, Krender::AdjustmentValues& values, int index,
             const std::string& text, std::string& error) {
    const Krender::ParameterDefinition& parameter = definition.parameters[index];
    if (!parameter.accepts(text, error)) return false;
    if (parameter.type == Krender::ParameterType::LUT && !text.empty()) {
        if (!Krender::LutLibrary::isLibraryReference(text) && !hasCubeExtension(text)) {
            error = "LUT bulunamadı: " + text + " (.cube dosyası, \"paket/kimlik\" ya da \"kullanici/ad.cube\")";
            return false;
        }
        if (Krender::LutLibrary::load(text, error) == nullptr) return false;
    }
    values.setText(index, text);
    return true;
}

// Kanal adı → anahtar (iki dilde); bilinmiyorsa boş.
std::string channelKey(const std::string& name, bool luminance) {
    if (name.empty() || name == "rgb") return "rgb";
    if (name == "kirmizi" || name == "red") return "kirmizi";
    if (name == "yesil" || name == "green") return "yesil";
    if (name == "mavi" || name == "blue") return "mavi";
    if (luminance && (name == "parlaklik" || name == "luminance")) return "parlaklik";
    return {};
}

// Renk araçlarının kısa komutları (kivilcim.renk ayarları).
bool applyColorTool(EngineFactory& vision, CommandId command, int width, int height,
                    const Kscript::CallArguments& arguments, std::string& error) {
    namespace Ids = Krender::AdjustmentIds;
    const char* id = command == CommandId::CURVE         ? Ids::CURVES
                     : command == CommandId::HUE_CURVE   ? Ids::HUE_CURVES
                     : command == CommandId::COLOR_RANGE ? Ids::COLOR_RANGES
                     : command == CommandId::LUT         ? Ids::LUT
                                                         : Ids::LEVELS;
    const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(id);
    if (definition == nullptr) {
        error = std::string("programla gelen ") + Ids::COLOR_PLUGIN + " paketi yüklü değil ya da kapalı";
        return false;
    }
    const auto number = [&](std::size_t index) { return static_cast<float>(arguments.numbers[index]); };
    const auto text = [&](std::size_t index) -> const std::string& { return arguments.strings[index]; };
    Krender::AdjustmentValues values = definition->neutralValues();
    const auto setNumber = [&](const std::string& key, float value) {
        const int index = definition->parameterIndex(key);
        if (index < 0) return;
        const Krender::ParameterDefinition& parameter = definition->parameters[index];
        values[index] = std::clamp(value, parameter.minimum, parameter.maximum);
    };

    if (command == CommandId::LEVELS) {
        const std::string channel = channelKey(text(3), false);
        if (channel.empty()) {
            error = "bilinmeyen kanal: " + text(3) + " (rgb, kirmizi, yesil, mavi)";
            return false;
        }
        if (number(0) >= number(1)) {
            error = "siyah noktası beyaz noktasından küçük olmalı";
            return false;
        }
        setNumber(channel + "_siyah", number(0));
        setNumber(channel + "_beyaz", number(1));
        setNumber(channel + "_gama", number(2));
    } else if (command == CommandId::AUTO_LEVELS) {
        const auto histogram = Krender::ImageHistogram::compute(vision.getDeviceData(), width, height, 3);
        const bool perChannel = number(0) != 0.0f;
        const auto ranges = Krender::AutoLevels::find(histogram, perChannel);
        const char* channels[] = {"kirmizi", "yesil", "mavi"};
        for (int c = 0; c < (perChannel ? 3 : 1); ++c) {
            const std::string channel = perChannel ? channels[c] : "rgb";
            setNumber(channel + "_siyah", std::round(ranges[c].black * 255.0f));
            setNumber(channel + "_beyaz", std::round(ranges[c].white * 255.0f));
        }
    } else if (command == CommandId::CURVE) {
        const std::string channel = channelKey(text(1), true);
        if (channel.empty()) {
            error = "bilinmeyen kanal: " + text(1) + " (rgb, kirmizi, yesil, mavi, parlaklik)";
            return false;
        }
        if (!setText(*definition, values, definition->parameterIndex(channel), text(0), error)) return false;
    } else if (command == CommandId::HUE_CURVE) {
        static const std::map<std::string, std::string> KINDS = {
            {"ton", "ton_ton"}, {"hue", "ton_ton"}, {"doygunluk", "ton_doygunluk"}, {"saturation", "ton_doygunluk"},
            {"parlaklik", "ton_parlaklik"}, {"luminance", "ton_parlaklik"},
            {"doygunluk_doygunluk", "doygunluk_doygunluk"}, {"saturation_saturation", "doygunluk_doygunluk"},
            {"parlaklik_doygunluk", "parlaklik_doygunluk"}, {"luminance_saturation", "parlaklik_doygunluk"}};
        const auto kind = KINDS.find(text(0));
        if (kind == KINDS.end()) {
            error = "bilinmeyen eğri türü: " + text(0) + " (ton, doygunluk, parlaklik, doygunluk_doygunluk, parlaklik_doygunluk)";
            return false;
        }
        if (!setText(*definition, values, definition->parameterIndex(kind->second), text(1), error)) return false;
    } else if (command == CommandId::COLOR_RANGE) {
        const auto& ranges = Krender::ColorRanges::ALL;
        const auto range = std::find_if(ranges.begin(), ranges.end(), [&](const Krender::ColorRanges::Range& candidate) {
            return text(0) == candidate.key || text(0) == candidate.englishKey;
        });
        if (range == ranges.end()) {
            error = "bilinmeyen renk: " + text(0) + " (kirmizi, turuncu, sari, yesil, turkuaz, mavi, mor, macenta)";
            return false;
        }
        setNumber(std::string("ton_") + range->key, number(1));
        setNumber(std::string("doygunluk_") + range->key, number(2));
        setNumber(std::string("parlaklik_") + range->key, number(3));
    } else {
        if (!setText(*definition, values, definition->parameterIndex("lut"), text(0), error)) return false;
        setNumber("yogunluk", number(1));
    }
    definition->apply(vision, values);
    return true;
}

// Lens komutları (kivilcim.lens ayarları).
bool applyLensTool(EngineFactory& vision, CommandId command, const std::string& sourcePath, const Kscript::CallArguments& arguments, std::string& error) {
    namespace Ids = Krender::AdjustmentIds;
    const char* id = command == CommandId::PERSPECTIVE   ? Ids::PERSPECTIVE
                     : command == CommandId::DISTORTION  ? Ids::DISTORTION
                     : command == CommandId::DENOISE     ? Ids::DENOISE
                                                         : Ids::LENS_PROFILE;
    const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(id);
    if (definition == nullptr) {
        error = std::string("programla gelen ") + Ids::LENS_PLUGIN + " paketi yüklü değil ya da kapalı";
        return false;
    }
    Krender::AdjustmentValues values = definition->neutralValues();
    const auto set = [&](const std::string& key, double value) {
        const int index = definition->parameterIndex(key);
        if (index < 0) return;
        const Krender::ParameterDefinition& parameter = definition->parameters[index];
        values[index] = std::clamp(static_cast<float>(value), parameter.minimum, parameter.maximum);
    };
    const auto& numbers = arguments.numbers;
    if (command == CommandId::PERSPECTIVE) {
        set("dikey", numbers[0]);
        set("yatay", numbers[1]);
        set("aci", numbers[2]);
        set("kirp", numbers[3]);
        set("olcek", numbers[4] * 100.0);
    } else if (command == CommandId::DISTORTION) {
        set("bozulma", numbers[0]);
        set("kirmizi", numbers[1]);
        set("mavi", numbers[2]);
        set("kirp", numbers[3]);
    } else if (command == CommandId::DENOISE) {
        set("parlaklik", numbers[0]);
        set("renk", numbers[1]);
        set("ayrinti", numbers[2]);
    } else {
        const Kio::PhotoInfo photo = sourcePath.empty() ? Kio::PhotoInfo{} : Kio::PhotoInfoReader::read(sourcePath);
        Krender::LensLibrary::Shot shot{photo.cameraMaker, photo.cameraModel, photo.lensModel, photo.focalLength, photo.focalLength35,
                                        photo.aperture, photo.distance};
        const std::string& name = arguments.strings[0];
        if (!name.empty()) shot.lensModel = name;
        if (numbers[1] > 0.0) shot.focal = static_cast<float>(numbers[1]);
        if (numbers[2] > 0.0) shot.aperture = static_cast<float>(numbers[2]);
        Krender::LensLibrary::Match match = Krender::LensLibrary::match(shot);
        if (match.lens == nullptr && !name.empty()) {      // makine bilinmiyor ya da uymuyor: adla ara
            match.lens = Krender::LensLibrary::find(name);
            if (match.lens == nullptr) {
                const auto found = Krender::LensLibrary::search(name, nullptr, 1);
                if (!found.empty()) match.lens = found.front();
            }
        }
        if (match.lens == nullptr) {
            error = !name.empty()                 ? "lens bulunamadı: " + name
                    : photo.empty()               ? std::string("resimde çekim bilgisi yok; lens adını verin")
                    : photo.lensModel.empty()     ? "bu makinenin lensi bilinmiyor: " + photo.cameraModel
                                                  : "lens veritabanında yok: " + photo.lensModel;
            return false;
        }
        if (match.camera == nullptr && photo.focalLength35 <= 0.0f) match.cropFactor = match.lens->cropFactor;   // makine bilinmiyor
        set("carpan", match.cropFactor);
        set("odak", shot.focal);
        set("diyafram", shot.aperture);
        for (const auto& [key, value] : Krender::LensLibrary::coefficients(*match.lens, match.cropFactor, shot.focal, shot.aperture, shot.distance)) {
            set(key, value);
        }
    }
    definition->apply(vision, values);
    return true;
}

} // namespace

bool CudaImageBackend::runOnGpu(CommandId command, Image& image, const Kscript::CallArguments& arguments, std::string& error) {
    EngineFactory& vision = engineFor(image.width, image.height);
    const auto number = [&](std::size_t index) { return index < arguments.numbers.size() ? static_cast<float>(arguments.numbers[index]) : 0.0f; };

    // Hareket: önce önceki resim yüklenip akış ona göre kurulur.
    if (command == CommandId::MOTION || command == CommandId::MOTION_COLOR || command == CommandId::MOTION_ARROWS ||
        command == CommandId::NORMAL_MAP) {
        const Image* previous = find(arguments.previous);
        if (previous == nullptr) {
            error = "önceki resim yok";
            return false;
        }
        if (previous->width != image.width || previous->height != image.height) {
            error = "önceki resimle boyut farklı";
            return false;
        }
        vision.uploadFrameFloat(previous->rgb.data());
        vision.applyOpticalFlowLucasKanade(1.0f);
    }

    // Eklenti çekirdeklerinde satır 0 alt kenardır (KvImage); burada resimler üst satır önce tutulur.
    const bool bottomUp = command == CommandId::ADJUST || command == CommandId::PERSPECTIVE || command == CommandId::DISTORTION ||
                          command == CommandId::LENS_PROFILE || command == CommandId::DENOISE;
    const auto flipRows = [&] {
        const std::size_t row = static_cast<std::size_t>(image.width) * CHANNELS;
        for (int y = 0; y < image.height / 2; ++y) {
            std::swap_ranges(&image.rgb[y * row], &image.rgb[y * row] + row, &image.rgb[(image.height - 1 - y) * row]);
        }
    };
    if (bottomUp) flipRows();
    vision.uploadFrameFloat(image.rgb.data());
    if (bottomUp) flipRows();        // hata olursa resim olduğu gibi kalır

    // Ayarlar: çalışma alanıyla aynı kayıt defteri (Krender::AdjustmentRegistry). Betik komutu ayarın tek
    // parametresini verir; diğerleri etkisiz değerinde kalır.
    const auto adjust = [&](const char* id, std::initializer_list<std::pair<int, float>> values) {
        const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(id);
        Krender::AdjustmentValues parameters = definition->neutralValues();
        for (const auto& [index, value] : values) parameters[index] = value;
        definition->apply(vision, parameters);
    };
    namespace Ids = Krender::AdjustmentIds;

    switch (command) {
        case CommandId::ADJUST: {
            const std::string id = arguments.strings.empty() ? std::string() : arguments.strings[0];
            const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(id);
            if (definition == nullptr) {
                error = "bilinmeyen ayar: " + id + " (eklentisi kurulu mu?)";
                return false;
            }
            if (arguments.rest.size() > definition->parameters.size()) {
                error = id + " en çok " + std::to_string(definition->parameters.size()) + " değer alır";
                return false;
            }
            Krender::AdjustmentValues parameters = definition->neutralValues();
            for (std::size_t i = 0; i < arguments.rest.size(); ++i) {
                if (definition->parameters[i].isText()) {
                    error = definition->parameters[i].key + " \"" + definition->parameters[i].key + "=değer\" yazısıyla verilir";
                    return false;
                }
                parameters[i] = static_cast<float>(arguments.rest[i]);
            }
            for (const std::string& text : arguments.restTexts) {
                std::string key, value;
                float numberValue = 0.0f;
                if (!Kplugin::splitKeyValue(text, key, value)) {
                    error = "değerler \"anahtar=değer\" biçiminde olmalı: " + text;
                    return false;
                }
                const int index = definition->parameterIndex(key);
                if (index < 0) {
                    error = id + " ayarında '" + key + "' parametresi yok";
                    return false;
                }
                if (definition->parameters[index].isText()) {
                    if (!setText(*definition, parameters, index, value, error)) return false;
                } else if (Kplugin::parseNumber(value, numberValue)) {
                    parameters[index] = numberValue;
                } else {
                    error = "'" + key + "' için sayı bekleniyor: " + value;
                    return false;
                }
            }
            definition->apply(vision, parameters);
            break;
        }
        case CommandId::LEVELS:
        case CommandId::AUTO_LEVELS:
        case CommandId::CURVE:
        case CommandId::HUE_CURVE:
        case CommandId::COLOR_RANGE:
        case CommandId::LUT:
            if (!applyColorTool(vision, command, image.width, image.height, arguments, error)) return false;
            break;
        case CommandId::PERSPECTIVE:
        case CommandId::DISTORTION:
        case CommandId::LENS_PROFILE:
        case CommandId::DENOISE:
            if (!applyLensTool(vision, command, image.sourcePath, arguments, error)) return false;
            break;
        case CommandId::BRIGHTNESS:    adjust(Ids::BRIGHTNESS_CONTRAST, {{0, number(0)}}); break;
        case CommandId::CONTRAST:      adjust(Ids::BRIGHTNESS_CONTRAST, {{1, number(0)}}); break;
        case CommandId::SATURATION:    adjust(Ids::HUE_SATURATION, {{1, number(0)}}); break;
        case CommandId::HUE:           adjust(Ids::HUE_SATURATION, {{0, number(0)}}); break;
        case CommandId::EXPOSURE:      adjust(Ids::EXPOSURE_GAMMA, {{0, number(0)}}); break;
        case CommandId::GAMMA:         adjust(Ids::EXPOSURE_GAMMA, {{1, number(0)}}); break;
        case CommandId::WHITE_BALANCE: adjust(Ids::COLOR_BALANCE, {{0, number(0)}, {1, number(1)}}); break;
        case CommandId::SHADOWS:       adjust(Ids::SHADOWS_HIGHLIGHTS, {{0, number(0)}}); break;
        case CommandId::HIGHLIGHTS:    adjust(Ids::SHADOWS_HIGHLIGHTS, {{1, number(0)}}); break;
        case CommandId::BLUR:          adjust(Ids::BLUR_SHARPEN, {{0, number(0)}}); break;
        case CommandId::GAUSSIAN_BLUR: vision.applyGaussianBlur5x5(); break;
        case CommandId::SHARPEN:       adjust(Ids::BLUR_SHARPEN, {{1, number(0)}}); break;
        case CommandId::EMBOSS:        vision.applyEmboss(); break;
        case CommandId::RETINEX:       vision.applyRetinexFast(number(0)); break;
        case CommandId::EDGES:         vision.applyEdgeDetection(); break;
        case CommandId::SOBEL_X:       vision.applySobelX(); break;
        case CommandId::SOBEL_Y:       vision.applySobelY(); break;
        case CommandId::SELECT_COLOR:  vision.rgbToHsv().isolateColor(number(0), number(1)).hsvToRgb(); break;
        case CommandId::RECOLOR:       vision.rgbToHsv().colorReplacement(number(0), number(1), number(2)).hsvToRgb(); break;
        case CommandId::MOTION:
            vision.applyOpticalFlowLucasKanade(1.0f);
            vision.applyJetScalarColorPalette(5.0f / std::fmax(number(0), 0.01f));
            break;
        case CommandId::MOTION_COLOR:
            vision.applyOpticalFlowLucasKanade(1.0f);
            vision.applyVectorFieldColoring(number(0));
            break;
        case CommandId::MOTION_ARROWS:
            vision.applyOpticalFlowLucasKanade(1.0f);
            vision.applyQuiverPlotVisualization(number(0));
            break;
        case CommandId::NORMAL_MAP:
            vision.applyOpticalFlowLucasKanade(1.0f);
            vision.applyNormalMapVisualization(number(0));
            break;
        case CommandId::DEPTH_MAP: {
            // Yakın açık, uzak koyu gri harita
            Kdepth::HeuristicDepthEstimator estimator;
            Kdepth::DepthMap depth;
            if (!estimator.estimate(vision.getDeviceData(), image.width, image.height, CHANNELS, false, depth)) {
                error = "derinlik tahmin edilemedi";
                return false;
            }
            std::vector<float> values;
            depth.download(values);
            for (std::size_t i = 0; i < values.size(); ++i) {
                const float value = std::clamp(values[i], 0.0f, 1.0f);
                image.rgb[i * 3 + 0] = image.rgb[i * 3 + 1] = image.rgb[i * 3 + 2] = value;
            }
            return true;
        }
        default:
            error = "bu komut GPU'da yürütülmez";
            return false;
    }

    vision.downloadFrameFloat(image.rgb.data());
    if (bottomUp) flipRows();
    return true;
}

namespace {

// Betikteki karışım modu adı (iki dilde, büyük / küçük harf ayırmaz) → numara. Boş: normal; bilinmeyen: -1.
int blendMode(const std::string& name) {
    const auto same = [&](const char* other) {
        return std::equal(name.begin(), name.end(), other, other + std::char_traits<char>::length(other), [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        });
    };
    if (name.empty()) return LAYER_BLEND_NORMAL;
    for (const LayerBlendInfo& info : LAYER_BLEND_LIST) {
        if (same(info.turkish) || same(info.english)) return info.id;
    }
    return -1;
}

// Katmanı (3 ya da 4 kanal, üst satır önce) opak resmin üstüne çalışma alanıyla aynı formülle bindirir.
template<typename Picture>
void blendOver(Picture& target, const float* layer, int layerChannels, float opacity, int mode) {
    for (int y = 0; y < target.height; ++y) {
        for (int x = 0; x < target.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * target.width + x;
            const float* in = layer + index * layerChannels;
            const float source[3] = {BlendMath::clamp01(in[0]), BlendMath::clamp01(in[1]), BlendMath::clamp01(in[2])};
            float alpha = (layerChannels == 4 ? BlendMath::clamp01(in[3]) : 1.0f) * opacity;
            // Çözülme deseni çalışma alanındaki satır düzenine (satır 0 alt kenar) göredir.
            if (mode == LAYER_BLEND_DISSOLVE) alpha = BlendMath::grain(x, target.height - 1 - y) < alpha ? 1.0f : 0.0f;
            float* out = &target.rgb[index * 3];
            float pixel[4] = {out[0], out[1], out[2], 1.0f};
            BlendMath::over(pixel, source, alpha, mode, false);
            for (int c = 0; c < 3; ++c) out[c] = pixel[c];
        }
    }
}

bool sameName(const std::string& name, const char* turkish, const char* english) { return name == turkish || name == english; }

// Betik adımları → dönüşüm zinciri. Hazır bükme içeriğin kutusuna kurulur (contentBox: sol, üst, sağ, alt).
bool buildChain(const std::vector<Kscript::LayerTransformStep>& steps, float aspect, const float contentBox[4],
                Kutil::TransformChain& chain, std::string& error) {
    using Step = Kscript::LayerTransformStep;
    static constexpr const char* PRESETS[][2] = {{"yay", "arc"}, {"kemer", "arch"}, {"dalga", "wave"}, {"siskin", "bulge"},
                                                 {"buzuk", "pinch"}, {"bayrak", "flag"}, {"burgu", "twist"}};
    chain = Kutil::TransformChain(aspect);
    for (const Step& step : steps) {
        Kutil::LayerTransform transform;
        const std::vector<float>& v = step.values;
        if (step.kind == Step::Kind::AFFINE) {
            transform.posX = v[0];
            transform.posY = v[1];
            transform.scaleX = v[2];
            transform.scaleY = v[3];
            transform.rotation = v[4];
            transform.pivotX = v[5];
            transform.pivotY = v[6];
        } else if (step.kind == Step::Kind::MESH) {
            transform.warp.reset(v[0], v[1], v[2], v[3]);
            transform.warp.active = true;
            for (std::size_t i = 0; i < transform.warp.points.size(); ++i) transform.warp.points[i] = {v[4 + i * 2], v[5 + i * 2]};
        } else {
            // Kutu, önceki adımlardan geçmemiş içeriğindir: hazır bükme ilk sırada yazılır.
            constexpr Kutil::WarpPreset IDS[] = {Kutil::WarpPreset::ARC, Kutil::WarpPreset::ARCH, Kutil::WarpPreset::WAVE, Kutil::WarpPreset::BULGE,
                                                 Kutil::WarpPreset::PINCH, Kutil::WarpPreset::FLAG, Kutil::WarpPreset::TWIST};
            int found = -1;
            for (int i = 0; i < static_cast<int>(std::size(IDS)); ++i) {
                if (sameName(step.preset, PRESETS[i][0], PRESETS[i][1])) found = i;
            }
            if (found < 0) {
                error = "bilinmeyen bükme biçimi: " + step.preset;
                return false;
            }
            transform.warp.reset(contentBox[0], contentBox[1], contentBox[2], contentBox[3]);
            Kutil::LayerTransform::applyPreset(transform.warp, IDS[found], v[0], aspect);
        }
        chain.add(transform);
    }
    return true;
}

bool usesPreset(const std::vector<Kscript::LayerTransformStep>& steps) {
    return std::any_of(steps.begin(), steps.end(), [](const auto& step) { return step.kind == Kscript::LayerTransformStep::Kind::PRESET; });
}

// Katman (float RGBA, üst satır önce) doğrudan kendi çözünürlüğünden hedefe dönüştürülür.
std::vector<float> transformLayer(const std::vector<float>& rgba, int layerWidth, int layerHeight, int width, int height,
                                  const Kutil::TransformChain& chain) {
    Kivilcim::Core::Cuda::CudaBuffer<float> source, target;
    source.resizeDiscard(rgba.size());
    source.copyFromHost(rgba.data(), rgba.size());
    target.resizeDiscard(static_cast<std::size_t>(width) * height * 4);
    Kutil::LayerResampler().rgbaFloat(source.data(), layerWidth, layerHeight, target.data(), width, height, chain, false);
    std::vector<float> result(target.size());
    target.copyToHost(result.data(), result.size());
    return result;
}

// Saydam olmayan piksellerin normalize kutusu; boşsa tüm katman.
void alphaBox(const std::vector<float>& rgba, int width, int height, float box[4]) {
    int left = width, top = height, right = -1, bottom = -1;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (rgba[(static_cast<std::size_t>(y) * width + x) * 4 + 3] <= 0.0f) continue;
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = std::max(bottom, y);
        }
    }
    if (right < 0) {
        left = top = 0;
        right = width - 1;
        bottom = height - 1;
    }
    box[0] = static_cast<float>(left) / width;
    box[1] = static_cast<float>(top) / height;
    box[2] = static_cast<float>(right + 1) / width;
    box[3] = static_cast<float>(bottom + 1) / height;
}

} // namespace

namespace {

using ByteBuffer = Kivilcim::Core::Cuda::CudaBuffer<unsigned char>;

// Float RGB (üst satır önce) → GPU'da opak RGBA8 (alt satır önce).
void uploadRgba8(const std::vector<float>& rgb, int width, int height, ByteBuffer& out) {
    std::vector<unsigned char> bytes(static_cast<std::size_t>(width) * height * 4, 255);
    for (int y = 0; y < height; ++y) {
        const float* in = &rgb[static_cast<std::size_t>(y) * width * CHANNELS];
        unsigned char* row = &bytes[static_cast<std::size_t>(height - 1 - y) * width * 4];
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < CHANNELS; ++c) row[x * 4 + c] = static_cast<unsigned char>(std::clamp(in[x * CHANNELS + c], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }
    out.resizeDiscard(bytes.size());
    out.copyFromHost(bytes.data(), bytes.size());
}

} // namespace

Kscript::MaskRef CudaImageBackend::colorMask(ImageHandle handle, const Kscript::ColorMaskRequest& request, std::string& error) {
    const Image* image = find(handle);
    if (image == nullptr) {
        error = "geçersiz resim";
        return nullptr;
    }
    try {
        ByteBuffer pixels;
        uploadRgba8(image->rgb, image->width, image->height, pixels);
        Kutil::ColorSelectionSettings settings;
        settings.tolerance = request.tolerance;
        settings.contiguous = request.contiguous;
        settings.metric = request.fromPoint ? Kutil::ColorMetric::CHANNEL : Kutil::ColorMetric::PERCEPTUAL;
        Kutil::ColorSeed seed;
        if (request.fromPoint) {
            seed = Kutil::ColorSelection::sample(pixels.data(), image->width, image->height, static_cast<int>(request.x * image->width),
                                                 static_cast<int>(request.y * image->height), 1);
        } else {
            std::copy_n(request.color, 3, seed.color);
        }
        auto node = std::make_shared<Kscript::MaskNode>();
        node->kind = Kscript::MaskNode::Kind::PIXELS;
        node->pixelWidth = image->width;
        node->pixelHeight = image->height;
        node->pixels.assign(static_cast<std::size_t>(image->width) * image->height, 0.0f);
        const auto raster = Kutil::ColorSelection::select(pixels.data(), image->width, image->height, {seed}, settings);
        if (raster != nullptr) {
            const int left = static_cast<int>(std::lround(raster->left * image->width)), top = static_cast<int>(std::lround(raster->top * image->height));
            for (int y = 0; y < raster->height; ++y) {
                for (int x = 0; x < raster->width; ++x) {
                    node->pixels[static_cast<std::size_t>(top + y) * image->width + left + x] =
                        raster->coverage[static_cast<std::size_t>(y) * raster->width + x] / 255.0f;
                }
            }
        }
        return node;
    } catch (const std::exception& exception) {
        error = exception.what();
        return nullptr;
    }
}

bool CudaImageBackend::retouch(CommandId command, Image& image, const Kscript::CallArguments& arguments, std::string& error) {
    const int width = image.width, height = image.height;
    const std::vector<float> coverage = MaskRaster::rasterize(*arguments.mask, width, height);
    const int offsetX = command == CommandId::CONTENT_FILL ? 0 : static_cast<int>(std::lround(arguments.numbers[1] * width));
    const int offsetY = command == CommandId::CONTENT_FILL ? 0 : static_cast<int>(std::lround(arguments.numbers[2] * height));
    int left = width, top = height, right = -1, bottom = -1;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (coverage[static_cast<std::size_t>(y) * width + x] < 0.5f / 255.0f) continue;
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = y;
        }
    }
    if (right < 0) return true;   // boş maske: bir şey değişmez

    if (command == CommandId::CLONE) {
        const std::vector<float> source = image.rgb;
        for (int y = top; y <= bottom; ++y) {
            for (int x = left; x <= right; ++x) {
                const int sx = x + offsetX, sy = y + offsetY;
                if (sx < 0 || sy < 0 || sx >= width || sy >= height) continue;
                const std::size_t index = static_cast<std::size_t>(y) * width + x, from = static_cast<std::size_t>(sy) * width + sx;
                for (int c = 0; c < CHANNELS; ++c) {
                    float& out = image.rgb[index * CHANNELS + c];
                    out += (source[from * CHANNELS + c] - out) * coverage[index];
                }
            }
        }
        return true;
    }

    // Sonuç, çalışma alanındaki rötuş katmanı gibi saydam bir RGBA8 tamponda üretilip resme bindirilir.
    ByteBuffer pixels, mask, base, target;
    uploadRgba8(image.rgb, width, height, pixels);
    std::vector<unsigned char> bytes(coverage.size());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            bytes[static_cast<std::size_t>(height - 1 - y) * width + x] =
                static_cast<unsigned char>(coverage[static_cast<std::size_t>(y) * width + x] * 255.0f + 0.5f);
        }
    }
    mask.resizeDiscard(bytes.size());
    mask.copyFromHost(bytes.data(), bytes.size());
    base.resizeDiscard(pixels.size());
    base.zero();
    target.resizeDiscard(pixels.size());
    target.zero();

    if (command == CommandId::HEAL && (offsetX != 0 || offsetY != 0)) {
        Kutil::HealBlend::Request request;
        request.width = width;
        request.height = height;
        request.source = request.destination = pixels.data();
        request.base = base.data();
        request.target = target.data();
        request.coverage = mask.data();
        request.region = {left, top, right - left + 1, bottom - top + 1};
        request.offsetX = offsetX;
        request.offsetY = offsetY;
        Kutil::HealBlend().apply(request);
    } else {
        Kutil::ContentFillSettings settings;
        if (command == CommandId::CONTENT_FILL) {
            settings.expand = static_cast<int>(std::lround(std::clamp(arguments.numbers[1], 0.0, 64.0)));
            settings.colorAdaptation = static_cast<float>(arguments.numbers[2]);
            settings.seed = static_cast<std::uint32_t>(std::clamp(arguments.numbers[3], 0.0, 1.0e9));
        }
        if (!Kutil::ContentFill().apply(pixels.data(), mask.data(), nullptr, base.data(), target.data(), width, height, 1.0f, settings)) {
            error = "çevrede örnek alınacak yer yok";
            return false;
        }
    }
    std::vector<unsigned char> result(target.size());
    target.copyToHost(result.data(), result.size());
    for (int y = 0; y < height; ++y) {
        const unsigned char* row = &result[static_cast<std::size_t>(height - 1 - y) * width * 4];
        float* out = &image.rgb[static_cast<std::size_t>(y) * width * CHANNELS];
        for (int x = 0; x < width; ++x) {
            const float amount = row[x * 4 + 3] / 255.0f;
            if (amount <= 0.0f) continue;
            for (int c = 0; c < CHANNELS; ++c) out[x * CHANNELS + c] += (row[x * 4 + c] / 255.0f - out[x * CHANNELS + c]) * amount;
        }
    }
    return true;
}

ImageHandle CudaImageBackend::apply(CommandId command, ImageHandle handle, const Kscript::CallArguments& arguments,
                                    std::string& error) {
    if (command == CommandId::CLONE || command == CommandId::HEAL || command == CommandId::CONTENT_FILL) {
        Image* image = find(handle);
        if (image == nullptr || !arguments.mask) {
            error = image == nullptr ? "geçersiz resim" : "maske bekleniyor";
            return NO_IMAGE;
        }
        try {
            return retouch(command, *image, arguments, error) ? handle : NO_IMAGE;
        } catch (const std::exception& exception) {
            error = exception.what();
            return NO_IMAGE;
        }
    }
    if (!arguments.mask) return applyUnmasked(command, handle, arguments, error);

    // Maskeli: kopyada uygula, kapsamayla özgüne karıştır.
    Image* source = find(handle);
    if (source == nullptr) {
        error = "geçersiz resim";
        return NO_IMAGE;
    }
    std::vector<float> coverage;
    try {
        coverage = MaskRaster::rasterize(*arguments.mask, source->width, source->height);
        if (!arguments.transforms.empty()) {   // katman maskesi katmanla birlikte dönüşür
            float box[4] = {0.0f, 0.0f, 1.0f, 1.0f};
            if (usesPreset(arguments.transforms)) {
                Kio::FloatImage layer;
                if (!Kio::ImageReader::read(arguments.strings[0], 4, false, layer, error)) return NO_IMAGE;
                alphaBox(layer.pixels, layer.width, layer.height, box);
            }
            Kutil::TransformChain chain;
            if (!buildChain(arguments.transforms, static_cast<float>(source->width) / source->height, box, chain, error)) return NO_IMAGE;
            Kivilcim::Core::Cuda::CudaBuffer<float> before, after;
            before.resizeDiscard(coverage.size());
            before.copyFromHost(coverage.data(), coverage.size());
            after.resizeDiscard(coverage.size());
            Kutil::LayerResampler().maskFloat(before.data(), source->width, source->height, after.data(), source->width, source->height, chain, false);
            after.copyToHost(coverage.data(), coverage.size());
        }
    } catch (const std::exception& exception) {   // maske resmi okunamadı
        error = exception.what();
        return NO_IMAGE;
    }
    const ImageHandle working = store(*source);
    source = find(handle);
    const ImageHandle result = applyUnmasked(command, working, arguments, error);
    if (result == NO_IMAGE) {
        release(working);
        return NO_IMAGE;
    }
    const Image* processed = find(result);
    if (processed->width != source->width || processed->height != source->height) {
        release(working);
        error = "maske bu komutla kullanılamaz";
        return NO_IMAGE;
    }
    for (std::size_t i = 0; i < coverage.size(); ++i) {
        const float amount = coverage[i];
        if (amount <= 0.0f) continue;
        for (int c = 0; c < CHANNELS; ++c) {
            float& out = source->rgb[i * CHANNELS + c];
            out = out * (1.0f - amount) + processed->rgb[i * CHANNELS + c] * amount;
        }
    }
    release(working);
    return handle;
}

ImageHandle CudaImageBackend::applyUnmasked(CommandId command, ImageHandle handle, const Kscript::CallArguments& arguments,
                                            std::string& error) {
    Image* source = find(handle);
    if (source == nullptr) {
        error = "geçersiz resim";
        return NO_IMAGE;
    }
    const Kscript::Command& definition = Kscript::CommandRegistry::get(command);

    try {
        // CPU işlemleri
        if (command == CommandId::CROP) {
            const auto clamp01 = [](double v) { return std::clamp(v, 0.0, 1.0); };
            const int left = static_cast<int>(std::lround(clamp01(arguments.numbers[0]) * source->width));
            const int top = static_cast<int>(std::lround(clamp01(arguments.numbers[1]) * source->height));
            const int right = static_cast<int>(std::lround(clamp01(arguments.numbers[2]) * source->width));
            const int bottom = static_cast<int>(std::lround(clamp01(arguments.numbers[3]) * source->height));
            if (right - left < 1 || bottom - top < 1) {
                error = "kırpma alanı boş";
                return NO_IMAGE;
            }
            Image cropped;
            cropped.icc = source->icc;
            cropped.width = right - left;
            cropped.height = bottom - top;
            cropped.rgb.resize(static_cast<std::size_t>(cropped.width) * cropped.height * CHANNELS);
            for (int y = 0; y < cropped.height; ++y) {
                std::copy_n(&source->rgb[(static_cast<std::size_t>(top + y) * source->width + left) * CHANNELS],
                            static_cast<std::size_t>(cropped.width) * CHANNELS,
                            &cropped.rgb[static_cast<std::size_t>(y) * cropped.width * CHANNELS]);
            }
            *source = std::move(cropped);
            return handle;
        }
        if (command == CommandId::RESIZE) {
            const double scale = arguments.numbers[0];
            const int width = std::max(1, static_cast<int>(std::lround(source->width * scale)));
            const int height = std::max(1, static_cast<int>(std::lround(source->height * scale)));
            if (scale <= 0.0 || width > 30000 || height > 30000) {
                error = "geçersiz ölçek";
                return NO_IMAGE;
            }
            Image scaled;
            scaled.icc = source->icc;
            scaled.width = width;
            scaled.height = height;
            scaled.rgb.resize(static_cast<std::size_t>(width) * height * CHANNELS);
            stbir_resize_float(source->rgb.data(), source->width, source->height, 0, scaled.rgb.data(), width, height, 0,
                               CHANNELS);
            *source = std::move(scaled);
            return handle;
        }
        if (command == CommandId::BLEND) {
            const Image* overlay = find(arguments.images.empty() ? NO_IMAGE : arguments.images[0]);
            if (overlay == nullptr) {
                error = "harmanlanacak resim yok";
                return NO_IMAGE;
            }
            std::vector<float> matched;
            const float* other = overlay->rgb.data();
            if (overlay->width != source->width || overlay->height != source->height) {
                matched.resize(source->rgb.size());
                stbir_resize_float(overlay->rgb.data(), overlay->width, overlay->height, 0, matched.data(), source->width,
                                   source->height, 0, CHANNELS);
                other = matched.data();
            }
            const float amount = std::clamp(static_cast<float>(arguments.numbers.size() > 1 ? arguments.numbers[1] : 0.5), 0.0f, 1.0f);
            const int mode = blendMode(arguments.strings.size() > 2 ? arguments.strings[2] : std::string());
            if (mode < 0) {
                error = "bilinmeyen karışım modu: " + arguments.strings[2];
                return NO_IMAGE;
            }
            if (mode != LAYER_BLEND_NORMAL) {
                blendOver(*source, other, CHANNELS, amount, mode);
                return handle;
            }
            for (std::size_t i = 0; i < source->rgb.size(); ++i) {
                source->rgb[i] = source->rgb[i] * (1.0f - amount) + other[i] * amount;
            }
            return handle;
        }

        if (command == CommandId::LAYER) {
            const int mode = blendMode(arguments.strings[2]);
            if (mode < 0) {
                error = "bilinmeyen karışım modu: " + arguments.strings[2];
                return NO_IMAGE;
            }
            Kio::FloatImage layer;
            if (!Kio::ImageReader::read(arguments.strings[0], 4, false, layer, error)) return NO_IMAGE;
            if (!arguments.transforms.empty()) {
                float box[4] = {0.0f, 0.0f, 1.0f, 1.0f};
                if (usesPreset(arguments.transforms)) alphaBox(layer.pixels, layer.width, layer.height, box);
                Kutil::TransformChain chain;
                if (!buildChain(arguments.transforms, static_cast<float>(source->width) / source->height, box, chain, error)) return NO_IMAGE;
                layer.pixels = transformLayer(layer.pixels, layer.width, layer.height, source->width, source->height, chain);
            } else if (layer.width != source->width || layer.height != source->height) {
                std::vector<float> scaled(static_cast<std::size_t>(source->width) * source->height * 4);
                // Alfa ağırlıklı ölçekleme: saydam piksellerin rengi kenara sızmaz.
                stbir_resize_float_generic(layer.pixels.data(), layer.width, layer.height, 0, scaled.data(), source->width,
                                           source->height, 0, 4, 3, 0, STBIR_EDGE_CLAMP, STBIR_FILTER_DEFAULT,
                                           STBIR_COLORSPACE_LINEAR, nullptr);
                layer.pixels = std::move(scaled);
            }
            blendOver(*source, layer.pixels.data(), 4, std::clamp(static_cast<float>(arguments.numbers[1]), 0.0f, 1.0f), mode);
            return handle;
        }

        // GPU işlemleri: analizler kopya üzerinde çalışır (resim değişmez).
        if (definition.mutates) {
            return runOnGpu(command, *source, arguments, error) ? handle : NO_IMAGE;
        }
        Image result = *source;
        if (!runOnGpu(command, result, arguments, error)) return NO_IMAGE;
        return store(std::move(result));
    } catch (const std::exception& exception) {
        error = exception.what();
        return NO_IMAGE;
    }
}

bool CudaImageBackend::composeText(ImageHandle handle, const Kscript::TextSpec& text,
                                   const std::vector<Kscript::LayerTransformStep>& transforms, std::string& error) {
    Image* image = find(handle);
    if (image == nullptr) {
        error = "geçersiz resim";
        return false;
    }
    if (text.text.empty()) return true;
    if (!textRasterizer) textRasterizer = std::make_unique<Kutil::TextRasterizer>();

    // Font boyutu resim pikselidir (projectToBuffer = 1). Tampon satır 0 alt kenar, düz alfa.
    std::vector<unsigned char> rgba;
    Kutil::TextLayout layout;
    if (!textRasterizer->render(text.text, text.x, text.y, text.boxWidth, toTextStyle(text), image->width, image->height,
                                1.0f, rgba, layout)) {
        error = "font yüklenemedi";
        return false;
    }
    if (!transforms.empty()) {
        const auto toFloat = [](const std::vector<unsigned char>& bytes, int width, int height) {   // üst satır önce
            std::vector<float> values(bytes.size());
            const std::size_t row = static_cast<std::size_t>(width) * 4;
            for (int y = 0; y < height; ++y) {
                for (std::size_t i = 0; i < row; ++i) values[y * row + i] = bytes[(height - 1 - y) * row + i] / 255.0f;
            }
            return values;
        };
        try {
            std::vector<float> layer = toFloat(rgba, image->width, image->height);
            float box[4];
            alphaBox(layer, image->width, image->height, box);
            Kutil::TransformChain chain;
            if (!buildChain(transforms, static_cast<float>(image->width) / image->height, box, chain, error)) return false;
            // Büyütülen metin daha yüksek çözünürlükte çizilip dönüştürülür (çalışma alanıyla aynı kural).
            int layerWidth = image->width, layerHeight = image->height;
            const int factor = Kutil::TextDetail::factorFor(chain.magnification());
            Kutil::TextDetail detail;
            if (factor > 1 && detail.render(*textRasterizer, text.text, text.x, text.y, text.boxWidth, toTextStyle(text), image->width,
                                            image->height, 1.0f, factor, box[0], box[1], box[2], box[3])) {
                layer = toFloat(detail.rgba, detail.width, detail.height);
                layerWidth = detail.width;
                layerHeight = detail.height;
                Kutil::TransformChain placed(chain.getAspect());
                placed.add(detail.placement);
                for (const Kutil::LayerTransform& step : chain.getSteps()) placed.add(step);
                chain = placed;
            }
            const std::vector<float> placed = transformLayer(layer, layerWidth, layerHeight, image->width, image->height, chain);
            blendOver(*image, placed.data(), 4, 1.0f, LAYER_BLEND_NORMAL);
        } catch (const std::exception& exception) {
            error = exception.what();
            return false;
        }
        return true;
    }
    for (int y = 0; y < image->height; ++y) {
        const unsigned char* in = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
        float* out = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
        for (int x = 0; x < image->width; ++x) {
            const float alpha = in[x * 4 + 3] / 255.0f;
            if (alpha <= 0.0f) continue;
            for (int c = 0; c < CHANNELS; ++c) {
                out[x * 3 + c] = out[x * 3 + c] * (1.0f - alpha) + (in[x * 4 + c] / 255.0f) * alpha;
            }
        }
    }
    return true;
}

std::unique_ptr<Kdepth::DepthLayerDocument> CudaImageBackend::buildDepth(const Kscript::DepthSpec& depth, std::string& error) {
    auto document = std::make_unique<Kdepth::DepthLayerDocument>();
    try {
        Kivilcim::Core::Cuda::CudaBuffer<unsigned char> source;
        if (!depth.filePath.empty()) {
            // Kayıtlı katman: belge dosyadaki çalışma boyutunda (kaynak görüntü gerekmez) kurulur.
            std::ifstream file(fromUtf8(depth.filePath), std::ios::binary);
            if (!file.is_open()) {
                error = "dosya açılamadı: " + depth.filePath;
                return nullptr;
            }
            const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            int width = 0, height = 0;
            if (!readDepthFileSize(bytes, width, height)) {
                error = "geçersiz .kdepth dosyası";
                return nullptr;
            }
            const std::vector<unsigned char> black(static_cast<std::size_t>(width) * height * CHANNELS, 0);
            source.resizeDiscard(black.size());
            source.copyFromHost(black.data(), black.size());
            std::istringstream stream(bytes);
            if (!document->initialize(source.data(), width, height) || !document->load(stream)) {
                error = "fiziksel katman okunamadı: " + depth.filePath;
                return nullptr;
            }
        } else {
            // Tahmin: kaynak resim alt satır önce yüklenir, otomatik analiz çalışır.
            const Image* image = find(depth.estimatedFrom);
            if (image == nullptr) {
                error = "tahmin için resim yok";
                return nullptr;
            }
            // Derinlik belgesi RGB8 kaynak ister (alt satır önce).
            std::vector<unsigned char> flipped(image->rgb.size());
            const std::size_t rowValues = static_cast<std::size_t>(image->width) * CHANNELS;
            for (int y = 0; y < image->height; ++y) {
                const float* in = &image->rgb[static_cast<std::size_t>(y) * rowValues];
                unsigned char* out = &flipped[static_cast<std::size_t>(image->height - 1 - y) * rowValues];
                for (std::size_t i = 0; i < rowValues; ++i) {
                    out[i] = static_cast<unsigned char>(std::clamp(in[i], 0.0f, 1.0f) * 255.0f + 0.5f);
                }
            }
            source.resizeDiscard(flipped.size());
            source.copyFromHost(flipped.data(), flipped.size());
            if (!document->initialize(source.data(), image->width, image->height) || !document->analyze()) {
                error = "derinlik tahmin edilemedi";
                return nullptr;
            }
        }

        // Betikteki hat ve alanlar: normalize (sol üst, y aşağı) → çalışma pikseli (satır 0 alt kenar).
        const float width = static_cast<float>(document->getWidth());
        const float height = static_cast<float>(document->getHeight());
        const auto toPoints = [&](const std::vector<float>& values) {
            std::vector<Kutil::RoiPoint> points;
            for (std::size_t i = 0; i + 1 < values.size(); i += 2) {
                points.push_back({std::clamp(values[i], 0.0f, 1.0f) * width, (1.0f - std::clamp(values[i + 1], 0.0f, 1.0f)) * height});
            }
            return points;
        };
        bool regionsAdded = false;
        for (const Kscript::DepthSpec::Contour& contour : depth.contours) {
            if (contour.region) {
                Kdepth::DepthRegion region;
                region.polygon = Kutil::RoiPolygon(toPoints(contour.points));
                region.fillMode = Kdepth::RegionFillMode::CONSTANT;
                region.depthA = region.depthB = contour.level;
                document->regions.push_back(std::move(region));
                regionsAdded = true;
            } else {
                Kdepth::IsoContour line;
                line.level = contour.level;
                line.points = toPoints(contour.points);
                document->contours.push_back(std::move(line));
                document->touch();
                document->applyContourEdit(static_cast<int>(document->contours.size()) - 1);   // yoldaki hatları iter
            }
        }
        if (regionsAdded) {
            document->touch();
            document->rebuild();
        }
        if (!document->isReady()) {
            error = "fiziksel katman üretilemedi";
            return nullptr;
        }
        return document;
    } catch (const std::exception& exception) {
        error = exception.what();
        return nullptr;
    }
}

bool CudaImageBackend::illuminate(ImageHandle handle, const Kscript::DepthSpec& depth, const std::vector<Kscript::LightSpec>& lights,
                                  const Kscript::IlluminateSettings& settings, std::string& error) {
    Image* image = find(handle);
    if (image == nullptr) {
        error = "geçersiz resim";
        return false;
    }
    if (lights.empty()) return true;
    if (static_cast<int>(lights.size()) > Klight::LightingRenderer::MAX_LIGHTS) {
        error = "en çok " + std::to_string(Klight::LightingRenderer::MAX_LIGHTS) + " ışık";
        return false;
    }

    const std::unique_ptr<Kdepth::DepthLayerDocument> document = buildDepth(depth, error);
    if (!document) return false;

    try {
        Klight::LightingSettings lighting;
        for (const Kscript::LightSpec& light : lights) lighting.lights.push_back(toLightSource(light));
        if (settings.ambient >= 0.0f) lighting.ambientIntensity = settings.ambient;
        if (settings.shadowStrength >= 0.0f) {
            lighting.shadowStrength = std::min(settings.shadowStrength, 1.0f);
            lighting.shadows = settings.shadowStrength > 0.0f;
        }
        lighting.portrait = settings.portrait > 0.0f;

        Klight::LightingRenderer renderer;
        const Kdepth::DepthMap& map = document->getDepth();
        if (!renderer.render(map.data(), map.getWidth(), map.getHeight(), lighting)) {
            error = "ışıklandırma hesaplanamadı";
            return false;
        }

        // Çalışma alanıyla aynı birleştirme: float RGBA (0-1), satır 0 alt kenar.
        const std::size_t pixels = static_cast<std::size_t>(image->width) * image->height;
        std::vector<float> rgba(pixels * 4);
        for (int y = 0; y < image->height; ++y) {
            const float* in = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
            float* out = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
            for (int x = 0; x < image->width; ++x) {
                for (int c = 0; c < 3; ++c) out[x * 4 + c] = in[x * 3 + c];
                out[x * 4 + 3] = 1.0f;
            }
        }
        Kivilcim::Core::Cuda::CudaBuffer<float> buffer;
        buffer.resizeDiscard(rgba.size());
        buffer.copyFromHost(rgba.data(), rgba.size());
        OperationWrapper::applyLightingRgba(buffer.data(), image->width, image->height, renderer.shade(), renderer.specular(),
                                            renderer.getWidth(), renderer.getHeight(), 1.0f);
        buffer.copyToHost(rgba.data(), rgba.size());
        for (int y = 0; y < image->height; ++y) {
            const float* in = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
            float* out = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
            for (int x = 0; x < image->width; ++x) {
                for (int c = 0; c < 3; ++c) out[x * 3 + c] = in[x * 4 + c];
            }
        }
        return true;
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

ImageHandle CudaImageBackend::depthToImage(const Kscript::DepthSpec& depth, ImageHandle reference, std::string& error) {
    const std::unique_ptr<Kdepth::DepthLayerDocument> document = buildDepth(depth, error);
    if (!document) return NO_IMAGE;
    try {
        std::vector<float> values;
        document->getDepth().download(values);
        const int sourceWidth = document->getWidth();
        const int sourceHeight = document->getHeight();

        // Boyut: referans resim, yoksa tahmin kaynağı, o da yoksa çalışma boyutu.
        const Image* size = find(reference);
        if (size == nullptr) size = find(depth.estimatedFrom);
        Image result;
        result.width = size != nullptr ? size->width : sourceWidth;
        result.height = size != nullptr ? size->height : sourceHeight;
        result.rgb.resize(static_cast<std::size_t>(result.width) * result.height * CHANNELS);
        for (int y = 0; y < result.height; ++y) {
            // Derinlik satır 0 alt kenar: v ters çevrilir.
            const float v = 1.0f - (y + 0.5f) / result.height;
            for (int x = 0; x < result.width; ++x) {
                const float value = sampleBilinear(values, sourceWidth, sourceHeight, (x + 0.5f) / result.width, v);
                const float gray = std::clamp(value, 0.0f, 1.0f);
                float* pixel = &result.rgb[(static_cast<std::size_t>(y) * result.width + x) * CHANNELS];
                pixel[0] = pixel[1] = pixel[2] = gray;
            }
        }
        return store(std::move(result));
    } catch (const std::exception& exception) {
        error = exception.what();
        return NO_IMAGE;
    }
}

} // namespace Kheadless
