#include "Headless/CudaImageBackend.h"

#include "Headless/MaskRaster.h"

#include "Cuda/CudaBuffer.cuh"
#include "Depth/DepthLayerDocument.h"
#include "Depth/DepthMap.h"
#include "Depth/HeuristicDepthEstimator.h"
#include "EngineFactory/EngineFactory.cuh"
#include "Export/ImageExporter.h"
#include "Lighting/LightingRenderer.h"
#include "OperationWrapper.cuh"
#include "Text/TextRasterizer.h"
#include "stb_image.h"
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
#include <sstream>

namespace Kheadless {

namespace {

using Kscript::CommandId;
using Kscript::ImageHandle;
using Kscript::NO_IMAGE;

constexpr int CHANNELS = 3;
constexpr float WHITE_BALANCE_SCALE = 0.15f / 100.0f;   // AdjustmentPipeline ile aynı

std::filesystem::path fromUtf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

Kio::ExportFormat exportFormat(std::string name) {
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (name == "jpeg" || name == "jpg") return Kio::ExportFormat::JPEG;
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
    // UTF-8 yol: dosya akışla okunur (stb'nin fopen'ı Türkçe karakterli yolu açamaz).
    std::ifstream file(fromUtf8(pathUtf8), std::ios::binary);
    if (!file) {
        error = "dosya açılamadı";
        return NO_IMAGE;
    }
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    int width = 0, height = 0, components = 0;
    unsigned char* pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height, &components, CHANNELS);
    if (pixels == nullptr) {
        error = stbi_failure_reason() ? stbi_failure_reason() : "çözülemedi";
        return NO_IMAGE;
    }
    Image image;
    image.width = width;
    image.height = height;
    image.rgb.assign(pixels, pixels + static_cast<std::size_t>(width) * height * CHANNELS);
    stbi_image_free(pixels);
    return store(std::move(image));
}

bool CudaImageBackend::save(ImageHandle handle, const std::string& pathUtf8, const std::string& format, int quality,
                            std::string& error) {
    const Image* image = find(handle);
    if (image == nullptr) {
        error = "geçersiz resim";
        return false;
    }
    // Kio::ImageExporter float RGBA, alt satır önce bekler.
    std::vector<float> rgba(static_cast<std::size_t>(image->width) * image->height * 4);
    for (int y = 0; y < image->height; ++y) {
        const unsigned char* in = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
        float* out = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
        for (int x = 0; x < image->width; ++x) {
            out[x * 4 + 0] = in[x * 3 + 0] / 255.0f;
            out[x * 4 + 1] = in[x * 3 + 1] / 255.0f;
            out[x * 4 + 2] = in[x * 3 + 2] / 255.0f;
            out[x * 4 + 3] = 1.0f;
        }
    }
    std::error_code ignored;
    std::filesystem::create_directories(fromUtf8(pathUtf8).parent_path(), ignored);
    return Kio::ImageExporter::exportImage(rgba, image->width, image->height, {}, exportFormat(format), image->width,
                                           image->height, quality, false, 72, pathUtf8, error);
}

ImageHandle CudaImageBackend::copy(ImageHandle handle) {
    const Image* image = find(handle);
    return image == nullptr ? NO_IMAGE : store(*image);
}

void CudaImageBackend::release(ImageHandle handle) {
    images.erase(handle);
}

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
        vision.uploadFrame(previous->rgb.data());
        vision.applyOpticalFlowLucasKanade(1.0f);
    }

    vision.uploadFrame(image.rgb.data());

    switch (command) {
        case CommandId::BRIGHTNESS:    vision.applyBrightnessRgb(number(0)); break;
        case CommandId::CONTRAST:      vision.applyContrastRgb(number(0), 0.5f); break;
        case CommandId::SATURATION:    vision.rgbToHsv().applySaturation(number(0)).hsvToRgb(); break;
        case CommandId::HUE:           vision.rgbToHsv().applyHueShift(number(0)).hsvToRgb(); break;
        case CommandId::EXPOSURE:      vision.applyExposure(number(0)); break;
        case CommandId::GAMMA:         vision.applyGammaRgb(1.0f / std::fmax(number(0), 0.01f)); break;   // kaydırıcıyla aynı yön
        case CommandId::WHITE_BALANCE:
            if (number(0) != 0.0f) vision.applyTemperature(number(0) * WHITE_BALANCE_SCALE);
            if (number(1) != 0.0f) vision.applyTint(number(1) * WHITE_BALANCE_SCALE);
            break;
        case CommandId::SHADOWS:       vision.applyShadowsHighlightsRgb(number(0), 0.0f); break;
        case CommandId::HIGHLIGHTS:    vision.applyShadowsHighlightsRgb(0.0f, number(0)); break;
        case CommandId::BLUR:          vision.applyBoxBlur(static_cast<int>(std::lround(number(0)))); break;
        case CommandId::GAUSSIAN_BLUR: vision.applyGaussianBlur5x5(); break;
        case CommandId::SHARPEN:       vision.applySharpen(number(0)); break;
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
                const unsigned char value = static_cast<unsigned char>(std::clamp(values[i], 0.0f, 1.0f) * 255.0f + 0.5f);
                image.rgb[i * 3 + 0] = image.rgb[i * 3 + 1] = image.rgb[i * 3 + 2] = value;
            }
            return true;
        }
        default:
            error = "bu komut GPU'da yürütülmez";
            return false;
    }

    vision.downloadFrame(image.rgb.data());
    return true;
}

ImageHandle CudaImageBackend::apply(CommandId command, ImageHandle handle, const Kscript::CallArguments& arguments,
                                    std::string& error) {
    if (!arguments.mask) return applyUnmasked(command, handle, arguments, error);

    // Maskeli: kopyada uygula, kapsamayla özgüne karıştır.
    Image* source = find(handle);
    if (source == nullptr) {
        error = "geçersiz resim";
        return NO_IMAGE;
    }
    const ImageHandle working = store(*source);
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
    const std::vector<float> coverage = MaskRaster::rasterize(*arguments.mask, source->width, source->height);
    for (std::size_t i = 0; i < coverage.size(); ++i) {
        const float amount = coverage[i];
        if (amount <= 0.0f) continue;
        for (int c = 0; c < CHANNELS; ++c) {
            unsigned char& out = source->rgb[i * CHANNELS + c];
            out = static_cast<unsigned char>(out * (1.0f - amount) + processed->rgb[i * CHANNELS + c] * amount + 0.5f);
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
            scaled.width = width;
            scaled.height = height;
            scaled.rgb.resize(static_cast<std::size_t>(width) * height * CHANNELS);
            stbir_resize_uint8_srgb(source->rgb.data(), source->width, source->height, 0, scaled.rgb.data(), width, height, 0,
                                    CHANNELS, STBIR_ALPHA_CHANNEL_NONE, 0);
            *source = std::move(scaled);
            return handle;
        }
        if (command == CommandId::BLEND) {
            const Image* overlay = find(arguments.images.empty() ? NO_IMAGE : arguments.images[0]);
            if (overlay == nullptr) {
                error = "harmanlanacak resim yok";
                return NO_IMAGE;
            }
            std::vector<unsigned char> matched;
            const unsigned char* other = overlay->rgb.data();
            if (overlay->width != source->width || overlay->height != source->height) {
                matched.resize(source->rgb.size());
                stbir_resize_uint8_srgb(overlay->rgb.data(), overlay->width, overlay->height, 0, matched.data(), source->width,
                                        source->height, 0, CHANNELS, STBIR_ALPHA_CHANNEL_NONE, 0);
                other = matched.data();
            }
            const float amount = std::clamp(static_cast<float>(arguments.numbers.size() > 1 ? arguments.numbers[1] : 0.5), 0.0f, 1.0f);
            for (std::size_t i = 0; i < source->rgb.size(); ++i) {
                source->rgb[i] = static_cast<unsigned char>(source->rgb[i] * (1.0f - amount) + other[i] * amount + 0.5f);
            }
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

bool CudaImageBackend::composeText(ImageHandle handle, const Kscript::TextSpec& text, std::string& error) {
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
    for (int y = 0; y < image->height; ++y) {
        const unsigned char* in = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
        unsigned char* out = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
        for (int x = 0; x < image->width; ++x) {
            const float alpha = in[x * 4 + 3] / 255.0f;
            if (alpha <= 0.0f) continue;
            for (int c = 0; c < CHANNELS; ++c) {
                out[x * 3 + c] = static_cast<unsigned char>(out[x * 3 + c] * (1.0f - alpha) + in[x * 4 + c] * alpha + 0.5f);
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
            std::vector<unsigned char> flipped(image->rgb.size());
            const std::size_t rowBytes = static_cast<std::size_t>(image->width) * CHANNELS;
            for (int y = 0; y < image->height; ++y) {
                std::copy_n(&image->rgb[static_cast<std::size_t>(y) * rowBytes], rowBytes,
                            &flipped[static_cast<std::size_t>(image->height - 1 - y) * rowBytes]);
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
            const unsigned char* in = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
            float* out = &rgba[static_cast<std::size_t>(image->height - 1 - y) * image->width * 4];
            for (int x = 0; x < image->width; ++x) {
                for (int c = 0; c < 3; ++c) out[x * 4 + c] = in[x * 3 + c] / 255.0f;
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
            unsigned char* out = &image->rgb[static_cast<std::size_t>(y) * image->width * CHANNELS];
            for (int x = 0; x < image->width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    out[x * 3 + c] = static_cast<unsigned char>(std::clamp(in[x * 4 + c], 0.0f, 1.0f) * 255.0f + 0.5f);
                }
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
                const unsigned char gray = static_cast<unsigned char>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
                unsigned char* pixel = &result.rgb[(static_cast<std::size_t>(y) * result.width + x) * CHANNELS];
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
