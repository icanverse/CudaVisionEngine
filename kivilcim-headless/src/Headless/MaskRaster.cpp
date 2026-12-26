#include "Headless/MaskRaster.h"

#include "Import/ImageReader.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace Kheadless {

namespace {

using Kscript::MaskNode;

constexpr int SAMPLES = 4;   // eksen başına alt örnek

// Şekil kapsaması: satır satır, her alt örnek satırında kenar kesişimleri bulunur (çift-tek kuralı).
void rasterizePolygon(const std::vector<float>& points, int width, int height, std::vector<float>& coverage) {
    const std::size_t count = points.size() / 2;
    if (count < 3) return;
    std::vector<float> crossings;
    std::vector<float> row(static_cast<std::size_t>(width));
    const float weight = 1.0f / (SAMPLES * SAMPLES);

    float minY = 1.0f, maxY = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        minY = std::min(minY, points[i * 2 + 1]);
        maxY = std::max(maxY, points[i * 2 + 1]);
    }
    const int firstRow = std::clamp(static_cast<int>(std::floor(minY * height)), 0, height);
    const int lastRow = std::clamp(static_cast<int>(std::ceil(maxY * height)), 0, height);

    for (int y = firstRow; y < lastRow; ++y) {
        std::fill(row.begin(), row.end(), 0.0f);
        for (int sy = 0; sy < SAMPLES; ++sy) {
            const float py = (y + (sy + 0.5f) / SAMPLES) / height;
            crossings.clear();
            for (std::size_t i = 0; i < count; ++i) {
                const float x0 = points[i * 2], y0 = points[i * 2 + 1];
                const std::size_t j = (i + 1) % count;
                const float x1 = points[j * 2], y1 = points[j * 2 + 1];
                if ((y0 <= py) == (y1 <= py)) continue;
                crossings.push_back((x0 + (py - y0) / (y1 - y0) * (x1 - x0)) * width);
            }
            std::sort(crossings.begin(), crossings.end());
            for (std::size_t k = 0; k + 1 < crossings.size(); k += 2) {
                // [a, b) aralığını alt örnek sütunlarıyla kapla
                const float a = crossings[k];
                const float b = crossings[k + 1];
                const int startX = std::max(0, static_cast<int>(std::floor(a)));
                const int endX = std::min(width - 1, static_cast<int>(std::ceil(b)));
                for (int x = startX; x <= endX; ++x) {
                    int inside = 0;
                    for (int sx = 0; sx < SAMPLES; ++sx) {
                        const float px = x + (sx + 0.5f) / SAMPLES;
                        if (px >= a && px < b) ++inside;
                    }
                    row[static_cast<std::size_t>(x)] += inside * weight;
                }
            }
        }
        float* out = &coverage[static_cast<std::size_t>(y) * width];
        for (int x = 0; x < width; ++x) out[x] = std::min(1.0f, row[static_cast<std::size_t>(x)]);
    }
}

std::vector<float> ellipsePolygon(float left, float top, float right, float bottom, int width, int height) {
    const float cx = (left + right) * 0.5f, cy = (top + bottom) * 0.5f;
    const float rx = std::fabs(right - left) * 0.5f, ry = std::fabs(bottom - top) * 0.5f;
    const int segments = std::clamp(static_cast<int>((rx * width + ry * height) * 0.75f), 32, 720);
    std::vector<float> points;
    points.reserve(static_cast<std::size_t>(segments) * 2);
    for (int i = 0; i < segments; ++i) {
        const float angle = 6.28318530718f * i / segments;
        points.push_back(cx + rx * std::cos(angle));
        points.push_back(cy + ry * std::sin(angle));
    }
    return points;
}

void boxBlur(std::vector<float>& values, int width, int height, int radius) {
    if (radius <= 0) return;
    std::vector<float> temporary(values.size());
    const float norm = 1.0f / static_cast<float>(2 * radius + 1);
    const auto pass = [&](const std::vector<float>& in, std::vector<float>& out, bool horizontal) {
        const int length = horizontal ? width : height;
        const int lines = horizontal ? height : width;
        for (int line = 0; line < lines; ++line) {
            const auto index = [&](int i) {
                return horizontal ? static_cast<std::size_t>(line) * width + i : static_cast<std::size_t>(i) * width + line;
            };
            const auto at = [&](int i) { return in[index(std::clamp(i, 0, length - 1))]; };   // kenar uzatılır
            float sum = 0.0f;
            for (int i = -radius; i <= radius; ++i) sum += at(i);
            for (int i = 0; i < length; ++i) {
                out[index(i)] = sum * norm;
                sum += at(i + radius + 1) - at(i - radius);
            }
        }
    };
    for (int iteration = 0; iteration < 3; ++iteration) {
        pass(values, temporary, true);
        pass(temporary, values, false);
    }
}

std::vector<float> evaluate(const MaskNode& node, int width, int height) {
    const std::size_t size = static_cast<std::size_t>(width) * height;
    std::vector<float> coverage;
    switch (node.kind) {
        case MaskNode::Kind::BOX:
        case MaskNode::Kind::ELLIPSE:
        case MaskNode::Kind::FREEFORM: {
            coverage.assign(size, 0.0f);
            if (node.kind == MaskNode::Kind::FREEFORM) {
                rasterizePolygon(node.values, width, height, coverage);
            } else if (node.values.size() >= 4) {
                const float left = std::min(node.values[0], node.values[2]), right = std::max(node.values[0], node.values[2]);
                const float top = std::min(node.values[1], node.values[3]), bottom = std::max(node.values[1], node.values[3]);
                const std::vector<float> points = node.kind == MaskNode::Kind::BOX
                                                      ? std::vector<float>{left, top, right, top, right, bottom, left, bottom}
                                                      : ellipsePolygon(left, top, right, bottom, width, height);
                rasterizePolygon(points, width, height, coverage);
            }
            return coverage;
        }
        case MaskNode::Kind::IMAGE: {
            Kio::FloatImage image;
            std::string error;
            if (!Kio::ImageReader::read(node.file, 3, false, image, error)) {
                throw std::runtime_error("maske resmi okunamadı: " + node.file + " (" + error + ")");
            }
            std::vector<float> gray(static_cast<std::size_t>(image.width) * image.height);
            for (std::size_t i = 0; i < gray.size(); ++i) {
                gray[i] = std::clamp((image.pixels[i * 3] + image.pixels[i * 3 + 1] + image.pixels[i * 3 + 2]) / 3.0f, 0.0f, 1.0f);
            }
            if (image.width == width && image.height == height) return gray;
            coverage.resize(size);
            stbir_resize_float(gray.data(), image.width, image.height, 0, coverage.data(), width, height, 0, 1);
            for (float& value : coverage) value = std::clamp(value, 0.0f, 1.0f);   // süzgeç taşması
            return coverage;
        }
        case MaskNode::Kind::PIXELS: {
            if (node.pixels.empty()) return std::vector<float>(size, 0.0f);
            if (node.pixelWidth == width && node.pixelHeight == height) return node.pixels;
            coverage.resize(size);
            stbir_resize_float(node.pixels.data(), node.pixelWidth, node.pixelHeight, 0, coverage.data(), width, height, 0, 1);
            for (float& value : coverage) value = std::clamp(value, 0.0f, 1.0f);
            return coverage;
        }
        case MaskNode::Kind::INVERT:
            coverage = node.first ? evaluate(*node.first, width, height) : std::vector<float>(size, 0.0f);
            for (float& value : coverage) value = 1.0f - value;
            return coverage;
        case MaskNode::Kind::FEATHER: {
            coverage = node.first ? evaluate(*node.first, width, height) : std::vector<float>(size, 0.0f);
            const float pixels = node.values.empty() ? 0.0f : node.values[0];
            boxBlur(coverage, width, height, static_cast<int>(std::lround(pixels * 0.5f)));
            return coverage;
        }
        case MaskNode::Kind::UNION:
        case MaskNode::Kind::SUBTRACT:
        case MaskNode::Kind::INTERSECT: {
            coverage = node.first ? evaluate(*node.first, width, height) : std::vector<float>(size, 0.0f);
            const std::vector<float> other = node.second ? evaluate(*node.second, width, height) : std::vector<float>(size, 0.0f);
            for (std::size_t i = 0; i < size; ++i) {
                if (node.kind == MaskNode::Kind::UNION) coverage[i] = std::max(coverage[i], other[i]);
                else if (node.kind == MaskNode::Kind::SUBTRACT) coverage[i] = coverage[i] * (1.0f - other[i]);
                else coverage[i] = std::min(coverage[i], other[i]);
            }
            return coverage;
        }
    }
    return std::vector<float>(size, 0.0f);
}

} // namespace

std::vector<float> MaskRaster::rasterize(const Kscript::MaskNode& mask, int width, int height) {
    if (width <= 0 || height <= 0) return {};
    return evaluate(mask, width, height);
}

} // namespace Kheadless
