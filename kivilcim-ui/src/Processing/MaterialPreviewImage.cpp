#include "Processing/MaterialPreviewImage.h"

#include "Processing/AdjustmentPipeline.h"
#include "Runtime/MaterialProgram.h"
#include "TextureUtility/CudaDynamicTexture.cuh"

#include <algorithm>
#include <exception>

namespace Kui {

bool MaterialPreviewImage::capture(const AdjustmentPipeline& pipeline, int maxSide, bool backgroundOnly) {
    const int fullWidth = pipeline.getProxyWidth();
    const int fullHeight = pipeline.getProxyHeight();
    if (!pipeline.isReady() || fullWidth <= 0 || fullHeight <= 0) return false;

    try {
        std::vector<float> full;
        int channels = 4;
        if (backgroundOnly) {
            const float* background = pipeline.getAdjustedRgb();
            if (background == nullptr) return false;
            channels = 3;
            full.resize(static_cast<std::size_t>(fullWidth) * fullHeight * 3);
            Kivilcim::Core::Cuda::CudaBuffer<float> copy(full.size());
            copy.copyFromDevice(background, full.size());
            copy.copyToHost(full.data(), full.size());
        } else if (!pipeline.readComposite(full)) {
            return false;
        }

        // Kutu ortalamasıyla küçültme
        const float scale = std::min(1.0f, static_cast<float>(maxSide) / static_cast<float>(std::max(fullWidth, fullHeight)));
        width = std::max(1, static_cast<int>(static_cast<float>(fullWidth) * scale + 0.5f));
        height = std::max(1, static_cast<int>(static_cast<float>(fullHeight) * scale + 0.5f));
        hostSource.assign(static_cast<std::size_t>(width) * height * 4, 1.0f);
        for (int y = 0; y < height; ++y) {
            const int y0 = static_cast<int>(static_cast<long long>(y) * fullHeight / height);
            const int y1 = std::max(y0 + 1, static_cast<int>(static_cast<long long>(y + 1) * fullHeight / height));
            for (int x = 0; x < width; ++x) {
                const int x0 = static_cast<int>(static_cast<long long>(x) * fullWidth / width);
                const int x1 = std::max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * fullWidth / width));
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int sy = y0; sy < y1; ++sy) {
                    for (int sx = x0; sx < x1; ++sx) {
                        const float* pixel = &full[(static_cast<std::size_t>(sy) * fullWidth + sx) * channels];
                        for (int c = 0; c < channels; ++c) sum[c] += pixel[c];
                    }
                }
                const float count = static_cast<float>((y1 - y0) * (x1 - x0));
                float* target = &hostSource[(static_cast<std::size_t>(y) * width + x) * 4];
                for (int c = 0; c < channels; ++c) target[c] = sum[c] / count;
            }
        }
        source.resizeDiscard(hostSource.size());
        source.copyFromHost(hostSource.data(), hostSource.size());
        return true;
    } catch (const std::exception&) {
        release();
        return false;
    }
}

void MaterialPreviewImage::release() {
    width = height = 0;
    hostSource.clear();
    source.reset();
    result.reset();
    layer.reset();
    parameterBuffer.reset();
}

bool MaterialPreviewImage::render(const Knode::MaterialProgram& program, const std::vector<float>& parameters, float time,
                                  std::unique_ptr<CudaDynamicTexture>& texture, std::string& error) {
    if (empty()) return false;
    try {
        const std::size_t count = hostSource.size();
        layer.resizeDiscard(count);
        result.resizeDiscard(count);
        if (parameterBuffer.size() < std::max<std::size_t>(1, parameters.size())) {
            parameterBuffer.resizeDiscard(std::max<std::size_t>(1, parameters.size()));
        }
        if (!parameters.empty()) parameterBuffer.copyFromHost(parameters.data(), parameters.size());

        if (!program.imageLayer(source.data(), layer.data(), width, height, nullptr, nullptr, 0, 0, {}, parameterBuffer.data(),
                                time, -1, nullptr, error)) {
            return false;
        }
        // Katman kaynağın üstüne opaklığıyla biner (küçük görüntü: CPU yeterli).
        hostLayer.resize(count);
        hostResult.resize(count);
        layer.copyToHost(hostLayer.data(), count);
        for (std::size_t i = 0; i < count; i += 4) {
            const float alpha = static_cast<float>(hostLayer[i + 3]) / 255.0f;
            for (std::size_t c = 0; c < 3; ++c) {
                const float value = static_cast<float>(hostLayer[i + c]) / 255.0f;
                hostResult[i + c] = hostSource[i + c] + (value - hostSource[i + c]) * alpha;
            }
            hostResult[i + 3] = 1.0f;
        }
        result.copyFromHost(hostResult.data(), count);
        if (!texture || texture->getWidth() != width || texture->getHeight() != height) {
            texture = std::make_unique<CudaDynamicTexture>(width, height);
        }
        return texture->updateFromDeviceData(result.data(), 4, 1.0f);
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

} // namespace Kui
