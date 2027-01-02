#include "Processing/DetailPreview.h"

#include "Processing/LayerStack.h"

#include "Cuda/GpuMemory.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace Kui {

namespace {

// Hattın piksel başına VRAM'i (kaynak, birleşim, motor tamponları, doku); her katman ölçeklenmiş bir kopya ekler.
constexpr double BYTES_PER_PIXEL = 130.0;
constexpr double LAYER_BYTES_PER_PIXEL = 8.0;

} // namespace

void DetailPreview::setDisplayProfile(const Krender::ColorProfile* profile) {
    if (profile != nullptr) displayProfile = *profile;
    else displayProfile.reset();
    if (pipeline) pipeline->setDisplayProfile(profile);
    isCurrent = false;
}

void DetailPreview::setPrintProof(const std::vector<float>& table, float warnAbove) {
    proofTable = table;
    proofWarn = warnAbove;
    if (pipeline) pipeline->setPrintProof(table, warnAbove);
    isCurrent = false;
}

void DetailPreview::release() {
    if (decoding.valid()) decoding.wait();
    decoding = {};
    pipeline.reset();
    isCurrent = false;
    hasFailed = false;
}

bool DetailPreview::prepare(const Kdata::WorkspaceStateData& state, int side, int width, int height, std::size_t layerCount) {
    if (pipeline) return true;

    if (!decoding.valid()) {
        const double needed = static_cast<double>(width) * height * (BYTES_PER_PIXEL + LAYER_BYTES_PER_PIXEL * static_cast<double>(layerCount));
        // Gerekirse geçmiş ve gizli katmanlar RAM'e iner; yine sığmazsa keskin görünüm RAM'den çizilip yavaşlamasın.
        if (!Kcore::GpuMemory::makeRoom(static_cast<std::size_t>(needed))) {
            std::cout << "[DetailPreview] VRAM yetersiz, önizleme çözünürlüğünde kalındı\n";
            hasFailed = true;
            return false;
        }
        if (!state.project.imagePath.empty()) {
            decoding = std::async(std::launch::async, [path = state.project.imagePath, side] {
                auto image = std::make_unique<AdjustmentPipeline::DecodedImage>();
                if (!AdjustmentPipeline::decode(path, side, *image)) image.reset();
                return image;
            });
        }
    }

    auto created = std::make_unique<AdjustmentPipeline>();
    bool loaded = false;
    if (decoding.valid()) {
        if (decoding.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        const std::unique_ptr<AdjustmentPipeline::DecodedImage> image = decoding.get();
        loaded = image != nullptr && created->loadDecoded(*image);
    } else {
        loaded = created->loadSolidColor(state.project.projectWidth, state.project.projectHeight, state.project.bgColor, side);
    }
    if (!loaded) {
        hasFailed = true;
        return false;
    }
    created->setDisplayProfile(displayProfile ? &*displayProfile : nullptr);
    created->setPrintProof(proofTable, proofWarn);
    pipeline = std::move(created);
    return true;
}

unsigned int DetailPreview::update(const Kdata::WorkspaceStateData& state, const AdjustmentPipeline& preview, const LayerStack& layerStack,
                                   const LightingPipeline* lighting, MaterialPipeline* material,
                                   bool contentChanged, bool busy, float screenScale, double now) {
    if (contentChanged) isCurrent = false;
    if (contentChanged || busy) quietSince = now;
    if (!preview.isReady() || preview.getProxyWidth() <= 0) return 0;

    const int documentSide = std::max(preview.getDocumentWidth(), preview.getDocumentHeight());
    const int previewSide = std::max(preview.getProxyWidth(), preview.getProxyHeight());
    const int side = std::min(documentSide, MAX_SIDE);
    const float magnification = screenScale * static_cast<float>(preview.getOriginalWidth()) / static_cast<float>(preview.getProxyWidth());
    if (side <= previewSide * 1.1f || magnification < MAGNIFICATION) {
        if (pipeline && now - lastNeeded > KEEP_SECONDS) {
            pipeline.reset();
            isCurrent = false;
        }
        return 0;
    }
    lastNeeded = now;
    if (isCurrent) return pipeline->getTextureId();
    if (hasFailed || now - quietSince < QUIET_SECONDS) return 0;

    const int width = static_cast<int>(std::lround(static_cast<double>(preview.getDocumentWidth()) * side / documentSide));
    const int height = static_cast<int>(std::lround(static_cast<double>(preview.getDocumentHeight()) * side / documentSide));
    if (!prepare(state, side, width, height, state.layers.layers.size())) return 0;

    pipeline->setLightingSource(lighting);
    pipeline->setMaterialSource(material);
    pipeline->render(state.layers, layerStack);
    isCurrent = true;
    return pipeline->getTextureId();
}

} // namespace Kui
