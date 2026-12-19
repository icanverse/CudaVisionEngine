#include "Processing/MagneticLassoPipeline.h"

#include "Cuda/CudaBuffer.cuh"
#include "OperationWrapper.cuh"
#include "Processing/AdjustmentPipeline.h"
#include "Tools/SelectionTool.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>

namespace Kui {

void MagneticLassoPipeline::reset() {
    liveWire.clear();
    previewFromIndex = -1;
    previewCellX = -1;
    previewCellY = -1;
}

bool MagneticLassoPipeline::buildCostMap(const AdjustmentPipeline& adjustments) {
    const float* rgb = adjustments.getAdjustedRgb();
    const int sourceWidth = adjustments.getProxyWidth();
    const int sourceHeight = adjustments.getProxyHeight();
    if (rgb == nullptr || sourceWidth <= 0 || sourceHeight <= 0) return false;

    const int longSide = std::max(sourceWidth, sourceHeight);
    const float factor = longSide > MAX_COST_SIDE ? static_cast<float>(MAX_COST_SIDE) / longSide : 1.0f;
    const int width = std::max(1, static_cast<int>(std::lround(sourceWidth * factor)));
    const int height = std::max(1, static_cast<int>(std::lround(sourceHeight * factor)));

    try {
        Kivilcim::Core::Cuda::CudaBuffer<float> cost(static_cast<std::size_t>(width) * height);
        OperationWrapper::edgeCostMap(rgb, sourceWidth, sourceHeight, 3, cost.data(), width, height);
        std::vector<float> host(cost.size());
        cost.copyToHost(host.data(), host.size());
        liveWire.setCostMap(std::move(host), width, height);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[MagneticLasso] Kenar haritasi uretilemedi: " << error.what() << "\n";
        liveWire.clear();
        return false;
    }
}

// Normalize iki nokta arası kenara yapışık yol (normalize).
std::vector<Kutil::RoiPoint> MagneticLassoPipeline::route(const Kutil::RoiPoint& from, const Kutil::RoiPoint& to) const {
    if (!liveWire.isReady()) return {from, to};
    const float width = static_cast<float>(liveWire.getWidth());
    const float height = static_cast<float>(liveWire.getHeight());

    std::vector<Kutil::RoiPoint> path = liveWire.shortestPath({from.x * width, from.y * height}, {to.x * width, to.y * height});
    for (Kutil::RoiPoint& point : path) {
        point.x /= width;
        point.y /= height;
    }
    path.front() = from;
    path.back() = to;
    return path;
}

void MagneticLassoPipeline::update(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& adjustments) {
    Kdata::MagneticLassoData& lasso = state.magnetic;

    if (state.tools.activeCanvasTool != Kdata::CanvasTool::SELECT_MAGNETIC || lasso.cancelRequested) {
        if (lasso.active || lasso.cancelRequested) lasso.reset();
        reset();
        return;
    }

    if (lasso.startRequested && lasso.cursorValid) {
        reset();
        buildCostMap(adjustments);   // başarısızsa düz çizgilerle devam eder
        lasso.active = true;
        lasso.path.assign(1, lasso.cursor);
        lasso.anchors.assign(1, 0);
        lasso.preview.clear();
    }

    if (lasso.active) {
        // Önizleme: imleç yeni bir hücreye geçtiyse veya çapa değiştiyse yeniden hesaplanır.
        if (lasso.cursorValid && !lasso.path.empty()) {
            const int cellX = static_cast<int>(lasso.cursor.x * std::max(liveWire.getWidth(), 1));
            const int cellY = static_cast<int>(lasso.cursor.y * std::max(liveWire.getHeight(), 1));
            const int fromIndex = static_cast<int>(lasso.path.size()) - 1;
            if (cellX != previewCellX || cellY != previewCellY || fromIndex != previewFromIndex) {
                lasso.preview = route(lasso.path.back(), lasso.cursor);
                previewCellX = cellX;
                previewCellY = cellY;
                previewFromIndex = fromIndex;
            }
        }

        if (lasso.undoRequested) {
            if (lasso.anchors.size() > 1) {
                lasso.anchors.pop_back();
                lasso.path.resize(lasso.anchors.back() + 1);
                previewFromIndex = -1;
            } else {
                lasso.reset();
                reset();
                return;
            }
        }

        if (lasso.anchorRequested && lasso.preview.size() >= 2) {
            lasso.path.insert(lasso.path.end(), lasso.preview.begin() + 1, lasso.preview.end());
            lasso.anchors.push_back(lasso.path.size() - 1);
            previewFromIndex = -1;
        }

        if (lasso.closeRequested) {
            // Son çapadan başlangıca kenar boyunca kapanır.
            std::vector<Kutil::RoiPoint> closing = route(lasso.path.back(), lasso.path.front());
            std::vector<Kutil::RoiPoint> loop = lasso.path;
            if (closing.size() > 2) loop.insert(loop.end(), closing.begin() + 1, closing.end() - 1);

            // Sadeleştirme maliyet haritası pikselinde yapılır.
            const float width = static_cast<float>(std::max(liveWire.getWidth(), 1));
            const float height = static_cast<float>(std::max(liveWire.getHeight(), 1));
            for (Kutil::RoiPoint& point : loop) { point.x *= width; point.y *= height; }
            loop = Kutil::LiveWire::simplify(loop, SIMPLIFY_TOLERANCE);
            for (Kutil::RoiPoint& point : loop) { point.x /= width; point.y /= height; }

            Kutil::SelectionShape shape;
            shape.points = std::move(loop);
            shape.operation = lasso.operation;
            SelectionTool::commitShape(state, std::move(shape));

            lasso.reset();
            reset();
            return;
        }
    }

    lasso.startRequested = false;
    lasso.anchorRequested = false;
    lasso.undoRequested = false;
}

} // namespace Kui
