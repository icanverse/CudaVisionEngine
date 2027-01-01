#include "Print/PrintLayout.h"

#include <algorithm>

namespace Kio {

PrintSheet PrintLayout::plan(const PrintPaper& portrait, const PrintPaper& landscape, const PrintSettings& settings, float imageWidth, float imageHeight) {
    PrintSheet best;
    float bestScale = -1.0f;
    const int count = std::max(settings.perSheet, 1);
    for (const bool sideways : {false, true}) {
        if (settings.orientation == PrintOrientation::PORTRAIT && sideways) continue;
        if (settings.orientation == PrintOrientation::LANDSCAPE && !sideways) continue;
        const PrintPaper& paper = sideways ? landscape : portrait;
        const float left = std::max(settings.margin, paper.left), top = std::max(settings.margin, paper.top);
        const float right = std::min(paper.width - settings.margin, paper.right), bottom = std::min(paper.height - settings.margin, paper.bottom);
        for (int columns = 1; columns <= count; ++columns) {
            if (count % columns != 0) continue;
            const int rows = count / columns;
            const float width = std::max((right - left - GAP * (columns - 1)) / columns, 1.0f);
            const float height = std::max((bottom - top - GAP * (rows - 1)) / rows, 1.0f);
            const float scale = std::min(width / std::max(imageWidth, 1e-3f), height / std::max(imageHeight, 1e-3f));
            if (scale <= bestScale * 1.001f) continue;
            bestScale = scale;
            best = {sideways, columns, rows, paper, left, top, width, height};
        }
    }
    return best;
}

PrintPlacement PrintLayout::place(const PrintSheet& sheet, int cell, PrintFit fit, float width, float height) {
    width = std::max(width, 1e-3f);
    height = std::max(height, 1e-3f);
    const float cellX = sheet.left + static_cast<float>(cell % sheet.columns) * (sheet.cellWidth + GAP);
    const float cellY = sheet.top + static_cast<float>(cell / sheet.columns) * (sheet.cellHeight + GAP);
    const float horizontal = sheet.cellWidth / width, vertical = sheet.cellHeight / height;
    const float scale = fit == PrintFit::CONTAIN ? std::min(horizontal, vertical) : fit == PrintFit::COVER ? std::max(horizontal, vertical) : 1.0f;
    const float fullWidth = width * scale, fullHeight = height * scale;
    PrintPlacement result;
    result.width = std::min(fullWidth, sheet.cellWidth);
    result.height = std::min(fullHeight, sheet.cellHeight);
    result.x = cellX + (sheet.cellWidth - result.width) * 0.5f;
    result.y = cellY + (sheet.cellHeight - result.height) * 0.5f;
    const float hiddenX = 0.5f * (1.0f - result.width / fullWidth), hiddenY = 0.5f * (1.0f - result.height / fullHeight);
    result.left = hiddenX;
    result.right = 1.0f - hiddenX;
    result.top = hiddenY;
    result.bottom = 1.0f - hiddenY;
    result.clipped = fit == PrintFit::ACTUAL && (hiddenX > 1e-3f || hiddenY > 1e-3f);
    return result;
}

} // namespace Kio
