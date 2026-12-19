#ifndef KIVILCIM_UI_PROCESSING_LAYERADJUSTMENTS_H
#define KIVILCIM_UI_PROCESSING_LAYERADJUSTMENTS_H

#include "Data/WorkspaceStateData.h"
#include "Render/AdjustmentRegistry.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace Kui {

    // Katmana bağlı ayarlar (Kdata::LayerAdjustment) için ortak işlemler.
    // Sağ araç paneli, Filtreler menüsü, katmanlar paneli ve özellikler paneli
    // aynı kuralları kullanır:
    //   - Ayar seçili katmana eklenir ve katmanlar panelinde onun alt öğesi olur.
    //   - Fiziksel (DEPTH) katmana ve kilitli katmana ayar eklenmez.
    //   - Seçim varsa ayar o seçimle maskelenir (yalnızca seçili alana uygulanır).
    //   - Aynı türden ve aynı maskeli ayar varsa yenisi eklenmez, var olan seçilir.
    class LayerAdjustments {
    public:
        static bool canAdjust(const Kdata::LayerData& layers) {
            if (!layers.hasActiveLayer()) return false;
            const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
            return layer.type != Kdata::LayerType::DEPTH && layer.type != Kdata::LayerType::LIGHT &&
                   layer.type != Kdata::LayerType::MATERIAL && !layer.isLocked;
        }

        // Aktif katmanın seçili ayarı; yoksa nullptr.
        static Kdata::LayerAdjustment* findActive(Kdata::LayerData& layers) {
            if (!layers.hasActiveLayer() || layers.activeAdjustmentId < 0) return nullptr;
            for (Kdata::LayerAdjustment& adjustment : layers.layers[layers.activeLayerIndex].adjustments) {
                if (adjustment.id == layers.activeAdjustmentId) return &adjustment;
            }
            return nullptr;
        }

        // Aktif katmanda bu türden (ve aynı maskeli) ayar varsa seçer, yoksa ekler.
        // Seçim varsa yeni ayar onunla maskelenir. Özellikler paneli açılır.
        static bool selectOrAdd(Kdata::WorkspaceStateData& state, Kdata::AdjustmentTool type) {
            Kdata::LayerData& layers = state.layers;
            if (type == Kdata::AdjustmentTool::NONE || !layers.hasActiveLayer()) return false;

            const bool masked = state.selection.hasSelection();
            const float feather = masked ? state.tools.selectionCtx.feather : 0.0f;

            Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
            for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
                const bool sameMask = masked
                    ? adjustment.maskShapes == state.selection.shapes && adjustment.maskFeather == feather
                    : !adjustment.hasMask();
                if (adjustment.type == type && sameMask) {
                    select(state, layers.activeLayerIndex, adjustment.id);
                    return true;
                }
            }

            if (!canAdjust(layers)) return false;

            Kdata::LayerAdjustment adjustment;
            adjustment.id = layers.nextAdjustmentId++;
            adjustment.type = type;
            if (masked) {
                adjustment.maskShapes = state.selection.shapes;
                adjustment.maskFeather = feather;
            }
            layer.adjustments.push_back(adjustment);
            select(state, layers.activeLayerIndex, adjustment.id);
            return true;
        }

        static void select(Kdata::WorkspaceStateData& state, int layerIndex, int adjustmentId) {
            Kdata::LayerData& layers = state.layers;
            if (layerIndex < 0 || layerIndex >= static_cast<int>(layers.layers.size())) return;

            layers.activeLayerIndex = layerIndex;
            layers.activeAdjustmentId = adjustmentId;
            state.tools.activeAdjustment = Kdata::AdjustmentTool::NONE;
            for (const Kdata::LayerAdjustment& adjustment : layers.layers[layerIndex].adjustments) {
                if (adjustment.id == adjustmentId) {
                    state.tools.activeAdjustment = adjustment.type;
                    state.tools.activeCanvasTool = Kdata::CanvasTool::NONE;
                }
            }
        }

        // Katmanın kendisini seçer (ayar seçimi ve özellikler paneli kapanır).
        static void selectLayer(Kdata::WorkspaceStateData& state, int layerIndex) {
            state.layers.activeLayerIndex = layerIndex;
            state.layers.activeAdjustmentId = -1;
            state.tools.activeAdjustment = Kdata::AdjustmentTool::NONE;
        }

        static void deselect(Kdata::WorkspaceStateData& state) {
            state.layers.activeAdjustmentId = -1;
            state.tools.activeAdjustment = Kdata::AdjustmentTool::NONE;
        }

        static bool removeActive(Kdata::WorkspaceStateData& state) {
            Kdata::LayerData& layers = state.layers;
            if (!layers.hasActiveLayer() || layers.activeAdjustmentId < 0) return false;

            auto& list = layers.layers[layers.activeLayerIndex].adjustments;
            const auto it = std::find_if(list.begin(), list.end(), [&](const Kdata::LayerAdjustment& adjustment) {
                return adjustment.id == layers.activeAdjustmentId;
            });
            if (it == list.end()) return false;

            list.erase(it);
            deselect(state);
            return true;
        }

        // Seçili ayarın maskesini aktif seçimle değiştirir (seçim yoksa bir şey yapmaz).
        static bool setMaskFromSelection(Kdata::WorkspaceStateData& state) {
            Kdata::LayerAdjustment* adjustment = findActive(state.layers);
            if (adjustment == nullptr || !state.selection.hasSelection()) return false;
            adjustment->maskShapes = state.selection.shapes;
            adjustment->maskFeather = state.tools.selectionCtx.feather;
            return true;
        }

        // Seçili ayarın maskesini kaldırır: ayar tüm katmana uygulanır.
        static bool clearMask(Kdata::WorkspaceStateData& state) {
            Kdata::LayerAdjustment* adjustment = findActive(state.layers);
            if (adjustment == nullptr || !adjustment->hasMask()) return false;
            adjustment->maskShapes.clear();
            adjustment->maskFeather = 0.0f;
            return true;
        }

        // Ayarı etkisiz değerlerine döndürür (yalnızca türüne ait alanlar).
        static void reset(Kdata::LayerAdjustment& adjustment) {
            adjustment.params = Kdata::AdjustmentContext{};
        }

        // Görünür ayarların içeriğinden imza (değişince yeniden işlenir).
        static std::uint64_t signature(const std::vector<Kdata::LayerAdjustment>& adjustments) {
            std::uint64_t hash = 1469598103934665603ull;
            auto mix = [&](std::uint64_t value) {
                hash ^= value;
                hash *= 1099511628211ull;
            };
            auto mixFloat = [&](float value) {
                std::uint32_t bits = 0;
                static_assert(sizeof(bits) == sizeof(value));
                std::memcpy(&bits, &value, sizeof(bits));
                mix(bits);
            };
            for (const Kdata::LayerAdjustment& a : adjustments) {
                if (!a.isVisible) continue;
                mix(static_cast<std::uint64_t>(a.type) + 1);
                const Kdata::AdjustmentContext& p = a.params;
                for (float value : {p.brightness, p.contrast, p.temperature, p.tint, p.hue, p.saturation,
                                    p.lightness, p.exposure, p.gamma, p.shadows, p.highlights, p.blur, p.sharpen}) {
                    mixFloat(value);
                }
                if (a.hasMask()) mix(Kutil::selectionSignature(a.maskShapes, a.maskFeather));
            }
            return hash;
        }

        // Ayarın kayıt defterindeki kimliği (Krender::AdjustmentRegistry); bilinmeyen türde boş.
        static const char* registryId(Kdata::AdjustmentTool type) {
            switch (type) {
                case Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST: return Krender::AdjustmentIds::BRIGHTNESS_CONTRAST;
                case Kdata::AdjustmentTool::COLOR_BALANCE:       return Krender::AdjustmentIds::COLOR_BALANCE;
                case Kdata::AdjustmentTool::EXPOSURE_GAMMA:      return Krender::AdjustmentIds::EXPOSURE_GAMMA;
                case Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS:  return Krender::AdjustmentIds::SHADOWS_HIGHLIGHTS;
                case Kdata::AdjustmentTool::HUE_SATURATION:      return Krender::AdjustmentIds::HUE_SATURATION;
                case Kdata::AdjustmentTool::BLUR_SHARPEN:        return Krender::AdjustmentIds::BLUR_SHARPEN;
                default:                                         return "";
            }
        }

        // Ayarın parametreleri, kayıt defterindeki tanımın sırasıyla.
        static Krender::AdjustmentValues registryValues(const Kdata::LayerAdjustment& adjustment) {
            const Kdata::AdjustmentContext& a = adjustment.params;
            switch (adjustment.type) {
                case Kdata::AdjustmentTool::BRIGHTNESS_CONTRAST: return {a.brightness, a.contrast, 0.0f, 0.0f};
                case Kdata::AdjustmentTool::COLOR_BALANCE:       return {a.temperature, a.tint, 0.0f, 0.0f};
                case Kdata::AdjustmentTool::EXPOSURE_GAMMA:      return {a.exposure, a.gamma, 0.0f, 0.0f};
                case Kdata::AdjustmentTool::SHADOWS_HIGHLIGHTS:  return {a.shadows, a.highlights, 0.0f, 0.0f};
                case Kdata::AdjustmentTool::HUE_SATURATION:      return {a.hue, a.saturation, a.lightness, 0.0f};
                case Kdata::AdjustmentTool::BLUR_SHARPEN:        return {a.blur, a.sharpen, 0.0f, 0.0f};
                default:                                         return {};
            }
        }

        static bool hasVisible(const std::vector<Kdata::LayerAdjustment>& adjustments) {
            return std::any_of(adjustments.begin(), adjustments.end(),
                               [](const Kdata::LayerAdjustment& adjustment) { return adjustment.isVisible; });
        }
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LAYERADJUSTMENTS_H
