#ifndef KIVILCIM_UI_PROCESSING_LAYERADJUSTMENTS_H
#define KIVILCIM_UI_PROCESSING_LAYERADJUSTMENTS_H

#include "Data/LayerTree.h"
#include "Data/WorkspaceStateData.h"
#include "Render/AdjustmentPreset.h"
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

        // Belgede derinlik katmanı ya da derinlik kullanan ayar var mı. İkisi de yoksa yeni eklenen için derinlik
        // yapay zekâyla çıkarılabilir; varsa çıkarmak var olan görünümü değiştirir, kullanıcıya bırakılır.
        static bool hasDepthLayer(const Kdata::LayerData& layers) {
            return std::any_of(layers.layers.begin(), layers.layers.end(), [](const Kdata::Layer& layer) { return layer.type == Kdata::LayerType::DEPTH; });
        }
        static bool usesDepth(const Kdata::LayerData& layers) {
            for (const Kdata::Layer& layer : layers.layers) {
                for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
                    const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(adjustment);
                    if (definition != nullptr && definition->usesDepth()) return true;
                }
            }
            return false;
        }

        // Seçim, aktif katmanın kendi uzayında (dönüştürülmüş katmanda ayar maskesi katmanla birlikte taşınır).
        static std::vector<Kutil::SelectionShape> selectionForLayer(const Kdata::WorkspaceStateData& state) {
            std::vector<Kutil::SelectionShape> shapes = state.selection.shapes;
            const float aspect = static_cast<float>(std::max(state.project.projectWidth, 1)) / static_cast<float>(std::max(state.project.projectHeight, 1));
            const Kutil::TransformChain chain = Kdata::LayerTree::transformChain(state.layers, state.layers.activeLayerIndex, aspect);
            if (chain.isIdentity() || Kutil::hasRasterShape(shapes)) return shapes;   // piksel seçimini MaskOperations dönüştürür
            const int divisions = chain.isAffine() ? 1 : 16;   // bükmede düz kenar eğrilir
            for (Kutil::SelectionShape& shape : shapes) {
                std::vector<Kutil::RoiPoint> points;
                for (std::size_t i = 0; i < shape.points.size(); ++i) {
                    const Kutil::RoiPoint& a = shape.points[i];
                    const Kutil::RoiPoint& b = shape.points[(i + 1) % shape.points.size()];
                    const int parts = shape.points.size() > 64 ? 1 : divisions;
                    for (int part = 0; part < parts; ++part) {
                        const float t = static_cast<float>(part) / parts;
                        points.push_back(chain.unmap({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}));
                    }
                }
                shape.points = std::move(points);
            }
            return shapes;
        }

        // Aktif katmanda bu türden (ve aynı maskeli) ayar varsa seçer, yoksa ekler.
        // Seçim varsa yeni ayar onunla maskelenir. Özellikler paneli açılır.
        // kind: ayar kayıt defterindeki kimlik (Krender::AdjustmentRegistry).
        static bool selectOrAdd(Kdata::WorkspaceStateData& state, const std::string& kind) {
            Kdata::LayerData& layers = state.layers;
            if (kind.empty() || !layers.hasActiveLayer()) return false;

            const bool masked = state.selection.hasSelection();
            const float feather = masked ? state.tools.selectionCtx.feather : 0.0f;

            const std::vector<Kutil::SelectionShape> maskShapes = masked ? selectionForLayer(state) : std::vector<Kutil::SelectionShape>{};
            const std::uint64_t rasterSource = Kutil::hasRasterShape(maskShapes) ? Kutil::selectionSignature(maskShapes, feather) : 0;
            Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
            for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) {
                const bool sameMask = rasterSource != 0 ? adjustment.pixelMask.exists() && adjustment.maskSource == rasterSource
                    : masked
                    ? !adjustment.pixelMask.exists() && adjustment.maskShapes == maskShapes && adjustment.maskFeather == feather
                    : !adjustment.hasMask();
                if (adjustment.kind == kind && sameMask) {
                    select(state, layers.activeLayerIndex, adjustment.id);
                    return true;
                }
            }

            if (!canAdjust(layers)) return false;
            const bool depthBefore = usesDepth(layers) || hasDepthLayer(layers) ||
                                     (state.pages.valid(state.pages.activeIndex) && state.pages.pages[state.pages.activeIndex].motion.kind != Kdata::PageMotionKind::NONE);

            Kdata::LayerAdjustment adjustment;
            adjustment.id = layers.nextAdjustmentId++;
            adjustment.kind = kind;
            if (masked) {
                adjustment.maskShapes = maskShapes;
                adjustment.maskFeather = feather;
            }
            layer.adjustments.push_back(adjustment);
            select(state, layers.activeLayerIndex, adjustment.id);
            if (!depthBefore && usesDepth(layers)) state.editors.depthWanted = true;
            return true;
        }

        static void select(Kdata::WorkspaceStateData& state, int layerIndex, int adjustmentId) {
            Kdata::LayerData& layers = state.layers;
            if (layerIndex < 0 || layerIndex >= static_cast<int>(layers.layers.size())) return;

            layers.activeLayerIndex = layerIndex;
            layers.activeAdjustmentId = adjustmentId;
            layers.maskEditing = false;
            state.tools.activeAdjustment.clear();
            for (const Kdata::LayerAdjustment& adjustment : layers.layers[layerIndex].adjustments) {
                if (adjustment.id == adjustmentId) {
                    state.tools.activeAdjustment = adjustment.kind;
                    state.tools.activeCanvasTool = Kdata::CanvasTool::NONE;
                }
            }
        }

        // Katmanın kendisini seçer (ayar seçimi ve özellikler paneli kapanır).
        static void selectLayer(Kdata::WorkspaceStateData& state, int layerIndex) {
            state.layers.activeLayerIndex = layerIndex;
            state.layers.activeAdjustmentId = -1;
            state.layers.maskEditing = false;
            state.tools.activeAdjustment.clear();
        }

        static void deselect(Kdata::WorkspaceStateData& state) {
            state.layers.maskEditing = false;
            state.layers.activeAdjustmentId = -1;
            state.tools.activeAdjustment.clear();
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
            adjustment->maskShapes = selectionForLayer(state);
            adjustment->maskFeather = state.tools.selectionCtx.feather;
            adjustment->pixelMask = {};
            state.layers.maskEditing = false;
            return true;
        }

        // Seçili ayarın maskesini kaldırır: ayar tüm katmana uygulanır.
        static bool clearMask(Kdata::WorkspaceStateData& state) {
            Kdata::LayerAdjustment* adjustment = findActive(state.layers);
            if (adjustment == nullptr || !adjustment->hasMask()) return false;
            adjustment->maskShapes.clear();
            adjustment->maskFeather = 0.0f;
            adjustment->pixelMask = {};
            state.layers.maskEditing = false;
            return true;
        }

        // Ayarı etkisiz değerlerine döndürür. Tanımı yoksa (eklenti kurulu değil) değerler korunur.
        static void reset(Kdata::LayerAdjustment& adjustment) {
            if (definition(adjustment) != nullptr) adjustment.params.clear();
        }

        // Değerleri verilen ayarı aktif katmana ekler. Ayarın kimliği; eklenemezse -1 (ayar kayıtlı değil,
        // katmana ayar uygulanamaz). masked: seçim varsa onunla maskelenir.
        static int append(Kdata::WorkspaceStateData& state, const Krender::PresetAdjustment& step, bool masked = true) {
            Kdata::LayerData& layers = state.layers;
            if (!canAdjust(layers) || Krender::AdjustmentRegistry::find(step.id) == nullptr) return -1;
            Kdata::LayerAdjustment adjustment;
            adjustment.id = layers.nextAdjustmentId++;
            adjustment.kind = step.id;
            for (const Krender::PresetAdjustment::Value& value : step.values) {
                if (value.text.empty()) adjustment.setValue(value.key, value.number);
                else adjustment.setText(value.key, value.text);
            }
            if (masked && state.selection.hasSelection()) {
                adjustment.maskShapes = selectionForLayer(state);
                adjustment.maskFeather = state.tools.selectionCtx.feather;
            }
            const int id = adjustment.id;
            layers.layers[layers.activeLayerIndex].adjustments.push_back(std::move(adjustment));
            return id;
        }

        // Ön ayarın ayarlarını aktif katmana ekler (her biri yeni ayar; seçim varsa onunla maskeli).
        // Kayıtlı olmayan ayarlar atlanır. Eklenen ayar sayısı.
        static int applyPreset(Kdata::WorkspaceStateData& state, const Krender::AdjustmentPreset& preset) {
            int added = 0;
            int lastId = -1;
            for (const Krender::PresetAdjustment& step : preset.adjustments) {
                const int id = append(state, step);
                if (id < 0) continue;
                lastId = id;
                ++added;
            }
            if (lastId >= 0) select(state, state.layers.activeLayerIndex, lastId);
            return added;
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
            auto mixText = [&](const std::string& text) {
                for (const char c : text) mix(static_cast<unsigned char>(c));
                mix(0xFF);
            };
            for (const Kdata::LayerAdjustment& a : adjustments) {
                if (!a.isVisible) continue;
                mixText(a.kind);
                // Etkin değerler tanımın sırasıyla (anahtar sırası ve eksik anahtar imzayı değiştirmez).
                const Krender::AdjustmentValues values = registryValues(a);
                for (const float value : values.numbers) mixFloat(value);
                for (const std::string& text : values.texts) mixText(text);
                if (!a.maskShapes.empty()) mix(Kutil::selectionSignature(a.maskShapes, a.maskFeather));
                // İçeriğin sürümü burada bilinmez: AdjustmentPipeline::adjustmentsKey ekler.
                if (a.pixelMask.exists()) mix(static_cast<std::uint64_t>(a.pixelMask.id) * 2 + (a.pixelMask.enabled ? 1 : 0) + 0x5A5A0000ull);
            }
            return hash;
        }

        // Ayarın kayıt defterindeki tanımı; eklentisi kurulu değilse nullptr.
        static const Krender::AdjustmentDefinition* definition(const Kdata::LayerAdjustment& adjustment) {
            return Krender::AdjustmentRegistry::find(adjustment.kind);
        }

        // Ayarın parametreleri, kayıt defterindeki tanımın sırasıyla (verilmeyenler etkisiz değerinde).
        static Krender::AdjustmentValues registryValues(const Kdata::LayerAdjustment& adjustment) {
            const Krender::AdjustmentDefinition* found = definition(adjustment);
            if (found == nullptr) return {};
            Krender::AdjustmentValues values = found->neutralValues();
            for (std::size_t i = 0; i < found->parameters.size(); ++i) {
                const Krender::ParameterDefinition& parameter = found->parameters[i];
                if (!parameter.isText()) values[i] = adjustment.value(parameter.key, values[i]);
                else if (const std::string* text = adjustment.text(parameter.key); text != nullptr && !text->empty()) values.setText(i, *text);
            }
            return values;
        }

        // Ayarın görünen adı; eklentisi yoksa kimliği.
        static std::string displayName(const Kdata::LayerAdjustment& adjustment) {
            const Krender::AdjustmentDefinition* found = definition(adjustment);
            return found != nullptr ? found->displayName() : adjustment.kind;
        }

        static bool hasVisible(const std::vector<Kdata::LayerAdjustment>& adjustments) {
            return std::any_of(adjustments.begin(), adjustments.end(),
                               [](const Kdata::LayerAdjustment& adjustment) { return adjustment.isVisible; });
        }
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LAYERADJUSTMENTS_H
