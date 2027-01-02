#include "Tools/LightingEditor.h"
#include "Platform/Locale.h"
#include "Dialogs/DialogFrame.h"
#include "Theme/SircaWidgets.h"

#include "Layers/ToolboxIconButton.h"
#include "Lighting/LightingPresets.h"
#include "Lighting/LightingRenderer.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float SIDE_PANEL_WIDTH = 350.0f;
constexpr float HANDLE_RADIUS = 9.0f;
constexpr float HANDLE_HIT = 12.0f;
constexpr float PI = 3.14159265358979f;

const char* lightTypeName(Klight::LightType type) {
    switch (type) {
        case Klight::LightType::DIRECTIONAL: return tr("Güneş (yönlü)");
        case Klight::LightType::SPOT:        return "Spot";
        default:                             return tr("Nokta");
    }
}

ImU32 lightColor(const Klight::LightSource& light, float alpha = 1.0f) {
    return IM_COL32(static_cast<int>(std::clamp(light.color[0], 0.0f, 1.0f) * 255.0f),
                    static_cast<int>(std::clamp(light.color[1], 0.0f, 1.0f) * 255.0f),
                    static_cast<int>(std::clamp(light.color[2], 0.0f, 1.0f) * 255.0f),
                    static_cast<int>(alpha * 255.0f));
}

// Sırça imzasındaki vurgu renkli bölüm başlığı (Ayarlar ve dosya pencereleriyle aynı).
void sectionTitle(const char* title) {
    Kui::DialogFrame::sectionHeader(title);
}

bool slider(const char* label, const char* id, float* value, float minValue, float maxValue, const char* format) {
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    ImGui::SameLine(118.0f);
    ImGui::SetNextItemWidth(-FLT_MIN);
    return Kui::SircaWidgets::slider(id, value, minValue, maxValue, format);
}

// Güneş okunun ekrandaki ucu: azimut 0 = sağ, 90 = yukarı; boy = cos(yükseklik açısı).
ImVec2 sunTip(const Klight::LightSource& light, const ImVec2& center, float maxLength) {
    const float azimuth = light.azimuth * PI / 180.0f;
    const float length = maxLength * std::cos(std::clamp(light.elevation, 1.0f, 90.0f) * PI / 180.0f);
    return ImVec2(center.x + std::cos(azimuth) * length, center.y - std::sin(azimuth) * length);
}

} // namespace

Kdata::Layer* LightingEditor::editingLayer(Kdata::WorkspaceStateData& state) const {
    for (Kdata::Layer& layer : state.layers.layers) {
        if (layer.id == editingLayerId && layer.type == Kdata::LayerType::LIGHT) return &layer;
    }
    return nullptr;
}

bool LightingEditor::open(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    isOpen = true;
    isNewLayer = false;
    selectedLight = 0;
    draggingHandle = -1;
    editingLayerId = state.editors.lightingCtx.editingLayerId;

    if (editingLayer(state) == nullptr) {
        // Yeni ışık katmanı: seçili fiziksel katmana, yoksa ilk fiziksel katmana bağlanır.
        int depthLayerId = -1;
        const Kdata::LayerData& layers = state.layers;
        if (layers.hasActiveLayer() && layers.layers[layers.activeLayerIndex].type == Kdata::LayerType::DEPTH) {
            depthLayerId = layers.layers[layers.activeLayerIndex].id;
        }
        for (const Kdata::Layer& layer : layers.layers) {
            if (depthLayerId < 0 && layer.type == Kdata::LayerType::DEPTH) depthLayerId = layer.id;
        }
        if (depthLayerId < 0) {
            editingLayerId = -1;
            return false;   // önce fiziksel katman gerekir (pencerede bilgi gösterilir)
        }

        Klight::LightingSettings settings;
        Klight::LightSource light;
        light.x = 0.3f;
        light.y = 0.28f;
        settings.lights.push_back(light);
        if (const Klight::LightingPreset* preset = Klight::LightingPresets::find(state.editors.lightingCtx.preset)) {
            Klight::LightingPresets::apply(*preset, settings);
        }
        state.editors.lightingCtx.preset.clear();

        editingLayerId = layerStack.addLightLayer(state.layers, depthLayerId, settings);
        LayerAdjustments::selectLayer(state, state.layers.activeLayerIndex);
        isNewLayer = true;
    }

    state.editors.lightingCtx.editingLayerId = editingLayerId;
    if (const Kdata::Layer* layer = editingLayer(state)) initialLayer = *layer;
    return editingLayerId >= 0;
}

void LightingEditor::close(Kdata::WorkspaceStateData& state) {
    isOpen = false;
    editingLayerId = -1;
    draggingHandle = -1;
    state.editors.lightingCtx.editingLayerId = -1;
    state.editors.lightingCtx.preset.clear();
    state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
}

void LightingEditor::cancel(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    Kdata::LayerData& layers = state.layers;
    for (int i = 0; i < static_cast<int>(layers.layers.size()); ++i) {
        if (layers.layers[i].id != editingLayerId) continue;
        if (isNewLayer) {
            layers.activeLayerIndex = i;
            layerStack.deleteActiveLayer(layers);
        } else {
            Kdata::Layer& layer = layers.layers[i];
            layer.lighting = initialLayer.lighting;
            layer.lightDepthLayerId = initialLayer.lightDepthLayerId;
            layer.opacity = initialLayer.opacity;
        }
        break;
    }
    close(state);
}

void LightingEditor::render(Kdata::WorkspaceStateData& state, LayerStack& layerStack, ImGuiID viewportId) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::LIGHTING) {
        isOpen = false;
        return;
    }
    if (!isOpen || state.editors.lightingCtx.editingLayerId != editingLayerId) open(state, layerStack);

    const ThemePalette& palette = SircaTheme::palette();
    bool windowOpen = true;
    Kui::DialogFrame::placeEditor(viewportId, ImVec2(1180.0f, 760.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.workspaceBottom);
    const bool visible = ImGui::Begin(tr("Sanal Işık###LightingEditor"), &windowOpen,
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    Kdata::Layer* layer = editingLayer(state);
    if (visible) {
        if (layer == nullptr) {
            ImGui::Dummy(ImVec2(0.0f, 24.0f));
            ImGui::Indent(24.0f);
            ImGui::TextWrapped(tr("Sanal ışık, fiziksel katmanın derinliğini kullanır. Önce bir fiziksel katman oluşturun."));
            ImGui::Dummy(ImVec2(0.0f, 8.0f));
            if (ImGui::Button(tr("Fiziksel katman oluştur..."))) {
                state.editors.isoDepthCtx.editingLayerId = -1;
                state.editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
                isOpen = false;
            }
            ImGui::Unindent(24.0f);
        } else {
            const float canvasWidth = std::max(200.0f, ImGui::GetContentRegionAvail().x - SIDE_PANEL_WIDTH);
            ImGui::BeginChild("LightingCanvas", ImVec2(canvasWidth, 0.0f), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
            renderCanvas(state, *layer);
            ImGui::EndChild();

            ImGui::SameLine(0.0f, 0.0f);
            ImGui::PushStyleColor(ImGuiCol_ChildBg, palette.dockPanelBg);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 10.0f));
            ImGui::BeginChild("LightingSidePanel", ImVec2(0.0f, 0.0f), ImGuiChildFlags_AlwaysUseWindowPadding);
            renderSidePanel(state, layerStack, *layer);
            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();
        }
    }
    ImGui::End();

    if (!windowOpen && state.editors.activeEditor == Kdata::ExclusiveEditor::LIGHTING) {
        if (editingLayer(state) != nullptr) cancel(state, layerStack);
        else close(state);
    }
}

void LightingEditor::renderCanvas(Kdata::WorkspaceStateData& state, Kdata::Layer& layer) {
    const ThemePalette& palette = SircaTheme::palette();
    const ImVec2 canvasMin = ImGui::GetCursorScreenPos();
    const ImVec2 canvasSize = ImGui::GetContentRegionAvail();
    const ImVec2 canvasMax(canvasMin.x + canvasSize.x, canvasMin.y + canvasSize.y);

    ImGui::InvisibleButton("##LightingCanvasHit", ImVec2(std::max(canvasSize.x, 1.0f), std::max(canvasSize.y, 1.0f)));
    const bool hovered = ImGui::IsItemHovered();
    const bool activated = ImGui::IsItemActivated();
    const bool active = ImGui::IsItemActive();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(canvasMin, canvasMax, SircaTheme::u32(palette.canvasBg));

    const float imageWidth = static_cast<float>(std::max(state.project.projectWidth, 1));
    const float imageHeight = static_cast<float>(std::max(state.project.projectHeight, 1));
    const Kutil::CanvasTransform transform(canvasMin.x, canvasMin.y, canvasSize.x, canvasSize.y,
                                           imageWidth, imageHeight, {0.0f, 0.0f, imageWidth, imageHeight}, {});

    // Çalışma alanının canlı sonucu (ışık katmanı dahil)
    const unsigned int texture = state.project.proxyID != 0 ? state.project.proxyID : state.project.textureID;
    if (texture != 0) {
        const auto corners = transform.visibleCornersOnScreen();
        const auto uv = transform.visibleCornersUv();
        drawList->AddImageQuad((ImTextureID)(intptr_t)texture,
                               ImVec2(corners[0].x, corners[0].y), ImVec2(corners[1].x, corners[1].y),
                               ImVec2(corners[2].x, corners[2].y), ImVec2(corners[3].x, corners[3].y),
                               ImVec2(uv[0].x, uv[0].y), ImVec2(uv[1].x, uv[1].y),
                               ImVec2(uv[2].x, uv[2].y), ImVec2(uv[3].x, uv[3].y));
    }

    const auto toScreen = [&](float x, float y) {
        const Kutil::RoiPoint p = transform.normalizedToScreen({x, y});
        return ImVec2(p.x, p.y);
    };
    const Kutil::RoiPoint centerPoint = transform.normalizedToScreen({0.5f, 0.5f});
    const ImVec2 center(centerPoint.x, centerPoint.y);
    const float imageScreenWidth = imageWidth * transform.pixelScale();
    const float sunLength = 0.35f * std::min(imageScreenWidth, imageHeight * transform.pixelScale());
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    // Tutamağa tıklama: önce seçili ışığın tutamakları, sonra diğerleri
    std::vector<Klight::LightSource>& lights = layer.lighting.lights;
    if (activated) {
        draggingHandle = -1;
        const auto hit = [&](const ImVec2& p) { return std::hypot(mouse.x - p.x, mouse.y - p.y) <= HANDLE_HIT; };
        for (int pass = 0; pass < 2 && draggingHandle < 0; ++pass) {
            for (int i = 0; i < static_cast<int>(lights.size()) && draggingHandle < 0; ++i) {
                if ((pass == 0) != (i == selectedLight)) continue;
                const Klight::LightSource& light = lights[i];
                if (light.type == Klight::LightType::DIRECTIONAL) {
                    if (hit(sunTip(light, center, sunLength))) { selectedLight = i; draggingHandle = 2; }
                } else {
                    if (light.type == Klight::LightType::SPOT && hit(toScreen(light.targetX, light.targetY))) {
                        selectedLight = i; draggingHandle = 1;
                    } else if (hit(toScreen(light.x, light.y))) {
                        selectedLight = i; draggingHandle = 0;
                    }
                }
            }
        }
    }

    if (active && draggingHandle >= 0 && selectedLight >= 0 && selectedLight < static_cast<int>(lights.size())) {
        Klight::LightSource& light = lights[selectedLight];
        const Kutil::RoiPoint normalized = transform.screenToNormalized({mouse.x, mouse.y});
        if (draggingHandle == 0) {
            light.x = std::clamp(normalized.x, -0.5f, 1.5f);
            light.y = std::clamp(normalized.y, -0.5f, 1.5f);
        } else if (draggingHandle == 1) {
            light.targetX = std::clamp(normalized.x, 0.0f, 1.0f);
            light.targetY = std::clamp(normalized.y, 0.0f, 1.0f);
        } else {
            const float dx = mouse.x - center.x;
            const float dy = mouse.y - center.y;
            light.azimuth = std::fmod(std::atan2(-dy, dx) * 180.0f / PI + 360.0f, 360.0f);
            const float length = std::clamp(std::hypot(dx, dy) / std::max(sunLength, 1.0f), 0.0f, 1.0f);
            light.elevation = std::clamp(std::acos(length) * 180.0f / PI, 1.0f, 90.0f);
        }
    }
    if (!active) draggingHandle = -1;

    // Tutamakların çizimi
    for (int i = 0; i < static_cast<int>(lights.size()); ++i) {
        const Klight::LightSource& light = lights[i];
        const bool selected = i == selectedLight;
        const ImU32 fill = lightColor(light, light.enabled ? 1.0f : 0.35f);
        const ImU32 outline = selected ? SircaTheme::u32(palette.accent) : IM_COL32(0, 0, 0, 180);

        if (light.type == Klight::LightType::DIRECTIONAL) {
            const ImVec2 tip = sunTip(light, center, sunLength);
            drawList->AddCircle(center, sunLength, IM_COL32(255, 255, 255, selected ? 60 : 25), 64, 1.0f);
            drawList->AddLine(center, tip, IM_COL32(0, 0, 0, 150), 4.0f);
            drawList->AddLine(center, tip, fill, 2.0f);
            drawList->AddCircleFilled(tip, HANDLE_RADIUS, fill);
            drawList->AddCircle(tip, HANDLE_RADIUS, outline, 0, selected ? 2.5f : 1.5f);
            continue;
        }

        const ImVec2 position = toScreen(light.x, light.y);
        if (light.type == Klight::LightType::POINT) {
            drawList->AddCircle(position, light.radius * imageScreenWidth, lightColor(light, selected ? 0.45f : 0.2f), 96, 1.0f);
        } else {
            const ImVec2 target = toScreen(light.targetX, light.targetY);
            const float coneRadius = std::hypot(target.x - position.x, target.y - position.y) *
                                     std::tan(std::clamp(light.coneAngle, 1.0f, 80.0f) * PI / 180.0f) * 0.6f;
            drawList->AddLine(position, target, lightColor(light, 0.7f), 1.5f);
            drawList->AddCircle(target, std::max(coneRadius, 6.0f), lightColor(light, selected ? 0.5f : 0.25f), 64, 1.0f);
            drawList->AddCircleFilled(target, 5.0f, IM_COL32(255, 255, 255, 220));
            drawList->AddCircle(target, 5.0f, outline, 0, 1.5f);
        }
        drawList->AddCircleFilled(position, HANDLE_RADIUS, fill);
        drawList->AddCircle(position, HANDLE_RADIUS, outline, 0, selected ? 2.5f : 1.5f);
    }

    if (hovered) {
        SircaTheme::pushFont(FontRole::SMALL);
        drawList->AddText(ImVec2(canvasMin.x + 12.0f, canvasMax.y - 24.0f), SircaTheme::u32(palette.textFaint),
                          tr("Tutamakları sürükle: konum  ·  spot: hedef  ·  güneş: yön (merkeze yakın = tepeden)"));
        SircaTheme::popFont();
    }
}

void LightingEditor::renderSidePanel(Kdata::WorkspaceStateData& state, LayerStack& layerStack, Kdata::Layer& layer) {
    const ThemePalette& palette = SircaTheme::palette();
    Klight::LightingSettings& settings = layer.lighting;
    std::vector<Klight::LightSource>& lights = settings.lights;

    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextUnformatted(tr("Sanal Işık"));
    SircaTheme::popFont();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextWrapped(tr("Fiziksel katmanın derinliğiyle altındaki katmanları aydınlatır; sonuç çalışma alanında canlı görünür."));
    ImGui::PopStyleColor();

    // ------------------------------------------------ derinlik kaynağı
    sectionTitle(tr("Derinlik kaynağı"));
    std::string currentName = tr("(yok)");
    for (const Kdata::Layer& candidate : state.layers.layers) {
        if (candidate.id == layer.lightDepthLayerId) currentName = candidate.name;
    }
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##DepthSource", currentName.c_str())) {
        for (const Kdata::Layer& candidate : state.layers.layers) {
            if (candidate.type != Kdata::LayerType::DEPTH) continue;
            ImGui::PushID(candidate.id);
            if (ImGui::Selectable(candidate.name.c_str(), candidate.id == layer.lightDepthLayerId)) {
                layer.lightDepthLayerId = candidate.id;
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }

    // ------------------------------------------------ hazır düzenler
    sectionTitle(tr("Hazır ışıklar"));
    const float presetWidth = (ImGui::GetContentRegionAvail().x - 6.0f) * 0.5f;
    int column = 0;
    for (const Klight::LightingPreset& preset : Klight::LightingPresets::all()) {
        if (column++ % 2 == 1) ImGui::SameLine(0.0f, 6.0f);
        if (Kui::DialogFrame::secondaryButton((std::string(tr(preset.name)) + "##" + preset.id).c_str(), ImVec2(presetWidth, 0.0f))) {
            Klight::LightingPresets::apply(preset, settings);
            selectedLight = 0;
            draggingHandle = -1;
        }
    }

    ImGui::Dummy(ImVec2(0.0f, 4.0f));
    Kui::SircaWidgets::toggle(tr("Portre (yumuşak ışık)"), &settings.portrait);
    ImGui::SetItemTooltip(tr("Yüze ışık verirken açın: göz çukuru ve alın gibi küçük girinti\n"
                          "çıkıntılar yok sayılır, ışık ve gölge yumuşak yayılır."));
    Kui::SircaWidgets::toggle(tr("Kenarları koru"), &settings.keepEdges);
    ImGui::SetItemTooltip(tr("Işık nesnelerin sınırından taşmaz: kişinin çevresinde parlak hale oluşmaz."));

    // ------------------------------------------------ ışıklar
    sectionTitle(tr("Işıklar"));
    const auto addLight = [&](Klight::LightType type) {
        if (static_cast<int>(lights.size()) >= Klight::LightingRenderer::MAX_LIGHTS) return;
        Klight::LightSource light;
        light.type = type;
        if (type == Klight::LightType::DIRECTIONAL) light.color[0] = light.color[1] = light.color[2] = 1.0f;
        if (type == Klight::LightType::SPOT) { light.x = 0.5f; light.y = 0.15f; light.height = 0.35f; light.radius = 1.2f; }
        lights.push_back(light);
        selectedLight = static_cast<int>(lights.size()) - 1;
    };
    if (ImGui::Button(tr("+ Nokta"))) addLight(Klight::LightType::POINT);
    ImGui::SameLine();
    if (ImGui::Button(tr("+ Güneş"))) addLight(Klight::LightType::DIRECTIONAL);
    ImGui::SameLine();
    if (ImGui::Button("+ Spot")) addLight(Klight::LightType::SPOT);

    int removeIndex = -1;
    for (int i = 0; i < static_cast<int>(lights.size()); ++i) {
        Klight::LightSource& light = lights[i];
        ImGui::PushID(i);
        Kui::SircaWidgets::toggle("##Enabled", &light.enabled);
        ImGui::SetItemTooltip(tr("Aç / kapat"));
        ImGui::SameLine();
        ImGui::ColorButton("##Swatch", ImVec4(light.color[0], light.color[1], light.color[2], 1.0f),
                           ImGuiColorEditFlags_NoTooltip, ImVec2(16.0f, 16.0f));
        ImGui::SameLine();
        const std::string label = std::string(lightTypeName(light.type)) + " " + std::to_string(i + 1);
        if (ImGui::Selectable(label.c_str(), i == selectedLight, 0, ImVec2(ImGui::GetContentRegionAvail().x - 30.0f, 0.0f))) {
            selectedLight = i;
        }
        ImGui::SameLine();
        if (ToolboxUI::toolButton("Sil##Light", Icon::Remove, 14.0f, false, tr("Işığı sil"))) removeIndex = i;
        ImGui::PopID();
    }
    if (removeIndex >= 0) {
        lights.erase(lights.begin() + removeIndex);
        selectedLight = std::min(selectedLight, static_cast<int>(lights.size()) - 1);
    }

    // ------------------------------------------------ seçili ışık
    if (selectedLight >= 0 && selectedLight < static_cast<int>(lights.size())) {
        Klight::LightSource& light = lights[selectedLight];
        sectionTitle(lightTypeName(light.type));
        ImGui::SetNextItemWidth(-FLT_MIN);
        ImGui::ColorEdit3("##LightColor", light.color, ImGuiColorEditFlags_PickerHueWheel);
        slider(tr("Yoğunluk"), "##Intensity", &light.intensity, 0.0f, 4.0f, "%.2f");
        if (light.type == Klight::LightType::DIRECTIONAL) {
            slider(tr("Yön"), "##Azimuth", &light.azimuth, 0.0f, 360.0f, "%.0f°");
            slider(tr("Yükseklik açısı"), "##Elevation", &light.elevation, 1.0f, 90.0f, "%.0f°");
        } else {
            slider(tr("Yükseklik"), "##Height", &light.height, 0.01f, 1.0f, "%.2f");
            slider(tr("Erişim"), "##Radius", &light.radius, 0.05f, 2.5f, "%.2f");
            if (light.type == Klight::LightType::SPOT) {
                slider(tr("Koni açısı"), "##Cone", &light.coneAngle, 3.0f, 80.0f, "%.0f°");
                slider(tr("Kenar yumuşaklığı"), "##ConeSoft", &light.coneSoftness, 0.0f, 1.0f, "%.2f");
            }
        }
    }

    // ------------------------------------------------ ortam ve yüzey
    sectionTitle(tr("Ortam ve yüzey"));
    ImGui::ColorEdit3("##Ambient", settings.ambientColor, ImGuiColorEditFlags_NoInputs);
    ImGui::SameLine();
    ImGui::TextUnformatted(tr("Ortam rengi"));
    slider(tr("Ortam"), "##AmbientIntensity", &settings.ambientIntensity, 0.0f, 1.5f, "%.2f");
    slider(tr("Kabartma"), "##Relief", &settings.reliefHeight, 0.0f, 0.25f, "%.3f");
    slider(tr("Yüzey yumuşatma"), "##Smoothing", &settings.surfaceSmoothing, 0.0f, 1.0f, "%.2f");
    ImGui::SetItemTooltip(tr("Derinlikteki kırışıkları ve siluet sıçramalarını yumuşatır.\n"
                          "Yüzeyde dalga veya kabarcık görünüyorsa artırın."));
    slider(tr("Parlama"), "##Specular", &settings.specularStrength, 0.0f, 1.0f, "%.2f");
    slider(tr("Parlaklık"), "##Shininess", &settings.shininess, 2.0f, 128.0f, "%.0f");
    float effect = layer.opacity * 100.0f;
    if (slider(tr("Etki"), "##Effect", &effect, 0.0f, 100.0f, "%.0f%%")) layer.opacity = effect / 100.0f;

    // ------------------------------------------------ gölge
    sectionTitle(tr("Gölge"));
    Kui::SircaWidgets::toggle(tr("Derinlikten düşen gölgeler"), &settings.shadows);
    ImGui::BeginDisabled(!settings.shadows);
    slider(tr("Koyuluk"), "##ShadowStrength", &settings.shadowStrength, 0.0f, 1.0f, "%.2f");
    slider(tr("Yumuşaklık"), "##ShadowSoftness", &settings.shadowSoftness, 0.0f, 1.0f, "%.2f");
    ImGui::EndDisabled();

    // ------------------------------------------------ onay
    ImGui::Dummy(ImVec2(0.0f, 14.0f));
    const float buttonWidth = (ImGui::GetContentRegionAvail().x - 8.0f) * 0.5f;
    if (ImGui::Button(tr("Vazgeç"), ImVec2(buttonWidth, 32.0f))) {
        cancel(state, layerStack);
        return;
    }
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::PushStyleColor(ImGuiCol_Button, palette.accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, palette.accentHover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, palette.accentActive);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.onAccent);
    if (ImGui::Button(tr("Tamam"), ImVec2(buttonWidth, 32.0f))) close(state);
    ImGui::PopStyleColor(4);
}

} // namespace Kui
