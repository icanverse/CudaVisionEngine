#include "Tools/MaterialGallery.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Processing/LayerAdjustments.h"
#include "Processing/LayerStack.h"
#include "Theme/SircaTheme.h"

#include "Codegen/MaterialCodegen.h"
#include "Io/MaterialFile.h"
#include "Platform/Resources.h"
#include "Runtime/MaterialCompiler.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <utility>

using Kcore::tr;

namespace Kui {

namespace {

constexpr int COLUMNS = 3;
constexpr int THUMBNAIL_SIDE = 420;              // çizilen boyutun ~2 katı
constexpr float CARD_ASPECT = 16.0f / 10.0f;
const ImVec2 WINDOW_SIZE(620.0f, 700.0f);

} // namespace

struct MaterialGallery::Item {
    std::string path;                            // UTF-8
    bool own = false;                            // kullanıcının dosyası
    Knode::NodeGraph graph;
    std::string text;
    Knode::GeneratedMaterial generated;
    std::unique_ptr<CudaDynamicTexture> texture;
    bool ready = false;
    bool failed = false;
};

MaterialGallery::MaterialGallery() = default;
MaterialGallery::~MaterialGallery() { release(); }

void MaterialGallery::release() {
    items.clear();
    compiler.reset();
    preview.release();
}

Kdata::Layer* MaterialGallery::targetLayer(Kdata::WorkspaceStateData& state) const {
    for (Kdata::Layer& layer : state.layers.layers) {
        if (layer.id == targetLayerId && layer.type == Kdata::LayerType::MATERIAL) return &layer;
    }
    return nullptr;
}

// ------------------------------------------------------------------ açılış / kapanış
void MaterialGallery::open(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline) {
    isOpen = true;
    createdHere = awaitingLayer = false;
    errorText.clear();
    appliedPath.clear();
    targetLayerId = std::exchange(state.editors.nodeGraphCtx.galleryLayerId, -1);
    if (const Kdata::Layer* layer = targetLayer(state)) {
        originalSettings = layer->material;
        originalName = layer->name;
    } else {
        targetLayerId = -1;
    }
    if (!preview.capture(pipeline, THUMBNAIL_SIDE, targetLayerId >= 0)) preview.release();
    loadItems();
}

void MaterialGallery::close(Kdata::WorkspaceStateData& state) {
    isOpen = false;
    if (state.editors.activeEditor == Kdata::ExclusiveEditor::MATERIAL_GALLERY) {
        state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    }
}

void MaterialGallery::cancel(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    if (Kdata::Layer* layer = targetLayer(state)) {
        if (createdHere) {
            LayerAdjustments::selectLayer(state, static_cast<int>(layer - state.layers.layers.data()));
            layerStack.deleteActiveLayer(state.layers);
        } else {
            layer->material = originalSettings;
            layer->name = originalName;
        }
    }
    close(state);
}

// ------------------------------------------------------------------ liste
void MaterialGallery::loadItems() {
    // Dosyalar her açılışta yeniden okunur (kullanıcı yeni materyal kaydetmiş olabilir).
    items.clear();
    nextThumbnail = 0;
    const auto scan = [this](const std::filesystem::path& directory, bool own) {
        std::vector<std::filesystem::path> files;
        std::error_code error;
        for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
            if (it->path().extension() == Knode::MaterialFile::EXTENSION) files.push_back(it->path());
        }
        std::sort(files.begin(), files.end());
        for (const std::filesystem::path& file : files) addItem(FileDialogs::toUtf8(file), own);
    };
    scan(Kcore::Resources::path("materyaller"), false);
    scan(FileDialogs::fromUtf8(AppPaths::defaultMaterialsDirectory()), true);
}

void MaterialGallery::addItem(const std::string& path, bool own) {
    auto item = std::make_unique<Item>();
    std::vector<std::string> errors;
    if (!Knode::MaterialFile::load(path, item->graph, errors)) return;
    item->path = path;
    item->own = own;
    item->text = Knode::MaterialFile::write(item->graph);
    item->generated = Knode::MaterialCodegen::generate(item->graph);
    items.push_back(std::move(item));
}

void MaterialGallery::updateThumbnails() {
    if (preview.empty() || nextThumbnail >= items.size()) return;
    if (!compiler) compiler = std::make_unique<Knode::MaterialCompiler>();
    Item& item = *items[nextThumbnail];
    compiler->request(item.generated);
    compiler->update();
    if (compiler->status() == Knode::MaterialCompiler::Status::FAILED) {
        item.failed = true;
        ++nextThumbnail;
        return;
    }
    if (!compiler->isCurrent()) return;
    std::vector<float> parameters;
    std::string error;
    Knode::MaterialCodegen::fillParameters(item.graph, item.generated, parameters);
    item.ready = preview.render(*compiler->program(), parameters, 0.0f, item.texture, error);
    item.failed = !item.ready;
    ++nextThumbnail;
}

// ------------------------------------------------------------------ uygulama
void MaterialGallery::receiveLayer(Kdata::WorkspaceStateData& state) {
    if (!awaitingLayer || state.editors.nodeGraphCtx.createLayerRequested) return;
    awaitingLayer = false;
    targetLayerId = std::exchange(state.editors.nodeGraphCtx.createdLayerId, -1);
    errorText = std::exchange(state.editors.nodeGraphCtx.createLayerError, {});
    createdHere = targetLayerId >= 0;
    appliedPath = createdHere ? pendingPath : std::string();
}

void MaterialGallery::apply(Kdata::WorkspaceStateData& state, const Item& item) {
    if (awaitingLayer) return;
    errorText.clear();
    const std::string linkedPath = item.own ? item.path : std::string();   // hazır materyal katmana gömülür
    if (Kdata::Layer* layer = targetLayer(state)) {
        layer->material.graphText = item.text;
        layer->material.filePath = linkedPath;
        layer->material.values.clear();
        layer->name = tr(item.graph.name);
        appliedPath = item.path;
        return;
    }
    Kdata::NodeGraphContext& request = state.editors.nodeGraphCtx;
    request.createLayerRequested = true;
    request.createLayerGraph = item.text;
    request.createLayerPath = linkedPath;
    request.createLayerName = tr(item.graph.name);
    pendingPath = item.path;
    awaitingLayer = true;
}

void MaterialGallery::openFile(Kdata::WorkspaceStateData& state) {
    const std::string path = FileDialogs::openFile(AppPaths::defaultMaterialsDirectory(), tr("Materyal seç"), tr("Kıvılcım materyali"),
                                                   Knode::MaterialFile::EXTENSION);
    if (path.empty()) return;
    for (const std::unique_ptr<Item>& item : items) {
        if (item->path == path) {
            apply(state, *item);
            return;
        }
    }
    const std::size_t before = items.size();
    addItem(path, true);
    if (items.size() == before) errorText = tr("Bu dosya bir materyal olarak okunamadı.");
    else apply(state, *items.back());
}

// ------------------------------------------------------------------ pencere
void MaterialGallery::renderGrid(Kdata::WorkspaceStateData& state, bool own) {
    const ThemePalette& palette = SircaTheme::palette();
    const float gap = 12.0f;
    const float width = std::floor((ImGui::GetContentRegionAvail().x - gap * (COLUMNS - 1)) / COLUMNS);
    const float imageHeight = std::floor(width / CARD_ASPECT);
    const ImVec2 cardSize(width, imageHeight + ImGui::GetTextLineHeight() + 14.0f);
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    int column = 0;
    const Item* clicked = nullptr;
    for (const std::unique_ptr<Item>& entry : items) {
        const Item& item = *entry;
        if (item.own != own) continue;
        if (column > 0) ImGui::SameLine(0.0f, gap);
        column = (column + 1) % COLUMNS;

        ImGui::PushID(item.path.c_str());
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const ImVec2 max(min.x + cardSize.x, min.y + cardSize.y);
        const ImVec2 imageMax(max.x, min.y + imageHeight);
        if (ImGui::InvisibleButton("##Card", cardSize) && !item.failed) clicked = &item;
        const bool hovered = ImGui::IsItemHovered();
        const bool selected = !appliedPath.empty() && item.path == appliedPath;

        drawList->AddRectFilled(min, max, SircaTheme::u32(hovered ? palette.surfaceHover : palette.surface), 8.0f);
        if (item.ready && item.texture) {
            // Kartı dolduracak şekilde ortadan kırpılır (doku satır 0 alt kenar: v çevrilir).
            const float aspect = static_cast<float>(preview.getWidth()) / static_cast<float>(preview.getHeight());
            const float cardAspect = width / imageHeight;
            const float cropX = aspect > cardAspect ? (1.0f - cardAspect / aspect) * 0.5f : 0.0f;
            const float cropY = aspect < cardAspect ? (1.0f - aspect / cardAspect) * 0.5f : 0.0f;
            drawList->AddImageRounded(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(item.texture->getTextureID()))), min,
                                      imageMax, ImVec2(cropX, 1.0f - cropY), ImVec2(1.0f - cropX, cropY), IM_COL32_WHITE, 8.0f,
                                      ImDrawFlags_RoundCornersTop);
        } else {
            const char* text = item.failed ? tr("Önizlenemedi") : preview.empty() ? tr("Görüntü yok") : tr("Hazırlanıyor…");
            const ImVec2 size = ImGui::CalcTextSize(text);
            drawList->AddText(ImVec2(min.x + (width - size.x) * 0.5f, min.y + (imageHeight - size.y) * 0.5f),
                              SircaTheme::u32(palette.textFaint), text);
        }
        drawList->PushClipRect(min, max, true);
        drawList->AddText(ImVec2(min.x + 10.0f, imageMax.y + 7.0f), SircaTheme::u32(selected ? palette.accent : palette.text),
                          tr(item.graph.name).c_str());
        drawList->PopClipRect();
        drawList->AddRect(min, max, SircaTheme::u32(selected ? palette.accent : hovered ? palette.borderStrong : palette.border), 8.0f, 0,
                          selected ? 2.0f : 1.0f);
        ImGui::PopID();
        if (column == 0) ImGui::Dummy(ImVec2(0.0f, gap - ImGui::GetStyle().ItemSpacing.y));
    }
    if (clicked != nullptr) apply(state, *clicked);
}

void MaterialGallery::render(Kdata::WorkspaceStateData& state, const AdjustmentPipeline& pipeline, LayerStack& layerStack,
                             ImGuiID viewportId) {
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::MATERIAL_GALLERY) {
        isOpen = false;
        return;
    }
    if (!isOpen) open(state, pipeline);
    receiveLayer(state);
    if (targetLayerId >= 0 && targetLayer(state) == nullptr) {   // katman silindi
        targetLayerId = -1;
        createdHere = false;
        appliedPath.clear();
    }
    updateThumbnails();

    // Çalışma alanının soluna yakın açılır: sağdaki tuval ve Özellikler görünür kalır.
    if (const ImGuiViewport* viewport = ImGui::FindViewportByID(viewportId)) {
        ImGui::SetNextWindowPos(ImVec2(viewport->Pos.x + 24.0f, viewport->Pos.y + 70.0f), ImGuiCond_Appearing);
        ImGui::SetNextWindowSize(ImVec2(WINDOW_SIZE.x, std::min(WINDOW_SIZE.y, viewport->Size.y - 100.0f)), ImGuiCond_Appearing);
    }
    const ThemePalette& palette = SircaTheme::palette();
    bool windowOpen = true;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 14.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.workspaceBottom);
    const bool visible = ImGui::Begin(tr("Materyal seç###MaterialGallery"), &windowOpen,
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking |
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    if (visible) {
        ImGui::PushStyleColor(ImGuiCol_Text, errorText.empty() ? palette.textMuted : palette.danger);
        ImGui::TextWrapped("%s", !errorText.empty() ? errorText.c_str()
                                 : targetLayerId >= 0 ? tr("Uygulandı. Beğenmezseniz başka birine tıklayın; ayarları sağdaki Özellikler'de.")
                                 : state.selection.hasSelection() ? tr("Tıkladığınız materyal seçili alana uygulanır.")
                                                                  : tr("Tıkladığınız materyal görüntünün tamamına uygulanır. Yalnızca bir bölüm için önce tuvalde alan seçin."));
        ImGui::PopStyleColor();
        ImGui::Dummy(ImVec2(0.0f, 4.0f));

        const float footerHeight = ImGui::GetFrameHeight() + 20.0f;
        ImGui::BeginChild("GalleryItems", ImVec2(0.0f, -footerHeight));
        DialogFrame::sectionHeader(tr("Hazır materyaller"));
        renderGrid(state, false);
        const bool hasOwn = std::any_of(items.begin(), items.end(), [](const std::unique_ptr<Item>& item) { return item->own; });
        if (hasOwn) {
            ImGui::Dummy(ImVec2(0.0f, 8.0f));
            DialogFrame::sectionHeader(tr("Benim materyallerim"));
            renderGrid(state, true);
        }
        ImGui::EndChild();

        ImGui::Separator();
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        if (DialogFrame::secondaryButton(tr("Dosyadan aç..."), ImVec2(130.0f, 0.0f))) openFile(state);
        ImGui::SameLine();
        if (DialogFrame::secondaryButton(targetLayerId >= 0 ? tr("Gelişmiş düzenle...") : tr("Kendin yap..."), ImVec2(150.0f, 0.0f))) {
            isOpen = false;
            state.editors.nodeGraphCtx.editingMaterialLayerId = targetLayerId;   // uygulanan materyalden başlar
            state.editors.activeEditor = Kdata::ExclusiveEditor::NODE_GRAPH;
        }
        ImGui::SetItemTooltip(tr("Gelişmiş: düğümleri bağlayarak kendi materyalinizi üretirsiniz."));
        ImGui::SameLine(ImGui::GetWindowWidth() - 18.0f - 200.0f - ImGui::GetStyle().ItemSpacing.x);
        if (DialogFrame::secondaryButton(tr("Vazgeç"), ImVec2(100.0f, 0.0f))) cancel(state, layerStack);
        ImGui::SetItemTooltip(tr("Bu pencerede uygulanan materyali geri alır."));
        ImGui::SameLine();
        if (DialogFrame::accentButton(tr("Tamam"), ImVec2(100.0f, 0.0f))) close(state);
    }
    ImGui::End();
    if (!windowOpen) close(state);
}

} // namespace Kui
