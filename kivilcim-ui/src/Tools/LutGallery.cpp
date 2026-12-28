#include "Tools/LutGallery.h"
#include "Platform/Locale.h"

#include "Dialogs/DialogFrame.h"
#include "EngineFactory/EngineFactory.cuh"
#include "Persistence/FileDialogs.h"
#include "Processing/LayerAdjustments.h"
#include "Render/CubeLut.h"
#include "TextureUtility/CudaDynamicTexture.cuh"
#include "Theme/SircaTheme.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <system_error>

using Kcore::tr;

namespace Kui {

namespace {

constexpr int COLUMNS = 3;
constexpr int THUMBNAILS_PER_FRAME = 3;
constexpr float CARD_ASPECT = 16.0f / 10.0f;
const ImVec2 WINDOW_SIZE(620.0f, 700.0f);
constexpr const char* BUNDLED = "kivilcim.lutlar";       // programla gelen paket
constexpr const char* OTHER_PLUGINS = "*";               // grup: diğer eklentiler
constexpr const char* EXTENSION = ".cube";

std::string groupOf(const Krender::LutItem& item) {
    return item.pluginId.empty() || item.pluginId == BUNDLED ? item.pluginId : OTHER_PLUGINS;
}

} // namespace

struct LutGallery::Item {
    Krender::LutItem lut;                        // reference boş: orijinal (LUT yok)
    std::string group;
    std::unique_ptr<CudaDynamicTexture> texture;
    bool ready = false;
    std::string error;
};

LutGallery::LutGallery() = default;
LutGallery::~LutGallery() { release(); }

void LutGallery::release() {
    items.clear();
    engine.reset();
    engineWidth = engineHeight = 0;
}

void LutGallery::loadItems() {
    items.clear();
    nextThumbnail = 0;
    auto original = std::make_unique<Item>();
    original->lut.nameTr = "Orijinal";
    original->lut.nameEn = "Original";
    original->group = BUNDLED;
    items.push_back(std::move(original));
    for (Krender::LutItem& lut : Krender::LutLibrary::list()) {
        auto item = std::make_unique<Item>();
        item->group = groupOf(lut);
        item->lut = std::move(lut);
        items.push_back(std::move(item));
    }
}

void LutGallery::open(Kdata::WorkspaceStateData& state) {
    isOpen = true;
    errorText.clear();
    const Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(state.layers);
    const std::string* reference = adjustment->text(state.colorTools.galleryKey);
    originalReference = reference != nullptr ? *reference : std::string();
    loadItems();   // dosyalar her açılışta yeniden taranır
}

void LutGallery::updateThumbnails(const Kdata::AdjustmentInput& input) {
    if (input.image.width <= 0 || input.image.height <= 0) return;
    if (input.revision != inputRevision) {
        inputRevision = input.revision;
        nextThumbnail = 0;                       // eski resimler yenisi gelene kadar durur
    }
    if (nextThumbnail >= items.size()) return;
    const Krender::AdjustmentDefinition* definition = Krender::AdjustmentRegistry::find(Krender::AdjustmentIds::LUT);
    if (definition == nullptr) return;
    try {
        if (!engine || engineWidth != input.image.width || engineHeight != input.image.height) {
            engine = std::make_unique<EngineFactory>(input.image.width, input.image.height, 3);
            engineWidth = input.image.width;
            engineHeight = input.image.height;
        }
        for (int i = 0; i < THUMBNAILS_PER_FRAME && nextThumbnail < items.size(); ++i, ++nextThumbnail) {
            Item& item = *items[nextThumbnail];
            item.error.clear();
            engine->uploadFrameFloat(input.image.rgb.data());
            if (!item.lut.reference.empty()) {
                if (Krender::LutLibrary::load(item.lut.reference, item.error) == nullptr) continue;
                Krender::AdjustmentValues values = definition->neutralValues();
                values.setText(static_cast<std::size_t>(definition->parameterIndex("lut")), item.lut.reference);
                definition->apply(*engine, values);
            }
            if (!item.texture || item.texture->getWidth() != engineWidth || item.texture->getHeight() != engineHeight) {
                item.texture = std::make_unique<CudaDynamicTexture>(engineWidth, engineHeight);
            }
            item.ready = item.texture->updateFromDeviceData(engine->getDeviceData(), 3, 1.0f);
        }
    } catch (const std::exception& error) {
        std::cerr << "[LutGallery] Kucuk resim uretilemedi: " << error.what() << "\n";
        nextThumbnail = items.size();
    }
}

void LutGallery::importFile(Kdata::LayerAdjustment& adjustment, const std::string& key) {
    const std::string path = FileDialogs::openFile("", tr("LUT seç"), tr("LUT dosyası"), EXTENSION);
    if (path.empty()) return;
    std::string error;
    const std::string reference = Krender::LutLibrary::import(FileDialogs::fromUtf8(path), error);
    if (reference.empty()) {
        errorText = tr("Bu dosya LUT olarak okunamadı: ") + error;
        return;
    }
    errorText.clear();
    adjustment.setText(key, reference);
    loadItems();
}

void LutGallery::renderGrid(Kdata::LayerAdjustment& adjustment, const std::string& key, const std::string& group) {
    const ThemePalette& palette = SircaTheme::palette();
    const float gap = 12.0f;
    const float width = std::floor((ImGui::GetContentRegionAvail().x - gap * (COLUMNS - 1)) / COLUMNS);
    const float imageHeight = std::floor(width / CARD_ASPECT);
    const ImVec2 cardSize(width, imageHeight + ImGui::GetTextLineHeight() + 14.0f);
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    const std::string* stored = adjustment.text(key);
    const std::string current = stored != nullptr ? *stored : std::string();

    int column = 0;
    for (const std::unique_ptr<Item>& entry : items) {
        const Item& item = *entry;
        if (item.group != group) continue;
        if (column > 0) ImGui::SameLine(0.0f, gap);
        column = (column + 1) % COLUMNS;

        ImGui::PushID(item.lut.reference.c_str());
        const ImVec2 min = ImGui::GetCursorScreenPos();
        const ImVec2 max(min.x + cardSize.x, min.y + cardSize.y);
        const ImVec2 imageMax(max.x, min.y + imageHeight);
        if (ImGui::InvisibleButton("##Card", cardSize) && item.error.empty()) adjustment.setText(key, item.lut.reference);
        const bool hovered = ImGui::IsItemHovered();
        const bool selected = item.lut.reference == current;
        if (!item.error.empty()) ImGui::SetItemTooltip("%s", tr(item.error).c_str());

        drawList->AddRectFilled(min, max, SircaTheme::u32(hovered ? palette.surfaceHover : palette.surface), 8.0f);
        if (item.ready && item.texture && item.error.empty()) {
            // Kartı dolduracak şekilde ortadan kırpılır (doku satır 0 alt kenar: v çevrilir).
            const float aspect = static_cast<float>(item.texture->getWidth()) / static_cast<float>(item.texture->getHeight());
            const float cardAspect = width / imageHeight;
            const float cropX = aspect > cardAspect ? (1.0f - cardAspect / aspect) * 0.5f : 0.0f;
            const float cropY = aspect < cardAspect ? (1.0f - aspect / cardAspect) * 0.5f : 0.0f;
            drawList->AddImageRounded(ImTextureRef(static_cast<ImTextureID>(static_cast<intptr_t>(item.texture->getTextureID()))), min,
                                      imageMax, ImVec2(cropX, 1.0f - cropY), ImVec2(1.0f - cropX, cropY), IM_COL32_WHITE, 8.0f,
                                      ImDrawFlags_RoundCornersTop);
        } else {
            const char* text = item.error.empty() ? tr("Hazırlanıyor…") : tr("Okunamadı");
            const ImVec2 size = ImGui::CalcTextSize(text);
            drawList->AddText(ImVec2(min.x + (width - size.x) * 0.5f, min.y + (imageHeight - size.y) * 0.5f),
                              SircaTheme::u32(palette.textFaint), text);
        }
        drawList->PushClipRect(min, max, true);
        drawList->AddText(ImVec2(min.x + 10.0f, imageMax.y + 7.0f), SircaTheme::u32(selected ? palette.accent : palette.text),
                          item.lut.displayName().c_str());
        drawList->PopClipRect();
        drawList->AddRect(min, max, SircaTheme::u32(selected ? palette.accent : hovered ? palette.borderStrong : palette.border), 8.0f, 0,
                          selected ? 2.0f : 1.0f);
        ImGui::PopID();
        if (column == 0) ImGui::Dummy(ImVec2(0.0f, gap - ImGui::GetStyle().ItemSpacing.y));
    }
}

// Görünür ve maskesiz ayarlar sırayla tek tabloya yazılır; komşu piksellere ya da konuma bağlı olanlar giremez.
void LutGallery::exportAdjustments(Kdata::WorkspaceStateData& state) {
    const auto message = [&](const std::string& text, bool error) {
        pendingMessage = text;
        pendingMessageError = error;
    };
    if (!state.layers.hasActiveLayer()) return;
    std::vector<std::pair<std::string, Krender::AdjustmentValues>> chain;
    std::vector<std::string> skipped;
    for (const Kdata::LayerAdjustment& adjustment : state.layers.layers[state.layers.activeLayerIndex].adjustments) {
        if (!adjustment.isVisible) continue;
        if (adjustment.hasMask()) skipped.push_back(LayerAdjustments::displayName(adjustment) + tr(" (maskeli)"));
        else chain.emplace_back(adjustment.kind, LayerAdjustments::registryValues(adjustment));
    }
    Krender::CubeLut lut;
    std::string error;
    if (!Krender::bakeLut(chain, Krender::CubeLut::DEFAULT_SIZE, lut, skipped, error)) {
        message(tr("LUT kaydedilemedi: ") + error, true);
        return;
    }
    const std::filesystem::path folder = Krender::LutLibrary::userFolder();
    std::error_code ignored;
    std::filesystem::create_directories(folder, ignored);
    const std::string suggested = FileDialogs::toUtf8(folder / FileDialogs::fromUtf8(FileDialogs::sanitizeFileName(state.project.name) + EXTENSION));
    const std::string path = FileDialogs::saveFile(suggested, tr("Ayarları LUT olarak kaydet"), tr("LUT dosyası"), EXTENSION);
    if (path.empty()) return;
    const std::filesystem::path file = FileDialogs::fromUtf8(path);
    lut.title = FileDialogs::toUtf8(file.stem());
    if (!lut.save(file, error)) {
        message(error, true);
        return;
    }
    std::string text = tr("LUT kaydedildi: ") + FileDialogs::toUtf8(file.filename());
    for (std::size_t i = 0; i < skipped.size(); ++i) text += (i == 0 ? tr(". LUT'a yazılamayan ayarlar: ") : ", ") + skipped[i];
    message(text, false);
    if (isOpen) loadItems();
}

void LutGallery::render(Kdata::WorkspaceStateData& state, ImGuiID viewportId) {
    // Dosya penceresi açıkken ImGui saati durur, sonraki karede birden atlar; süre o karede başlatılır.
    if (!pendingMessage.empty()) {
        state.documents.message = std::move(pendingMessage);
        state.documents.messageError = pendingMessageError;
        state.documents.messageUntil = ImGui::GetTime() + 7.0;
        pendingMessage.clear();
    }
    if (state.colorTools.exportRequested) {
        state.colorTools.exportRequested = false;
        exportAdjustments(state);
    }
    Kdata::ColorToolData& tools = state.colorTools;
    Kdata::LayerAdjustment* adjustment = LayerAdjustments::findActive(state.layers);
    // Ayar silindi / başka ayar seçildi ya da başka bir düzenleyici açıldı: galeri kapanır, seçim kalır.
    if (!tools.galleryOpen || adjustment == nullptr || adjustment->id != tools.galleryAdjustmentId || state.editors.isEditorActive()) {
        tools.galleryOpen = false;
        if (isOpen) items.clear();
        isOpen = false;
        return;
    }
    if (!isOpen) open(state);
    if (tools.input != nullptr) updateThumbnails(*tools.input);

    // Materyal galerisi gibi solda açılır: tuval ve Özellikler görünür kalır.
    if (const ImGuiViewport* viewport = ImGui::FindViewportByID(viewportId)) {
        ImGui::SetNextWindowPos(ImVec2(viewport->Pos.x + 24.0f, viewport->Pos.y + 70.0f), ImGuiCond_Appearing);
        ImGui::SetNextWindowSize(ImVec2(WINDOW_SIZE.x, std::min(WINDOW_SIZE.y, viewport->Size.y - 100.0f)), ImGuiCond_Appearing);
    }
    const ThemePalette& palette = SircaTheme::palette();
    bool windowOpen = true;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f, 14.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, palette.workspaceBottom);
    const bool visible = ImGui::Begin(tr("LUT seç###LutGallery"), &windowOpen,
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking |
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    if (visible) {
        ImGui::PushStyleColor(ImGuiCol_Text, errorText.empty() ? palette.textMuted : palette.danger);
        ImGui::TextWrapped("%s", errorText.empty() ? tr("Tıkladığınız görünüm hemen uygulanır. Yoğunluğu sağdaki Özellikler'den ayarlayın.")
                                                   : errorText.c_str());
        ImGui::PopStyleColor();
        ImGui::Dummy(ImVec2(0.0f, 4.0f));

        ImGui::BeginChild("LutItems", ImVec2(0.0f, -(ImGui::GetFrameHeight() + 20.0f)));
        const auto section = [&](const char* title, const std::string& group) {
            if (std::none_of(items.begin(), items.end(), [&](const std::unique_ptr<Item>& item) { return item->group == group; })) return;
            DialogFrame::sectionHeader(title);
            renderGrid(*adjustment, tools.galleryKey, group);
            ImGui::Dummy(ImVec2(0.0f, 8.0f));
        };
        section(tr("Hazır görünümler"), BUNDLED);
        section(tr("Eklentilerden"), OTHER_PLUGINS);
        section(tr("Benim LUT'larım"), "");
        ImGui::EndChild();

        ImGui::Separator();
        ImGui::Dummy(ImVec2(0.0f, 2.0f));
        if (DialogFrame::secondaryButton(tr("Dosyadan yükle..."), ImVec2(150.0f, 0.0f))) importFile(*adjustment, tools.galleryKey);
        ImGui::SetItemTooltip(tr(".cube dosyası LUT klasörünüze kopyalanır ve burada kalır."));
        ImGui::SameLine(ImGui::GetWindowWidth() - 18.0f - 200.0f - ImGui::GetStyle().ItemSpacing.x);
        if (DialogFrame::secondaryButton(tr("Vazgeç"), ImVec2(100.0f, 0.0f))) {
            adjustment->setText(tools.galleryKey, originalReference);
            tools.galleryOpen = false;
        }
        ImGui::SameLine();
        if (DialogFrame::accentButton(tr("Tamam"), ImVec2(100.0f, 0.0f))) tools.galleryOpen = false;
    }
    ImGui::End();
    if (!windowOpen) tools.galleryOpen = false;
}

} // namespace Kui
