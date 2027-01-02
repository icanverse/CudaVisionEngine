#include "Dialogs/AboutView.h"

#include "Dialogs/DialogFrame.h"
#include "Platform/AppVersion.h"
#include "Platform/Locale.h"
#include "Platform/Resources.h"
#include "TextureUtility/TextureUtility.h"
#include "Theme/SircaTheme.h"
#include "imgui.h"

#include <cstdint>
#include <fstream>
#include <iterator>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

using Kcore::tr;

namespace Kui {

namespace {

constexpr float LOGO_SIDE = 92.0f;
constexpr float LICENSE_COLUMN = 250.0f;
constexpr float LICENSE_HEIGHT = 220.0f;
constexpr double COPIED_SECONDS = 2.0;
constexpr const char* SOURCE_URL = "https://github.com/icanverse/CudaVisionEngine";

struct Component {
    const char* name;
    const char* license;
    const char* file;     // resources/lisanslar/
};

constexpr Component COMPONENTS[] = {
    {"Dear ImGui", "MIT", "imgui.txt"},
    {"ImGuiColorTextEdit", "MIT", "texteditor.txt"},
    {"imgui-node-editor", "MIT", "node_editor.txt"},
    {"GLFW", "zlib", "glfw.txt"},
    {"LibRaw", "CDDL-1.0", "libraw.txt"},
    {"libwebp", "BSD-3-Clause", "libwebp.txt"},
    {"stb", "MIT", "stb.txt"},
    {"miniaudio", "MIT-0", "miniaudio.txt"},
    {"Lensfun", "CC BY-SA 3.0", "lensfun.txt"},
    {"Inter, JetBrains Mono", "SIL OFL 1.1", "fontlar.txt"},
    {"multilingual-e5-small", "MIT", "e5.txt"},
    {"ONNX Runtime", "MIT", "onnxruntime.txt"},
    {"DirectML", "Microsoft", "directml.txt"},
    {"BiRefNet_lite", "MIT", "birefnet.txt"},
    {"Depth Anything V2 Small", "Apache-2.0", "depth_anything.txt"},
    {"NVIDIA CUDA, NVRTC", "NVIDIA CUDA EULA", "nvidia.txt"},
};
constexpr int OWN_LICENSE = static_cast<int>(std::size(COMPONENTS));

std::string readLicense(const char* file) {
    std::ifstream stream(Kcore::Resources::path(std::string("lisanslar/") + file), std::ios::binary);
    if (!stream) return "";
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

bool link(const char* text) {
    const ThemePalette& palette = SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_Text, palette.accent);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
    if (!ImGui::IsItemHovered()) return false;
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    const ImVec2 min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
    ImGui::GetWindowDrawList()->AddLine(ImVec2(min.x, max.y), max, SircaTheme::u32(palette.accent));
    return ImGui::IsItemClicked();
}

void muted(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

} // namespace

void AboutView::render(const Kdata::PreferenceData& preferences) {
    if (!logoLoaded) {
        logoLoaded = true;
        int width = 0, height = 0;
        logoTexture = TextureUtility::loadMipmappedTextureFromFile(Kcore::Resources::pathUtf8("simge/sirca_256.png").c_str(), width, height);
    }

    ImGui::Dummy(ImVec2(0.0f, 10.0f));
    if (logoTexture != 0) {
        ImGui::Image(static_cast<ImTextureID>(static_cast<std::uintptr_t>(logoTexture)), ImVec2(LOGO_SIDE, LOGO_SIDE));
        ImGui::SameLine(0.0f, 18.0f);
    }
    ImGui::BeginGroup();
    SircaTheme::pushFont(FontRole::TITLE);
    ImGui::TextUnformatted("Sırça");
    SircaTheme::popFont();
    ImGui::Text(tr("Sürüm %s"), KIVILCIM_VERSION_TEXT);
    muted("© 2026 Cengiz Can Yılmaz");
    const bool copied = copiedAt >= 0.0 && ImGui::GetTime() - copiedAt < COPIED_SECONDS;
    if (DialogFrame::secondaryButton(copied ? tr("Kopyalandı") : tr("Sürüm bilgisini kopyala"), ImVec2(190.0f, ImGui::GetFrameHeight()))) {
        const std::string details = std::string("Sırça ") + KIVILCIM_VERSION_TEXT + " (" __DATE__ ")\n" + preferences.hw_gpuModel + ", " +
                                    std::to_string(preferences.hw_totalVramMB) + " MB VRAM\n" + preferences.hw_cpuModel + ", " +
                                    std::to_string(preferences.hw_totalRamMB) + " MB RAM\n";
        ImGui::SetClipboardText(details.c_str());
        copiedAt = ImGui::GetTime();
    }
    ImGui::SetItemTooltip("%s", tr("Sorun bildirirken yapıştırabilirsin: sürüm, ekran kartı, işlemci ve bellek."));
    ImGui::EndGroup();

    const auto licenseBox = [&](int index, const char* file) {
        if (openLicense == index) {
            openLicense = -1;
            return;
        }
        openLicense = index;
        licenseText = readLicense(file);
        if (licenseText.empty()) licenseText = tr("Lisans metni bulunamadı.");
    };
    const auto renderText = [&](int index) {
        if (openLicense != index) return;
        ImGui::PushStyleColor(ImGuiCol_ChildBg, SircaTheme::palette().frameBg);
        ImGui::PushID(index);
        if (ImGui::BeginChild("##Lisans", ImVec2(0.0f, LICENSE_HEIGHT), ImGuiChildFlags_AlwaysUseWindowPadding)) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(licenseText.c_str(), licenseText.c_str() + licenseText.size());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndChild();
        ImGui::PopID();
        ImGui::PopStyleColor();
    };

    DialogFrame::sectionHeader(tr("Lisans"));
    muted(tr("Sırça ve Kıvılcım motoru açık kaynaktır; Mozilla Public License 2.0 ile dağıtılır."));
    if (link(tr("Kaynak kodu GitHub'da aç  →"))) {
#ifdef _WIN32
        ShellExecuteA(nullptr, "open", SOURCE_URL, nullptr, nullptr, SW_SHOWNORMAL);
#endif
    }
    ImGui::SameLine(0.0f, 24.0f);
    if (link(openLicense == OWN_LICENSE ? tr("Lisans metnini kapat") : tr("Lisans metnini göster"))) licenseBox(OWN_LICENSE, "sirca.txt");
    renderText(OWN_LICENSE);

    DialogFrame::sectionHeader(tr("Kullanılan bileşenler"));
    muted(tr("Lisans metnini okumak için bir satıra tıkla."));
    for (int i = 0; i < OWN_LICENSE; ++i) {
        const Component& component = COMPONENTS[i];
        const float left = ImGui::GetCursorPosX();
        ImGui::PushID(i);
        if (ImGui::Selectable("##Bilesen", openLicense == i, ImGuiSelectableFlags_AllowOverlap)) licenseBox(i, component.file);
        ImGui::PopID();
        ImGui::SameLine(left + 8.0f);
        ImGui::TextUnformatted(component.name);
        ImGui::SameLine(left + LICENSE_COLUMN);
        ImGui::PushStyleColor(ImGuiCol_Text, SircaTheme::palette().textMuted);
        ImGui::TextUnformatted(component.license);
        ImGui::PopStyleColor();
        renderText(i);
    }

    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    muted(tr("NVIDIA, CUDA ve GeForce RTX, NVIDIA Corporation'ın ticari markalarıdır."));
}

} // namespace Kui
