#include "Presentation/PresentationAudio.h"
#include "Platform/Locale.h"

#include "Audio/AudioPlayer.h"
#include "Data/ProjectData.h"
#include "Persistence/FileDialogs.h"
#include "Persistence/ProjectStore.h"

#include <vector>

using Kcore::tr;

namespace Kui::PresentationAudio {

void drawSpeaker(ImDrawList* drawList, const ImVec2& center, float size, ImU32 color, bool muted) {
    const float s = size * 0.5f;
    const float thickness = std::max(1.0f, size * 0.09f);
    // Gövde (kare) ve koni (yamuk)
    const ImVec2 body[4] = {ImVec2(center.x - s * 0.95f, center.y - s * 0.32f), ImVec2(center.x - s * 0.45f, center.y - s * 0.32f),
                            ImVec2(center.x - s * 0.45f, center.y + s * 0.32f), ImVec2(center.x - s * 0.95f, center.y + s * 0.32f)};
    drawList->AddConvexPolyFilled(body, 4, color);
    const ImVec2 cone[4] = {ImVec2(center.x - s * 0.45f, center.y - s * 0.32f), ImVec2(center.x + s * 0.05f, center.y - s * 0.8f),
                            ImVec2(center.x + s * 0.05f, center.y + s * 0.8f), ImVec2(center.x - s * 0.45f, center.y + s * 0.32f)};
    drawList->AddConvexPolyFilled(cone, 4, color);
    if (muted) {
        drawList->AddLine(ImVec2(center.x + s * 0.3f, center.y - s * 0.35f), ImVec2(center.x + s * 0.95f, center.y + s * 0.35f), color, thickness);
        drawList->AddLine(ImVec2(center.x + s * 0.3f, center.y + s * 0.35f), ImVec2(center.x + s * 0.95f, center.y - s * 0.35f), color, thickness);
        return;
    }
    const ImVec2 arcCenter(center.x - s * 0.05f, center.y);
    drawList->PathArcTo(arcCenter, s * 0.5f, -0.75f, 0.75f, 10);
    drawList->PathStroke(color, ImDrawFlags_None, thickness);
    drawList->PathArcTo(arcCenter, s * 0.9f, -0.8f, 0.8f, 14);
    drawList->PathStroke(color, ImDrawFlags_None, thickness);
}

std::string pickAndImport(const Kdata::ProjectData& project, const char* title, std::string& error) {
    error.clear();
    std::vector<std::string> extensions;
    for (const char* const* e = AudioPlayer::extensions(); *e != nullptr; ++e) extensions.push_back(std::string(".") + *e);
    const std::string chosen = FileDialogs::openFile("", title, tr("Ses dosyaları (WAV, MP3, FLAC)"), extensions);
    if (chosen.empty()) return {};
    return importFile(project, chosen, error);
}

std::string importFile(const Kdata::ProjectData& project, const std::string& chosen, std::string& error) {
    if (!AudioPlayer::isSupported(chosen)) {
        error = tr("Bu ses biçimi desteklenmiyor (WAV, MP3, FLAC).");
        return {};
    }
    return ProjectStore::importAudio(project, chosen, error);
}

std::string fileName(const std::string& pathUtf8) {
    return FileDialogs::toUtf8(FileDialogs::fromUtf8(pathUtf8).filename());
}

bool previewButton(const char* id, const std::string& pathUtf8, float volume, const ImVec2& size) {
    AudioPlayer& player = AudioPlayer::instance();
    const bool playing = player.isPlaying(AudioPlayer::Channel::PREVIEW) &&
                         player.currentPath(AudioPlayer::Channel::PREVIEW) == pathUtf8;
    ImGui::PushID(id);
    const bool pressed = ImGui::Button(playing ? tr("Durdur") : tr("Dinle"), size);
    ImGui::PopID();
    if (pressed) {
        if (playing) player.stop(AudioPlayer::Channel::PREVIEW);
        else player.play(AudioPlayer::Channel::PREVIEW, pathUtf8, volume, false);
    }
    return pressed;
}

} // namespace Kui::PresentationAudio
