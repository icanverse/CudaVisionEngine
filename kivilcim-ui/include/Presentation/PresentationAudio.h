#pragma once

#include <string>

#include "imgui.h"

namespace Kdata {
    struct ProjectData;
}

namespace Kui::PresentationAudio {

    // Hoparlör simgesi (simge setinde ses yok): gövde + koni + iki dalga. size: yükseklik.
    void drawSpeaker(ImDrawList* drawList, const ImVec2& center, float size, ImU32 color, bool muted = false);

    // Ses dosyası seçtirir ve projenin sesler/ klasörüne kopyalar. İptal ya da hata: boş (hata iletisi error'da).
    std::string pickAndImport(const Kdata::ProjectData& project, const char* title, std::string& error);

    // Verilen ses dosyasını projenin sesler/ klasörüne kopyalar; hata: boş + error.
    std::string importFile(const Kdata::ProjectData& project, const std::string& pathUtf8, std::string& error);

    // Yolun yalnızca dosya adı (UTF-8).
    std::string fileName(const std::string& pathUtf8);

    // "Dinle / Durdur" düğmesi: bu dosya PREVIEW kanalında çalıyorsa durdurur, değilse çalar.
    bool previewButton(const char* id, const std::string& pathUtf8, float volume, const ImVec2& size);

} // namespace Kui::PresentationAudio
