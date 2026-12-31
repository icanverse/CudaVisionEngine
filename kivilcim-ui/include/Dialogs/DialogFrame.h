#ifndef KIVILCIM_UI_DIALOGS_DIALOGFRAME_H
#define KIVILCIM_UI_DIALOGS_DIALOGFRAME_H

#include "Platform/Locale.h"
#include "AssetsManager/IconManager.h"
#include "imgui.h"

#include <string>

namespace Kui {
namespace DialogFrame {

    // Sırça stil imzası: tüm Sırça pencereleri (Welcome'ın sağ paneli ve açılır
    // pencereleri, Ayarlar, Farklı kaydet, Dışa aktar) aynı zemini (likit shader +
    // tema örtüsü), başlığı, vurgu renkli bölüm başlıklarını, hap seçiciyi ve alt
    // çubuğu kullanır.
    //
    // Sırça pencere çerçevesi (Farklı kaydet, Dışa aktar...). Verilen
    // görünümün (çalışma alanı penceresi) ortasında, arkasını karartan modal
    // olarak açılır. begin() true dönerse içerik çizilir ve end() çağrılır.
    // Pencere ilk kez açılırken open() çağrılır.
    void open(const char* id);
    // Düzenleyici pencereleri her açılışta çalışma alanının ortasına yerleşir ve monitörden taşmaz.
    void placeEditor(ImGuiID viewportId, ImVec2 size);
    bool begin(const char* id, ImGuiID viewportId, float width);
    void end();

    // Zemin: likit shader + tema örtüsü + kenar. Doku tüm pencerelerde ortaktır ve
    // karede bir kez akar. releaseBackdrop() GL bağlamı kapanmadan çağrılır.
    // opacity < 1: yarı saydam cam (arkası görünen pencerelerde, ör. çentik); corners: yuvarlanacak köşeler.
    void drawBackdrop(ImDrawList* drawList, const ImVec2& min, const ImVec2& max, float rounding, float opacity = 1.0f,
                      ImDrawFlags corners = ImDrawFlags_None);
    void releaseBackdrop();

    // Başlık: vurgu renkli ikon kutusu + başlık + açıklama, altında ince çizgi.
    // closeId verilirse sağda kapatma düğmesi çizilir; basılırsa true döner.
    bool header(Icon icon, const char* title, const char* subtitle, const char* closeId = nullptr);

    // Bölüm başlığı: vurgu renginde, altında ince çizgi (alan gruplarını ayırır).
    void sectionHeader(const char* title);

    // Alan etiketi (soluk, küçük).
    void fieldLabel(const char* text);

    // Unix saniyesi → "29.12.2026 15:40" (yerel saat).
    std::string dateText(long long seconds);

    // Hap biçimli seçim grubu; seçilen değişirse true.
    bool segmented(const char* id, int* selected, const char* const* labels, int count, float width = -1.0f);

    // Kenarlıklı, yuvarlak köşeli küçük önizleme (doku dikey çevrik; uv kırpma bölgesi, y aşağı).
    void preview(unsigned int textureId, float imageAspect, const ImVec2& size,
                 float uvLeft = 0.0f, float uvTop = 0.0f, float uvRight = 1.0f, float uvBottom = 1.0f);

    // Alt çubuk: solda bilgi metni, sağda Vazgeç + vurgu butonu.
    // Enter onaylar, Esc vazgeçer. Onaylanırsa true; cancelled vazgeçince true olur.
    // destructive: onay butonu tehlike renginde (kalıcı silme gibi).
    bool footer(const char* info, const char* confirmLabel, bool confirmEnabled, bool& cancelled,
                const char* cancelLabel = Kcore::tr("Vazgeç"), bool destructive = false);

    bool accentButton(const char* label, const ImVec2& size);
    bool secondaryButton(const char* label, const ImVec2& size);
    bool dangerButton(const char* label, const ImVec2& size);

} // namespace DialogFrame
} // namespace Kui

#endif // KIVILCIM_UI_DIALOGS_DIALOGFRAME_H
