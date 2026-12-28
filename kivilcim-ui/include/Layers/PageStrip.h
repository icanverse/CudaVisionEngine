#ifndef KIVILCIM_UI_LAYERS_PAGESTRIP_H
#define KIVILCIM_UI_LAYERS_PAGESTRIP_H

#include "Data/WorkspaceStateData.h"
#include "Presentation/TransitionPicker.h"
#include "imgui.h"

#include <vector>

// Çalışma alanının altı: sayfa şeridi (küçük resimler, "+", sürükleyerek sıralama, sağ tık menüsü) ve
// sağ alt bar (boyut ve araç ipucu, yakınlaştırma, "Sayfalar", sayfa sayacı, ızgara görünümü, odak modu,
// kısayollar). Sayfa işlemleri state->pages.request'e yazılır; MainUI sonraki karenin başında işler.
class PageStrip {
public:
    // Panelin yüksekliği (şerit açık / kapalı); tuvalin alt boşluğu buna göre hesaplanır.
    [[nodiscard]] static float height(const Kdata::WorkspaceStateData& state);

    // left / right: panelin yatay sınırları, bottom: alt kenarı (çalışma alanı içeriğinin koordinatı).
    void render(Kdata::WorkspaceStateData* state, float left, float right, float bottom);

    // Izgara görünümü (açıksa): tüm sayfalar tuvalin serbest alanında.
    void renderGrid(Kdata::WorkspaceStateData* state, const ImVec2& min, const ImVec2& max);

    // Odak modu: paneller gizlenir, eski hâlleri saklanır (Görünüm menüsü de kullanır).
    static void toggleFocusMode(Kdata::WorkspaceStateData* state);

private:
    void renderStrip(Kdata::WorkspaceStateData* state, float width);
    void renderBar(Kdata::WorkspaceStateData* state, float width);
    void renderPopups(Kdata::WorkspaceStateData* state);
    static void renderTransferMenu(Kdata::WorkspaceStateData* state, int pageIndex);
    static void renderAudioMenu(Kdata::WorkspaceStateData* state, int pageIndex);
    static void renderMusicLane(Kdata::WorkspaceStateData* state, const std::vector<ImVec2>& thumbSpans);

    int contextIndex = -1;          // sağ tık menüsünün sayfası
    bool openMenu = false;
    bool openRename = false;
    bool openRemove = false;
    bool openHelp = false;
    bool openTransition = false;    // geçiş seçicisi (iki küçük resim arası düğme / sağ tık menüsü)
    int transitionPageId = -1;      // geçişi düzenlenen sayfa (kimlik: sayfalar taşınsa da doğru kalır)
    ImVec2 transitionAnchor;        // seçicinin alt kenarının ortası (küçük resimlerin hemen üstü)
    Kui::TransitionPicker transitionPicker;
    char renameBuffer[128] = {};
    int lastActiveIndex = -1;       // etkin sayfa değişince şerit ona kayar
};

#endif // KIVILCIM_UI_LAYERS_PAGESTRIP_H
