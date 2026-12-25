#pragma once

namespace Kdata {
    struct PagesData;
    struct WorkspaceStateData;
}

namespace Kui::PresentationFeature {

    // Sunum araçları (F5 gösterimi, müzik ve sayfa sesleri, Sunum ayarları, geçişler) uygulamadadır ama yalnızca
    // OZELLIK sunum bildiren bir eklenti kuruluyken görünür. Sayfa şeridi, sunuma çevirme, şablonlar ve tüm
    // sayfaları dışa aktarma her zaman vardır. Belgedeki sunum verisi eklenti olmadan da korunur ve kaydedilir.
    inline constexpr const char* PLUGIN_ID = "kivilcim.sunum";

    [[nodiscard]] bool available();

    // Belgede eklenti olmadan görünmeyen bir şey var mı (müzik, sayfa sesi, geçiş, otomatik ilerleme, döngü).
    [[nodiscard]] bool hasData(const Kdata::PagesData& pages);

    // Tercihler › Eklentiler: eklenti kurulu değilse Keşfet'te, kuruluysa (ör. kapalı) Kurulu listesinde gösterir.
    void openPluginPage(Kdata::WorkspaceStateData& state);

} // namespace Kui::PresentationFeature
