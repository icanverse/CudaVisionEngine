#pragma once
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "EditorData.h"
#include "ViewportData.h"

namespace Kdata {

    // Sayfanın giriş geçişi (gösterimde önceki sayfadan bu sayfaya geçerken oynar; geri giderken oynamaz).
    // Geçiş bir eklentiden gelir (GECIS katkısı); eklentisi kurulu değilse geçiş atlanır ama seçim korunur.
    struct PageTransition {
        std::string id;                      // "<eklenti>/<geçiş>"; boş: geçiş yok
        float duration = 0.7f;               // saniye
        int direction = 0;                   // Krender::TransitionDirection
        std::map<std::string, float> values; // parametre anahtarı → değer (yoksa tanımın varsayılanı)

        bool operator==(const PageTransition&) const = default;
    };

    // 2,5B hareketli fotoğraf: gösterimde sayfa, derinliğine göre kamera oynuyormuş gibi canlanır.
    enum class PageMotionKind { NONE = 0, ZOOM_IN = 1, ZOOM_OUT = 2, SLIDE_LEFT = 3, SLIDE_RIGHT = 4, FLOAT = 5 };

    struct PageMotion {
        PageMotionKind kind = PageMotionKind::NONE;
        float duration = 8.0f;               // saniye; bitince son kare durur, FLOAT'ta bir turun süresi
        float strength = 0.5f;               // 0-1

        bool operator==(const PageMotion&) const = default;
    };

    // Projenin bir sayfası. Her sayfa kendi belgesidir: kendi arka planı (görsel ya da düz renk), kendi boyutu,
    // katmanları ve kırpması vardır. Yalnızca etkin sayfanın içeriği GPU'dadır; diğerleri diskte ya da
    // (kaydedilmemiş değişiklik varsa) RAM'de bekler (Kui::PageSnapshot, MainUI tutar).
    struct PageData {
        int id = 0;                     // 0: projenin ilk sayfası (proje klasörünün kökü), diğerleri sayfa_<id>/
        std::string name;
        std::string imagePath;          // UTF-8; boş: düz renk tuval
        int width = 0;                  // belge boyutu (görselden: görselin kendi boyutu)
        int height = 0;
        float bgColor[3] = {1.0f, 1.0f, 1.0f};

        // Sayfa sesi (gösterimde sayfa açılınca çalar). UTF-8 mutlak yol; proje klasöründeyse göreli kaydedilir.
        std::string audioPath;
        float audioVolume = 1.0f;

        PageTransition transition;
        PageMotion motion;

        ViewportData viewport;          // sayfaya dönünce görünüm korunur (kayda girmez)
        unsigned int thumbnail = 0;     // küçük resim dokusu (satır 0 alt kenar); sahibi MainUI
        int thumbWidth = 0;
        int thumbHeight = 0;
        bool modified = false;          // etkin değilken kaydedilmemiş değişikliği var (RAM'de)
    };

    // Sayfa şeridinden gelen istek; MainUI kare sonunda işler ve NONE'a çeker.
    enum class PageRequest { NONE, SWITCH_TO, ADD_BLANK, ADD_IMAGES, DUPLICATE_PAGE, REMOVE_PAGE, MOVE_PAGE, RENAME_PAGE };

    // Çalışma alanında açık belgeler (üst bardaki sekmeler). Yalnızca etkin belge yüklüdür; sekmeye
    // geçince açık olanın değişiklikleri kaydedilir ve diğeri açılır. İstekleri MainUI karşılar.
    struct DocumentTab {
        int projectId = -1;
        std::string name;
    };

    // Belgeden belgeye aktarma isteği: bu belgenin bir sayfası başka bir açık belgeye
    // yeni sayfa ya da (hedefin etkin sayfasına) katman olarak; bağlantılıysa kaynak değişince yenilenir.
    struct TransferRequest {
        int pageIndex = -1;       // -1: istek yok
        int targetProject = -1;
        bool asLayer = false;
        bool linked = false;
    };

    struct DocumentTabsData {
        std::vector<DocumentTab> tabs;
        int switchRequest = -1;   // proje kimliği; -1 yok
        int closeRequest = -1;
        TransferRequest transfer;

        // Alt bardaki kısa bildirim (ör. aktarma sonucu); süresi dolunca kaybolur.
        std::string message;
        double messageUntil = 0.0;  // ImGui::GetTime() cinsinden
        bool messageError = false;
    };

    // Sunumun genel ayarları (Dosya › Sunum ayarları). sayfalar.kvlcm'de saklanır.
    struct PresentationSettings {
        std::string musicPath;          // tüm sunum boyunca çalan arka plan müziği (boş: yok)
        float musicVolume = 0.6f;
        bool musicLoop = true;
        bool duckMusic = true;          // sayfa sesi çalarken müzik kısılır
        float autoAdvance = 0.0f;       // gösterimde saniye; 0: elle (ok tuşları / tıklama)
        bool loopShow = false;          // son sayfadan sonra başa dön
        bool advanceAfterAudio = false; // otomatik ilerlemede sayfa sesinin bitmesini bekle
        int slideWidth = 0;             // yeni boş sayfa ve PPTX slayt boyutu; 0: ilk sayfanınki
        int slideHeight = 0;

        bool operator==(const PresentationSettings&) const = default;
    };

    struct PagesData {
        // Sunum: sayfa şeridi, sayfa sayacı ve ızgara görünür. Kapalıyken belge tek görseldir
        // (Hoş geldin › "Sunum olarak aç" ya da Dosya › "Sunuma çevir" ile açılır).
        bool presentation = false;
        std::vector<PageData> pages;    // sıra = sunumdaki sıra
        int activeIndex = 0;
        int nextPageId = 1;
        bool structureModified = false; // ekle / sil / taşı / ad değişti (kaydedilmedi)
        PresentationSettings settings;
        bool settingsOpen = false;      // Sunum ayarları penceresi (kayda girmez)
        bool showRequested = false;     // gösterimi başlat (F5 / bar); MainUI karşılar
        bool showFromCurrent = false;   // showRequested: etkin sayfadan (değilse baştan)
        int showFromIndex = -1;         // showRequested: bu sayfadan (-1: yukarıdaki kurala göre); betik ister
        bool showing = false;           // tam ekran gösterim sürüyor (paneller gizli)
        unsigned int transitionTexture = 0; // geçiş oynarken sayfa yerine çizilen kare (satır 0 alt kenar)
        unsigned int motionTexture = 0;     // hareketli fotoğrafın bu karesi; 0: sayfanın kendisi çizilir
        bool showBlank = false;         // gösterim başlıyor, ilk sayfa henüz hazır değil: siyah ekran

        // Görünüm (kayda girmez)
        bool stripOpen = true;          // alttaki sayfa şeridi
        bool gridView = false;          // tüm sayfalar ızgarada
        bool focusMode = false;         // paneller gizli (Esc ile döner)
        ToolbarVisibility focusSavedToolbars;

        PageRequest request = PageRequest::NONE;
        int requestIndex = -1;
        int requestTarget = -1;         // MOVE_PAGE: hedef sıra
        std::string requestText;        // RENAME_PAGE: yeni ad

        [[nodiscard]] int count() const { return static_cast<int>(pages.size()); }
        [[nodiscard]] bool valid(int index) const { return index >= 0 && index < count(); }
        void ask(PageRequest type, int index = -1, int target = -1, std::string text = {}) {
            request = type;
            requestIndex = index;
            requestTarget = target;
            requestText = std::move(text);
        }
    };

}
