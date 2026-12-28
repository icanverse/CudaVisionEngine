#ifndef KIVILCIM_UI_ASSISTANT_ASSISTANTPANEL_H
#define KIVILCIM_UI_ASSISTANT_ASSISTANTPANEL_H

#include "Assistant/WishParser.h"
#include "Assistant/WishPlanner.h"
#include "Data/WorkspaceStateData.h"

#include "imgui.h"

#include <future>
#include <memory>
#include <string>
#include <vector>

namespace Kui {

    // Kuş yardımcı: tuvalin sağ alt köşesindeki neon kuş başı ve konuşma paneli. Yazılan isteği Kassist ile
    // çözer, ayarları seçili katmana ekler (hepsi tek geri alma adımı). Emin değilse uygulamaz, sorar.
    // Model ilk istekte arka planda yüklenir.
    class AssistantPanel {
    public:
        // areaMin / areaMax: tuvalin serbest alanı (ekran koordinatı).
        void render(Kdata::WorkspaceStateData& state, const ImVec2& areaMin, const ImVec2& areaMax);

        // Yazılan isteği başlatır (Enter ile aynı).
        void submit(Kdata::WorkspaceStateData& state, const std::string& text);
        void setOpen(bool value);

        enum class Mood { ASKING, THINKING, DONE, UNSURE };
        [[nodiscard]] Mood getMood() const { return mood; }
        [[nodiscard]] const std::string& getHeadline() const { return headline; }
        [[nodiscard]] const char* getInput() const { return input; }

    private:
        // Arka plan işi de kullanır; panel silinse bile iş bitene kadar yaşar.
        struct Core {
            Kassist::FeatureCatalog catalog;
            Kassist::LanguageModel model;
            Kassist::WishParser parser{catalog, model};
            std::string error;          // boş değilse model kullanılamıyor
        };
        struct Answer {
            std::vector<Kassist::Wish> wishes;
            std::string error;
        };
        // Kuşun eklediği ayar ("biraz daha" / "daha az" bunları değiştirir).
        struct Added {
            int layerId = -1;
            int adjustmentId = -1;
            bool scalable = false;
        };

        void setMood(Mood value);
        void update(Kdata::WorkspaceStateData& state);
        void think(Kdata::WorkspaceStateData& state, std::vector<Kassist::Wish> wishes);
        void proceed(Kdata::WorkspaceStateData& state);     // sıradaki soruyu sorar ya da uygular
        void apply(Kdata::WorkspaceStateData& state);
        void askAgain(const std::string& reason);           // nedenini söyler, yazılanı geri verir
        void scale(Kdata::WorkspaceStateData& state, float factor);
        void markStep(const Kdata::WorkspaceStateData& state);
        [[nodiscard]] Kdata::LayerAdjustment* find(Kdata::WorkspaceStateData& state, const Added& item) const;
        void forget();
        [[nodiscard]] std::vector<Kassist::Wish> suggestions(const Kdata::WorkspaceStateData& state) const;

        void renderPanel(Kdata::WorkspaceStateData& state, const ImVec2& areaMin, const ImVec2& areaMax);
        void renderBird(const ImVec2& areaMax);
        void renderAsking(Kdata::WorkspaceStateData& state, float width);
        void renderDone(Kdata::WorkspaceStateData& state, float width);
        void renderUnsure(Kdata::WorkspaceStateData& state, float width);
        // Satıra sığmayınca alta geçen yuvarlak düğme.
        bool chip(const std::string& label, float width);

        std::shared_ptr<Core> core;
        std::future<Answer> answer;
        std::vector<Kassist::Wish> pending;
        std::vector<Added> added;
        std::string document;           // etkin belge ve sayfa; değişince eklenenler unutulur

        Mood mood = Mood::ASKING;
        std::string headline;           // panelin cümlesi
        std::string note;               // altındaki soluk satır
        std::string question;           // düşünürken gösterilen istek
        std::string typed;              // elle yazılan istek; uygulanamazsa kutuya geri konur
        std::string redirected;         // istek seçili katman yerine bu katmana uygulandı
        char input[256] = "";
        bool focusInput = false;
        bool open = false;
        float openness = 0.0f;          // 0 kapalı, 1 açık
        float height = 0.0f;
        float targetHeight = 0.0f;
        double moodSince = 0.0;

        unsigned long long stepBefore = 0;      // uygulamadan önceki geçmiş sürümü
        unsigned long long stepAfter = 0;       // bu sürümdeyken "Geri al" kuşun adımını geri alır
        bool awaitingStep = false;
        unsigned long long measuredRevision = ~0ULL;

        unsigned int headTexture = 0;
        bool headLoaded = false;
        bool reducedMotion = false;     // Windows'ta animasyonlar kapalı
        float chipX = 0.0f;             // satırdaki yer
    };

} // namespace Kui

#endif // KIVILCIM_UI_ASSISTANT_ASSISTANTPANEL_H
