#pragma once

#include "Platform/Locale.h"
#include "Text/TextStyle.h"

#include <filesystem>
#include <string>
#include <vector>

struct ImDrawList;
struct ImVec2;

namespace Kui {

    // Sunum şablonu: hazır sayfa dizisi. Eklentiler içerik türü "sunum_sablonu" ile getirir:
    //   ICERIK sunum_sablonu koyu sablonlar/koyu.kvlcm-sunum "Koyu" "Dark"
    //
    // Dosya (.kvlcm-sunum):
    //   KVLCM_SUNUM_SABLONU 1
    //   AD "Koyu" "Dark"
    //   ACIKLAMA "..." "..."                 # isteğe bağlı
    //   BOYUT 1920 1080                      # slayt boyutu (piksel)
    //   SAYFA "Kapak"
    //     ZEMIN 0.08 0.08 0.10               # arka plan rengi (0-1)
    //     GORSEL arka.png                    # isteğe bağlı arka plan görseli (şablon dosyasına göre)
    //     METIN "Başlık" 0.5 0.36 110 renk=1,1,1 hiza=orta kalin genislik=0.8
    //   SON
    // METIN: metin ("\n" satır sonu), x, y (normalize çapa: hizaya göre sol / orta / sağ kenar, kutu metninde de;
    // y ilk satırın üstü),
    // font boyutu (slayt pikseli). Seçenekler: renk=r,g,b[,a] hiza=sol|orta|sag kalin italik
    // genislik=<normalize kutu genişliği> aralik=<satır aralığı>.
    struct TemplateText {
        std::string text;
        float x = 0.5f;
        float y = 0.4f;
        float boxWidth = 0.0f;
        Kutil::TextStyle style;
    };

    struct TemplatePage {
        std::string name;
        float background[3] = {1.0f, 1.0f, 1.0f};
        std::filesystem::path image;          // mutlak yol; boşsa düz zemin
        std::vector<TemplateText> texts;
    };

    struct PresentationTemplate {
        std::string id;                       // <eklenti kimliği>/<yerel kimlik>
        std::string pluginId;
        std::string nameTr;
        std::string nameEn;
        std::string descriptionTr;
        std::string descriptionEn;
        int width = 1920;
        int height = 1080;
        std::vector<TemplatePage> pages;

        [[nodiscard]] const std::string& displayName() const { return Kcore::Locale::english() && !nameEn.empty() ? nameEn : nameTr; }
        [[nodiscard]] const std::string& description() const {
            return Kcore::Locale::english() && !descriptionEn.empty() ? descriptionEn : descriptionTr;
        }
    };

    class PresentationTemplates {
    public:
        // Dosyayı okur ve doğrular. Hata: false + Türkçe ileti.
        static bool parse(const std::filesystem::path& file, PresentationTemplate& out, std::string& error);

        // Kurulu eklentilerin şablonları (içerik listesi değişince yeniden okunur).
        static const std::vector<PresentationTemplate>& available();
        static const PresentationTemplate* find(const std::string& id);

        // Sayfanın küçük çizimi (zemin + metinler ölçekli); görsel zeminde yalnızca renk ve "görsel" işareti.
        static void drawMiniature(ImDrawList* drawList, const PresentationTemplate& source, const TemplatePage& page,
                                  const ImVec2& min, const ImVec2& max);
    };

} // namespace Kui
