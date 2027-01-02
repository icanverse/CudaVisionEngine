#include "Assistant/AssistantTexts.h"

#include "Platform/Locale.h"

#include <cctype>
#include <string_view>

using Kcore::tr;

namespace Kui::AssistantTexts {

namespace {

using Result = Kassist::Plan::Result;

struct Phrase {
    const char* option = nullptr;   // "Aydınlat"
    const char* done = nullptr;     // "görüntüyü aydınlattım"
    const char* opened = nullptr;   // hem uygulanabilen hem yalnızca açılabilen özellikte: açılınca söylenen
};

Phrase phrase(const std::string& feature, int direction) {
    const bool up = direction >= 0;
    if (feature == "pozlama") return up ? Phrase{tr("Aydınlat"), tr("görüntüyü aydınlattım")} : Phrase{tr("Karart"), tr("görüntüyü kararttım")};
    if (feature == "kontrast") return up ? Phrase{tr("Kontrastı artır"), tr("kontrastı artırdım")} : Phrase{tr("Kontrastı azalt"), tr("kontrastı azalttım")};
    if (feature == "doygunluk") return up ? Phrase{tr("Renkleri canlandır"), tr("renkleri canlandırdım")} : Phrase{tr("Renkleri soldur"), tr("renkleri soldurdum")};
    if (feature == "sicaklik") return up ? Phrase{tr("Renkleri ısıt"), tr("renkleri ısıttım")} : Phrase{tr("Renkleri soğut"), tr("renkleri soğuttum")};
    if (feature == "yesil_macenta") return up ? Phrase{tr("Yeşil tonu gider"), tr("yeşil tonu giderdim")} : Phrase{tr("Pembe tonu gider"), tr("pembe tonu giderdim")};
    if (feature == "golgeler") return up ? Phrase{tr("Gölgeleri aç"), tr("gölgeleri açtım")} : Phrase{tr("Gölgeleri koyulaştır"), tr("gölgeleri koyulaştırdım")};
    if (feature == "isiklar") return up ? Phrase{tr("Parlak yerleri aç"), tr("parlak yerleri açtım")} : Phrase{tr("Parlak yerleri kıs"), tr("parlak yerleri kıstım")};
    if (feature == "netlik") return {tr("Keskinleştir"), tr("ayrıntıları keskinleştirdim")};
    if (feature == "bulaniklik") return {tr("Bulanıklaştır"), tr("görüntüyü bulanıklaştırdım")};
    if (feature == "gurultu") return {tr("Gürültüyü temizle"), tr("gürültüyü temizledim")};
    if (feature == "siyah_beyaz") return {tr("Siyah beyaz yap"), tr("görüntüyü siyah beyaz yaptım")};
    if (feature == "eski_film") return {tr("Eski film görünümü ver"), tr("eski film görünümü verdim")};
    if (feature == "film_greni") return {tr("Film greni ekle"), tr("film greni ekledim")};
    if (feature == "vinyet") return {tr("Kenarları karart"), tr("kenarları kararttım")};
    if (feature == "derinlik_bulanik") return {tr("Arka planı bulanıklaştır"), tr("arka planı bulanıklaştırdım")};
    if (feature == "sis") return {tr("Sis ekle"), tr("uzaklara sis ekledim")};
    if (feature == "degrade") return {tr("Degrade ekle"), tr("Degrade aracını açtım, görüntünün üstünde sürükleyerek çizebilirsin.")};
    if (feature == "sivilastir") return {tr("Sıvılaştır"), tr("Sıvılaştırma fırçasını açtım, değiştirmek istediğin yerin üstünden sürükle.")};
    if (feature == "arka_plan_sil") return {tr("Arka planı sil"), tr("Arka planı siliyorum: konu yeni katmana alınacak, özgün katman gizlenecek.")};
    if (feature == "konu_sec") return {tr("Konuyu seç"), tr("Konuyu buluyorum, bitince seçili olacak.")};
    if (feature == "sayfa_gecisi") return {tr("Sayfa geçişi üret"), tr("Geçişi hazırladım, düğüm editöründe oynuyor. Beğenirsen Geçiş olarak kaydet'e bas.")};
    if (feature == "yazdir") return {tr("Yazdır"), tr("Yazdırma penceresini açtım.")};
    if (feature == "ufuk") return {tr("Ufku düzelt"), tr("ufku düzelttim")};
    if (feature == "perspektif") return {tr("Perspektifi düzelt"), tr("Perspektif ayarını açtım, değeri Özellikler'den seçebilirsin.")};
    if (feature == "lens") return {tr("Lens bozulmasını düzelt"), tr("Lens ayarını açtım, lensini Özellikler'den seçebilirsin.")};
    if (feature == "otomatik") return {tr("Otomatik düzelt"), tr("görüntüyü ölçümüne göre düzelttim")};
    if (feature == "ton_kaydir") return {tr("Renk tonunu kaydır"), tr("Ton ayarını açtım, değeri Özellikler'den seçebilirsin.")};
    if (feature == "kirp") return {tr("Görüntüyü kırp"), tr("Kırpma aracını açtım, çerçeveyi sürükleyebilirsin.")};
    if (feature == "metin") return {tr("Yazı ekle"), tr("Metin aracını açtım, yazmak için görüntüye tıkla.")};
    if (feature == "leke_sil") return {tr("Leke sil"), tr("İyileştirme fırçasını açtım, lekenin üstünden geç.")};
    if (feature == "renk_degistir") return {tr("Bir rengi değiştir"), tr("rengi değiştirdim"), tr("Renk değiştirme ayarını açtım, renkleri Özellikler'den seçebilirsin.")};
    if (feature == "kabartma") return {tr("Kabartma ekle"), tr("kabartma ekledim")};
    if (feature == "sanal_isik") return {tr("Sanal ışık ekle"), tr("Sanal ışığı açtım, ışığı görüntünün üstünde sürükleyebilirsin.")};
    if (feature == "lut") return {tr("LUT uygula"), tr("LUT galerisini açtım.")};
    return {};
}

// Dildeki sırayla yerleştirir: "{} tonlarını güçlendirdim"
std::string fill(std::string text, std::string_view value) {
    if (const std::size_t at = text.find("{}"); at != std::string::npos) text.replace(at, 2, value);
    return text;
}

std::string lowered(const char* name) {
    return Kassist::FeatureCatalog::lower(name);
}

const std::string& featureName(const Kassist::FeatureCatalog& catalog, const std::string& id) {
    const Kassist::Feature* feature = catalog.find(id);
    if (feature == nullptr) return id;
    return Kcore::Locale::english() ? feature->nameEn : feature->nameTr;
}

std::string done(const Kassist::Wish& wish, const Kassist::FeatureCatalog& catalog, bool opened) {
    if (wish.feature == "renk_araligi") {
        return fill(wish.direction >= 0 ? tr("{} tonlarını güçlendirdim") : tr("{} tonlarını azalttım"), lowered(colorName(wish.color)));
    }
    const Phrase found = phrase(wish.feature, wish.direction);
    if (opened && found.opened != nullptr) return found.opened;
    if (found.done != nullptr) return found.done;
    // Eklentinin özelliği
    return fill(opened ? tr("{} ayarını açtım, değerleri Özellikler'den seçebilirsin.") : tr("{} ayarını ekledim"), featureName(catalog, wish.feature));
}

std::string capitalized(std::string text) {
    static constexpr struct { std::string_view lower, upper; } LETTERS[] = {{"ı", "I"}, {"ç", "Ç"}, {"ğ", "Ğ"}, {"ö", "Ö"}, {"ş", "Ş"}, {"ü", "Ü"}};
    if (text.empty()) return text;
    for (const auto& letter : LETTERS) {
        if (text.starts_with(letter.lower)) return text.replace(0, letter.lower.size(), letter.upper);
    }
    if (text[0] == 'i' && !Kcore::Locale::english()) return text.replace(0, 1, "İ");
    text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    return text;
}

} // namespace

const char* colorName(const std::string& color) {
    if (color == "kirmizi") return tr("Kırmızı");
    if (color == "turuncu") return tr("Turuncu");
    if (color == "sari") return tr("Sarı");
    if (color == "yesil") return tr("Yeşil");
    if (color == "turkuaz") return tr("Turkuaz");
    if (color == "mavi") return tr("Mavi");
    if (color == "mor") return tr("Mor");
    return tr("Macenta");
}

std::string option(const Kassist::FeatureCatalog& catalog, const std::string& feature, int direction, const std::string& color) {
    if (feature == "renk_araligi") {
        if (color.empty() || direction == 0) return tr("Tek bir rengi değiştir");
        return capitalized(fill(direction > 0 ? tr("{} tonlarını güçlendir") : tr("{} tonlarını azalt"), lowered(colorName(color))));
    }
    const Kassist::Feature* known = catalog.find(feature);
    const bool directed = known != nullptr && known->fixedDirection == 0 && known->action == "olcum";
    const Phrase found = directed && direction == 0 ? Phrase{} : phrase(feature, direction);
    if (found.option != nullptr) return found.option;
    if (known == nullptr) return feature;
    return Kcore::Locale::english() ? known->nameEn : known->nameTr;
}

std::string summary(const Kassist::Plan& plan, const Kassist::FeatureCatalog& catalog) {
    std::string applied, rest;
    const auto sentence = [&](const std::string& text) { rest += (rest.empty() ? "" : " ") + text; };
    for (const Kassist::Plan::Outcome& outcome : plan.outcomes) {
        const Kassist::Wish& wish = outcome.wish;
        switch (outcome.result) {
            case Result::APPLIED:
                applied += (applied.empty() ? "" : ", ") + done(wish, catalog, false);
                break;
            case Result::OPENED:
                sentence(done(wish, catalog, true));
                break;
            case Result::NOT_NEEDED:
                sentence(wish.feature == "ufuk" ? tr("Eğikliği ölçecek belirgin bir çizgi bulamadım.") : tr("Ölçüme göre düzeltilecek belirgin bir kusur yok."));
                break;
            case Result::UNAVAILABLE:
                sentence(fill(tr("{} için gereken eklenti kapalı ya da kurulu değil."), option(catalog, wish.feature, 0, wish.color)));
                break;
            case Result::UNSUPPORTED:
                sentence(fill(tr("Bunu yapamıyorum: {}"), "\"" + wish.text + "\"."));
                break;
        }
    }
    if (!applied.empty()) applied = capitalized(applied) + ".";
    return applied + (applied.empty() || rest.empty() ? "" : " ") + rest;
}

} // namespace Kui::AssistantTexts
