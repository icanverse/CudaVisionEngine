#ifndef KIVILCIM_LIGHTING_LIGHTING_LIGHTTYPES_H
#define KIVILCIM_LIGHTING_LIGHTING_LIGHTTYPES_H

#include <vector>

namespace Klight {

    enum class LightType {
        POINT = 0,          // bir noktadan her yöne
        DIRECTIONAL = 1,    // güneş: tüm sahneye aynı yönden
        SPOT = 2            // koni biçimli
    };

    // Tek bir ışık. Konumlar normalize görüntü koordinatındadır (0-1, sol üst,
    // y aşağı); yükseklik ve mesafeler görüntü GENİŞLİĞİ cinsindendir.
    struct LightSource {
        LightType type = LightType::POINT;
        bool enabled = true;
        float color[3] = {1.0f, 0.86f, 0.66f};
        float intensity = 1.2f;

        // Nokta / spot
        float x = 0.5f;
        float y = 0.35f;
        float height = 0.22f;       // taban düzleminden yükseklik
        float radius = 0.75f;       // erişim: bu mesafede ışık sıfıra iner

        // Yönlü (derece): azimut 0 = sağdan, 90 = yukarıdan; yükseklik açısı 90 = tepeden
        float azimuth = 135.0f;
        float elevation = 35.0f;

        // Spot: hedef nokta (yüzeyde) ve koni
        float targetX = 0.5f;
        float targetY = 0.65f;
        float coneAngle = 28.0f;    // yarım açı (derece)
        float coneSoftness = 0.35f; // 0 = sert kenar, 1 = tamamen yumuşak

        bool operator==(const LightSource&) const = default;
    };

    // Bir ışık katmanının tüm ayarları.
    struct LightingSettings {
        std::vector<LightSource> lights;

        float ambientColor[3] = {1.0f, 1.0f, 1.0f};
        float ambientIntensity = 0.45f;     // ışık almayan yerin aydınlığı (1 = değişmez)

        float reliefHeight = 0.06f;         // derinlik 1 → görüntü genişliğinin bu kadarı yükseklik
        // Yüzey yumuşatma (0-1): normal ve gölgeden önce derinlik Gauss ile yumuşatılır.
        // Fiziksel katmanın hat üzerindeki kırışıklarını ve siluet sıçramalarını giderir.
        float surfaceSmoothing = 0.5f;
        // Portre: yüzdeki küçük girinti çıkıntılar (göz çukuru, alın) yok sayılır, ışık ve gölge yumuşak yayılır.
        bool portrait = false;
        // Nesne sınırındaki derinlik sıçraması yüzey eğimi sayılmaz: siluetin dışında ışık halesi oluşmaz.
        // Bu ayardan önce kaydedilen projelerde kapalı açılır, görünümleri değişmez.
        bool keepEdges = true;
        float specularStrength = 0.25f;
        float shininess = 24.0f;

        bool shadows = true;
        float shadowStrength = 0.8f;        // 0 = gölge yok, 1 = tam karanlık (ortam kalır)
        float shadowSoftness = 0.5f;        // 0 = keskin, 1 = çok yumuşak

        bool operator==(const LightingSettings&) const = default;
    };

} // namespace Klight

#endif // KIVILCIM_LIGHTING_LIGHTING_LIGHTTYPES_H
