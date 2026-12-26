#ifndef KIVILCIM_RENDER_RENDER_LENSLIBRARY_H
#define KIVILCIM_RENDER_RENDER_LENSLIBRARY_H

#include <string>
#include <utility>
#include <vector>

namespace Krender {

    // Lens ölçümleri: resources/lensfun altındaki Lensfun veritabanı (CC BY-SA 3.0; bkz. KAYNAKLAR.md).
    // Dosyalar ilk kullanımda okunur. Hesap özgündür; Lensfun kitaplığı kullanılmaz.
    class LensLibrary {
    public:
        struct Distortion { float focal; float d[5]; };       // yarıçap çarpanı: d0 + d1 r + d2 r² + d3 r³ + d4 r⁴
        struct Fringing { float focal; float red[3]; float blue[3]; };
        struct Vignetting { float focal, aperture, distance; float k[3]; };

        struct Lens {
            std::string id;                 // "Marka|Model|çarpan": projede saklanır
            std::string maker;
            std::string model;
            std::vector<std::string> mounts;
            float cropFactor = 1.0f;        // ölçümün yapıldığı algılayıcı
            float aspectRatio = 1.5f;
            float minFocal = 0.0f, maxFocal = 0.0f;
            float minAperture = 0.0f;
            std::vector<Distortion> distortion;
            std::vector<Fringing> fringing;
            std::vector<Vignetting> vignetting;

            [[nodiscard]] std::string displayName() const;
        };

        struct Camera {
            std::string maker;
            std::string model;
            std::string mount;
            float cropFactor = 1.0f;
        };

        struct Shot {
            std::string cameraMaker, cameraModel, lensModel;
            float focal = 0.0f;
            float focal35 = 0.0f;
            float aperture = 0.0f;
            float distance = 0.0f;
        };

        struct Match {
            const Camera* camera = nullptr;
            const Lens* lens = nullptr;
            float cropFactor = 1.0f;
        };

        // Çekim bilgisinden makine ve lens. Lens adı güvenle eşleşmezse lens boş kalır.
        [[nodiscard]] static Match match(const Shot& shot);
        [[nodiscard]] static const Lens* find(const std::string& id);
        // Adında aranan sözcüklerin hepsi geçen lensler; makine verilirse yalnızca ona takılanlar.
        [[nodiscard]] static std::vector<const Lens*> search(const std::string& words, const Camera* camera, std::size_t limit);

        // Lens profili ayarının (kivilcim.lens/lens_profili) katsayıları: d0-d4, k0-k2, m0-m2, v1-v3.
        // Yarıçaplar görüntünün yarım köşegenine çevrilir; ara odak uzaklığı komşu ölçümler arasında bulunur.
        [[nodiscard]] static std::vector<std::pair<std::string, float>> coefficients(const Lens& lens, float cropFactor, float focal,
                                                                                     float aperture, float distance);

        [[nodiscard]] static std::size_t lensCount();
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_LENSLIBRARY_H
