#ifndef KIVILCIM_IO_IMPORT_PHOTOINFO_H
#define KIVILCIM_IO_IMPORT_PHOTOINFO_H

#include <string>
#include <vector>

namespace Kio {

    // Çekim bilgisi. Bilinmeyen alan boş ya da 0'dır.
    struct PhotoInfo {
        std::string cameraMaker;
        std::string cameraModel;
        std::string lensModel;
        float focalLength = 0.0f;      // mm
        float focalLength35 = 0.0f;    // 35 mm eşdeğeri
        float aperture = 0.0f;         // f sayısı
        float distance = 0.0f;         // odak mesafesi, metre

        [[nodiscard]] bool empty() const { return cameraModel.empty() && lensModel.empty() && focalLength <= 0.0f; }
    };

    // EXIF: JPEG (APP1) ve TIFF; RAW dosyaları LibRaw ile. Dosya güvenilmezdir: her okuma sınır denetimlidir.
    class PhotoInfoReader {
    public:
        // Bilgi yoksa ya da okunamazsa boş PhotoInfo döner.
        static PhotoInfo read(const std::string& pathUtf8);
        static PhotoInfo parse(const std::vector<unsigned char>& bytes);
    };

} // namespace Kio

#endif // KIVILCIM_IO_IMPORT_PHOTOINFO_H
