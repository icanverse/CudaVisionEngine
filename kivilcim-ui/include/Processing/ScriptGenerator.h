#ifndef KIVILCIM_UI_PROCESSING_SCRIPTGENERATOR_H
#define KIVILCIM_UI_PROCESSING_SCRIPTGENERATOR_H

#include "Data/WorkspaceStateData.h"
#include "Script/ScriptTypes.h"

#include <string>

namespace Kui {

    // Çalışma alanındaki düzenlemeleri Kıvılcım betiğine çevirir.
    //
    // Düzenlemeler bir "islem duzenle(foto) { … }" bloğuna yazılır; ardından blok
    // projenin görseline uygulanıp kaydedilir (resim foto = oku(…)). Klasördeki tüm
    // resimler için döngü yorum satırı olarak eklenir. Katmanlar alttan üste türlü
    // değişkenlerle çevrilir: arka plan ayarları (maskeli olanlar maske değişkeniyle),
    // metin → metin + ekle, fiziksel → oku(.kdepth) (kayıtlı proje) ya da mesafeHarita(),
    // ışık → ışık değişkenleri + yak(…).ortam(…).golge(…); ardından kırpma ve ölçek.
    // Karşılığı olmayanlar (piksel katmanları, bazı biçim ayarları) "Notlar"da yazılır.
    // Hiç düzenleme yoksa boş metin döner.
    class ScriptGenerator {
    public:
        [[nodiscard]] static bool hasEdits(const Kdata::WorkspaceStateData& state);
        [[nodiscard]] static std::string fromWorkspace(const Kdata::WorkspaceStateData& state, Kscript::Language language);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_SCRIPTGENERATOR_H
