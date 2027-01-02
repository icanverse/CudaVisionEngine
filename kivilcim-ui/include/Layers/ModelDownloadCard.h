#ifndef KIVILCIM_UI_LAYERS_MODELDOWNLOADCARD_H
#define KIVILCIM_UI_LAYERS_MODELDOWNLOADCARD_H

#include "Data/WorkspaceStateData.h"
#include "Plugin/Download.h"
#include "imgui.h"

#include <future>
#include <string>

namespace Kui {

    // Yapay zekâ modelinin indirilmesi: tuvalin sol altında küçük kart. Çalışma alanını kilitlemez; bitince istenen işi
    // kendiliğinden başlatmaz (kullanıcı başka şeyle uğraşıyor olabilir), düğmesini gösterir.
    class ModelDownloadCard {
    public:
        ~ModelDownloadCard();

        // areaMin, areaMax: tuvalin boş alanı (ekran).
        void render(Kdata::WorkspaceStateData& state, const ImVec2& areaMin, const ImVec2& areaMax);

    private:
        enum class Phase { HIDDEN, DOWNLOADING, READY, FAILED };

        Phase phase = Phase::HIDDEN;
        Kplugin::DownloadProgress progress;
        std::future<std::string> future;        // hata metni; boşsa başarılı
        std::string error;
        Kdata::SubjectAction action = Kdata::SubjectAction::SELECT;      // inen modelin işi

        void start();
        void update(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_MODELDOWNLOADCARD_H
