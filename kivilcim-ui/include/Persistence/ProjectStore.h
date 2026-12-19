#ifndef KIVILCIM_UI_PERSISTENCE_PROJECTSTORE_H
#define KIVILCIM_UI_PERSISTENCE_PROJECTSTORE_H

#include "Data/WorkspaceStateData.h"

#include <filesystem>

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Çalışma alanının diske kaydı.
    //
    // Klasör: <proje klasörü>/kivilcim_<id>/
    //   proje.kvlcm            katman tanımları + ayarlar (KvlcmSerializer, KVLCM_V2)
    //   katman_<id>.png        piksel katmanları (proxy boyutunda RGBA)
    //   derinlik_<id>.kdepth   fiziksel katmanlar (Kdepth::DepthLayerDocument::save)
    // Proje klasörü ProjectData::kvlcmDir'dir; boşsa varsayılan proje klasörü kullanılır.
    class ProjectStore {
    public:
        [[nodiscard]] static std::filesystem::path projectFolder(const Kdata::ProjectData& project);
        [[nodiscard]] static bool exists(const Kdata::ProjectData& project);

        static bool save(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack);

        // pipeline hazır ve layerStack initialize edilmiş olmalıdır. Kayıt yoksa false.
        static bool load(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_PROJECTSTORE_H
