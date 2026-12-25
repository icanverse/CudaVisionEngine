#ifndef KIVILCIM_UI_TOOLS_LUTGALLERY_H
#define KIVILCIM_UI_TOOLS_LUTGALLERY_H

#include "Data/WorkspaceStateData.h"
#include "imgui.h"

#include <memory>
#include <string>
#include <vector>

class CudaDynamicTexture;
class EngineFactory;

namespace Kui {

    // LUT galerisi: paketlerin ve kullanıcının LUT'ları, düzenlenen katmanın kendi görüntüsünde çizilmiş
    // küçük resimlerle. Tıklanan LUT ayara hemen yazılır; "Vazgeç" açılıştakine döner. Küçük resimler
    // karede birkaç tane üretilir ve ayarın girişi değişince yenilenir.
    //
    // Etkin katmanın ayarlarını .cube olarak kaydetme isteğini (ColorToolData::exportRequested) de karşılar.
    class LutGallery {
    public:
        LutGallery();
        ~LutGallery();
        LutGallery(const LutGallery&) = delete;
        LutGallery& operator=(const LutGallery&) = delete;

        void render(Kdata::WorkspaceStateData& state, ImGuiID viewportId);

        // GL / CUDA kaynakları bağlam kapanmadan bırakılır.
        void release();

    private:
        struct Item;

        std::vector<std::unique_ptr<Item>> items;
        std::unique_ptr<EngineFactory> engine;
        int engineWidth = 0;
        int engineHeight = 0;
        std::size_t nextThumbnail = 0;
        unsigned long long inputRevision = 0;

        bool isOpen = false;
        std::string originalReference;                 // "Vazgeç" için
        std::string errorText;
        std::string pendingMessage;                    // dosya penceresinden sonraki karede gösterilir
        bool pendingMessageError = false;

        void open(Kdata::WorkspaceStateData& state);
        void loadItems();
        void updateThumbnails(const Kdata::AdjustmentInput& input);
        void renderGrid(Kdata::LayerAdjustment& adjustment, const std::string& key, const std::string& pluginGroup);
        void importFile(Kdata::LayerAdjustment& adjustment, const std::string& key);
        void exportAdjustments(Kdata::WorkspaceStateData& state);
    };

} // namespace Kui

#endif // KIVILCIM_UI_TOOLS_LUTGALLERY_H
