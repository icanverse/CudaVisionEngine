#ifndef KIVILCIM_UI_PROCESSING_LIGHTEFFECTS_H
#define KIVILCIM_UI_PROCESSING_LIGHTEFFECTS_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"
#include "Processing/LightEffectPackage.h"

#include <memory>
#include <string>
#include <vector>

namespace Kui {

    class AdjustmentPipeline;
    class SelectionPipeline;

    // Işık efektleri: hazır paketten, elle de kurulabilen katmanlardan oluşan bir grup yapar.
    //   - Paket seçilince grup kurulur ve tuvalde görünür (previewing: geçmiş askıda). Kabul edilince tek geri alma adımı olur,
    //     vazgeçilince kalkar. Grup sonradan seçilirse aynı panelle düzenlenir; her değişiklik olağan geri alma adımıdır.
    //   - Özne: seçim varsa o; yoksa yapay zekâ ile aranır (SubjectDialog seçimi doldurur). Seçim efekt kurulunca kalkar,
    //     vazgeçilince geri gelir.
    //   - Küçük resimler belgenin küçük kopyasında, aynı kodla üretilir; karede en çok bir tane.
    // Seçim menüsünün tek başına kurduğu ayar katmanları da buradadır: Odak vurgusu, Kenar ışığı; ayrıca seçimi ters çevirme.
    class LightEffects {
    public:
        LightEffects();
        ~LightEffects();

        // Paneli açar: paketler okunur; özne yoksa aranır (model kuruluysa).
        static void open(Kdata::WorkspaceStateData& state);
        // Seçili grup ışık efektiyse o; değilse nullptr.
        [[nodiscard]] static Kdata::Layer* activeGroup(Kdata::LayerData& layers);

        // Her karede, seçim maskesi hazırlandıktan sonra.
        void update(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline, const SelectionPipeline& selection);
        [[nodiscard]] static bool holdsHistory(const Kdata::WorkspaceStateData& state) { return state.editors.lightEffects.previewing; }
        void release();     // belge kapanınca; GL bağlamı yaşarken

    private:
        struct Package {
            std::string id;
            LightEffectPackage content;
            unsigned int texture = 0;
        };
        struct Thumbnails;

        std::vector<Package> packages;
        bool wasOpen = false;
        bool searched = false;                          // özne bu açılışta bir kez arandı
        Kdata::LightEffectRequest waiting = Kdata::LightEffectRequest::NONE;    // özne bulununca yapılacak iş
        Kdata::LightEffectTag waitingTag;
        LayerStack::PixelBuffer subject;                // belge boyutunda 8 bit; boş: bilinmiyor
        std::uint64_t subjectKey = 0;
        std::vector<Kutil::SelectionShape> shelvedSelection;    // önizlemede kaldırılan seçim
        int shelvedActive = -1;
        int lineLayerId = -1;                           // panel açılırken seçili olan çizgi katmanı
        std::unique_ptr<Thumbnails> thumbnails;

        void loadPackages(Kdata::LightEffectsContext& context);
        [[nodiscard]] const Package* find(const std::string& id) const;
        bool captureSubject(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, const SelectionPipeline& selection);
        bool subjectFromGroup(const Kdata::LayerData& layers, const LayerStack& layerStack, int groupIndex);
        int build(Kdata::LayerData& layers, LayerStack& layerStack, const Package& package, const Kdata::LightEffectTag& tag, float projectWidth,
                  const unsigned char* mask, const Kdata::Layer* line, int index, int parentId);
        bool configure(Kdata::LayerData& layers, const Package& package, const Kdata::LightEffectTag& tag, int groupIndex, float projectWidth);
        void remove(Kdata::WorkspaceStateData& state, LayerStack& layerStack, int groupId);
        void choose(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void finish(Kdata::WorkspaceStateData& state, bool keep, LayerStack& layerStack);
        void addFromSelection(Kdata::WorkspaceStateData& state, LayerStack& layerStack, bool rim);
        void updateThumbnails(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, AdjustmentPipeline& pipeline);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_LIGHTEFFECTS_H
