#ifndef KIVILCIM_UI_PROCESSING_WORKSPACEHISTORY_H
#define KIVILCIM_UI_PROCESSING_WORKSPACEHISTORY_H

#include "Data/WorkspaceStateData.h"
#include "Processing/LayerStack.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Kui {

    // Çalışma alanının geri al / yinele geçmişi.
    //
    // Her adım çalışma alanının anlık görüntüsüdür: ayarlar, katman tanımları ve
    // katman içerikleri (paylaşımlı işaretçiler; içerik kopyalanmaz). Adımlar
    // otomatik kaydedilir: her karenin sonunda durum son adımdan farklıysa ve
    // hiçbir arayüz öğesi etkin değilse (kaydırıcı bırakıldı, ad yazımı bitti)
    // yeni adım eklenir. Böylece bir kaydırıcı sürüklemesi tek adım olur.
    // Fiziksel Katman editörü açıkken kayıt askıya alınır; editörün kendi geri
    // alması vardır ve kapanışta tüm düzenleme tek adım olur.
    // Katman seçimi geri alma adımı oluşturmaz.
    class WorkspaceHistory {
    public:
        static constexpr std::size_t DEFAULT_MAX_STEPS = 50;
        // Geçmişin tuttuğu piksel tamponlarının (katmanlar belge çözünürlüğünde) VRAM sınırındaki payı. Aşılınca eski
        // tamponlar ek belleğe (RAM) iner; RAM de doluysa en eski adımlar düşer (en az MIN_STEPS adım kalır).
        // Toplam VRAM okunamazsa FALLBACK_BUDGET kullanılır.
        static constexpr double VRAM_BUDGET_FRACTION = 0.30;
        static constexpr std::size_t FALLBACK_BUDGET = 1536ull << 20;
        static constexpr std::size_t MIN_STEPS = 3;

        void reset(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack);
        void clear();

        void setSuspended(bool suspended) { isSuspended = suspended; }

        // Karenin sonunda çağrılır.
        void captureIfChanged(Kdata::WorkspaceStateData& state, const LayerStack& layerStack, bool interfaceBusy);

        bool undo(Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        bool redo(Kdata::WorkspaceStateData& state, LayerStack& layerStack);

        // UNDO / REDO eylemi (Baz Bar, Düzen menüsü) bekliyorsa işler ve NONE'a çeker.
        bool handleAction(Kdata::WorkspaceStateData& state, LayerStack& layerStack);

        [[nodiscard]] bool canUndo() const { return current > 0; }
        [[nodiscard]] bool canRedo() const { return current >= 0 && current + 1 < static_cast<int>(steps.size()); }

        // Kaydedilmemiş değişiklik var mı (son kayıttan bu yana)?
        [[nodiscard]] bool isDirty() const { return current != savedStep; }
        void markSaved() { savedStep = current; }
        // Adıma dönüşmemiş değişiklik (açık bir editörde ya da sürükleme sırasında) var mı?
        [[nodiscard]] bool hasPendingChange(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) const;
        // Her yeni adımda, geri almada ve yinelemede artar (otomatik kayıt: son kopyadan beri değişti mi?).
        [[nodiscard]] std::uint64_t getRevision() const { return revision; }

        // visit(içerik, şu anki adıma uzaklık): LayerMemory tamponları buradan görür.
        template <typename Visitor>
        void forEachStep(Visitor&& visit) const {
            for (int i = 0; i < static_cast<int>(steps.size()); ++i) visit(steps[i].content, i > current ? i - current : current - i);
        }

    private:
        struct Step {
            Kdata::AdjustmentContext adjustments;
            Kdata::LayerData layers;
            std::vector<Kutil::SelectionShape> selection;   // seçim de geri alınabilir
            Kdata::CropData crop;
            LayerStack::ContentSnapshot content;
            std::uint64_t contentSignature = 0;
        };

        [[nodiscard]] Step capture(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack) const;
        void apply(const Step& step, Kdata::WorkspaceStateData& state, LayerStack& layerStack);
        void updateFlags(Kdata::WorkspaceStateData& state) const;
        // Adımların paylaşmadığı (geçmişe özgü) piksel belleği bütçeyi aşarsa RAM'e indirir ya da en eski adımları düşer.
        void enforceMemoryBudget(const Kdata::LayerData& layers, const LayerStack& layerStack);
        [[nodiscard]] static std::size_t memoryBudget();

        std::vector<Step> steps;
        int current = -1;
        int savedStep = -1;
        std::uint64_t revision = 0;
        std::size_t maxSteps = DEFAULT_MAX_STEPS;
        bool isSuspended = false;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PROCESSING_WORKSPACEHISTORY_H
