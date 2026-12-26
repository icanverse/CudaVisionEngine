#ifndef KIVILCIM_UI_DATA_LAYERTREE_H
#define KIVILCIM_UI_DATA_LAYERTREE_H

#include "Data/LayerData.h"

namespace Kdata {

    // Katman gruplarının ağaç işlemleri.
    //
    // Katmanlar tek düz listede kalır (0 en alttaki); grup üyeliği Layer::parentId ile tutulur. Kural: grubun
    // üyeleri listede grubun hemen altında kesintisiz durur, grup katmanı onların üstündedir. Böylece bir
    // katmanın alt ağacı her zaman [subtreeBegin, index] aralığıdır. Bütün taşıma işlemleri bu kuralı korur.
    class LayerTree {
    public:
        // Taşımada hedef: ref katmanının üstü / altı ya da ref grubunun içi (en üstü / en altı).
        enum class Place { ABOVE, BELOW, INSIDE_TOP, INSIDE_BOTTOM };
        struct Target {
            int referenceId = -1;
            Place place = Place::ABOVE;
            [[nodiscard]] bool valid() const { return referenceId >= 0; }
        };

        [[nodiscard]] static int indexOf(const LayerData& layers, int id);
        // Katmanın (grupsa üyeleriyle) listedeki ilk indeksi.
        [[nodiscard]] static int subtreeBegin(const LayerData& layers, int index);
        // [index]'i içeren ve ebeveyni parentId olan ata (kendisi olabilir); yoksa -1.
        [[nodiscard]] static int ancestorUnder(const LayerData& layers, int index, int parentId);
        [[nodiscard]] static bool isInside(const LayerData& layers, int id, int groupId);
        [[nodiscard]] static int depth(const LayerData& layers, int index);
        // Kapalı bir grubun içinde mi (listede gösterilmez)?
        [[nodiscard]] static bool isCollapsedAway(const LayerData& layers, int index);
        // Kendisi ve bütün üst grupları görünür mü?
        [[nodiscard]] static bool isShown(const LayerData& layers, int index);
        // Kırpılmış katmanın tabanı (aynı gruptaki, altındaki ilk kırpılmamış görüntülü katman); yoksa -1.
        [[nodiscard]] static int clipBase(const LayerData& layers, int index);

        // Katman dönüştürülebilir mi (piksel, metin, grup; arka plan değil)?
        [[nodiscard]] static bool canTransform(const Layer& layer);
        // Katmanın piksellerinden tuvale: kendi dönüşümü, sonra içinde olduğu grupların dönüşümleri. includeSelf false:
        // yalnızca gruplar. aspect: belgenin genişlik / yükseklik oranı.
        [[nodiscard]] static Kutil::TransformChain transformChain(const LayerData& layers, int index, float aspect, bool includeSelf = true);

        // Tuval uzayındaki içerik (yapıştırılan, taşınan parça) dönüştürülmüş bir grubun içine düşerse grubun üstüne alınır:
        // yoksa ikinci kez dönüşürdü.
        static void placeOutsideTransforms(LayerData& layers, int id);

        [[nodiscard]] static bool canMoveTo(const LayerData& layers, int id, const Target& target);
        static bool moveTo(LayerData& layers, int id, const Target& target);
        // Yukarı (+1) / aşağı (-1) düğmesinin hedefi: komşunun öte yanı, açık grubun içi ya da gruptan dışarı.
        [[nodiscard]] static Target step(const LayerData& layers, int index, int direction);

        // Bozuk ebeveynleri (silinmiş, döngülü, grup olmayan) köke alır ve sıralama kuralını kurar.
        static void normalize(LayerData& layers);
    };

} // namespace Kdata

#endif // KIVILCIM_UI_DATA_LAYERTREE_H
