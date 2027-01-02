#ifndef KIVILCIM_UTILITY_MERGE_FRAMEMERGER_H
#define KIVILCIM_UTILITY_MERGE_FRAMEMERGER_H

#include <cstddef>
#include <numeric>
#include <vector>

namespace Kutil {

    struct MergedImage {
        int width = 0;
        int height = 0;
        std::vector<float> rgba;
        bool reduced = false;           // bellek ya da boyut sınırı yüzünden küçültüldü
    };

    // Birden çok kareden tek görüntü. Kareler bellekte tutulmaz, iki kez verilir: measure hepsine sırayla, analyze ve prepare bir kez,
    // blend hepsine blendOrder sırasıyla, sonra finish. Kareler RGB float, aynı boyut. Hata: std::exception.
    class FrameMerger {
    public:
        virtual ~FrameMerger() = default;
        // false: kare diğerlerine benzemiyor, kullanılmayacak. Bazı birleştiriciler buna analyze'da karar verir (isUsed).
        virtual bool measure(const std::vector<float>& rgb, int width, int height) = 0;
        // Yalnızca işlemcide çalışır: arka plan iş parçacığında çağrılabilir.
        virtual void analyze() {}
        virtual void prepare() = 0;
        virtual void blend(const std::vector<float>& rgb) = 0;
        virtual void finish(MergedImage& result) = 0;
        [[nodiscard]] virtual bool isUsed(std::size_t index) const = 0;
        [[nodiscard]] virtual std::vector<std::size_t> blendOrder(std::size_t count) const {
            std::vector<std::size_t> order(count);
            std::iota(order.begin(), order.end(), std::size_t{0});
            return order;
        }
        // width x height boyutlu count kare için ekran kartı belleği (bayt).
        [[nodiscard]] virtual std::size_t memoryNeeded(int width, int height, std::size_t count) const = 0;
    };

} // namespace Kutil

#endif // KIVILCIM_UTILITY_MERGE_FRAMEMERGER_H
