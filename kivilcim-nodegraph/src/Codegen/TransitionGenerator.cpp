#include "Codegen/TransitionGenerator.h"

#include <random>
#include <string>

namespace Knode {

namespace {

constexpr float COLUMN = 250.0f;
constexpr float ROW = 200.0f;

// Düğümleri port adlarıyla bağlayan küçük yardımcı.
struct Builder {
    NodeGraph graph;

    explicit Builder(const char* name) {
        graph.name = name;
        graph.context = GraphContext::TRANSITION;
    }
    int add(const char* type, float column, float row) {
        const Node* node = graph.addNode(type, column * COLUMN, row * ROW);
        return node != nullptr ? node->id : -1;
    }
    void output(float column, float row) { graph.replaceOutput(graph.outputNode()->id, column * COLUMN, row * ROW); }
    [[nodiscard]] int out() const { return graph.outputNode()->id; }
    void link(int from, const char* output, int to, const char* input) {
        const Node* source = graph.find(from);
        const Node* target = graph.find(to);
        if (source != nullptr && target != nullptr) {
            graph.connect(from, source->definition()->outputIndex(output), to, target->definition()->inputIndex(input));
        }
    }
    void set(int node, const char* input, NodeValue value) {
        if (const Node* target = graph.find(node)) graph.setValue(node, target->definition()->inputIndex(input), value);
    }
    void expose(int node, const char* input, const char* label, float minimum, float maximum) {
        const Node* target = graph.find(node);
        if (target == nullptr) return;
        const int index = target->definition()->inputIndex(input);
        graph.setExposed(node, index, true);
        graph.describeExposed(node, index, label, minimum, maximum);
    }
};

} // namespace

NodeGraph TransitionGenerator::starter() {
    Builder b("Yeni geçiş");
    b.graph.duration = 0.9f;
    b.output(3, 0);
    const int from = b.add("eskiSayfa", 0, 0), to = b.add("yeniSayfa", 0, 1), direction = b.add("yon", 0, 2);
    const int mask = b.add("gecisMaskesi", 1, 2), mix = b.add("karistir", 2, 0);
    b.set(mask, "yumusaklik", {0.25f});
    b.link(direction, "eksen", mask, "desen");
    b.link(from, "renk", mix, "a");
    b.link(to, "renk", mix, "b");
    b.link(mask, "maske", mix, "t");
    b.link(mix, "sonuc", b.out(), "renk");
    b.expose(mask, "yumusaklik", "Kenar yumuşaklığı", 0.01f, 0.8f);
    return b.graph;
}

NodeGraph TransitionGenerator::random(std::uint32_t seed) {
    std::mt19937 engine(seed);
    // std dağıtımları derleyiciye göre değişir; aynı tohum her yerde aynı sonucu versin.
    const auto unit = [&] { return static_cast<float>(engine() >> 8) / 16777216.0f; };
    const auto between = [&](float low, float high) { return low + (high - low) * unit(); };
    const auto chance = [&](float probability) { return unit() < probability; };

    Builder b("Rastgele geçiş");
    b.graph.duration = between(0.9f, 1.7f);
    b.output(8, 0);

    // Her desen 0-1 arasında bir sayı verir; küçük yer önce açılır.
    const auto pattern = [&](int kind, float row, bool first) {
        const char* const scaleLabel = first ? "Desen sıklığı" : "İkinci desen sıklığı";
        switch (kind) {
            case 0: {
                const int direction = b.add("yon", 0, row);
                return std::pair<int, const char*>(direction, "eksen");
            }
            case 1: {
                const int position = b.add("konum", 0, row), noise = b.add("yumusakGurultu", 1, row), spread = b.add("yumusakAdim", 2, row);
                b.set(noise, "olcek", {between(2.5f, 10.0f)});
                b.set(noise, "ayrinti", {between(2.0f, 6.0f)});
                b.set(spread, "alt", {0.22f});
                b.set(spread, "ust", {0.78f});
                b.link(position, "konum", noise, "konum");
                b.link(noise, "deger", spread, "x");
                b.expose(noise, "olcek", scaleLabel, 1.0f, 16.0f);
                return std::pair<int, const char*>(spread, "deger");
            }
            case 2: {
                const int position = b.add("konum", 0, row), cells = b.add("hucre", 1, row);
                b.set(cells, "olcek", {between(4.0f, 16.0f)});
                b.link(position, "konum", cells, "konum");
                b.expose(cells, "olcek", scaleLabel, 2.0f, 30.0f);
                return std::pair<int, const char*>(cells, "rastgele");
            }
            case 3: {
                const int blocks = b.add("uvBlok", 0, row), hash = b.add("karma", 1, row);
                b.set(blocks, "sayi", {static_cast<float>(static_cast<int>(between(12.0f, 70.0f)))});
                b.link(blocks, "uv", hash, "konum");
                b.expose(blocks, "sayi", first ? "Blok sayısı" : "İkinci desenin blok sayısı", 6.0f, 160.0f);
                return std::pair<int, const char*>(hash, "deger");
            }
            default: {
                const int position = b.add("konum", 0, row), center = b.add("cikar", 1, row), length = b.add("uzunluk", 2, row);
                b.set(center, "b", {0.889f, 0.5f, 0.0f});
                b.link(position, "konum", center, "a");
                b.link(center, "sonuc", length, "v");
                return std::pair<int, const char*>(length, "deger");
            }
        }
    };
    const int firstKind = static_cast<int>(unit() * 5.0f) % 5;
    std::pair<int, const char*> shape = pattern(firstKind, 3.0f, true);
    if (firstKind == 0 || firstKind == 4 || chance(0.6f)) {
        // Düz desenler tek başına sıradan kalır: farklı bir desenle karışır.
        int secondKind = static_cast<int>(unit() * 5.0f) % 5;
        if (secondKind == firstKind) secondKind = (secondKind + 1) % 5;
        const std::pair<int, const char*> second = pattern(secondKind, 4.5f, false);
        const float share = between(0.35f, 0.65f);
        const int a = b.add("aralik", 3, 3), c = b.add("aralik", 3, 4.5f), sum = b.add("sayiTopla", 4, 3);
        b.set(a, "son", {share});
        b.set(c, "son", {1.0f - share});
        b.link(shape.first, shape.second, a, "x");
        b.link(second.first, second.second, c, "x");
        b.link(a, "deger", sum, "a");
        b.link(c, "deger", sum, "b");
        shape = {sum, "deger"};
    }
    const int mask = b.add("gecisMaskesi", 5, 3);
    b.set(mask, "yumusaklik", {between(0.05f, 0.35f)});
    b.link(shape.first, shape.second, mask, "desen");
    b.expose(mask, "yumusaklik", "Kenar yumuşaklığı", 0.01f, 0.6f);

    const int from = b.add("eskiSayfa", 5, 0), to = b.add("yeniSayfa", 5, 1), mix = b.add("karistir", 6.5f, 0);
    b.link(from, "renk", mix, "a");
    b.link(to, "renk", mix, "b");
    b.link(mask, "maske", mix, "t");
    b.link(mix, "sonuc", b.out(), "renk");

    if (chance(0.5f)) {
        // Geçişin ortasında en güçlü, uçlarda sıfır bükülme.
        const int progress = b.add("ilerleme", 0, 0), turn = b.add("aralik", 2, 0), zoom = b.add("aralik", 2, 1), warp = b.add("uvDonustur", 3.5f, 0);
        b.set(turn, "son", {chance(0.5f) ? between(-60.0f, 60.0f) : 0.0f});
        b.set(zoom, "bas", {1.0f});
        b.set(zoom, "son", {between(1.15f, 1.8f)});
        b.link(progress, "tepe", turn, "x");
        b.link(progress, "tepe", zoom, "x");
        b.link(turn, "deger", warp, "dondur");
        b.link(zoom, "deger", warp, "yakinlastir");
        b.link(warp, "uv", from, "uv");
        b.link(warp, "uv", to, "uv");
        b.expose(turn, "son", "Dönüş açısı", -180.0f, 180.0f);
        b.expose(zoom, "son", "Yakınlaşma", 1.0f, 3.0f);
    }
    if (chance(0.55f)) {
        const int color = b.add("hsvRenk", 5, 5), glow = b.add("carp", 6.5f, 3);
        b.set(color, "ton", {unit()});
        b.set(color, "doygunluk", {between(0.5f, 0.95f)});
        b.link(color, "renk", glow, "a");
        b.link(mask, "kenar", glow, "b");
        b.link(glow, "sonuc", b.out(), "isima");
        b.expose(color, "ton", "Işık tonu", 0.0f, 1.0f);
        b.expose(color, "parlaklik", "Işık gücü", 0.0f, 1.0f);
    }
    return b.graph;
}

} // namespace Knode
