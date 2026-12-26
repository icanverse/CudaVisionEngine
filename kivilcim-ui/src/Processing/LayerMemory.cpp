#include "Processing/LayerMemory.h"

#include "Cuda/GpuMemory.h"
#include "Processing/LayerStack.h"
#include "Processing/WorkspaceHistory.h"

#include <algorithm>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace Kui {

namespace {

constexpr std::size_t MEGABYTE = std::size_t{1} << 20;
constexpr std::size_t MIN_BYTES = MEGABYTE;   // daha küçüğünü taşımanın yararı yok

enum Tier { HISTORY = 0, HIDDEN = 1, VISIBLE = 2, ACTIVE = 3 };

struct Entry {
    const std::shared_ptr<LayerStack::PixelBuffer>* buffer = nullptr;
    long references = 0;    // geçmişin ve katman yığınının tuttuğu kopya sayısı
    int tier = HISTORY;
    int distance = 1 << 30; // şu anki adıma en yakın kullanımı
};

using Entries = std::unordered_map<const LayerStack::PixelBuffer*, Entry>;

// Başka tutan (vuruş, rötuş, taşıma) varsa data() adresi saklanmış olabilir.
bool isMovable(const Entry& entry) {
    return entry.buffer->use_count() == entry.references && (*entry.buffer)->sizeBytes() >= MIN_BYTES;
}

void add(Entries& entries, const std::shared_ptr<LayerStack::PixelBuffer>& buffer, int tier, int distance) {
    if (!buffer) return;
    Entry& entry = entries[buffer.get()];
    entry.buffer = &buffer;
    ++entry.references;
    entry.tier = std::max(entry.tier, tier);
    entry.distance = std::min(entry.distance, distance);
}

Entries collect(const Kdata::LayerData* layers, const LayerStack& layerStack, const WorkspaceHistory& history) {
    Entries entries;
    history.forEachStep([&](const LayerStack::ContentSnapshot& content, int distance) {
        for (const auto& [id, buffer] : content.pixels) add(entries, buffer, HISTORY, distance);
        for (const auto& [id, buffer] : content.masks) add(entries, buffer, HISTORY, distance);
    });

    std::unordered_map<int, int> layerTiers, maskTiers;
    if (layers != nullptr) {
        for (int i = 0; i < static_cast<int>(layers->layers.size()); ++i) {
            const Kdata::Layer& layer = layers->layers[i];
            const int tier = i == layers->activeLayerIndex ? ACTIVE : Kdata::LayerTree::isShown(*layers, i) ? VISIBLE : HIDDEN;
            layerTiers[layer.id] = tier;
            maskTiers[layer.pixelMask.id] = tier;
            for (const Kdata::LayerAdjustment& adjustment : layer.adjustments) maskTiers[adjustment.pixelMask.id] = tier;
        }
    }
    const auto tierOf = [](const std::unordered_map<int, int>& tiers, int id) {
        const auto it = tiers.find(id);
        return it != tiers.end() ? it->second : static_cast<int>(HIDDEN);
    };
    for (const auto& [id, buffer] : layerStack.pixelMap()) add(entries, buffer, tierOf(layerTiers, id), 0);
    for (const auto& [id, buffer] : layerStack.maskMap()) add(entries, buffer, tierOf(maskTiers, id), 0);
    return entries;
}

} // namespace

std::size_t LayerMemory::reclaim(std::size_t bytes, const Kdata::LayerData& layers, const LayerStack& layerStack,
                                 const WorkspaceHistory& history, bool includeVisible, int maxBuffers) {
    const Entries entries = collect(&layers, layerStack, history);
    std::vector<const Entry*> victims;
    for (const auto& [key, entry] : entries) {
        if (entry.tier > (includeVisible ? VISIBLE : HIDDEN) || (*entry.buffer)->isOnHost() || !isMovable(entry)) continue;
        victims.push_back(&entry);
    }
    std::sort(victims.begin(), victims.end(), [](const Entry* a, const Entry* b) {
        if (a->tier != b->tier) return a->tier < b->tier;
        if (a->distance != b->distance) return a->distance > b->distance;
        return (*a->buffer)->sizeBytes() > (*b->buffer)->sizeBytes();
    });

    std::size_t freed = 0;
    int moved = 0;
    for (const Entry* entry : victims) {
        if (freed >= bytes || (maxBuffers > 0 && moved >= maxBuffers)) break;
        if (!(*entry->buffer)->moveTo(true)) continue;   // RAM'e sığmadı; daha küçüğü sığabilir
        freed += (*entry->buffer)->sizeBytes();
        ++moved;
    }
    return freed;
}

void LayerMemory::update(const Kdata::LayerData& layers, const LayerStack& layerStack, const WorkspaceHistory& history) {
    const Kcore::GpuMemory::Usage usage = Kcore::GpuMemory::usage();
    if (usage.deviceTotal == 0) return;
    const std::size_t room = Kcore::GpuMemory::deviceRoom();
    const std::size_t low = std::min<std::size_t>(usage.deviceLimit / 8, 1024 * MEGABYTE);

    if (room < low) {
        // Görünür katman ancak yer gerçekten bitince iner; dönüş eşiği daha yüksek olduğu için gidip gelmez.
        if (usage.hostLimit > 0) reclaim(low - room, layers, layerStack, history, room < low / 4, 1);
        return;
    }
    if (usage.hostBytes == 0) return;

    const Entries entries = collect(&layers, layerStack, history);
    const Entry* best = nullptr;
    for (const auto& [key, entry] : entries) {
        if (entry.tier < VISIBLE || !(*entry.buffer)->isOnHost() || !isMovable(entry)) continue;
        if ((*entry.buffer)->sizeBytes() + 2 * low > room) continue;
        if (best == nullptr || entry.tier > best->tier) best = &entry;
    }
    if (best != nullptr) (*best->buffer)->moveTo(false);
}

std::size_t LayerMemory::historyBytes(const LayerStack& layerStack, const WorkspaceHistory& history, std::size_t* historyOnlyHost) {
    std::size_t device = 0, host = 0;
    for (const auto& [key, entry] : collect(nullptr, layerStack, history)) {
        if (entry.tier != HISTORY) continue;
        ((*entry.buffer)->isOnHost() ? host : device) += (*entry.buffer)->sizeBytes();
    }
    if (historyOnlyHost != nullptr) *historyOnlyHost = host;
    return device;
}

} // namespace Kui
