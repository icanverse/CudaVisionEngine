#include "Data/LayerTree.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace Kdata {

int LayerTree::indexOf(const LayerData& layers, int id) {
    if (id < 0) return -1;
    for (int i = 0; i < static_cast<int>(layers.layers.size()); ++i) {
        if (layers.layers[i].id == id) return i;
    }
    return -1;
}

int LayerTree::ancestorUnder(const LayerData& layers, int index, int parentId) {
    // Bozuk (döngülü) veride sonsuz döngüye girmemek için adım sayısı sınırlıdır.
    for (std::size_t guard = 0; index >= 0 && guard <= layers.layers.size(); ++guard) {
        if (layers.layers[index].parentId == parentId) return index;
        index = indexOf(layers, layers.layers[index].parentId);
    }
    return -1;
}

bool LayerTree::isInside(const LayerData& layers, int id, int groupId) {
    const int index = indexOf(layers, id);
    return index >= 0 && ancestorUnder(layers, index, groupId) >= 0;
}

int LayerTree::subtreeBegin(const LayerData& layers, int index) {
    const int id = layers.layers[index].id;
    if (layers.layers[index].type != LayerType::GROUP) return index;
    int begin = index;
    while (begin > 0 && ancestorUnder(layers, begin - 1, id) >= 0) --begin;
    return begin;
}

int LayerTree::depth(const LayerData& layers, int index) {
    int result = 0;
    int parent = indexOf(layers, layers.layers[index].parentId);
    while (parent >= 0 && result < static_cast<int>(layers.layers.size())) {
        ++result;
        parent = indexOf(layers, layers.layers[parent].parentId);
    }
    return result;
}

bool LayerTree::isCollapsedAway(const LayerData& layers, int index) {
    int parent = indexOf(layers, layers.layers[index].parentId);
    for (std::size_t guard = 0; parent >= 0 && guard <= layers.layers.size(); ++guard) {
        if (!layers.layers[parent].isExpanded) return true;
        parent = indexOf(layers, layers.layers[parent].parentId);
    }
    return false;
}

bool LayerTree::isShown(const LayerData& layers, int index) {
    for (std::size_t guard = 0; index >= 0 && guard <= layers.layers.size(); ++guard) {
        if (!layers.layers[index].isVisible) return false;
        index = indexOf(layers, layers.layers[index].parentId);
    }
    return true;
}

bool LayerTree::canTransform(const Layer& layer) {
    // Degrade tüm katmanı kaplar; yeri kendi uçlarıyla değişir.
    if (layer.type == LayerType::SHAPE && layer.shape.type == ShapeType::GRADIENT) return false;
    return !layer.isBackground && (layer.type == LayerType::PIXEL || layer.type == LayerType::TEXT ||
                                    layer.type == LayerType::SHAPE || layer.type == LayerType::SMART || layer.type == LayerType::GROUP);
}

Kutil::TransformChain LayerTree::transformChain(const LayerData& layers, int index, float aspect, bool includeSelf) {
    Kutil::TransformChain chain(aspect);
    if (index < 0 || index >= static_cast<int>(layers.layers.size()) || !canTransform(layers.layers[index])) return chain;
    if (includeSelf) chain.add(layers.layers[index].transform);
    int parent = indexOf(layers, layers.layers[index].parentId);
    for (std::size_t guard = 0; parent >= 0 && guard <= layers.layers.size(); ++guard) {
        chain.add(layers.layers[parent].transform);
        parent = indexOf(layers, layers.layers[parent].parentId);
    }
    return chain;
}

void LayerTree::placeOutsideTransforms(LayerData& layers, int id) {
    int outermost = -1;
    int parent = indexOf(layers, id);
    for (std::size_t guard = 0; parent >= 0 && guard <= layers.layers.size(); ++guard) {
        if (layers.layers[parent].id != id && !layers.layers[parent].transform.isIdentity()) outermost = layers.layers[parent].id;
        parent = indexOf(layers, layers.layers[parent].parentId);
    }
    if (outermost < 0) return;
    layers.layers[indexOf(layers, id)].isClipped = false;
    if (moveTo(layers, id, {outermost, Place::ABOVE})) layers.activeLayerIndex = indexOf(layers, id);
}

int LayerTree::clipBase(const LayerData& layers, int index) {
    if (!layers.layers[index].isClipped) return -1;
    const int parentId = layers.layers[index].parentId;
    int below = subtreeBegin(layers, index) - 1;
    while (below >= 0 && layers.layers[below].parentId == parentId) {
        const Layer& candidate = layers.layers[below];
        if (!candidate.isClipped && candidate.type != LayerType::DEPTH) {   // fiziksel katman yalnızca veridir, atlanır
            return candidate.type == LayerType::LIGHT || candidate.type == LayerType::ADJUSTMENT ? -1 : below;   // kendi görüntüleri yoktur
        }
        below = subtreeBegin(layers, below) - 1;
    }
    return -1;
}

bool LayerTree::canMoveTo(const LayerData& layers, int id, const Target& target) {
    const int index = indexOf(layers, id);
    const int reference = indexOf(layers, target.referenceId);
    if (index < 0 || reference < 0 || index == reference) return false;
    const Layer& moved = layers.layers[index];
    if (moved.isBackground || moved.isLocked) return false;
    if (isInside(layers, target.referenceId, id)) return false;   // grup kendi içine taşınamaz
    const Layer& other = layers.layers[reference];
    if (other.isBackground) return target.place == Place::ABOVE;  // arka plan hep en altta
    if (target.place == Place::INSIDE_TOP || target.place == Place::INSIDE_BOTTOM) {
        return other.type == LayerType::GROUP && !other.isLocked;
    }
    return true;
}

bool LayerTree::moveTo(LayerData& layers, int id, const Target& target) {
    if (!canMoveTo(layers, id, target)) return false;
    const int activeId = layers.hasActiveLayer() ? layers.layers[layers.activeLayerIndex].id : -1;

    const int index = indexOf(layers, id);
    const int begin = subtreeBegin(layers, index);
    std::vector<Layer> block(std::make_move_iterator(layers.layers.begin() + begin),
                             std::make_move_iterator(layers.layers.begin() + index + 1));
    layers.layers.erase(layers.layers.begin() + begin, layers.layers.begin() + index + 1);

    const int reference = indexOf(layers, target.referenceId);
    int insertAt = reference;                                 // INSIDE_TOP: grubun hemen altı
    int parentId = layers.layers[reference].id;
    switch (target.place) {
        case Place::ABOVE:
            insertAt = reference + 1;
            parentId = layers.layers[reference].parentId;
            break;
        case Place::BELOW:
            insertAt = subtreeBegin(layers, reference);
            parentId = layers.layers[reference].parentId;
            break;
        case Place::INSIDE_BOTTOM: insertAt = subtreeBegin(layers, reference); break;
        case Place::INSIDE_TOP: break;
    }
    block.back().parentId = parentId;
    layers.layers.insert(layers.layers.begin() + insertAt, std::make_move_iterator(block.begin()),
                         std::make_move_iterator(block.end()));
    if (activeId >= 0) layers.activeLayerIndex = indexOf(layers, activeId);
    return true;
}

LayerTree::Target LayerTree::step(const LayerData& layers, int index, int direction) {
    if (index < 0 || index >= static_cast<int>(layers.layers.size())) return {};
    const Layer& layer = layers.layers[index];
    Target target;
    if (direction > 0) {
        if (index + 1 >= static_cast<int>(layers.layers.size())) return {};
        const int sibling = ancestorUnder(layers, index + 1, layer.parentId);
        if (sibling < 0) {
            target = {layer.parentId, Place::ABOVE};          // grubun en üstünde: dışarı
        } else {
            const Layer& other = layers.layers[sibling];
            const bool enter = other.type == LayerType::GROUP && other.isExpanded && !other.isLocked;
            target = {other.id, enter ? Place::INSIDE_BOTTOM : Place::ABOVE};
        }
    } else {
        const int below = subtreeBegin(layers, index) - 1;
        if (below < 0) return {};
        const Layer& other = layers.layers[below];
        if (other.parentId != layer.parentId || (other.isBackground && layer.parentId >= 0)) {
            target = {layer.parentId, Place::BELOW};          // grubun en altında: dışarı
        } else {
            const bool enter = other.type == LayerType::GROUP && other.isExpanded && !other.isLocked;
            target = {other.id, enter ? Place::INSIDE_TOP : Place::BELOW};
        }
    }
    return canMoveTo(layers, layer.id, target) ? target : Target{};
}

void LayerTree::normalize(LayerData& layers) {
    const int activeId = layers.hasActiveLayer() ? layers.layers[layers.activeLayerIndex].id : -1;
    for (int i = static_cast<int>(layers.layers.size()) - 1; i >= 0; --i) {   // üst gruplar önce düzelir
        Layer& layer = layers.layers[i];
        const int parent = indexOf(layers, layer.parentId);
        const bool valid = parent >= 0 && layers.layers[parent].type == LayerType::GROUP && !layer.isBackground &&
                           parent != i && ancestorUnder(layers, parent, -1) >= 0;
        if (!valid) layer.parentId = -1;
    }

    std::vector<Layer> ordered;
    ordered.reserve(layers.layers.size());
    const auto emit = [&](const auto& self, int parentId) -> void {
        for (std::size_t i = 0; i < layers.layers.size(); ++i) {
            if (layers.layers[i].parentId != parentId) continue;
            const int id = layers.layers[i].id;
            if (layers.layers[i].type == LayerType::GROUP) self(self, id);
            ordered.push_back(layers.layers[i]);
        }
    };
    emit(emit, -1);
    layers.layers = std::move(ordered);
    if (activeId >= 0) layers.activeLayerIndex = indexOf(layers, activeId);
}

} // namespace Kdata
