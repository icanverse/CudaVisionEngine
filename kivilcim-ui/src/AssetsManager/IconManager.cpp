#include "AssetsManager/IconManager.h"

#include "AssetsManager/IconAtlasLayout.h"
#include "Platform/Resources.h"
#include "TextureUtility/TextureUtility.h"

#include "imgui_impl_opengl3_loader.h"

#include <iostream>

unsigned int IconManager::atlasTexture = 0;
std::unordered_map<Icon, IconUV> IconManager::uvCache;

void IconManager::initialize() {
    int atlasWidth = 0;
    int atlasHeight = 0;

    const std::string atlasPath = Kcore::Resources::pathUtf8(Kui::ICON_ATLAS_PATH);
    atlasTexture = TextureUtility::loadMipmappedTextureFromFile(
        atlasPath.c_str(),
        atlasWidth,
        atlasHeight
    );

    if (atlasTexture == 0) {
        std::cout << "[IconManager - HATA] Ikon atlasi yuklenemedi: " << atlasPath << "\n";
        return;
    }

    const int expectedWidth = Kui::ICON_ATLAS_COLUMNS * Kui::ICON_ATLAS_CELL_SIZE;
    const int expectedHeight = Kui::ICON_ATLAS_ROWS * Kui::ICON_ATLAS_CELL_SIZE;

    if (atlasWidth != expectedWidth || atlasHeight != expectedHeight) {
        std::cout << "[IconManager - UYARI] Atlas boyutu yerlesim basligiyla uyusmuyor ("
                  << atlasWidth << "x" << atlasHeight << ", beklenen "
                  << expectedWidth << "x" << expectedHeight
                  << "). build_icons.py yeniden calistirilmali.\n";
    }

    // Hucre kenarindaki bosluk UV'ye dahil edilmez; buton yalnizca ikon alanini cizer.
    const float inset = static_cast<float>(Kui::ICON_ATLAS_CELL_SIZE - Kui::ICON_ATLAS_ICON_SIZE) * 0.5f;
    const float invWidth = 1.0f / static_cast<float>(atlasWidth);
    const float invHeight = 1.0f / static_cast<float>(atlasHeight);

    uvCache.clear();
    for (const auto& cell : Kui::ICON_ATLAS_CELLS) {
        const float x0 = static_cast<float>(cell.column * Kui::ICON_ATLAS_CELL_SIZE) + inset;
        const float y0 = static_cast<float>(cell.row * Kui::ICON_ATLAS_CELL_SIZE) + inset;
        const float x1 = x0 + static_cast<float>(Kui::ICON_ATLAS_ICON_SIZE);
        const float y1 = y0 + static_cast<float>(Kui::ICON_ATLAS_ICON_SIZE);

        uvCache[cell.id] = IconUV{ x0 * invWidth, y0 * invHeight, x1 * invWidth, y1 * invHeight };
    }

    std::cout << "[IconManager] " << uvCache.size() << " ikon atlastan yuklendi.\n";
}

unsigned int IconManager::getAtlasTexture() {
    return atlasTexture;
}

bool IconManager::getUV(Icon id, IconUV& outUV) {
    const auto it = uvCache.find(id);
    if (it == uvCache.end()) {
        return false;
    }

    outUV = it->second;
    return true;
}

void IconManager::shutdown() {
    if (atlasTexture != 0) {
        glDeleteTextures(1, &atlasTexture);
        atlasTexture = 0;
    }

    uvCache.clear();
    std::cout << "[IconManager] Ikon atlasi bellekten kaldirildi.\n";
}
