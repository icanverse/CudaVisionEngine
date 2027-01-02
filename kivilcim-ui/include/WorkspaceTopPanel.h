#pragma once

#include "Layers/CommandSearch.h"
#include "PreferencesPanel.h"
#include "Data/WorkspaceStateData.h"
#include "imgui.h"

struct GLFWwindow;

// Yalnizca ayrik Workspace viewport'u icin kullanilir. Ana pencerenin
// TopPanel sinifindan bagimsizdir; bu nedenle mevcut panel davranisini degistirmez.
class WorkspaceTopPanel {
public:
    // YENİ MİMARİ: Artık doğrudan state'i parametre olarak alıyoruz.
    bool render(Kdata::WorkspaceStateData* state, GLFWwindow* window, float displayWidth, unsigned int logoTextureId = 0);

    static float getPanelHeight();
    // Pencere, barın büyütme düğmesiyle çalışma alanına yayılmış mı.
    static bool windowMaximized(GLFWwindow* window);

    // Barın sıcak alt tonu çizgisiz biçimde içeriğe erir. İçeriğin (tuvalin)
    // üstüne, araç kutularının altına çizilir: top = içeriğin üst kenarı.
    static void drawBottomFade(ImDrawList* drawList, float left, float right, float top);
    static void setSharedLogoTexture(unsigned int logoTextureId) {
        if (logoTextureId != 0) sharedLogoTextureId = logoTextureId;
    }

private:
    bool isDragging = false;
    int tabMenuProject = -1;     // sağ tık menüsünün sekmesi
    Kui::CommandSearch commandSearch;
    bool searchButton(Kdata::WorkspaceStateData& state, float y);   // true: çalışma alanını kapat
    bool openTabMenu = false;
    int dragOffsetX = 0;
    int dragOffsetY = 0;
    inline static unsigned int sharedLogoTextureId = 0;
};