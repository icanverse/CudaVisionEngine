#pragma once
#include <GLFW/glfw3.h>

class TopPanel {
private:
    bool isDragging = false;
    int dragOffsetX = 0;
    int dragOffsetY = 0;

    static void toggleMaximize(GLFWwindow* window);

public:
    // showPreferences: ayarlar butonu bu bayragi acip kapatir.
    // themeToggleRequested: acik/koyu tema butonuna basildiginda true yapilir.
    void render(GLFWwindow* window, float displayWidth, unsigned int logoTextureId,
                bool& showPreferences, bool& themeToggleRequested);
    float static getPanelHeight();
};
