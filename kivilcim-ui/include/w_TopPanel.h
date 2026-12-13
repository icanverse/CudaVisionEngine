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
    // closeRequested: kapat butonu pencereyi kendisi kapatmaz, karari MainUI verir.
    void render(GLFWwindow* window, float displayWidth, unsigned int logoTextureId,
                bool& showPreferences, bool& themeToggleRequested, bool& closeRequested);
    float static getPanelHeight();
};
