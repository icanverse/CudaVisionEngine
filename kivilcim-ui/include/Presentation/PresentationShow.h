#pragma once

#include "imgui.h"

struct GLFWwindow;

namespace Kdata {
    struct WorkspaceStateData;
}

namespace Kui {

    // Tam ekran gösterim (F5 / Shift+F5, Sunum ayarları ya da sayfa barı). Çalışma alanı penceresi
    // bulunduğu monitörü kaplar, paneller gizlenir; yalnızca sayfa görünür. Sayfa geçişi sayfa şeridinin
    // isteğiyle (SWITCH_TO) yapılır. Sesler: arka plan müziği gösterim boyunca, sayfa sesi sayfa açılınca.
    class PresentationShow {
    public:
        // Her kare, çalışma alanı çizilmeden önce: kısayollar, otomatik ilerleme, sesler.
        void update(Kdata::WorkspaceStateData& state, GLFWwindow* workspaceWindow);
        // Çalışma alanı kapanırken / belge değişirken.
        void stop(Kdata::WorkspaceStateData& state);
        [[nodiscard]] bool active() const { return running; }

        // Gösterim çizimi (Workspace, gösterimdeyken panellerin yerine çağırır).
        static void draw(Kdata::WorkspaceStateData& state, unsigned int textureId, const ImVec2& min, const ImVec2& max,
                         ImDrawList* drawList);

    private:
        void start(Kdata::WorkspaceStateData& state, GLFWwindow* window, int fromIndex);
        void enterPage(Kdata::WorkspaceStateData& state);
        void go(Kdata::WorkspaceStateData& state, int index);

        bool running = false;
        int projectId = -1;
        int currentIndex = -1;       // sesi çalınan / süresi sayılan sayfa
        int pendingIndex = -1;       // istenen sayfa (geçiş sürüyor)
        double pageStart = 0.0;
        bool waitingAfterAudio = false;

        GLFWwindow* window = nullptr;
        bool wasMaximized = false;
        int savedX = 0, savedY = 0, savedWidth = 0, savedHeight = 0;
    };

} // namespace Kui
