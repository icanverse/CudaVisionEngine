#ifndef KIVILCIM_UI_PLATFORM_WINDOWRESIZER_H
#define KIVILCIM_UI_PLATFORM_WINDOWRESIZER_H

struct GLFWwindow;
struct GLFWcursor;

namespace Kui {

    // Çerçevesiz pencereyi kenarından ve köşesinden sürükleyerek boyutlandırır.
    class WindowResizer {
    public:
        WindowResizer() = default;
        ~WindowResizer();
        WindowResizer(const WindowResizer&) = delete;
        WindowResizer& operator=(const WindowResizer&) = delete;

        // Panellerden önce her kare; kenardayken alttaki öğeler fareyi almaz.
        void update(GLFWwindow* window, bool enabled);
        // Kenardan ayrılınca geri konan imleç (nullptr: sistem oku).
        void setDefaultCursor(GLFWcursor* cursor) { defaultCursor = cursor; }

    private:
        enum Edge { NONE = 0, LEFT = 1, RIGHT = 2, TOP = 4, BOTTOM = 8 };

        int activeEdges = NONE;
        int shownEdges = NONE;
        double startCursorX = 0.0, startCursorY = 0.0;   // ekran, gerçek piksel
        int startX = 0, startY = 0, startWidth = 0, startHeight = 0;
        GLFWcursor* defaultCursor = nullptr;
        GLFWcursor* horizontalCursor = nullptr;
        GLFWcursor* verticalCursor = nullptr;
        GLFWcursor* cornerDownCursor = nullptr;   // sol üst - sağ alt
        GLFWcursor* cornerUpCursor = nullptr;     // sağ üst - sol alt

        static int edgesAt(GLFWwindow* window);
        void showCursor(GLFWwindow* window, int edges);
        void drag(GLFWwindow* window) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PLATFORM_WINDOWRESIZER_H
