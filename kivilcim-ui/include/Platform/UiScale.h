#ifndef KIVILCIM_UI_PLATFORM_UISCALE_H
#define KIVILCIM_UI_PLATFORM_UISCALE_H

struct GLFWwindow;

namespace Kui {

    // Arayüzü ekran ölçeğine (Windows %125, %150 ...) uydurur.
    //
    // ImGui mantıksal birimle çalışır: panellerdeki bütün ölçüler "büyük" boyuta ve %100 ekrana göredir. Pencere konumu, boyutu ve
    // fare bu sınıfta gerçek piksele çevrilir; çizim ve yazılar ekranın gerçek çözünürlüğünde üretilir.
    //     gerçek piksel = mantıksal birim * value()
    // Doğrudan GLFW / Windows ile konuşan kod gerçek piksel, ImGui ile konuşan kod mantıksal birim kullanır.
    class UiScale {
    public:
        // ImGui_ImplGlfw_Init'ten sonra bir kez.
        static void install(GLFWwindow* mainWindow);

        // ImGui_ImplGlfw_NewFrame ile ImGui::NewFrame arasında. activeWindow: ölçeği belirleyen pencere
        // (başka ölçekli ekrana taşınınca arayüz fare bırakılınca uyarlanır).
        static void beginFrame(GLFWwindow* activeWindow);

        // Kullanıcının seçtiği boyut (PreferenceData::interfaceSize); bir sonraki karede uygulanır.
        static void setSize(int interfaceSize);

        static float value();
        static float toLogical(double pixels) { return static_cast<float>(pixels / value()); }
        static int toPixels(float logical);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PLATFORM_UISCALE_H
