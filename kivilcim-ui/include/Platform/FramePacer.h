#ifndef KIVILCIM_UI_PLATFORM_FRAMEPACER_H
#define KIVILCIM_UI_PLATFORM_FRAMEPACER_H

struct GLFWwindow;

namespace Kui {

    // Kare hızını sınırlar: ekran yenileme hızından hızlı çizilmez, kullanıcı bir şey yapmıyorken yavaşlar.
    // İlk fare / klavye hareketinde beklemeden tam hıza döner.
    class FramePacer {
    public:
        FramePacer();
        ~FramePacer();
        FramePacer(const FramePacer&) = delete;
        FramePacer& operator=(const FramePacer&) = delete;

        // Sıradaki karenin zamanına kadar bekler ve pencere olaylarını işler (glfwPollEvents yerine).
        // fullRate: gösterim ya da pencere geçişi sürüyor, boşta sayılmaz.
        void wait(GLFWwindow* mainWindow, bool fullRate);

    private:
        double nextFrame = 0.0;
        double lastInput = 0.0;
        void* timer = nullptr;      // yüksek çözünürlüklü bekleme (Windows)

        void sleepUntil(double time);
        double frameSeconds(GLFWwindow* mainWindow, bool fullRate, double now) const;
    };

} // namespace Kui

#endif // KIVILCIM_UI_PLATFORM_FRAMEPACER_H
