#include "GlfwInteropTarget.h"

#include "Platform/DisplayScale.h"

#include <algorithm>
#include <cmath>
#include <iostream>

// Layers'ta PBO kullanmak için gerekli OpenGL C++ Köprüleri (Sıfır Bağımlılık)
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#define GL_STREAM_DRAW 0x88E0

typedef void (*PFNGLGENBUFFERSPROC)(int, unsigned int*);
typedef void (*PFNGLBINDBUFFERPROC)(unsigned int, unsigned int);
typedef void (*PFNGLBUFFERDATAPROC)(unsigned int, ptrdiff_t, const void*, unsigned int);

PFNGLGENBUFFERSPROC glGenBuffersExt = nullptr;
PFNGLBINDBUFFERPROC glBindBufferExt = nullptr;
PFNGLBUFFERDATAPROC glBufferDataExt = nullptr;

// 1. DİKKAT: Kurucu fonksiyona "cuda_pbo_resource(nullptr)" eklendi!
GlfwInteropTarget::GlfwInteropTarget(int w, int h, int c, const std::string& title)
    : width(w), height(h), channels(c), cuda_pbo_resource(nullptr) {

    if (!glfwInit()) exit(1);

    glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);   // önce ortalanır, sonra gösterilir (sol üstte yanıp sönmez)
    // Pencere ekran ölçeğiyle büyür; arayüz sıkı olduğu için biraz daha küçük açılır. Sahne tamponu sabit boyuttadır.
    constexpr float WINDOW_DENSITY = 0.85f;
    const float scale = Kcore::DisplayScale::of(nullptr) * WINDOW_DENSITY;
    window = glfwCreateWindow(static_cast<int>(std::lround(width * scale)), static_cast<int>(std::lround(height * scale)),
                              title.c_str(), NULL, NULL);
    if (!window) exit(1);
    centerOnPrimaryMonitor();
    glfwShowWindow(window);
    glfwMakeContextCurrent(window);

    glfwSwapInterval(0);

    glGenBuffersExt = (PFNGLGENBUFFERSPROC)glfwGetProcAddress("glGenBuffers");
    glBindBufferExt = (PFNGLBINDBUFFERPROC)glfwGetProcAddress("glBindBuffer");
    glBufferDataExt = (PFNGLBUFFERDATAPROC)glfwGetProcAddress("glBufferData");

    glGenBuffersExt(1, &pbo);
    glBindBufferExt(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferDataExt(GL_PIXEL_UNPACK_BUFFER, width * height * channels, NULL, GL_STREAM_DRAW);
    glBindBufferExt(GL_PIXEL_UNPACK_BUFFER, 0);

    // ==========================================
    // HATA YAKALAYICI EKLENDİ
    // ==========================================
    cudaError_t err = cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard);
    if (err != cudaSuccess) {
        std::cout << "[FATAL] CUDA-GL Koprusu Kurulamadi! Hata: " << cudaGetErrorString(err) << std::endl;
    } else {
        std::cout << "[Basari] CUDA-GL Koprusu VRAM'e baglandi." << std::endl;
    }
}

// Pencereyi birincil ekranın çalışma alanına (görev çubuğu hariç) ortalar;
// ekrandan büyükse çalışma alanına sığdırır.
void GlfwInteropTarget::centerOnPrimaryMonitor() {
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    if (monitor == nullptr) return;

    int areaX = 0, areaY = 0, areaWidth = 0, areaHeight = 0;
    glfwGetMonitorWorkarea(monitor, &areaX, &areaY, &areaWidth, &areaHeight);
    if (areaWidth <= 0 || areaHeight <= 0) return;

    int windowWidth = 0, windowHeight = 0;
    glfwGetWindowSize(window, &windowWidth, &windowHeight);
    if (windowWidth > areaWidth || windowHeight > areaHeight) {
        windowWidth = std::min(windowWidth, areaWidth);
        windowHeight = std::min(windowHeight, areaHeight);
        glfwSetWindowSize(window, windowWidth, windowHeight);
    }
    glfwSetWindowPos(window, areaX + (areaWidth - windowWidth) / 2, areaY + (areaHeight - windowHeight) / 2);
}

GlfwInteropTarget::~GlfwInteropTarget() {
    if (sceneTexture != 0) glDeleteTextures(1, &sceneTexture);
    cudaGraphicsUnregisterResource(cuda_pbo_resource);
    glfwDestroyWindow(window);
    glfwTerminate();
}

unsigned char* GlfwInteropTarget::mapVRAM() {
    // Güvenlik Kilidi 1: Pointer boşsa çökme, null döndür!
    if (cuda_pbo_resource == nullptr) {
        return nullptr;
    }

    // Güvenlik Kilidi 2: Eşleme sırasında hata çıkarsa çökme!
    cudaError_t err = cudaGraphicsMapResources(1, &cuda_pbo_resource, 0);
    if (err != cudaSuccess) {
        std::cout << "[HATA] mapResources Patladi: " << cudaGetErrorString(err) << std::endl;
        return nullptr;
    }

    unsigned char* d_pbo_data = nullptr;
    size_t num_bytes;
    cudaGraphicsResourceGetMappedPointer((void**)&d_pbo_data, &num_bytes, cuda_pbo_resource);

    return d_pbo_data;
}

void GlfwInteropTarget::unmapAndRender() {
    // CUDA'ya "İşim bitti, kilidi aç" de
    cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0);

    int targetWidth = 0;
    int targetHeight = 0;
    glfwGetFramebufferSize(window, &targetWidth, &targetHeight);
    if (targetWidth <= 0 || targetHeight <= 0) return;

    glPushAttrib(GL_ALL_ATTRIB_BITS);
    glPushClientAttrib(GL_CLIENT_PIXEL_STORE_BIT);
    glViewport(0, 0, targetWidth, targetHeight);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glClear(GL_COLOR_BUFFER_BIT);

    // Sahne PBO'dan (VRAM) dokuya alınır; pencere hangi boyutta olursa olsun tamamı kaplanır.
    const bool firstFrame = sceneTexture == 0;
    if (firstFrame) glGenTextures(1, &sceneTexture);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, sceneTexture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    if (firstFrame) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
    }
    glBindBufferExt(GL_PIXEL_UNPACK_BUFFER, pbo);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
    glBindBufferExt(GL_PIXEL_UNPACK_BUFFER, 0);

    // En / boy oranı korunur: taşan kenar kırpılır. İlk satır üsttedir.
    const float sceneAspect = static_cast<float>(width) / static_cast<float>(height);
    const float targetAspect = static_cast<float>(targetWidth) / static_cast<float>(targetHeight);
    const float u = targetAspect < sceneAspect ? 0.5f * targetAspect / sceneAspect : 0.5f;
    const float v = targetAspect > sceneAspect ? 0.5f * sceneAspect / targetAspect : 0.5f;
    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.5f - u, 0.5f - v); glVertex2f(-1.0f, 1.0f);
    glTexCoord2f(0.5f + u, 0.5f - v); glVertex2f(1.0f, 1.0f);
    glTexCoord2f(0.5f + u, 0.5f + v); glVertex2f(1.0f, -1.0f);
    glTexCoord2f(0.5f - u, 0.5f + v); glVertex2f(-1.0f, -1.0f);
    glEnd();
    glPopClientAttrib();
    glPopAttrib();

    // Çifte Yansıtmayı (Double Buffering) iptal ettik, main.cpp hallediyor.
}

bool GlfwInteropTarget::shouldClose() {
    return glfwWindowShouldClose(window);
}