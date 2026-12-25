#ifndef CUDAVISIONENGINE_GLFWINTEROPTARGET_H
#define CUDAVISIONENGINE_GLFWINTEROPTARGET_H

#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>

#include <string>

class GlfwInteropTarget
{
private:

    GLFWwindow* window = nullptr;

    unsigned int pbo = 0;

    cudaGraphicsResource* cuda_pbo_resource = nullptr;

    int width = 0;
    int height = 0;
    int channels = 0;

    unsigned int sceneTexture = 0;   // sahne pencereye bununla, yumuşak ölçeklenerek yayılır

    void centerOnPrimaryMonitor();

public:

    GlfwInteropTarget(
        int w,
        int h,
        int c,
        const std::string& title
    );

    ~GlfwInteropTarget();

    GlfwInteropTarget(const GlfwInteropTarget&) = delete;
    GlfwInteropTarget& operator=(const GlfwInteropTarget&) = delete;

    GLFWwindow* getWindow() const
    {
        return window;
    }

    unsigned char* mapVRAM();

    void unmapAndRender();

    bool shouldClose();
};

#endif