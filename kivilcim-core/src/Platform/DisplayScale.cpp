#include "Platform/DisplayScale.h"

#include <algorithm>
#include <cstdlib>

#ifdef KIVILCIM_GLFW
#include <GLFW/glfw3.h>
#endif

namespace Kcore {

float DisplayScale::of(GLFWwindow* window) {
    if (const char* forced = std::getenv("KIVILCIM_OLCEK")) {
        const float value = static_cast<float>(std::atof(forced));
        if (value > 0.0f) return std::clamp(value, MINIMUM, MAXIMUM);
    }

    float x = 1.0f;
    float y = 1.0f;
#ifdef KIVILCIM_GLFW
    if (window != nullptr) {
        glfwGetWindowContentScale(window, &x, &y);
    } else if (GLFWmonitor* monitor = glfwGetPrimaryMonitor()) {
        glfwGetMonitorContentScale(monitor, &x, &y);
    }
#else
    (void)window;
#endif
    return x > 0.0f ? std::clamp(x, MINIMUM, MAXIMUM) : 1.0f;
}

} // namespace Kcore
