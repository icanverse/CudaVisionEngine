#include "Runtime/MaterialProgram.h"

#include <cuda.h>

namespace Knode {

namespace {

bool check(CUresult result, const char* what, std::string& error) {
    if (result == CUDA_SUCCESS) return true;
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    error = std::string(what) + ": " + (name != nullptr ? name : "bilinmeyen CUDA hatası");
    return false;
}

constexpr unsigned BLOCK_2D = 16;
constexpr unsigned BLOCK_1D = 256;

} // namespace

MaterialProgram::~MaterialProgram() {
    if (module != nullptr) cuModuleUnload(static_cast<CUmodule>(module));
}

std::unique_ptr<MaterialProgram> MaterialProgram::load(const std::vector<char>& binary, std::string& error) {
    if (binary.empty()) {
        error = "boş modül";
        return nullptr;
    }
    if (!check(cuInit(0), "cuInit", error)) return nullptr;

    std::unique_ptr<MaterialProgram> program(new MaterialProgram());
    CUmodule module = nullptr;
    if (!check(cuModuleLoadData(&module, binary.data()), "modül yüklenemedi", error)) return nullptr;
    program->module = module;

    CUfunction function = nullptr;
    if (!check(cuModuleGetFunction(&function, module, "knodePreview"), "knodePreview", error)) return nullptr;
    program->previewKernel = function;
    if (!check(cuModuleGetFunction(&function, module, "knodeImage"), "knodeImage", error)) return nullptr;
    program->imageKernel = function;
    if (!check(cuModuleGetFunction(&function, module, "knodeImageLayer"), "knodeImageLayer", error)) return nullptr;
    program->imageLayerKernel = function;
    if (!check(cuModuleGetFunction(&function, module, "knodeSurface"), "knodeSurface", error)) return nullptr;
    program->surfaceKernel = function;
    return program;
}

bool MaterialProgram::preview(float* d_rgba, int width, int height, const float* d_parameters, float time, int probe,
                              PreviewShape shape, float angle, void* stream, std::string& error) const {
    if (width <= 0 || height <= 0) return true;
    int shapeIndex = static_cast<int>(shape);
    void* arguments[] = {&d_rgba, &width, &height, &d_parameters, &time, &probe, &shapeIndex, &angle};
    return check(cuLaunchKernel(static_cast<CUfunction>(previewKernel), (width + BLOCK_2D - 1) / BLOCK_2D,
                                (height + BLOCK_2D - 1) / BLOCK_2D, 1, BLOCK_2D, BLOCK_2D, 1, 0, static_cast<CUstream>(stream),
                                arguments, nullptr),
                 "önizleme çekirdeği", error);
}

bool MaterialProgram::image(const float* d_inRgba, float* d_outRgba, int width, int height, const float* d_depth, int depthWidth,
                            int depthHeight, float relief, const float* d_parameters, float time, int probe, void* stream,
                            std::string& error) const {
    if (width <= 0 || height <= 0) return true;
    void* arguments[] = {&d_inRgba, &d_outRgba, &width, &height, &d_depth, &depthWidth, &depthHeight, &relief,
                         &d_parameters, &time, &probe};
    return check(cuLaunchKernel(static_cast<CUfunction>(imageKernel), (width + BLOCK_2D - 1) / BLOCK_2D,
                                (height + BLOCK_2D - 1) / BLOCK_2D, 1, BLOCK_2D, BLOCK_2D, 1, 0, static_cast<CUstream>(stream),
                                arguments, nullptr),
                 "görsel çekirdeği", error);
}

bool MaterialProgram::imageLayer(const float* d_inRgba, unsigned char* d_outRgba8, int width, int height, const unsigned char* d_mask,
                                 const float* d_depth, int depthWidth, int depthHeight, const LayerMapping& mapping,
                                 const float* d_parameters, float time, int probe, void* stream, std::string& error) const {
    if (width <= 0 || height <= 0) return true;
    float relief = mapping.relief, scale = mapping.scale, rotation = mapping.rotation;
    float offsetX = mapping.offsetX, offsetY = mapping.offsetY;
    void* arguments[] = {&d_inRgba, &d_outRgba8, &width, &height, &d_mask, &d_depth, &depthWidth, &depthHeight, &relief,
                         &scale, &rotation, &offsetX, &offsetY, &d_parameters, &time, &probe};
    return check(cuLaunchKernel(static_cast<CUfunction>(imageLayerKernel), (width + BLOCK_2D - 1) / BLOCK_2D,
                                (height + BLOCK_2D - 1) / BLOCK_2D, 1, BLOCK_2D, BLOCK_2D, 1, 0, static_cast<CUstream>(stream),
                                arguments, nullptr),
                 "materyal katmanı çekirdeği", error);
}

bool MaterialProgram::surface(const void* d_surfaces, float* d_outRgba, int count, const float* d_parameters, float time, int probe,
                              void* stream, std::string& error) const {
    if (count <= 0) return true;
    void* arguments[] = {&d_surfaces, &d_outRgba, &count, &d_parameters, &time, &probe};
    return check(cuLaunchKernel(static_cast<CUfunction>(surfaceKernel), (count + BLOCK_1D - 1) / BLOCK_1D, 1, 1, BLOCK_1D, 1, 1, 0,
                                static_cast<CUstream>(stream), arguments, nullptr),
                 "yüzey çekirdeği", error);
}

} // namespace Knode
