#include "Render/TransitionRegistry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>

namespace Krender {

namespace {

bool check(cudaError_t result, const char* what) {
    if (result == cudaSuccess) return true;
    cudaGetLastError();
    std::cerr << "[Gecis] " << what << ": " << cudaGetErrorString(result) << "\n";
    return false;
}

struct Image {
    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    int width = 0;
    int height = 0;

    void release() {
        if (texture != 0) cudaDestroyTextureObject(texture);
        if (array != nullptr) cudaFreeArray(array);
        texture = 0;
        array = nullptr;
        width = height = 0;
    }
};

struct Target {
    cudaArray_t array = nullptr;
    cudaSurfaceObject_t surface = 0;
    int width = 0;
    int height = 0;

    void release() {
        if (surface != 0) cudaDestroySurfaceObject(surface);
        if (array != nullptr) cudaFreeArray(array);
        surface = 0;
        array = nullptr;
        width = height = 0;
    }
};

} // namespace

struct TransitionRenderer::Impl {
    Image images[2];
    Target target;

    ~Impl() {
        for (Image& image : images) image.release();
        target.release();
    }

    bool prepareTarget(int width, int height) {
        if (target.array != nullptr && target.width == width && target.height == height) return true;
        target.release();
        const cudaChannelFormatDesc format = cudaCreateChannelDesc<float4>();
        if (!check(cudaMallocArray(&target.array, &format, width, height, cudaArraySurfaceLoadStore), "kare ayrılamadı")) {
            target.array = nullptr;
            return false;
        }
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = target.array;
        if (!check(cudaCreateSurfaceObject(&target.surface, &resource), "yüzey açılamadı")) {
            target.surface = 0;
            target.release();
            return false;
        }
        target.width = width;
        target.height = height;
        return true;
    }
};

TransitionRenderer::TransitionRenderer() : impl(std::make_unique<Impl>()) {}
TransitionRenderer::~TransitionRenderer() = default;

bool TransitionRenderer::setImage(Slot slot, const unsigned char* rgba, int width, int height) {
    if (rgba == nullptr || width <= 0 || height <= 0) return false;
    Image& image = impl->images[static_cast<int>(slot)];
    if (image.width != width || image.height != height) {
        image.release();
        const cudaChannelFormatDesc format = cudaCreateChannelDesc<uchar4>();
        if (!check(cudaMallocArray(&image.array, &format, width, height), "sayfa dokusu ayrılamadı")) {
            image.array = nullptr;
            return false;
        }
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = image.array;
        cudaTextureDesc description{};
        description.addressMode[0] = cudaAddressModeClamp;
        description.addressMode[1] = cudaAddressModeClamp;
        description.filterMode = cudaFilterModeLinear;
        description.readMode = cudaReadModeNormalizedFloat;
        description.normalizedCoords = 1;
        if (!check(cudaCreateTextureObject(&image.texture, &resource, &description, nullptr), "sayfa dokusu açılamadı")) {
            image.texture = 0;
            image.release();
            return false;
        }
        image.width = width;
        image.height = height;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 4;
    return check(cudaMemcpy2DToArray(image.array, 0, 0, rgba, rowBytes, rowBytes, height, cudaMemcpyHostToDevice),
                 "sayfa yüklenemedi");
}

bool TransitionRenderer::ready() const {
    return impl->images[0].texture != 0 && impl->images[1].texture != 0;
}

bool TransitionRenderer::render(const TransitionDefinition& transition, TransitionFrame frame) {
    if (!ready()) return false;
    frame.from = impl->images[0].texture;
    frame.to = impl->images[1].texture;
    return transition.render(frame);
}

bool TransitionRenderer::renderToMemory(const TransitionDefinition& transition, TransitionFrame frame,
                                        std::vector<unsigned char>& rgba, double* gpuMilliseconds) {
    if (!ready() || !impl->prepareTarget(frame.width, frame.height)) return false;
    const auto fit = [&](const Image& image) {
        return TransitionFit::contain(static_cast<float>(image.width), static_cast<float>(image.height),
                                      static_cast<float>(frame.width), static_cast<float>(frame.height));
    };
    frame.fromFit = fit(impl->images[0]);
    frame.toFit = fit(impl->images[1]);
    frame.out = impl->target.surface;
    if (gpuMilliseconds == nullptr) {
        if (!render(transition, frame)) return false;
    } else {
        // Boştaki GPU'nun saat hızı düşer; tek ölçüm yanıltır. Aynı kare art arda çizilir, ortanca alınır.
        std::array<double, 9> samples{};
        for (double& sample : samples) {
            const auto start = std::chrono::steady_clock::now();
            if (!render(transition, frame) || !check(cudaDeviceSynchronize(), "çekirdek hatası")) return false;
            sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::sort(samples.begin(), samples.end());
        *gpuMilliseconds = samples[samples.size() / 2];
    }

    // Çekirdek hatası (ör. geçersiz bellek) eşzamansızdır, kopyada ortaya çıkar.
    std::vector<float> pixels(static_cast<std::size_t>(frame.width) * frame.height * 4);
    const std::size_t rowBytes = static_cast<std::size_t>(frame.width) * 4 * sizeof(float);
    if (!check(cudaMemcpy2DFromArray(pixels.data(), rowBytes, impl->target.array, 0, 0, rowBytes, frame.height,
                                     cudaMemcpyDeviceToHost), "kare okunamadı")) {
        return false;
    }
    rgba.resize(pixels.size());
    std::transform(pixels.begin(), pixels.end(), rgba.begin(), [](float value) {
        return static_cast<unsigned char>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
    });
    return true;
}

} // namespace Krender
