#ifndef KIVILCIM_DEPTH_DEPTH_DEPTHMAP_H
#define KIVILCIM_DEPTH_DEPTH_DEPTHMAP_H

#include "Cuda/CudaBuffer.cuh"

#include <cstddef>
#include <vector>

namespace Kdepth {

    // VRAM'de tek kanallı float derinlik haritası. Kural: 1 = yakın, 0 = uzak.
    // Satır 0 görüntünün alt kenarıdır (proxy ile aynı OpenGL satır düzeni).
    class DepthMap {
    public:
        DepthMap() = default;

        void resize(int newWidth, int newHeight) {
            width = newWidth;
            height = newHeight;
            buffer.resizeDiscard(pixelCount());
        }

        void release() noexcept {
            buffer.reset();
            width = 0;
            height = 0;
        }

        void upload(const std::vector<float>& values) {
            buffer.copyFromHost(values.data(), pixelCount());
        }

        void download(std::vector<float>& outValues) const {
            outValues.resize(pixelCount());
            buffer.copyToHost(outValues.data(), pixelCount());
        }

        void copyFrom(const DepthMap& other) {
            resize(other.width, other.height);
            buffer.copyFromDevice(other.buffer.data(), pixelCount());
        }

        [[nodiscard]] float* data() noexcept { return buffer.data(); }
        [[nodiscard]] const float* data() const noexcept { return buffer.data(); }
        [[nodiscard]] int getWidth() const noexcept { return width; }
        [[nodiscard]] int getHeight() const noexcept { return height; }
        [[nodiscard]] bool empty() const noexcept { return buffer.empty(); }
        [[nodiscard]] std::size_t pixelCount() const noexcept {
            return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        }

    private:
        Kivilcim::Core::Cuda::CudaBuffer<float> buffer;
        int width = 0;
        int height = 0;
    };

} // namespace Kdepth

#endif // KIVILCIM_DEPTH_DEPTH_DEPTHMAP_H
