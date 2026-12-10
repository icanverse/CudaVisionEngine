#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "EngineFactory/EngineFactory.cuh"
#include "Video/Demuxer.h"
#include "Video/NvDecoder.h"

namespace {

constexpr int WARMUP_FRAMES    = 10;
constexpr int VERIFY_FRAME_IDX = 30;
constexpr int MAX_FRAMES       = 300;

struct CudaTimer {
    cudaEvent_t startEvent{};
    cudaEvent_t stopEvent{};

    CudaTimer() {
        cudaEventCreate(&startEvent);
        cudaEventCreate(&stopEvent);
    }

    ~CudaTimer() {
        cudaEventDestroy(startEvent);
        cudaEventDestroy(stopEvent);
    }

    void start() { cudaEventRecord(startEvent, 0); }

    float stopMs() {
        cudaEventRecord(stopEvent, 0);
        cudaEventSynchronize(stopEvent);
        float ms = 0.0F;
        cudaEventElapsedTime(&ms, startEvent, stopEvent);
        return ms;
    }
};

struct FrameMetrics {
    int frameIndex;
    float decodeAndConvertMs;
    float colorOpMs;
    float retinexMs;
    float convMs;
    float purePipelineMs;
    float endToEndMs;
    double vramUsedMb;
};

double getUsedVramMb() {
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    return static_cast<double>(totalBytes - freeBytes) / (1024.0 * 1024.0);
}

void savePPM(
    const std::string& filename,
    const unsigned char* rgbData,
    int width,
    int height
) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Dogrulama dosyasi acilamadi: " + filename);
    }
    out << "P6\n" << width << ' ' << height << "\n255\n";
    out.write(
        reinterpret_cast<const char*>(rgbData),
        static_cast<std::streamsize>(width) * height * 3
    );
}

} // namespace

int main() {
    try {
        cudaSetDevice(0);
        cudaFree(nullptr);

        // H.264 (AVC) 4K MP4 dosya yolunu buraya ver
        const std::string videoPath = "assets/assets/Test Jellyfin 4K HEVC 8bit 70M.mp4";
        const std::string csvPath   = "kivilcim_4k_benchmark.csv";

        Demuxer demuxer(videoPath);
        const int width    = demuxer.getWidth();
        const int height   = demuxer.getHeight();
        const int channels = 3;

        if (width <= 0 || height <= 0) {
            throw std::runtime_error("Video acilamadi veya boyut okunamadi: " + videoPath);
        }

        NvDecoder decoder(demuxer.isHevc() ? cudaVideoCodec_HEVC : cudaVideoCodec_H264);
        EngineFactory engine(width, height, channels);

        CudaTimer timerDecode;
        CudaTimer timerColor;
        CudaTimer timerRetinex;
        CudaTimer timerConv;

        std::vector<FrameMetrics> metrics;
        metrics.reserve(MAX_FRAMES);

        std::cout << "[Kivilcim Benchmark] Baslatiliyor (" << width << "x" << height << ")...\n";

        int frameIdx = 0;
        uint8_t* packetData = nullptr;
        int packetSize = 0;

        while (frameIdx < MAX_FRAMES && demuxer.readPacket(&packetData, &packetSize)) {
            // --- AŞAMA 1: NVDEC Decode + NV12->RGB Float (Zero-Copy VRAM) ---
            timerDecode.start();
            decoder.decodePacket(packetData, packetSize);
            demuxer.freePacket();

            CUdeviceptr d_nv12Frame = 0;
            unsigned int pitch = 0;

            if (!decoder.getDecodedFrame(&d_nv12Frame, &pitch)) {
                timerDecode.stopMs();
                continue;
            }

            engine.loadNV12DevicePointer(d_nv12Frame, static_cast<int>(pitch));
            decoder.releaseFrame(d_nv12Frame);
            const float decodeMs = timerDecode.stopMs();

            // --- AŞAMA 2: Renk Uzayı + Color Operation ---
            timerColor.start();
            engine.rgbToHsv()
                  .colorReplacement(120.0F, 25.0F, 200.0F);
            const float colorMs = timerColor.stopMs();

            // --- AŞAMA 3: Retinex ---
            timerRetinex.start();
            engine.applyRetinex();
            const float retinexMs = timerRetinex.stopMs();

            // --- AŞAMA 4: RGB Dönüşüm + 2D Konvolüsyon ---
            timerConv.start();
            engine.hsvToRgb()
                  .applyGaussianBlur5x5()
                  .applySharpen();
            const float convMs = timerConv.stopMs();

            // --- DOĞRULAMA KARESİ (Zamanlayıcı dışında) ---
            if (frameIdx == VERIFY_FRAME_IDX) {
                std::vector<unsigned char> hostBuf(
                    static_cast<std::size_t>(width) * height * channels
                );
                engine.downloadFrame(hostBuf.data());
                savePPM("verify_frame_30.ppm", hostBuf.data(), width, height);
                std::cout << "[Kivilcim Benchmark] Dogrulama karesi kaydedildi: verify_frame_30.ppm\n";
            }

            if (frameIdx >= WARMUP_FRAMES) {
                const float purePipelineMs = colorMs + retinexMs + convMs;
                const float endToEndMs     = decodeMs + purePipelineMs;

                metrics.push_back({
                    frameIdx,
                    decodeMs,
                    colorMs,
                    retinexMs,
                    convMs,
                    purePipelineMs,
                    endToEndMs,
                    getUsedVramMb()
                });
            }

            ++frameIdx;
        }

        // --- CSV ÇIKTISI ---
        std::ofstream csv(csvPath);
        csv << "Frame,Decode_NV12toRGB_ms,ColorOp_ms,Retinex_ms,Convolution_ms,PurePipeline_ms,EndToEnd_ms,PurePipeline_FPS,EndToEnd_FPS,VRAM_Used_MB\n";
        csv << std::fixed << std::setprecision(4);

        double sumDecode   = 0.0;
        double sumPipeline = 0.0;
        double sumEndToEnd = 0.0;

        for (const auto& m : metrics) {
            const float pipeFps = (m.purePipelineMs > 0.0F) ? (1000.0F / m.purePipelineMs) : 0.0F;
            const float e2eFps  = (m.endToEndMs > 0.0F)     ? (1000.0F / m.endToEndMs)     : 0.0F;

            csv << m.frameIndex << ','
                << m.decodeAndConvertMs << ','
                << m.colorOpMs << ','
                << m.retinexMs << ','
                << m.convMs << ','
                << m.purePipelineMs << ','
                << m.endToEndMs << ','
                << pipeFps << ','
                << e2eFps << ','
                << m.vramUsedMb << '\n';

            sumDecode   += m.decodeAndConvertMs;
            sumPipeline += m.purePipelineMs;
            sumEndToEnd += m.endToEndMs;
        }

        if (!metrics.empty()) {
            const auto count = static_cast<double>(metrics.size());
            const double avgDec  = sumDecode / count;
            const double avgPipe = sumPipeline / count;
            const double avgE2E  = sumEndToEnd / count;

            std::cout << "\n--- BENCHMARK OZETI (" << metrics.size() << " kare) ---\n"
                      << "Ortalama Decode+NV12  : " << avgDec  << " ms\n"
                      << "Ortalama Saf Pipeline : " << avgPipe << " ms (" << (1000.0 / avgPipe) << " FPS)\n"
                      << "Ortalama Uctan Uca    : " << avgE2E  << " ms (" << (1000.0 / avgE2E)  << " FPS)\n"
                      << "CSV kaydedildi        : " << csvPath << '\n';
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Hata] " << e.what() << '\n';
        return 1;
    }
}