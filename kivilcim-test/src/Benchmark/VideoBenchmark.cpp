#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "EngineFactory/EngineFactory.cuh"
#include "Video/Demuxer.h"
#include "Video/NvDecoder.h"

namespace {

constexpr int WARMUP_FRAMES    = 10;
constexpr int VERIFY_FRAME_IDX = 30;

struct BenchmarkConfig {
    std::string videoPath = "assets/assets/Test Jellyfin 4K HEVC 8bit 70M.mp4";
    std::string csvPath   = "kivilcim_4k_benchmark.csv";
    std::string mode      = "profiling"; // "profiling" veya "throughput"
    int maxFrames         = 300;         // durationSec == 0 iken kullanılır
    int durationSec       = 0;           // > 0 ise termal kararlılık döngüsü (ör. 300)
    bool withOutputDenorm = false;       // copyToDeviceUchar (PBO öncesi çıkış) ölçümü
    bool saveVerifyFrame  = true;        // Sadece profiling modunda aktif
};

BenchmarkConfig parseArgs(int argc, char* argv[]) {
    BenchmarkConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--video" && i + 1 < argc) {
            cfg.videoPath = argv[++i];
        } else if (arg == "--csv" && i + 1 < argc) {
            cfg.csvPath = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            cfg.mode = argv[++i];
        } else if (arg == "--frames" && i + 1 < argc) {
            cfg.maxFrames = std::stoi(argv[++i]);
        } else if (arg == "--duration" && i + 1 < argc) {
            cfg.durationSec = std::stoi(argv[++i]);
        } else if (arg == "--with-output") {
            cfg.withOutputDenorm = true;
        } else if (arg == "--no-verify") {
            cfg.saveVerifyFrame = false;
        }
    }
    return cfg;
}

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

struct DeviceUcharBuffer {
    unsigned char* ptr = nullptr;

    explicit DeviceUcharBuffer(std::size_t bytes) {
        if (bytes > 0 && cudaMalloc(&ptr, bytes) != cudaSuccess) {
            throw std::runtime_error("Cikti VRAM tamponu ayrilamadi.");
        }
    }

    ~DeviceUcharBuffer() {
        if (ptr) {
            cudaFree(ptr);
        }
    }
};

struct FrameMetrics {
    int frameIndex;
    double elapsedSec;
    float decodeAndConvertMs;
    float colorOpMs;
    float retinexMs;
    float convMs;
    float outputDenormMs;
    float purePipelineMs;
    float endToEndMs;
    double vramTotalUsedMb;
    double vramEngineDeltaMb;
};

double getUsedVramMb() {
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    return static_cast<double>(totalBytes - freeBytes) / (1024.0 * 1024.0);
}

double percentile(std::vector<float> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = (p / 100.0) * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return static_cast<double>(values[lo]) * (1.0 - frac) +
           static_cast<double>(values[hi]) * frac;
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

int main(int argc, char* argv[]) {
    try {
        const BenchmarkConfig cfg = parseArgs(argc, argv);
        const bool isThroughput = (cfg.mode == "throughput");

        cudaSetDevice(0);
        cudaFree(nullptr);

        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);

#ifdef NDEBUG
        const std::string buildType = "Release";
#else
        const std::string buildType = "Debug";
#endif

        // Motor kaynakları ayrılmadan önceki sistem taban VRAM kullanımı
        const double baseVramMb = getUsedVramMb();

        // 4K / 1080p HEVC veya H.264 MP4 kaynağı
        auto demuxer = std::make_unique<Demuxer>(cfg.videoPath);
        const int width    = demuxer->getWidth();
        const int height   = demuxer->getHeight();
        const int channels = 3;

        if (width <= 0 || height <= 0) {
            throw std::runtime_error("Video acilamadi veya boyut okunamadi: " + cfg.videoPath);
        }

        const cudaVideoCodec codec = demuxer->isHevc() ? cudaVideoCodec_HEVC : cudaVideoCodec_H264;
        auto decoder = std::make_unique<NvDecoder>(codec);
        EngineFactory engine(width, height, channels);

        std::unique_ptr<DeviceUcharBuffer> outputScratch;
        if (cfg.withOutputDenorm) {
            outputScratch = std::make_unique<DeviceUcharBuffer>(
                static_cast<std::size_t>(width) * height * channels
            );
        }

        CudaTimer timerDecode;
        CudaTimer timerColor;
        CudaTimer timerRetinex;
        CudaTimer timerConv;
        CudaTimer timerOutput;
        CudaTimer timerTotal;

        std::vector<FrameMetrics> metrics;
        if (!isThroughput) {
            metrics.reserve(cfg.durationSec > 0 ? cfg.durationSec * 120 : cfg.maxFrames);
        }

        std::cout << "[Kivilcim Benchmark] GPU: " << prop.name
                  << " | Build: " << buildType
                  << " | Mod: " << cfg.mode
                  << " | Cozunurluk: " << width << "x" << height
                  << " | Kodek: " << (demuxer->isHevc() ? "HEVC" : "H.264")
                  << " | Taban VRAM: " << std::fixed << std::setprecision(2) << baseVramMb << " MB\n";

        int frameIdx = 0;
        int measuredFrames = 0;
        uint8_t* packetData = nullptr;
        int packetSize = 0;

        bool measureStarted = false;
        std::chrono::steady_clock::time_point wallStart{};
        double totalWallMs = 0.0;
        float totalGpuMs = 0.0F;

        while (true) {
            // Bitiş koşulu: süre bazlı veya kare bazlı
            if (cfg.durationSec > 0) {
                if (measureStarted) {
                    const double elapsedSec = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - wallStart
                    ).count();
                    if (elapsedSec >= static_cast<double>(cfg.durationSec)) {
                        break;
                    }
                }
            } else if (frameIdx >= cfg.maxFrames) {
                break;
            }

            if (!demuxer->readPacket(&packetData, &packetSize)) {
                if (cfg.durationSec > 0) {
                    // Termal kararlılık koşusunda videoyu temiz biçimde başa sar
                    demuxer = std::make_unique<Demuxer>(cfg.videoPath);
                    decoder = std::make_unique<NvDecoder>(codec);
                    continue;
                }
                break;
            }

            if (frameIdx == WARMUP_FRAMES && !measureStarted) {
                cudaDeviceSynchronize();
                measureStarted = true;
                wallStart = std::chrono::steady_clock::now();
                if (isThroughput) {
                    timerTotal.start();
                }
            }

            if (isThroughput) {
                // --- THROUGHPUT MODU: Aşama içi cudaEventSynchronize YOK ---
                decoder->decodePacket(packetData, packetSize);
                demuxer->freePacket();

                CUdeviceptr d_nv12Frame = 0;
                unsigned int pitch = 0;
                if (!decoder->getDecodedFrame(&d_nv12Frame, &pitch)) {
                    continue;
                }

                engine.loadNV12DevicePointer(d_nv12Frame, static_cast<int>(pitch));
                decoder->releaseFrame(d_nv12Frame);

                engine.rgbToHsv()
                      .colorReplacement(120.0F, 25.0F, 200.0F)
                      .applyRetinexFast()
                      .hsvToRgb()
                      .applyGaussianBlur5x5()
                      .applySharpen();

                if (cfg.withOutputDenorm) {
                    engine.copyToDeviceUchar(outputScratch->ptr);
                }

                if (measureStarted) {
                    ++measuredFrames;
                }
                ++frameIdx;
                continue;
            }

            // --- PROFILING MODU: Aşama Bazlı Gecikme Ölçümü ---
            timerDecode.start();
            decoder->decodePacket(packetData, packetSize);
            demuxer->freePacket();

            CUdeviceptr d_nv12Frame = 0;
            unsigned int pitch = 0;
            if (!decoder->getDecodedFrame(&d_nv12Frame, &pitch)) {
                timerDecode.stopMs();
                continue;
            }

            engine.loadNV12DevicePointer(d_nv12Frame, static_cast<int>(pitch));
            decoder->releaseFrame(d_nv12Frame);
            const float decodeMs = timerDecode.stopMs();

            timerColor.start();
            engine.rgbToHsv()
                  .colorReplacement(120.0F, 25.0F, 200.0F);
            const float colorMs = timerColor.stopMs();

            timerRetinex.start();
            engine.applyRetinexFast();
            const float retinexMs = timerRetinex.stopMs();

            timerConv.start();
            engine.hsvToRgb()
                  .applyGaussianBlur5x5()
                  .applySharpen();
            const float convMs = timerConv.stopMs();

            float outputMs = 0.0F;
            if (cfg.withOutputDenorm) {
                timerOutput.start();
                engine.copyToDeviceUchar(outputScratch->ptr);
                outputMs = timerOutput.stopMs();
            }

            if (cfg.saveVerifyFrame && frameIdx == VERIFY_FRAME_IDX) {
                std::vector<unsigned char> hostBuf(
                    static_cast<std::size_t>(width) * height * channels
                );
                engine.downloadFrame(hostBuf.data());
                savePPM("verify_frame_30.ppm", hostBuf.data(), width, height);
                std::cout << "[Kivilcim Benchmark] Dogrulama karesi kaydedildi: verify_frame_30.ppm\n";
            }

            if (measureStarted) {
                const double elapsedSec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - wallStart
                ).count();
                const float purePipelineMs = colorMs + retinexMs + convMs + outputMs;
                const float endToEndMs     = decodeMs + purePipelineMs;
                const double totalVram     = getUsedVramMb();
                const double deltaVram     = std::max(0.0, totalVram - baseVramMb);

                metrics.push_back({
                    frameIdx,
                    elapsedSec,
                    decodeMs,
                    colorMs,
                    retinexMs,
                    convMs,
                    outputMs,
                    purePipelineMs,
                    endToEndMs,
                    totalVram,
                    deltaVram
                });
                ++measuredFrames;
            }

            ++frameIdx;
        }

        if (isThroughput) {
            if (measureStarted && measuredFrames > 0) {
                totalGpuMs = timerTotal.stopMs();
                totalWallMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - wallStart
                ).count();

                const double totalVram = getUsedVramMb();
                const double deltaVram = std::max(0.0, totalVram - baseVramMb);

                std::cout << "\n--- THROUGHPUT OZETI (" << measuredFrames << " kare) ---\n"
                          << std::fixed << std::setprecision(4)
                          << "GPU Toplam Sure      : " << totalGpuMs << " ms ("
                          << (static_cast<double>(measuredFrames) * 1000.0 / totalGpuMs) << " FPS)\n"
                          << "Duvar Saati (Wall)   : " << totalWallMs << " ms ("
                          << (static_cast<double>(measuredFrames) * 1000.0 / totalWallMs) << " FPS)\n"
                          << "Kare Basina (Wall)   : " << (totalWallMs / measuredFrames) << " ms\n"
                          << "VRAM (Motor Delta)   : " << std::setprecision(2) << deltaVram
                          << " MB (Toplam GPU: " << totalVram << " MB)\n";
            }
            return 0;
        }

        // --- PROFILING CSV ÇIKTISI ---
        std::ofstream csv(cfg.csvPath);
        csv << "Frame,Elapsed_s,Decode_NV12toRGB_ms,ColorOp_ms,Retinex_ms,Convolution_ms,"
               "OutputDenorm_ms,PurePipeline_ms,EndToEnd_ms,PurePipeline_FPS,EndToEnd_FPS,"
               "VRAM_TotalUsed_MB,VRAM_EngineDelta_MB\n";
        csv << std::fixed << std::setprecision(4);

        double sumDecode = 0.0, sumColor = 0.0, sumRetinex = 0.0;
        double sumConv = 0.0, sumOutput = 0.0, sumPipeline = 0.0, sumEndToEnd = 0.0;
        double maxDeltaVram = 0.0;

        std::vector<float> e2eSamples;
        std::vector<float> first30sE2E;
        std::vector<float> last30sE2E;
        e2eSamples.reserve(metrics.size());

        const double totalElapsed = metrics.empty() ? 0.0 : metrics.back().elapsedSec;

        for (const auto& m : metrics) {
            const float pipeFps = (m.purePipelineMs > 0.0F) ? (1000.0F / m.purePipelineMs) : 0.0F;
            const float e2eFps  = (m.endToEndMs > 0.0F)     ? (1000.0F / m.endToEndMs)     : 0.0F;

            csv << m.frameIndex << ','
                << m.elapsedSec << ','
                << m.decodeAndConvertMs << ','
                << m.colorOpMs << ','
                << m.retinexMs << ','
                << m.convMs << ','
                << m.outputDenormMs << ','
                << m.purePipelineMs << ','
                << m.endToEndMs << ','
                << pipeFps << ','
                << e2eFps << ','
                << m.vramTotalUsedMb << ','
                << m.vramEngineDeltaMb << '\n';

            sumDecode   += m.decodeAndConvertMs;
            sumColor    += m.colorOpMs;
            sumRetinex  += m.retinexMs;
            sumConv     += m.convMs;
            sumOutput   += m.outputDenormMs;
            sumPipeline += m.purePipelineMs;
            sumEndToEnd += m.endToEndMs;
            maxDeltaVram = std::max(maxDeltaVram, m.vramEngineDeltaMb);
            e2eSamples.push_back(m.endToEndMs);

            if (cfg.durationSec >= 60) {
                if (m.elapsedSec <= 30.0) first30sE2E.push_back(m.endToEndMs);
                if (m.elapsedSec >= totalElapsed - 30.0) last30sE2E.push_back(m.endToEndMs);
            }
        }

        if (!metrics.empty()) {
            const auto count = static_cast<double>(metrics.size());
            const double avgDec  = sumDecode / count;
            const double avgPipe = sumPipeline / count;
            const double avgE2E  = sumEndToEnd / count;

            std::cout << "\n--- PROFILING OZETI (" << metrics.size() << " kare | "
                      << buildType << ") ---\n"
                      << std::fixed << std::setprecision(4)
                      << "Decode+NV12           : " << avgDec << " ms\n"
                      << "ColorOp               : " << (sumColor / count) << " ms\n"
                      << "Retinex               : " << (sumRetinex / count) << " ms\n"
                      << "Convolution           : " << (sumConv / count) << " ms\n";
            if (cfg.withOutputDenorm) {
                std::cout << "OutputDenorm (PBO)    : " << (sumOutput / count) << " ms\n";
            }
            std::cout << "Saf Pipeline (Ort)    : " << avgPipe << " ms (" << (1000.0 / avgPipe) << " FPS)\n"
                      << "Uctan Uca (Ort)       : " << avgE2E  << " ms (" << (1000.0 / avgE2E)  << " FPS)\n"
                      << "Uctan Uca P50/P95/P99 : "
                      << percentile(e2eSamples, 50.0) << " / "
                      << percentile(e2eSamples, 95.0) << " / "
                      << percentile(e2eSamples, 99.0) << " ms\n"
                      << "VRAM (Motor Delta)    : " << std::setprecision(2) << maxDeltaVram << " MB\n"
                      << "CSV kaydedildi        : " << cfg.csvPath << '\n';

            if (!first30sE2E.empty() && !last30sE2E.empty()) {
                const double p95First = percentile(first30sE2E, 95.0);
                const double p95Last  = percentile(last30sE2E, 95.0);
                const double driftPct = ((p95Last - p95First) / p95First) * 100.0;
                std::cout << "Termal P95 (Ilk 30s -> Son 30s): " << std::setprecision(4)
                          << p95First << " ms -> " << p95Last << " ms ("
                          << std::setprecision(2) << (driftPct >= 0 ? "+" : "") << driftPct << "%)\n";
            }
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Hata] " << e.what() << '\n';
        return 1;
    }
}