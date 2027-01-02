#include "Processing/MergeJob.h"

#include "Cuda/GpuMemory.h"
#include "Export/ImageExporter.h"
#include "Merge/ExposureFusion.h"
#include "Merge/FocusStack.h"
#include "Merge/Panorama.h"
#include "Persistence/FileDialogs.h"
#include "Platform/Locale.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>

using Kcore::tr;

namespace Kui {

namespace {

std::string fileName(const std::string& path) {
    return FileDialogs::toUtf8(FileDialogs::fromUtf8(path).filename());
}

// İlk dosyanın yanında henüz olmayan bir ad.
std::filesystem::path freeOutput(const std::string& firstPath, Kdata::MergeKind kind) {
    const std::filesystem::path source = FileDialogs::fromUtf8(firstPath);
    const std::string stem = FileDialogs::toUtf8(source.stem()) + (kind == Kdata::MergeKind::HDR ? "_hdr" : kind == Kdata::MergeKind::PANORAMA ? "_panorama" : "_odak");
    std::error_code error;
    for (int i = 1;; ++i) {
        const std::filesystem::path path = source.parent_path() / FileDialogs::fromUtf8(stem + (i > 1 ? "_" + std::to_string(i) : "") + ".png");
        if (!std::filesystem::exists(path, error)) return path;
    }
}

template <typename T>
bool isReady(std::future<T>& future) {
    return future.valid() && future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

} // namespace

void MergeJob::start(Kdata::MergeKind newKind, std::vector<std::string> files, bool option) {
    cancel();
    output.clear();
    error.clear();
    skipped.clear();
    reduced = false;
    kind = newKind;
    paths = std::move(files);
    if (paths.size() < 2) return;
    if (kind == Kdata::MergeKind::HDR) merger = std::make_unique<Kutil::ExposureFusion>(option);
    else if (kind == Kdata::MergeKind::PANORAMA) merger = std::make_unique<Kutil::Panorama>(option);
    else merger = std::make_unique<Kutil::FocusStack>(option);
    stage = Stage::MEASURE;
    load(0);
}

void MergeJob::cancel() {
    if (loading.valid()) loading.wait();
    if (writing.valid()) writing.wait();
    if (analyzing.valid()) analyzing.wait();
    analyzing = {};
    loading = {};
    writing = {};
    merger.reset();
    stage = Stage::IDLE;
}

void MergeJob::load(std::size_t index) {
    next = index;
    loading = std::async(std::launch::async, [path = paths[stage == Stage::BLEND ? order[index] : index]] {
        Loaded result;
        try {
            if (!Kio::ImageReader::read(path, 3, true, result.image, result.error) && result.error.empty()) result.error = tr("dosya okunamadı");
        } catch (const std::exception& exception) {
            result.error = exception.what();
        }
        return result;
    });
}

bool MergeJob::fail(const std::string& message) {
    cancel();
    error = message;
    return true;
}

float MergeJob::progress() const {
    if (stage == Stage::IDLE || paths.empty()) return 0.0f;
    if (stage == Stage::WRITE) return 0.95f;
    if (stage == Stage::ANALYZE) return 0.475f;
    const float done = static_cast<float>(next) + (stage == Stage::BLEND ? static_cast<float>(paths.size()) : 0.0f);
    return 0.95f * done / static_cast<float>(paths.size() * 2);
}

bool MergeJob::update() {
    if (stage == Stage::IDLE) return false;
    try {
        if (stage == Stage::WRITE) {
            if (!isReady(writing)) return false;
            const std::string problem = writing.get();
            if (!problem.empty()) {
                output.clear();
                return fail(tr("Sonuç yazılamadı: ") + problem);
            }
            cancel();
            return true;
        }
        if (stage == Stage::ANALYZE) {
            if (!isReady(analyzing)) return false;
            if (const std::string problem = analyzing.get(); !problem.empty()) return fail(tr("Birleştirilemedi: ") + problem);
            for (std::size_t i = 0; i < paths.size(); ++i) {
                if (!merger->isUsed(i)) skipped.push_back(fileName(paths[i]));
            }
            if (skipped.size() + 1 >= paths.size()) {
                return fail(kind == Kdata::MergeKind::PANORAMA
                                ? tr("Kareler yan yana getirilemedi. Aynı yerden makineyi çevirerek, birbirine en az beşte bir binen kareler seçin.")
                                : tr("Kareler birbirine benzemiyor; hizalanamadı. Aynı sahnenin art arda çekilmiş karelerini seçin."));
            }
            merger->prepare();
            order = merger->blendOrder(paths.size());
            stage = Stage::BLEND;
            load(0);
            return false;
        }
        if (!isReady(loading)) return false;

        const Loaded loaded = loading.get();
        const std::size_t index = next, file = stage == Stage::BLEND ? order[index] : index;
        if (!loaded.error.empty()) return fail(fileName(paths[file]) + ": " + loaded.error);
        const bool last = index + 1 == paths.size();
        const Kio::FloatImage& image = loaded.image;

        if (stage == Stage::MEASURE) {
            if (index == 0) {
                width = image.width;
                height = image.height;
                profile = image.iccProfile;
                Kcore::GpuMemory::makeRoom(merger->memoryNeeded(width, height, paths.size()));     // açılmazsa ek bellekte sürer
            } else if (image.width != width || image.height != height) {
                return fail(fileName(paths[index]) + tr(": boyutu ilk kareden farklı. Bütün kareler aynı boyutta olmalı."));
            }
            if (!last) load(index + 1);      // sıradaki, bu kare işlenirken çözülür
            (void)merger->measure(image.pixels, image.width, image.height);
            if (!last) return false;
            stage = Stage::ANALYZE;
            analyzing = std::async(std::launch::async, [frames = merger.get()] {
                try {
                    frames->analyze();
                    return std::string();
                } catch (const std::exception& exception) {
                    return std::string(exception.what());
                }
            });
            return false;
        }

        if (!last) load(index + 1);
        merger->blend(image.pixels);
        if (!last) return false;

        Kutil::MergedImage merged;
        merger->finish(merged);
        merger.reset();
        reduced = merged.reduced;
        const std::filesystem::path path = freeOutput(paths.front(), kind);
        output = FileDialogs::toUtf8(path);
        stage = Stage::WRITE;
        writing = std::async(std::launch::async, [rgba = std::move(merged.rgba), w = merged.width, h = merged.height, target = output, icc = profile] {
            std::string problem;
            const bool written = Kio::ImageExporter::exportImage(rgba, w, h, {}, Kio::ExportFormat::PNG, w, h, 100, false, 300, target, problem, 16, icc);
            return written ? std::string() : problem.empty() ? std::string(tr("dosya yazılamadı")) : problem;
        });
        return false;
    } catch (const std::exception& exception) {
        return fail(tr("Birleştirilemedi: ") + std::string(exception.what()));
    }
}

} // namespace Kui
