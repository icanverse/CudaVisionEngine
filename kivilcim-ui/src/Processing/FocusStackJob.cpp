#include "Processing/FocusStackJob.h"

#include "Cuda/GpuMemory.h"
#include "Export/ImageExporter.h"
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
std::filesystem::path freeOutput(const std::string& firstPath) {
    const std::filesystem::path source = FileDialogs::fromUtf8(firstPath);
    const std::string stem = FileDialogs::toUtf8(source.stem()) + "_odak";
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

void FocusStackJob::start(std::vector<std::string> files, bool align) {
    cancel();
    output.clear();
    error.clear();
    skipped.clear();
    paths = std::move(files);
    if (paths.size() < 2) return;
    stack = std::make_unique<Kutil::FocusStack>(align);
    stage = Stage::MEASURE;
    load(0);
}

void FocusStackJob::cancel() {
    if (loading.valid()) loading.wait();
    if (writing.valid()) writing.wait();
    loading = {};
    writing = {};
    stack.reset();
    stage = Stage::IDLE;
}

void FocusStackJob::load(std::size_t index) {
    next = index;
    loading = std::async(std::launch::async, [path = paths[index]] {
        Loaded result;
        try {
            if (!Kio::ImageReader::read(path, 3, true, result.image, result.error) && result.error.empty()) result.error = tr("dosya okunamadı");
        } catch (const std::exception& exception) {
            result.error = exception.what();
        }
        return result;
    });
}

bool FocusStackJob::fail(const std::string& message) {
    cancel();
    error = message;
    return true;
}

float FocusStackJob::progress() const {
    if (stage == Stage::IDLE || paths.empty()) return 0.0f;
    if (stage == Stage::WRITE) return 0.95f;
    const float done = static_cast<float>(next) + (stage == Stage::BLEND ? static_cast<float>(paths.size()) : 0.0f);
    return 0.95f * done / static_cast<float>(paths.size() * 2);
}

bool FocusStackJob::update() {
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
        if (!isReady(loading)) return false;

        const Loaded loaded = loading.get();
        const std::size_t index = next;
        if (!loaded.error.empty()) return fail(fileName(paths[index]) + ": " + loaded.error);
        const bool last = index + 1 == paths.size();
        const Kio::FloatImage& image = loaded.image;

        if (stage == Stage::MEASURE) {
            if (index == 0) {
                width = image.width;
                height = image.height;
                profile = image.iccProfile;
                Kcore::GpuMemory::makeRoom(Kutil::FocusStack::memoryNeeded(width, height));     // açılmazsa ek bellekte sürer
            } else if (image.width != width || image.height != height) {
                return fail(fileName(paths[index]) + tr(": boyutu ilk kareden farklı. Bütün kareler aynı boyutta olmalı."));
            }
            if (!last) load(index + 1);      // sıradaki, bu kare işlenirken çözülür
            if (!stack->measure(image.pixels, image.width, image.height)) skipped.push_back(fileName(paths[index]));
            if (!last) return false;
            if (skipped.size() + 1 >= paths.size()) return fail(tr("Kareler birbirine benzemiyor; hizalanamadı. Aynı sahnenin art arda çekilmiş karelerini seçin."));
            stack->prepare();
            stage = Stage::BLEND;
            load(0);
            return false;
        }

        if (!last) load(index + 1);
        stack->blend(image.pixels);
        if (!last) return false;

        std::vector<float> rgba;
        stack->finish(rgba);
        stack.reset();
        const std::filesystem::path path = freeOutput(paths.front());
        output = FileDialogs::toUtf8(path);
        stage = Stage::WRITE;
        writing = std::async(std::launch::async, [rgba = std::move(rgba), w = width, h = height, target = output, icc = profile] {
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
