#include "Dialogs/SubjectDialog.h"

#include <cuda_runtime.h>

#include "Cuda/GpuMemory.h"
#include "Dialogs/DialogFrame.h"
#include "Inference/ModelStore.h"
#include "Mask/SelectionShape.h"
#include "OperationWrapper.cuh"
#include "Platform/Locale.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerStack.h"
#include "Theme/SircaTheme.h"
#include "Tools/SelectionTool.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DIALOG_WIDTH = 460.0f;
constexpr double MESSAGE_SECONDS = 8.0;
constexpr std::size_t MODEL_MEMORY = 5400ull << 20;     // BiRefNet_lite'ın iş sırasındaki en yüksek kullanımı

void notify(Kdata::WorkspaceStateData& state, const std::string& text, bool error = true) {
    state.documents.message = text;
    state.documents.messageError = error;
    state.documents.messageUntil = ImGui::GetTime() + MESSAGE_SECONDS;
}

int indexOf(const Kdata::LayerData& layers, int id) {
    for (int i = 0; i < static_cast<int>(layers.layers.size()); ++i) {
        if (layers.layers[i].id == id) return i;
    }
    return -1;
}

} // namespace

void SubjectDialog::request(Kdata::WorkspaceStateData& state, Kdata::SubjectAction action) {
    if (!Kinfer::ModelSession::available()) {
        notify(state, tr("Yapay zekâ çalıştırıcısı bu kurulumda yok."));
        return;
    }
    if (action == Kdata::SubjectAction::REMOVE_BACKGROUND && !canRemoveBackground(state.layers)) {
        notify(state, tr("Arka planı silmek için görselin olduğu katmanı seçin."));
        return;
    }
    state.editors.subjectAction = action;
    state.editors.activeEditor = Kdata::ExclusiveEditor::SUBJECT;
}

bool SubjectDialog::canRemoveBackground(const Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return false;
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    return layer.isBackground || (layer.type == Kdata::LayerType::PIXEL && !layer.isLocked);
}

bool SubjectDialog::begin(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline) {
    width = layerStack.getWidth();
    height = layerStack.getHeight();
    std::vector<unsigned char> rgba;
    try {
        if (state.editors.subjectAction == Kdata::SubjectAction::SELECT) {
            LayerStack::PixelBuffer pixels;
            if (!pipeline.sampleAt(state.layers, layerStack, Kdata::SampleScope::ALL, pixels)) return false;
            rgba.resize(static_cast<std::size_t>(width) * height * 4);
            pixels.copyToHost(rgba.data(), rgba.size());
        } else {
            const Kdata::Layer& layer = state.layers.layers[state.layers.activeLayerIndex];
            layerId = layer.id;
            if (layer.isBackground) {
                const float* adjusted = pipeline.adjustedBackgroundAt(state.layers, width, height);
                if (adjusted == nullptr) return false;
                LayerStack::PixelBuffer pixels(static_cast<std::size_t>(width) * height * 4);
                OperationWrapper::convertRgbToRgba8(adjusted, pixels.data(), width, height, 3);
                rgba.resize(static_cast<std::size_t>(width) * height * 4);
                pixels.copyToHost(rgba.data(), rgba.size());
            } else if (!layerStack.downloadPixels(layer.id, rgba)) {
                return false;
            }
        }
        pipeline.releaseDocumentPipeline();
        Kcore::GpuMemory::makeRoom(MODEL_MEMORY);       // açılmazsa sürücü kendisi taşır: yavaşlar ama çalışır
    } catch (const std::exception& error) {
        std::cerr << "[Konu] Gorsel okunamadi: " << error.what() << "\n";
        return false;
    }
    job.start(std::move(rgba), width, height, state.editors.subjectAction == Kdata::SubjectAction::REMOVE_BACKGROUND);
    return true;
}

void SubjectDialog::applySelection(Kdata::WorkspaceStateData& state) {
    const Kinfer::MatteRefiner::Result result = job.takeResult();
    std::vector<unsigned char> flipped(result.alpha.size());        // seçim parçasında satır 0 üst kenardır
    for (int y = 0; y < height; ++y) {
        std::memcpy(flipped.data() + static_cast<std::size_t>(y) * width, result.alpha.data() + static_cast<std::size_t>(height - 1 - y) * width, width);
    }
    SelectionTool::commitShape(state, Kutil::makeRasterShape(Kutil::SelectionRaster::fromImage(flipped, width, height), Kutil::SelectionOperation::REPLACE));
}

bool SubjectDialog::applyCutout(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline) {
    Kdata::LayerData& layers = state.layers;
    const int source = indexOf(layers, layerId);
    if (source < 0) return false;
    Kinfer::MatteRefiner::Result result = job.takeResult();
    layers.activeLayerIndex = source;
    const int copyId = layerStack.duplicateActiveLayer(layers, pipeline);
    const int copyIndex = copyId >= 0 ? indexOf(layers, copyId) : -1;
    if (copyIndex < 0) return false;
    Kdata::Layer& copy = layers.layers[copyIndex];
    layers.layers[indexOf(layers, layerId)].isVisible = false;
    copy.isVisible = true;
    copy.name = tr("Konu");

    if (std::vector<unsigned char> old; copy.pixelMask.exists() && copy.pixelMask.enabled && layerStack.downloadMask(copy.pixelMask.id, old)) {
        for (std::size_t i = 0; i < result.alpha.size(); ++i) result.alpha[i] = static_cast<unsigned char>((result.alpha[i] * old[i] + 127) / 255);
    }
    if (copy.liquify != nullptr) {
        // Katman maskesi sıvılaştırmayla bükülmez; sonuç kaymasın diye piksellerin alfasına işlenir.
        for (std::size_t i = 0; i < result.alpha.size(); ++i) {
            result.rgba[i * 4 + 3] = static_cast<unsigned char>((result.rgba[i * 4 + 3] * result.alpha[i] + 127) / 255);
        }
        copy.pixelMask = {};
        return layerStack.replacePixels(copyId, result.rgba.data());
    }
    if (!layerStack.replacePixels(copyId, result.rgba.data())) return false;
    LayerStack::PixelBuffer mask(result.alpha.size());
    mask.copyFromHost(result.alpha.data(), result.alpha.size());
    const int maskId = layerStack.createMask(layers, mask.data());
    if (maskId == 0) return false;
    copy.pixelMask = {maskId, true};
    layerStack.pruneMasks(layers);
    return true;
}

void SubjectDialog::render(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline, ImGuiID viewportId) {
    const bool finished = job.update();
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::SUBJECT) {
        if (job.isRunning()) job.cancel();
        opened = false;
        return;
    }
    const auto close = [&] {
        job.cancel();
        state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    };
    const Kinfer::ModelInfo& model = Kinfer::ModelStore::subject();
    if (!opened) {
        if (state.editors.modelDownloading) {       // köşedeki kart zaten sürdürüyor
            notify(state, tr("Model iniyor; bitince sol alttaki karttan başlatabilirsiniz."), false);
            close();
            return;
        }
        if (Kinfer::ModelStore::installed(model) && !begin(state, layerStack, pipeline)) {
            notify(state, tr("Görsel okunamadı."));
            close();
            return;
        }
        DialogFrame::open(POPUP_ID);
        opened = true;
    }

    const bool removing = state.editors.subjectAction == Kdata::SubjectAction::REMOVE_BACKGROUND;
    bool done = false;
    if (finished && job.succeeded()) {
        try {
            if (!removing) applySelection(state);
            else if (!applyCutout(state, layerStack, pipeline)) notify(state, tr("Arka plan silinemedi."));
        } catch (const std::exception& error) {
            std::cerr << "[Konu] Sonuc uygulanamadi: " << error.what() << "\n";
            notify(state, tr("Arka plan silinemedi."));
        }
        if (job.usedProcessor()) notify(state, tr("Ekran kartı belleği yetmediği için işlemcide çalıştı; bu yüzden uzun sürdü."), false);
        done = true;
    }

    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return;
    DialogFrame::header(Icon::Layer_Duplicate, removing ? tr("Arka planı sil") : tr("Konuyu seç"),
                        removing ? tr("Konu yeni katmana alınır, özgün katman gizlenir.") : tr("Görüntünün ana konusu seçilir."));
    const ThemePalette& palette = SircaTheme::palette();
    const bool running = job.isRunning();
    bool cancelled = false;
    if (running) {
        const SubjectJob::Step step = job.step();
        ImGui::TextUnformatted(step == SubjectJob::Step::LOAD   ? tr("Model yükleniyor…")
                               : step == SubjectJob::Step::FIND   ? tr("Konu aranıyor…") : tr("Kenarlar inceltiliyor…"));
        // Yükleme ve aramanın ilerlemesi ölçülemez: akan çubuk.
        ImGui::ProgressBar(-static_cast<float>(ImGui::GetTime()), ImVec2(-1.0f, 6.0f), "");
    } else if (!Kinfer::ModelStore::installed(model)) {
        ImGui::TextWrapped(tr("Bu özellik için bir yapay zekâ modeli gerekiyor: %s (%.0f MB, %s lisansı). Bir kez indirilir; inerken çalışmaya devam edebilirsiniz."), model.title,
                           static_cast<double>(model.bytes) / 1e6, model.license);
    }
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::TextWrapped("%s", tr("Her şey bu bilgisayarda çalışır; fotoğrafınız hiçbir yere gönderilmez."));
    ImGui::PopStyleColor();
    if (!running && !done && !job.errorText().empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped("%s", job.errorText().c_str());
        ImGui::PopStyleColor();
    }
    const bool installed = Kinfer::ModelStore::installed(model);
    if (DialogFrame::footer("", running ? tr("Çalışıyor…") : installed ? tr("Yeniden dene") : tr("İndir"), !running && !done, cancelled)) {
        if (!installed) {
            state.editors.modelDownloadRequested = true;
            cancelled = true;       // pencere kapanır, indirme köşede sürer
        } else if (!begin(state, layerStack, pipeline)) {
            notify(state, tr("Görsel okunamadı."));
            cancelled = true;
        }
    }
    if (cancelled || done) {
        ImGui::CloseCurrentPopup();
        close();
    }
    DialogFrame::end();
}

} // namespace Kui
