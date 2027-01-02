#include "Dialogs/SubjectDialog.h"

#include <cuda_runtime.h>

#include "Cuda/GpuMemory.h"
#include "Dialogs/DialogFrame.h"
#include "Inference/ModelStore.h"
#include "Inference/SceneDepth.h"
#include "Mask/SelectionShape.h"
#include "OperationWrapper.cuh"
#include "Platform/Locale.h"
#include "Processing/AdjustmentPipeline.h"
#include "Processing/LayerAdjustments.h"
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
    if (action == Kdata::SubjectAction::SCENE_DEPTH) {
        for (auto layer = state.layers.layers.rbegin(); layer != state.layers.layers.rend(); ++layer) {
            if (layer->type != Kdata::LayerType::DEPTH) continue;
            state.editors.isoDepthCtx.editingLayerId = layer->id;
            state.editors.activeEditor = Kdata::ExclusiveEditor::ISO_DEPTH;
            return;
        }
    }
    state.editors.subjectAction = action;
    state.editors.activeEditor = Kdata::ExclusiveEditor::SUBJECT;
}

bool SubjectDialog::canRemoveBackground(const Kdata::LayerData& layers) {
    if (!layers.hasActiveLayer()) return false;
    const Kdata::Layer& layer = layers.layers[layers.activeLayerIndex];
    return layer.isBackground || (layer.type == Kdata::LayerType::PIXEL && !layer.isLocked);
}

const Kinfer::ModelInfo& SubjectDialog::modelFor(Kdata::SubjectAction action) {
    return action == Kdata::SubjectAction::SCENE_DEPTH ? Kinfer::ModelStore::depth() : Kinfer::ModelStore::subject();
}

void SubjectDialog::depthOffer(Kdata::WorkspaceStateData& state) {
    if (!Kinfer::ModelSession::available() || LayerAdjustments::hasDepthLayer(state.layers)) return;
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
    const bool downloading = state.editors.modelDownloading && state.editors.modelDownloadAction == Kdata::SubjectAction::SCENE_DEPTH;
    ImGui::BeginDisabled(downloading);
    if (ImGui::Button(downloading ? tr("Model indiriliyor…##DepthOffer") : tr("Derinliği yapay zekâ ile çıkar##DepthOffer"), ImVec2(-1.0f, 0.0f))) {
        request(state, Kdata::SubjectAction::SCENE_DEPTH);
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("%s", tr("Şimdi derinlik parlaklık ve konumdan tahmin ediliyor. Yapay zekâ neyin yakın olduğunu daha doğru bulur;\nsonuç fiziksel katman olarak eklenir ve düzeltilebilir."));
}

bool SubjectDialog::beginDepth(const AdjustmentPipeline& pipeline) {
    if (!pipeline.isReady()) return false;
    depthDocument = std::make_unique<Kdepth::DepthLayerDocument>();
    std::vector<float> rgb;
    if (!depthDocument->initialize(pipeline.getSourcePixels(), pipeline.getProxyWidth(), pipeline.getProxyHeight()) || !depthDocument->readWorkingRgb(rgb)) {
        depthDocument.reset();
        return false;
    }
    depthJob.start(std::move(rgb), depthDocument->getWidth(), depthDocument->getHeight());
    return true;
}

bool SubjectDialog::applyDepth(Kdata::WorkspaceStateData& state, LayerStack& layerStack) {
    std::vector<float> depth = depthJob.takeDepth();
    if (!depthDocument || depth.empty()) return false;
    const float focus = Kinfer::SceneDepth::centerFocus(depth, depthDocument->getWidth(), depthDocument->getHeight());
    if (!depthDocument->analyzeWith(std::move(depth))) return false;
    Kdata::LayerData& layers = state.layers;
    const int activeId = layers.hasActiveLayer() ? layers.layers[layers.activeLayerIndex].id : -1;
    if (layerStack.addDepthLayer(layers, std::move(depthDocument)) < 0) return false;
    if (const int index = indexOf(layers, activeId); index >= 0) layers.activeLayerIndex = index;      // kullanıcı ayarında kalır
    // Odağı elle seçilmemiş bulanıklık ortadaki nesneye odaklanır: varsayılan odak klasik tahmine göredir.
    for (Kdata::Layer& layer : layers.layers) {
        for (Kdata::LayerAdjustment& adjustment : layer.adjustments) {
            if (adjustment.kind != Krender::AdjustmentIds::DEPTH_BLUR) continue;
            const Krender::AdjustmentDefinition* definition = LayerAdjustments::definition(adjustment);
            if (definition == nullptr) continue;
            for (const Krender::ParameterDefinition& parameter : definition->parameters) {
                if (parameter.key == "odak" && adjustment.value(parameter.key, parameter.neutral) == parameter.neutral) adjustment.setValue(parameter.key, focus);
            }
        }
    }
    layerStack.markContentChanged();
    return true;
}

bool SubjectDialog::begin(Kdata::WorkspaceStateData& state, LayerStack& layerStack, AdjustmentPipeline& pipeline) {
    width = layerStack.getWidth();
    height = layerStack.getHeight();
    std::vector<unsigned char> rgba;
    try {
        if (state.editors.subjectAction == Kdata::SubjectAction::SCENE_DEPTH) return beginDepth(pipeline);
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
    if (state.editors.depthWanted) {
        state.editors.depthWanted = false;
        if (state.editors.activeEditor == Kdata::ExclusiveEditor::NONE && !LayerAdjustments::hasDepthLayer(state.layers) && DepthJob::available()) {
            request(state, Kdata::SubjectAction::SCENE_DEPTH);
        }
    }
    const bool subjectFinished = job.update(), depthFinished = depthJob.update();
    if (state.editors.activeEditor != Kdata::ExclusiveEditor::SUBJECT) {
        job.cancel();
        depthJob.cancel();
        depthDocument.reset();
        opened = false;
        return;
    }
    const bool deep = state.editors.subjectAction == Kdata::SubjectAction::SCENE_DEPTH;
    const bool finished = deep ? depthFinished : subjectFinished;
    const auto close = [&] {
        job.cancel();
        depthJob.cancel();
        state.editors.activeEditor = Kdata::ExclusiveEditor::NONE;
    };
    const Kinfer::ModelInfo& model = modelFor(state.editors.subjectAction);
    if (!opened) {
        if (state.editors.modelDownloading && !Kinfer::ModelStore::installed(model)) {       // köşedeki kart sürdürüyor
            const bool same = &modelFor(state.editors.modelDownloadAction) == &model;
            notify(state, same ? tr("Model iniyor; bitince sol alttaki karttan başlatabilirsiniz.") : tr("Başka bir model iniyor; bitince yeniden deneyin."), false);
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
    if (finished && (deep ? depthJob.succeeded() : job.succeeded())) {
        try {
            if (deep) {
                if (!applyDepth(state, layerStack)) notify(state, tr("Derinlik çıkarılamadı."));
            } else if (!removing) applySelection(state);
            else if (!applyCutout(state, layerStack, pipeline)) notify(state, tr("Arka plan silinemedi."));
        } catch (const std::exception& error) {
            std::cerr << "[Konu] Sonuc uygulanamadi: " << error.what() << "\n";
            notify(state, deep ? tr("Derinlik çıkarılamadı.") : tr("Arka plan silinemedi."));
        }
        if (deep ? depthJob.usedProcessor() : job.usedProcessor()) notify(state, tr("Ekran kartı belleği yetmediği için işlemcide çalıştı; bu yüzden uzun sürdü."), false);
        done = true;
    }

    if (!DialogFrame::begin(POPUP_ID, viewportId, DIALOG_WIDTH)) return;
    DialogFrame::header(deep ? Icon::Depth_Map : Icon::Layer_Duplicate, deep ? tr("Derinliği çıkar") : removing ? tr("Arka planı sil") : tr("Konuyu seç"),
                        deep ? tr("Yakın ve uzak yerler bulunur, fiziksel katman eklenir.") : removing ? tr("Konu yeni katmana alınır, özgün katman gizlenir.") : tr("Görüntünün ana konusu seçilir."));
    const ThemePalette& palette = SircaTheme::palette();
    const bool running = deep ? depthJob.isRunning() : job.isRunning();
    bool cancelled = false;
    if (running) {
        const SubjectJob::Step step = job.step();
        if (deep) ImGui::TextUnformatted(depthJob.step() == DepthJob::Step::LOAD ? tr("Model yükleniyor…")
                                          : depthJob.step() == DepthJob::Step::FIND ? tr("Derinlik çıkarılıyor…") : tr("Kenarlar inceltiliyor…"));
        else ImGui::TextUnformatted(step == SubjectJob::Step::LOAD   ? tr("Model yükleniyor…")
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
    const std::string& failure = deep ? depthJob.errorText() : job.errorText();
    if (!running && !done && !failure.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.danger);
        ImGui::TextWrapped("%s", failure.c_str());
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
