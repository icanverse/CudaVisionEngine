// MainUI: projenin sayfaları.
//
// Yalnızca etkin sayfanın içeriği GPU'dadır (ayar hattı, katman tamponları, seçim, metin / ışık / materyal
// hatları). Sayfa değişince eski sayfanın kaydedilmemiş değişiklikleri RAM'e iner (Kui::PageSnapshot),
// yeni sayfa RAM'deki kopyasından ya da diskten kurulur. Geri alma geçmişi etkin sayfanındır; sayfa
// değişince sıfırlanır (sayfanın değişiklikleri kaybolmaz, yalnızca geri alınamaz).

#include "MainUI.h"
#include "Platform/Locale.h"

#include "Import/ImageReader.h"
#include "Persistence/AppPaths.h"
#include "Persistence/FileDialogs.h"
#include "Persistence/ProjectStore.h"
#include "Presentation/PresentationTemplate.h"
#include "Processing/LayerAdjustments.h"
#include "TextureUtility/TextureUtility.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <iostream>

using Kcore::tr;

namespace {

constexpr int THUMBNAIL_SIDE = 240;
constexpr int DEFAULT_PAGE_WIDTH = 1920;
constexpr int DEFAULT_PAGE_HEIGHT = 1080;

// Birleştirme (float RGBA, satır 0 alt kenar) → uzun kenarı en çok maxSide olan RGBA8 (kutu süzgeci).
void downscale(const std::vector<float>& source, int width, int height, int maxSide, std::vector<unsigned char>& out,
               int& outWidth, int& outHeight) {
    const float scale = std::min(1.0f, static_cast<float>(maxSide) / static_cast<float>(std::max(width, height)));
    outWidth = std::max(1, static_cast<int>(std::lround(width * scale)));
    outHeight = std::max(1, static_cast<int>(std::lround(height * scale)));
    out.assign(static_cast<std::size_t>(outWidth) * outHeight * 4, 0);
    for (int y = 0; y < outHeight; ++y) {
        const int y0 = y * height / outHeight;
        const int y1 = std::max(y0 + 1, (y + 1) * height / outHeight);
        for (int x = 0; x < outWidth; ++x) {
            const int x0 = x * width / outWidth;
            const int x1 = std::max(x0 + 1, (x + 1) * width / outWidth);
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sy = y0; sy < y1; ++sy) {
                const float* row = source.data() + static_cast<std::size_t>(sy) * width * 4;
                for (int sx = x0; sx < x1; ++sx) {
                    for (int c = 0; c < 4; ++c) sum[c] += row[sx * 4 + c];
                }
            }
            const float count = static_cast<float>((y1 - y0) * (x1 - x0));
            unsigned char* pixel = out.data() + (static_cast<std::size_t>(y) * outWidth + x) * 4;
            for (int c = 0; c < 4; ++c) {
                pixel[c] = static_cast<unsigned char>(std::clamp(sum[c] / count, 0.0f, 1.0f) * 255.0f + 0.5f);
            }
        }
    }
}

std::string fileStem(const std::string& pathUtf8) {
    return Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(pathUtf8).stem());
}

// Bir belgenin sayfasının ProjectData'sı (görsel, boyut, renk). Küçük resim yalnızca açık belgede bilinir.
Kdata::ProjectData projectForPage(const Kdata::ProjectData& document, const Kdata::PageData& page) {
    Kdata::ProjectData result = document;
    result.imagePath = page.imagePath;
    result.projectWidth = page.width > 0 ? page.width : document.projectWidth;
    result.projectHeight = page.height > 0 ? page.height : document.projectHeight;
    for (int c = 0; c < 3; ++c) result.bgColor[c] = page.bgColor[c];
    return result;
}

// Birleştirmenin kırpılmış bölgesi, RGBA8 (satır 0 alt kenar).
void cropToRgba8(const std::vector<float>& composite, int width, int height, const Kdata::CropData& crop,
                 std::vector<unsigned char>& out, int& outWidth, int& outHeight) {
    const int left = std::clamp(static_cast<int>(std::lround(crop.left * width)), 0, width - 1);
    const int top = std::clamp(static_cast<int>(std::lround(crop.top * height)), 0, height - 1);
    const int right = std::clamp(static_cast<int>(std::lround(crop.right * width)), left + 1, width);
    const int bottom = std::clamp(static_cast<int>(std::lround(crop.bottom * height)), top + 1, height);
    outWidth = right - left;
    outHeight = bottom - top;
    out.resize(static_cast<std::size_t>(outWidth) * outHeight * 4);
    for (int row = 0; row < outHeight; ++row) {
        // Çıktı satırı alttan; üstten sayılan y = top + (outHeight - 1 - row).
        const int sourceRow = height - 1 - (top + outHeight - 1 - row);
        const float* in = composite.data() + (static_cast<std::size_t>(sourceRow) * width + left) * 4;
        unsigned char* o = out.data() + static_cast<std::size_t>(row) * outWidth * 4;
        for (int i = 0; i < outWidth * 4; ++i) o[i] = static_cast<unsigned char>(std::clamp(in[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    }
}

// Kaynağı (RGBA8, alttan) hedefin üstten sayılan dikdörtgenine yeniden örnekler (küçültmede alan
// ortalaması, büyütmede çift doğrusal). Hedef de alttan; dikdörtgen dışı ellenmez.
void resampleInto(const unsigned char* source, int sourceWidth, int sourceHeight, unsigned char* target, int targetWidth,
                  int targetHeight, int rectX, int rectY, int rectWidth, int rectHeight) {
    if (rectWidth <= 0 || rectHeight <= 0) return;
    const float stepX = static_cast<float>(sourceWidth) / rectWidth;
    const float stepY = static_cast<float>(sourceHeight) / rectHeight;
    for (int j = 0; j < rectHeight; ++j) {
        const int y = rectY + j;
        if (y < 0 || y >= targetHeight) continue;
        unsigned char* row = target + static_cast<std::size_t>(targetHeight - 1 - y) * targetWidth * 4;
        for (int i = 0; i < rectWidth; ++i) {
            const int x = rectX + i;
            if (x < 0 || x >= targetWidth) continue;
            // Renk, saydamlıkla ağırlıklandırılır: saydam piksellerin (çoğu dosyada siyah) rengi kenara karışmaz.
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const auto add = [&sum](const unsigned char* pixel, float weight) {
                const float alpha = pixel[3] * weight;
                for (int c = 0; c < 3; ++c) sum[c] += pixel[c] * alpha;
                sum[3] += alpha;
            };
            if (stepX > 1.0f || stepY > 1.0f) {
                const int x0 = std::min(sourceWidth - 1, static_cast<int>(i * stepX));
                const int x1 = std::clamp(static_cast<int>((i + 1) * stepX), x0 + 1, sourceWidth);
                const int top0 = std::min(sourceHeight - 1, static_cast<int>(j * stepY));
                const int top1 = std::clamp(static_cast<int>((j + 1) * stepY), top0 + 1, sourceHeight);
                for (int sy = top0; sy < top1; ++sy) {
                    const unsigned char* in = source + static_cast<std::size_t>(sourceHeight - 1 - sy) * sourceWidth * 4;
                    for (int sx = x0; sx < x1; ++sx) add(in + sx * 4, 1.0f);
                }
                if (sum[3] > 0.0f) for (int c = 0; c < 3; ++c) sum[c] /= sum[3];
                sum[3] /= static_cast<float>((x1 - x0) * (top1 - top0));
            } else {
                const float u = std::clamp((i + 0.5f) * stepX - 0.5f, 0.0f, sourceWidth - 1.0f);
                const float v = std::clamp((j + 0.5f) * stepY - 0.5f, 0.0f, sourceHeight - 1.0f);
                const int u0 = static_cast<int>(u), v0 = static_cast<int>(v);
                const int u1 = std::min(u0 + 1, sourceWidth - 1), v1 = std::min(v0 + 1, sourceHeight - 1);
                const float fu = u - u0, fv = v - v0;
                const auto at = [&](int sx, int sy) {
                    return source + (static_cast<std::size_t>(sourceHeight - 1 - sy) * sourceWidth + sx) * 4;
                };
                add(at(u0, v0), (1 - fu) * (1 - fv));
                add(at(u1, v0), fu * (1 - fv));
                add(at(u0, v1), (1 - fu) * fv);
                add(at(u1, v1), fu * fv);
                if (sum[3] > 0.0f) for (int c = 0; c < 3; ++c) sum[c] /= sum[3];
            }
            for (int c = 0; c < 4; ++c) row[x * 4 + c] = static_cast<unsigned char>(std::clamp(sum[c], 0.0f, 255.0f) + 0.5f);
        }
    }
}

// Saydam olmayan piksellerin sınırı (üstten sayılan); katman boşsa false.
bool alphaBounds(const std::vector<unsigned char>& rgba, int width, int height, int& x, int& y, int& boundsWidth,
                 int& boundsHeight) {
    int minX = width, minY = height, maxX = -1, maxY = -1;
    for (int row = 0; row < height; ++row) {
        const unsigned char* in = rgba.data() + static_cast<std::size_t>(row) * width * 4;
        const int top = height - 1 - row;
        for (int i = 0; i < width; ++i) {
            if (in[i * 4 + 3] == 0) continue;
            minX = std::min(minX, i);
            maxX = std::max(maxX, i);
            minY = std::min(minY, top);
            maxY = std::max(maxY, top);
        }
    }
    if (maxX < 0) return false;
    x = minX;
    y = minY;
    boundsWidth = maxX - minX + 1;
    boundsHeight = maxY - minY + 1;
    return true;
}

// Görüntüyü kutuya oranını koruyarak sığdırır ve ortalar.
void fitRect(int imageWidth, int imageHeight, float boxX, float boxY, float boxWidth, float boxHeight, int& x, int& y,
             int& width, int& height) {
    const float scale = std::min(boxWidth / std::max(imageWidth, 1), boxHeight / std::max(imageHeight, 1));
    width = std::max(1, static_cast<int>(std::lround(imageWidth * scale)));
    height = std::max(1, static_cast<int>(std::lround(imageHeight * scale)));
    x = static_cast<int>(std::lround(boxX + (boxWidth - width) * 0.5f));
    y = static_cast<int>(std::lround(boxY + (boxHeight - height) * 0.5f));
}

// Belge çözünürlüğü: uzun kenar en çok 8192 (AdjustmentPipeline::MAX_DOCUMENT_SIDE).
void documentSize(int width, int height, int& documentWidth, int& documentHeight) {
    const int longSide = std::max(width, height);
    const double scale = longSide > Kui::AdjustmentPipeline::MAX_DOCUMENT_SIDE
        ? static_cast<double>(Kui::AdjustmentPipeline::MAX_DOCUMENT_SIDE) / longSide : 1.0;
    documentWidth = std::max(1, static_cast<int>(width * scale + 0.5));
    documentHeight = std::max(1, static_cast<int>(height * scale + 0.5));
}

// Küçük resim (RGBA8, alttan) → sayfa şeridi önizlemesi.
std::vector<unsigned char> thumbnailOf(const std::vector<unsigned char>& rgba, int width, int height, int& outWidth,
                                       int& outHeight) {
    int x = 0, y = 0;
    fitRect(width, height, 0.0f, 0.0f, static_cast<float>(THUMBNAIL_SIDE), static_cast<float>(THUMBNAIL_SIDE), x, y,
            outWidth, outHeight);
    outWidth = std::min(outWidth, width);
    outHeight = std::min(outHeight, height);
    std::vector<unsigned char> out(static_cast<std::size_t>(outWidth) * outHeight * 4, 0);
    resampleInto(rgba.data(), width, height, out.data(), outWidth, outHeight, 0, 0, outWidth, outHeight);
    return out;
}

constexpr const char* TRANSFERRED_IMAGE = "aktarilan.png";

} // namespace

// =====================================================================
// ETKİN SAYFA
// =====================================================================

Kdata::ProjectData MainUI::pageProject(const Kdata::PageData& page) const {
    Kdata::ProjectData result = projectForPage(documentProject, page);
    if (page.id != 0) result.textureID = page.thumbnail;
    return result;
}

// appState.project etkin sayfayı gösterir (görsel, boyut, renk, küçük resim).
void MainUI::applyPageToProject() {
    const Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(pages.activeIndex)) {
        appState.project = documentProject;
        return;
    }
    appState.project = pageProject(pages.pages[pages.activeIndex]);
}

void MainUI::releasePageContent() {
    depthLayerEditor.close();
    layerStack.release();
    layerThumbnails.release();
    lightEffects.release();
    detailPreview.release();
    appState.viewport.detailTexture = 0;
    adjustmentPipeline.release();
    selectionPipeline.release();
    paintPipeline.cancel();
    transformPipeline.release();
    textPipeline.reset();
    shapePipeline.reset();
    smartObjects.reset();
    clipboardPipeline.release();
    magneticPipeline.reset();
    colorSelectPipeline.reset();
    retouchPipeline.release();
    lightingPipeline.reset();
    materialPipeline.reset();
}

// Etkin sayfayı GPU'ya kurar: snapshot varsa ondan (RAM), yoksa diskteki kaydından (yoksa boş sayfa).
void MainUI::loadActivePage(const Kui::PageSnapshot* snapshot) {
    applyPageToProject();
    Kdata::PagesData& pages = appState.pages;
    Kdata::PageData* page = pages.valid(pages.activeIndex) ? &pages.pages[pages.activeIndex] : nullptr;

    // Kütüphanedeki texture 256x144'luk thumbnail'dir. Calisma alaninda gorselin
    // en fazla 2048 px'lik proxy'si gosterilir; tam cozunurluk ekrana yuklenmez.
    if (!appState.project.imagePath.empty()) {
        std::cout << "[Sirca UI] Proxy yukleniyor : " << appState.project.imagePath << "\n";
        if (!adjustmentPipeline.loadSource(appState.project.imagePath)) {
            std::cout << "[Sirca UI - HATA] Proxy yuklenemedi, thumbnail gosteriliyor.\n";
        }
    } else {
        // Gorselsiz sayfa: secilen arka plan rengiyle duz tuval
        adjustmentPipeline.loadSolidColor(appState.project.projectWidth, appState.project.projectHeight,
                                          appState.project.bgColor);
    }

    if (adjustmentPipeline.isReady()) {
        // Görselden eklenen sayfanın boyutu ilk açılışta öğrenilir (ör. RAW önizlemesi okunamadıysa).
        if (page != nullptr && !page->imagePath.empty() &&
            (page->width != adjustmentPipeline.getOriginalWidth() || page->height != adjustmentPipeline.getOriginalHeight()) &&
            (page->width <= 0 || page->height <= 0)) {
            page->width = adjustmentPipeline.getOriginalWidth();
            page->height = adjustmentPipeline.getOriginalHeight();
            pages.structureModified = true;
            applyPageToProject();
        }

        // Katmanlar belge çözünürlüğünde (kaynağın kendi boyutu, uzun kenar en çok 8192 px); önizleme proxy'dir.
        layerStack.initialize(appState.layers, adjustmentPipeline.getDocumentWidth(),
                              adjustmentPipeline.getDocumentHeight(), appState.project.textureID);

        // Daha once kaydedilmis katmanlar, fiziksel katmanlar ve ayarlar geri yuklenir.
        if (snapshot != nullptr) {
            if (!Kui::ProjectStore::restore(appState, layerStack, adjustmentPipeline, *snapshot) || snapshot->incomplete) {
                reportDamagedDocument();
            }
        } else {
            bool incomplete = false;
            Kui::ProjectStore::load(appState, layerStack, adjustmentPipeline, &incomplete);
            if (incomplete) reportDamagedDocument();
        }

        // Seçim maskesi katmanlarla aynı (belge) boyutta: fırça ve pano onu katman pikseline uygular.
        // Yumuşatma kaynak pikseli cinsinden.
        selectionPipeline.initialize(adjustmentPipeline.getDocumentWidth(), adjustmentPipeline.getDocumentHeight(),
                                     adjustmentPipeline.getOriginalWidth());

        // Metin, ışık ve materyal katmanları birleştirmeden önce üretilir (küçük resim ilk karede doğru olsun).
        textPipeline.update(appState, layerStack, appState.project.projectWidth);
        shapePipeline.update(appState, layerStack, appState.project.projectWidth);
        smartObjects.update(appState, layerStack);
        lightingPipeline.update(appState, layerStack);
        materialPipeline.update(appState, layerStack);
        adjustmentPipeline.render(appState.layers, layerStack);
        appState.project.proxyID = adjustmentPipeline.getTextureId();
    }

    if (page != nullptr) appState.viewport = page->viewport;
    workspaceHistory.reset(appState, layerStack);
}

// Kaydetme, dışa aktarma ve sayfa değiştirme metin düzenlenirken de istenebilir; örnek metin belgeye girmesin.
void MainUI::dropUnwrittenText() {
    auto& layers = appState.layers.layers;
    const auto edited = std::find_if(layers.begin(), layers.end(), [&](const Kdata::Layer& layer) { return layer.id == appState.textEdit.layerId; });
    if (edited == layers.end() || edited->type != Kdata::LayerType::TEXT || !(appState.textEdit.isSample || edited->text.text.empty())) return;
    Kui::LayerAdjustments::selectLayer(appState, static_cast<int>(edited - layers.begin()));
    appState.textEdit = Kdata::TextEditData{};
    const Kdata::InstantAction action = appState.tools.lastFiredAction;
    appState.tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
    layerStack.handleAction(appState, adjustmentPipeline);
    appState.tools.lastFiredAction = action;
}

// Etkin sayfadan çıkılırken: kaydedilmemiş değişiklik RAM'e iner, küçük resim yenilenir.
void MainUI::leaveActivePage() {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(pages.activeIndex)) return;
    Kdata::PageData& page = pages.pages[pages.activeIndex];
    page.viewport = appState.viewport;
    if (!adjustmentPipeline.isReady()) return;
    dropUnwrittenText();

    if (workspaceHistory.isDirty()) {
        auto snapshot = std::make_shared<Kui::PageSnapshot>();
        if (!Kui::ProjectStore::capture(appState, layerStack, *snapshot)) {
            std::cerr << "[Sayfalar] Sayfanin bazi katmanlari indirilemedi: " << page.name << "\n";
        }
        pageMemory[page.id] = std::move(snapshot);
        page.modified = true;
    }
    captureActiveThumbnail();
}

void MainUI::switchPage(int index) {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(index) || index == pages.activeIndex || currentMode != AppMode::WORKSPACE) return;

    leaveActivePage();
    releasePageContent();

    // Araç ve görünüm tercihleri sayfa değişince korunur; belgeye ait durum sıfırlanır. Eklenti paneli
    // belge düzeyindedir (sayfaya bağlı değil), açık kalır.
    const Kdata::CanvasTool tool = appState.tools.activeCanvasTool;
    const std::string pluginPanel = appState.tools.activePluginPanel;
    appState.resetState();
    appState.tools.activeCanvasTool = tool;
    appState.tools.activePluginPanel = pluginPanel;

    pages.activeIndex = index;
    const auto memory = pageMemory.find(pages.pages[index].id);
    loadActivePage(memory != pageMemory.end() ? memory->second.get() : nullptr);
}

// =====================================================================
// KÜÇÜK RESİMLER
// =====================================================================

void MainUI::setPageThumbnail(Kdata::PageData& page, ThumbnailPixels pixels) {
    // Aynı boyutta: doku yerinde güncellenir (kimliği katmanlar panelinde ve geçmiş adımlarında kullanılıyor olabilir).
    if (page.thumbnail != 0 && page.thumbnail != documentProject.textureID && !pixels.rgba.empty() &&
        page.thumbWidth == pixels.width && page.thumbHeight == pixels.height) {
        glBindTexture(GL_TEXTURE_2D, page.thumbnail);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, pixels.width, pixels.height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.rgba.data());
        glBindTexture(GL_TEXTURE_2D, 0);
        thumbnailPixels[page.id] = std::move(pixels);
        return;
    }
    if (page.thumbnail != 0 && page.thumbnail != documentProject.textureID) {
        TextureUtility::deleteTexture(page.thumbnail);
    }
    page.thumbnail = 0;
    page.thumbWidth = pixels.width;
    page.thumbHeight = pixels.height;
    if (!pixels.rgba.empty()) {
        page.thumbnail = TextureUtility::createTextureFromPixels(pixels.rgba.data(), pixels.width, pixels.height);
    }
    thumbnailPixels[page.id] = std::move(pixels);
}

// Etkin sayfanın küçük resmi ekrandaki birleştirmeden (proxy).
void MainUI::captureActiveThumbnail() {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(pages.activeIndex) || !adjustmentPipeline.isReady()) return;
    std::vector<float> composite;
    if (!adjustmentPipeline.readComposite(composite)) return;
    ThumbnailPixels pixels;
    downscale(composite, adjustmentPipeline.getProxyWidth(), adjustmentPipeline.getProxyHeight(), THUMBNAIL_SIDE,
              pixels.rgba, pixels.width, pixels.height);
    Kdata::PageData& page = pages.pages[pages.activeIndex];
    setPageThumbnail(page, std::move(pixels));
    previewsToWrite.insert(page.id);
}

// Proje açılınca: kayıtlı önizleme, yoksa sayfanın görseli, yoksa düz renk.
void MainUI::loadPageThumbnails() {
    // Sunum değilken şerit yok: küçük resim gerekmez (görseli bir kez daha çözmek açılışı yavaşlatırdı).
    if (!appState.pages.presentation) return;
    for (Kdata::PageData& page : appState.pages.pages) {
        ThumbnailPixels pixels;
        const std::filesystem::path folder = Kui::ProjectStore::pageFolder(documentProject, page.id);
        pixels.rgba = Kui::ProjectStore::loadPreview(folder, pixels.width, pixels.height);
        if (pixels.rgba.empty() && !page.imagePath.empty()) {
            int sourceWidth = 0, sourceHeight = 0;
            unsigned char* data = TextureUtility::loadFittedPixels(page.imagePath, THUMBNAIL_SIDE, 4, pixels.width,
                                                                   pixels.height, sourceWidth, sourceHeight);
            if (data != nullptr) {
                pixels.rgba.assign(data, data + static_cast<std::size_t>(pixels.width) * pixels.height * 4);
                std::free(data);
                if (page.width <= 0 || page.height <= 0) {
                    page.width = sourceWidth;
                    page.height = sourceHeight;
                }
                // Bir sonraki açılışta görsel yeniden çözülmesin.
                Kui::ProjectStore::savePreview(folder, pixels.rgba, pixels.width, pixels.height);
            }
        }
        if (pixels.rgba.empty() && page.imagePath.empty()) {
            const int width = page.width > 0 ? page.width : DEFAULT_PAGE_WIDTH;
            const int height = page.height > 0 ? page.height : DEFAULT_PAGE_HEIGHT;
            const float scale = static_cast<float>(THUMBNAIL_SIDE) / static_cast<float>(std::max(width, height));
            pixels.width = std::max(1, static_cast<int>(std::lround(width * scale)));
            pixels.height = std::max(1, static_cast<int>(std::lround(height * scale)));
            pixels.rgba.resize(static_cast<std::size_t>(pixels.width) * pixels.height * 4);
            for (std::size_t i = 0; i < pixels.rgba.size(); i += 4) {
                for (int c = 0; c < 3; ++c) pixels.rgba[i + c] = static_cast<unsigned char>(page.bgColor[c] * 255.0f + 0.5f);
                pixels.rgba[i + 3] = 255;
            }
        }
        setPageThumbnail(page, std::move(pixels));
    }
}

void MainUI::releasePageThumbnails() {
    for (Kdata::PageData& page : appState.pages.pages) {
        if (page.thumbnail != 0 && page.thumbnail != documentProject.textureID) TextureUtility::deleteTexture(page.thumbnail);
        page.thumbnail = 0;
    }
    thumbnailPixels.clear();
    previewsToWrite.clear();
}

// =====================================================================
// SAYFA İŞLEMLERİ
// =====================================================================

std::string MainUI::uniquePageName(const std::string& base) const {
    const auto taken = [this](const std::string& name) {
        return std::any_of(appState.pages.pages.begin(), appState.pages.pages.end(),
                           [&](const Kdata::PageData& page) { return page.name == name; });
    };
    if (!base.empty() && !taken(base)) return base;
    const std::string stem = base.empty() ? tr("Sayfa") : base;
    for (int n = base.empty() ? appState.pages.count() + 1 : 2;; ++n) {
        const std::string name = stem + " " + std::to_string(n);
        if (!taken(name)) return name;
    }
}

// Görseller sırayla insertAt'tan başlayarak eklenir. Eklenen ilk sayfanın sırası (yoksa -1).
int MainUI::addPagesFromImages(const std::vector<std::string>& paths, int insertAt) {
    Kdata::PagesData& pages = appState.pages;
    insertAt = std::clamp(insertAt, 0, pages.count());
    int first = -1;
    for (const std::string& path : paths) {
        if (!Kui::FileDialogs::isSupportedImage(path)) {
            std::cout << "[Sayfalar] Desteklenmeyen dosya atlandi: " << path << "\n";
            continue;
        }
        Kdata::PageData page;
        page.id = pages.nextPageId++;
        page.name = uniquePageName(fileStem(path));
        page.imagePath = path;
        page.modified = true;

        ThumbnailPixels pixels;
        int sourceWidth = 0, sourceHeight = 0;
        unsigned char* data = TextureUtility::loadFittedPixels(path, THUMBNAIL_SIDE, 4, pixels.width, pixels.height,
                                                               sourceWidth, sourceHeight);
        if (data != nullptr) {
            pixels.rgba.assign(data, data + static_cast<std::size_t>(pixels.width) * pixels.height * 4);
            std::free(data);
            page.width = sourceWidth;
            page.height = sourceHeight;
        }
        if (Kui::PsdImport::isPsd(path)) {
            Kui::PsdImport::Result document;
            if (Kui::PsdImport::read(path, document)) {     // katmanlarıyla
                page.imagePath.clear();
                page.width = document.width;
                page.height = document.height;
                pageMemory[page.id] = std::move(document.page);
            }
            if (!document.notes.empty()) showDocumentMessage(document.notes, false);
        }

        pages.pages.insert(pages.pages.begin() + insertAt, page);
        if (insertAt <= pages.activeIndex) ++pages.activeIndex;
        setPageThumbnail(pages.pages[insertAt], std::move(pixels));
        previewsToWrite.insert(page.id);
        if (first < 0) first = insertAt;
        ++insertAt;
        pages.structureModified = true;
    }
    return first;
}

int MainUI::addLayersFromImages(const std::vector<std::string>& paths) {
    if (!adjustmentPipeline.isReady()) return 0;
    const int documentWidth = layerStack.getWidth();
    const int documentHeight = layerStack.getHeight();
    if (documentWidth <= 0 || documentHeight <= 0) return 0;
    // Belge kaynaktan küçük tutuluyorsa (uzun kenar > 8192) görsel de aynı oranda küçülür.
    const float documentScale = appState.project.projectWidth > 0
        ? static_cast<float>(documentWidth) / static_cast<float>(appState.project.projectWidth) : 1.0f;

    int added = 0;
    for (const std::string& path : paths) {
        int imageWidth = 0, imageHeight = 0, sourceWidth = 0, sourceHeight = 0;
        unsigned char* image = TextureUtility::loadFittedPixels(path, Kui::AdjustmentPipeline::MAX_DOCUMENT_SIDE, 4, imageWidth,
                                                                imageHeight, sourceWidth, sourceHeight);
        if (image == nullptr) {
            std::cerr << "[Ice aktar] Gorsel okunamadi: " << path << "\n";
            continue;
        }
        // Kendi boyutunda; belgeye sığmıyorsa oranını koruyarak sığdırılır.
        const float boxWidth = std::min(static_cast<float>(documentWidth), sourceWidth * documentScale);
        const float boxHeight = std::min(static_cast<float>(documentHeight), sourceHeight * documentScale);
        if (appState.editors.importCtx.asSmartObject) {
            Kdata::SmartContent content;
            content.source = Kui::SmartObjects::make(fileStem(path), imageWidth, imageHeight,
                                                     {image, image + static_cast<std::size_t>(imageWidth) * imageHeight * 4});
            std::free(image);
            const float scale = std::min(boxWidth / imageWidth, boxHeight / imageHeight);
            content.placement.scaleX = imageWidth * scale / documentWidth;
            content.placement.scaleY = imageHeight * scale / documentHeight;
            content.placement.posX = (1.0f - content.placement.scaleX) * 0.5f;
            content.placement.posY = (1.0f - content.placement.scaleY) * 0.5f;
            if (layerStack.addSmartLayer(appState.layers, content) >= 0) ++added;
            continue;
        }
        int x = 0, y = 0, width = 0, height = 0;
        fitRect(imageWidth, imageHeight, (documentWidth - boxWidth) * 0.5f, (documentHeight - boxHeight) * 0.5f, boxWidth, boxHeight,
                x, y, width, height);
        std::vector<unsigned char> pixels(static_cast<std::size_t>(documentWidth) * documentHeight * 4, 0);
        resampleInto(image, imageWidth, imageHeight, pixels.data(), documentWidth, documentHeight, x, y, width, height);
        std::free(image);

        const int id = layerStack.addPixelLayer(appState.layers);
        if (id < 0) continue;
        appState.layers.layers[appState.layers.activeLayerIndex].name = fileStem(path);
        if (!layerStack.replacePixels(id, pixels.data())) {
            const Kdata::InstantAction action = appState.tools.lastFiredAction;
            appState.tools.lastFiredAction = Kdata::InstantAction::LAYER_DELETE;
            layerStack.handleAction(appState, adjustmentPipeline);
            appState.tools.lastFiredAction = action;
            continue;
        }
        ++added;
    }
    if (added > 0) Kui::LayerAdjustments::selectLayer(appState, appState.layers.activeLayerIndex);
    return added;
}

void MainUI::importImages() {
    const std::vector<std::string> paths = appState.editors.importCtx.paths;
    const int total = static_cast<int>(paths.size());
    if (appState.editors.importCtx.target == Kdata::ImportContext::AS_LAYER) {
        const int added = addLayersFromImages(paths);
        if (added == 0) {
            std::string help;
            for (const std::string& path : paths) {
                if (help.empty()) help = Kio::ImageReader::helpFor(path);
            }
            importDialog.reportFailure(!help.empty() ? help : total > 1 ? tr("Görseller okunamadı ya da ekran kartı belleği yetmedi.")
                                                 : tr("Görsel okunamadı ya da ekran kartı belleği yetmedi."));
            return;
        }
        importDialog.close(appState);
        if (added < total) showDocumentMessage(std::to_string(total - added) + tr(" görsel eklenemedi."), true);
        return;
    }

    const int first = addPagesFromImages(paths, appState.pages.activeIndex + 1);
    if (first < 0) {
        importDialog.reportFailure(tr("Seçilen dosyalar sayfa olarak eklenemedi."));
        return;
    }
    appState.pages.presentation = true;   // çok sayfalı belge sunumdur
    appState.pages.stripOpen = true;
    importDialog.close(appState);
    switchPage(first);
}

// Boş sayfa: sunumun slayt boyutunda (ayarlanmadıysa etkin sayfanınkinde), beyaz.
void MainUI::addBlankPage(int insertAt, bool activate) {
    Kdata::PagesData& pages = appState.pages;
    insertAt = std::clamp(insertAt, 0, pages.count());
    Kdata::PageData page;
    page.id = pages.nextPageId++;
    page.name = uniquePageName("");
    page.width = appState.project.projectWidth > 0 ? appState.project.projectWidth : DEFAULT_PAGE_WIDTH;
    page.height = appState.project.projectHeight > 0 ? appState.project.projectHeight : DEFAULT_PAGE_HEIGHT;
    if (pages.settings.slideWidth > 0 && pages.settings.slideHeight > 0) {   // Sunum ayarları › Slayt boyutu
        page.width = pages.settings.slideWidth;
        page.height = pages.settings.slideHeight;
    }
    page.modified = true;
    pages.pages.insert(pages.pages.begin() + insertAt, page);
    if (insertAt <= pages.activeIndex) ++pages.activeIndex;

    ThumbnailPixels pixels;
    const float scale = static_cast<float>(THUMBNAIL_SIDE) / static_cast<float>(std::max(page.width, page.height));
    pixels.width = std::max(1, static_cast<int>(std::lround(page.width * scale)));
    pixels.height = std::max(1, static_cast<int>(std::lround(page.height * scale)));
    pixels.rgba.assign(static_cast<std::size_t>(pixels.width) * pixels.height * 4, 255);
    setPageThumbnail(pages.pages[insertAt], std::move(pixels));
    previewsToWrite.insert(page.id);
    pages.structureModified = true;
    if (activate) switchPage(insertAt);
}

void MainUI::duplicatePage(int index) {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(index)) return;
    const Kdata::PageData source = pages.pages[index];

    auto snapshot = std::make_shared<Kui::PageSnapshot>();
    if (index == pages.activeIndex) {
        dropUnwrittenText();
        Kui::ProjectStore::capture(appState, layerStack, *snapshot);
    } else if (const auto memory = pageMemory.find(source.id); memory != pageMemory.end()) {
        *snapshot = *memory->second;
    } else {
        Kui::ProjectStore::read(Kui::ProjectStore::pageFolder(documentProject, source.id), *snapshot);
    }

    Kdata::PageData page = source;
    page.id = pages.nextPageId++;
    page.name = uniquePageName(source.name + tr(" kopya"));
    page.thumbnail = 0;
    page.modified = true;
    const int insertAt = index + 1;
    pages.pages.insert(pages.pages.begin() + insertAt, page);
    if (insertAt <= pages.activeIndex) ++pages.activeIndex;
    pageMemory[page.id] = std::move(snapshot);

    ThumbnailPixels pixels;
    if (const auto found = thumbnailPixels.find(source.id); found != thumbnailPixels.end()) pixels = found->second;
    setPageThumbnail(pages.pages[insertAt], std::move(pixels));
    previewsToWrite.insert(page.id);
    pages.structureModified = true;
    switchPage(insertAt);
}

void MainUI::removePage(int index) {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(index) || pages.count() <= 1) return;
    if (index == pages.activeIndex) {
        switchPage(index + 1 < pages.count() ? index + 1 : index - 1);
    }
    Kdata::PageData& page = pages.pages[index];
    if (page.thumbnail != 0 && page.thumbnail != documentProject.textureID) TextureUtility::deleteTexture(page.thumbnail);
    pageMemory.erase(page.id);
    thumbnailPixels.erase(page.id);
    previewsToWrite.erase(page.id);
    pages.pages.erase(pages.pages.begin() + index);
    if (index < pages.activeIndex) --pages.activeIndex;
    pages.structureModified = true;   // klasörü kayıtta silinir
}

void MainUI::movePage(int from, int to) {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(from) || !pages.valid(to) || from == to) return;
    const int activeId = pages.pages[pages.activeIndex].id;
    const Kdata::PageData moved = pages.pages[from];
    pages.pages.erase(pages.pages.begin() + from);
    pages.pages.insert(pages.pages.begin() + to, moved);
    for (int i = 0; i < pages.count(); ++i) {
        if (pages.pages[i].id == activeId) pages.activeIndex = i;
    }
    pages.structureModified = true;
}

// Sayfa şeridinin isteği (önceki karede yazıldı); karenin başında işlenir.
void MainUI::handlePageRequest() {
    Kdata::PagesData& pages = appState.pages;
    const Kdata::PageRequest request = pages.request;
    const int index = pages.requestIndex;
    const int target = pages.requestTarget;
    const std::string text = pages.requestText;
    pages.ask(Kdata::PageRequest::NONE);

    switch (request) {
        case Kdata::PageRequest::NONE: break;
        case Kdata::PageRequest::SWITCH_TO: switchPage(index); break;
        case Kdata::PageRequest::ADD_BLANK: addBlankPage(index < 0 ? pages.activeIndex + 1 : index); break;
        case Kdata::PageRequest::ADD_IMAGES: {
            const std::vector<std::string> paths = Kui::FileDialogs::openFiles(
                documentProject.imagePath, tr("Görselden sayfa ekle"), tr("Görseller"), Kui::FileDialogs::imageExtensions());
            const int first = addPagesFromImages(paths, index < 0 ? pages.activeIndex + 1 : index);
            if (first >= 0) switchPage(first);
            break;
        }
        case Kdata::PageRequest::DUPLICATE_PAGE: duplicatePage(index); break;
        case Kdata::PageRequest::REMOVE_PAGE: removePage(index); break;
        case Kdata::PageRequest::MOVE_PAGE: movePage(index, target); break;
        case Kdata::PageRequest::RENAME_PAGE:
            if (pages.valid(index) && !text.empty() && pages.pages[index].name != text) {
                pages.pages[index].name = text;
                pages.structureModified = true;
            }
            break;
    }
}

// =====================================================================
// KAYIT
// =====================================================================

bool MainUI::workspaceDirty() const {
    if (workspaceHistory.isDirty() || appState.pages.structureModified) return true;
    return std::any_of(appState.pages.pages.begin(), appState.pages.pages.end(),
                       [](const Kdata::PageData& page) { return page.modified; });
}

// Projenin bütün sayfalarını target'a yazar. everything: değişmemiş sayfalar da (Farklı kaydet; kaynak
// documentProject'in klasörüdür). Başarılıysa değişiklik işaretleri temizlenir.
bool MainUI::savePages(const Kdata::ProjectData& target, bool everything) {
    Kdata::PagesData& pages = appState.pages;
    bool success = true;
    dropUnwrittenText();

    // Etkin sayfa GPU'dan.
    Kdata::WorkspaceStateData& state = appState;
    const Kdata::ProjectData active = state.project;
    state.project.id = target.id;
    state.project.kvlcmDir = target.kvlcmDir;
    success = Kui::ProjectStore::save(state, layerStack) && success;
    state.project = active;
    captureActiveThumbnail();

    for (int i = 0; i < pages.count(); ++i) {
        if (i == pages.activeIndex) continue;
        Kdata::PageData& page = pages.pages[i];
        const std::filesystem::path folder = Kui::ProjectStore::pageFolder(target, page.id);
        Kdata::ProjectData project = pageProject(page);
        project.id = target.id;
        project.kvlcmDir = target.kvlcmDir;

        if (const auto memory = pageMemory.find(page.id); memory != pageMemory.end()) {
            success = Kui::ProjectStore::write(folder, project, *memory->second) && success;
        } else if (everything) {
            Kui::PageSnapshot snapshot;
            if (Kui::ProjectStore::read(Kui::ProjectStore::pageFolder(documentProject, page.id), snapshot)) {
                success = Kui::ProjectStore::write(folder, project, snapshot) && success;
            }
        }
    }

    for (const Kdata::PageData& page : pages.pages) {
        const bool pending = previewsToWrite.count(page.id) != 0;
        if (!pending && !everything) continue;
        const auto found = thumbnailPixels.find(page.id);
        if (found != thumbnailPixels.end()) {
            Kui::ProjectStore::savePreview(Kui::ProjectStore::pageFolder(target, page.id), found->second.rgba,
                                           found->second.width, found->second.height);
        }
    }

    success = Kui::ProjectStore::savePages(target, pages) && success;
    if (success) {
        for (Kdata::PageData& page : pages.pages) page.modified = false;
        pageMemory.clear();
        previewsToWrite.clear();
        pages.structureModified = false;
    }
    return success;
}

// =====================================================================
// BELGE SEKMELERİ
// =====================================================================

// Etkin belge sekmelerde yoksa eklenir (adı güncel tutulur).
void MainUI::rememberOpenDocument() {
    std::vector<Kdata::DocumentTab>& tabs = appState.documents.tabs;
    for (Kdata::DocumentTab& tab : tabs) {
        if (tab.projectId == documentProject.id) {
            tab.name = documentProject.name;
            return;
        }
    }
    tabs.push_back(Kdata::DocumentTab{documentProject.id, documentProject.name});
}

void MainUI::handleDocumentRequest() {
    Kdata::DocumentTabsData& documents = appState.documents;
    if (documents.transfer.pageIndex >= 0) {
        const Kdata::TransferRequest request = documents.transfer;
        documents.transfer = Kdata::TransferRequest{};
        std::string message;
        const bool ok = transferPage(request, message);
        showDocumentMessage(message, !ok);
    }

    std::vector<Kdata::DocumentTab>& tabs = documents.tabs;
    const auto find = [&tabs](int id) {
        return std::find_if(tabs.begin(), tabs.end(), [id](const Kdata::DocumentTab& tab) { return tab.projectId == id; });
    };

    if (documents.switchRequest >= 0) {
        const int id = documents.switchRequest;
        documents.switchRequest = -1;
        if (id != documentProject.id) {
            openProject(id);
            // Proje artık yoksa (silinmiş / çöpte) sekmesi kalkar.
            if (documentProject.id != id) {
                const auto tab = find(id);
                if (tab != tabs.end()) tabs.erase(tab);
            }
        }
    }

    if (documents.closeRequest >= 0) {
        const int id = documents.closeRequest;
        documents.closeRequest = -1;
        const auto tab = find(id);
        if (tab == tabs.end()) return;
        if (id != documentProject.id) {
            tabs.erase(tab);
            return;
        }
        // Etkin belge kapanıyor: komşu sekmeye geçilir (açık olan kaydedilir), son sekmeyse çalışma alanı kapanır.
        if (tabs.size() <= 1) {
            beginWorkspaceClose();
            return;
        }
        const std::size_t index = static_cast<std::size_t>(tab - tabs.begin());
        const int next = tabs[index + 1 < tabs.size() ? index + 1 : index - 1].projectId;
        tabs.erase(tab);
        openProject(next);
    }
}

void MainUI::showDocumentMessage(const std::string& text, bool error) {
    appState.documents.message = tr(text);
    appState.documents.messageError = error;
    appState.documents.messageUntil = ImGui::GetTime() + 5.0;
}

void MainUI::reportDamagedDocument() {
    documentDamaged = true;
    showDocumentMessage(tr("Belgenin bir kısmı okunamadı, eksik açıldı. Kaydederseniz önce şimdiki hâli yedeklenir."), true);
    appState.documents.messageUntil = ImGui::GetTime() + 15.0;
}

// =====================================================================
// BELGEDEN BELGEYE AKTARMA VE BAĞLANTILAR
// =====================================================================

// Sayfayı ekran dışında, geçici katman yığınıyla üretir (etkin sayfaya ve geçmişe dokunulmaz).
bool MainUI::renderStoredPage(const Kdata::ProjectData& document, const Kdata::PageData& page,
                              const Kui::PageSnapshot* snapshot, std::vector<float>& composite, int& width, int& height,
                              Kdata::CropData& crop) {
    Kdata::WorkspaceStateData scratch = appState;   // tercihler ve eklenti ayarları korunur
    scratch.resetState();
    scratch.project = projectForPage(document, page);
    if (&document == &documentProject && page.id != 0) scratch.project.textureID = page.thumbnail;

    Kui::PageSnapshot stored;
    if (snapshot == nullptr && Kui::ProjectStore::read(Kui::ProjectStore::pageFolder(document, page.id), stored)) {
        snapshot = &stored;
    }

    Kui::LayerStack stack;
    Kui::TextPipeline text;
    Kui::ShapePipeline shape;
    Kui::SmartObjects smart;
    Kui::LightingPipeline lighting;
    Kui::MaterialPipeline material;
    bool ok = false;
    {
        Kui::AdjustmentPipeline full(true);
        full.setLightingSource(&lighting);
        full.setMaterialSource(&material);
        const bool loaded = !scratch.project.imagePath.empty()
            ? full.loadSource(scratch.project.imagePath, Kui::AdjustmentPipeline::FULL_RESOLUTION)
            : full.loadSolidColor(scratch.project.projectWidth, scratch.project.projectHeight, scratch.project.bgColor,
                                  Kui::AdjustmentPipeline::FULL_RESOLUTION);
        if (loaded) {
            stack.initialize(scratch.layers, full.getDocumentWidth(), full.getDocumentHeight(), scratch.project.textureID);
            if (snapshot != nullptr) Kui::ProjectStore::restore(scratch, stack, full, *snapshot);
            text.update(scratch, stack, scratch.project.projectWidth);
            shape.update(scratch, stack, scratch.project.projectWidth);
            smart.update(scratch, stack);
            lighting.update(scratch, stack);
            material.update(scratch, stack);
            full.render(scratch.layers, stack);
            if (full.readComposite(composite)) {
                width = full.getProxyWidth();
                height = full.getProxyHeight();
                crop = scratch.crop;
                ok = true;
            }
        }
    }
    text.reset();
    lighting.reset();
    material.reset();
    stack.release();
    return ok;
}

bool MainUI::renderSourcePage(int projectId, int pageId, std::vector<unsigned char>& rgba, int& width, int& height) {
    const Kdata::ProjectData* source = leftPanel.getProjectByID(projectId);
    if (source == nullptr || source->isTrashed) return false;
    if (Kui::ProjectStore::inspect(*source) != Kui::DocumentState::OK) return false;   // eksik çizim bağlantıya yazılmaz
    Kdata::PagesData list;
    Kui::ProjectStore::loadPages(*source, list);
    const auto page = std::find_if(list.pages.begin(), list.pages.end(),
                                   [pageId](const Kdata::PageData& item) { return item.id == pageId; });
    if (page == list.pages.end()) return false;
    std::vector<float> composite;
    int compositeWidth = 0, compositeHeight = 0;
    Kdata::CropData crop;
    if (!renderStoredPage(*source, *page, nullptr, composite, compositeWidth, compositeHeight, crop)) return false;
    cropToRgba8(composite, compositeWidth, compositeHeight, crop, rgba, width, height);
    return true;
}

// Bu belgenin bir sayfası kapalı bir belgeye yazılır: yeni sayfa (görseli aktarılan çizim) ya da
// hedefin etkin sayfasına, ortalanmış piksel katmanı. Bağlantılıysa hedef açılırken kaynak yeniyse yenilenir.
bool MainUI::transferPage(const Kdata::TransferRequest& request, std::string& message) {
    Kdata::ProjectData* target = leftPanel.getProjectByID(request.targetProject);
    if (target == nullptr || target->isTrashed || target->id == documentProject.id) {
        message = tr("Hedef belge bulunamadı.");
        return false;
    }
    if (!appState.pages.valid(request.pageIndex)) {
        message = tr("Aktarılacak sayfa bulunamadı.");
        return false;
    }
    if (Kui::ProjectStore::inspect(*target) != Kui::DocumentState::OK) {
        message = tr("Hedef belge hasarlı ya da daha yeni bir sürümle kaydedilmiş; içine yazılmadı.");
        return false;
    }

    // Kaynak önce kaydedilir: bağlantı kaydedilmiş hale bağlanır.
    if (workspaceDirty()) saveWorkspaceProject();

    std::vector<float> composite;
    int compositeWidth = 0, compositeHeight = 0;
    Kdata::CropData crop;
    bool fullResolution = false;
    if (!renderPageComposite(request.pageIndex, composite, compositeWidth, compositeHeight, crop, fullResolution)) {
        message = tr("Sayfa üretilemedi.");
        return false;
    }
    std::vector<unsigned char> image;
    int imageWidth = 0, imageHeight = 0;
    cropToRgba8(composite, compositeWidth, compositeHeight, crop, image, imageWidth, imageHeight);
    composite.clear();
    composite.shrink_to_fit();

    const Kdata::PageData& sourcePage = appState.pages.pages[request.pageIndex];
    const std::string name = appState.pages.count() > 1 ? documentProject.name + " · " + sourcePage.name : documentProject.name;
    Kui::PageLink link;
    link.sourceProject = documentProject.id;
    link.sourcePage = sourcePage.id;
    link.revision = Kui::ProjectStore::pageRevision(documentProject, sourcePage.id);

    Kdata::PagesData targetPages;
    Kui::ProjectStore::loadPages(*target, targetPages);
    const std::string suffix = request.linked ? tr(" (bağlantılı).") : ".";

    if (!request.asLayer) {
        Kdata::PageData page;
        page.id = targetPages.nextPageId++;
        page.name = name;
        page.width = imageWidth;
        page.height = imageHeight;
        const std::filesystem::path folder = Kui::ProjectStore::pageFolder(*target, page.id);
        std::error_code error;
        std::filesystem::create_directories(folder, error);
        page.imagePath = Kui::FileDialogs::toUtf8(folder / TRANSFERRED_IMAGE);
        if (!TextureUtility::savePixelsPng(page.imagePath, image.data(), imageWidth, imageHeight, 4)) {
            message = tr("Görüntü hedef belgeye yazılamadı.");
            return false;
        }
        int thumbWidth = 0, thumbHeight = 0;
        Kui::ProjectStore::savePreview(folder, thumbnailOf(image, imageWidth, imageHeight, thumbWidth, thumbHeight),
                                       thumbWidth, thumbHeight);
        targetPages.pages.push_back(page);
        if (!Kui::ProjectStore::savePages(*target, targetPages)) {
            message = tr("Hedef belgenin sayfa listesi yazılamadı.");
            return false;
        }
        if (request.linked) {
            link.layerId = -1;
            Kui::ProjectStore::saveLinks(folder, {link});
        }
        message = "“" + target->name + tr("” belgesine yeni sayfa olarak aktarıldı") + suffix;
        return true;
    }

    // Katman: hedefin etkin sayfasına, belge boyutunun %80'ine sığdırılmış ve ortalanmış.
    const int pageIndex = targetPages.valid(targetPages.activeIndex) ? targetPages.activeIndex : 0;
    if (!targetPages.valid(pageIndex)) {
        message = tr("Hedef belgenin sayfası bulunamadı.");
        return false;
    }
    const Kdata::PageData& page = targetPages.pages[pageIndex];
    const Kdata::ProjectData pageData = projectForPage(*target, page);
    int documentWidth = 0, documentHeight = 0;
    documentSize(pageData.projectWidth, pageData.projectHeight, documentWidth, documentHeight);

    const std::filesystem::path folder = Kui::ProjectStore::pageFolder(*target, page.id);
    Kui::PageSnapshot snapshot;
    if (!Kui::ProjectStore::read(folder, snapshot)) {
        snapshot = Kui::PageSnapshot{};
        snapshot.layers = Kdata::WorkspaceStateData{}.layers;   // yalnızca arka plan
    }
    // Kayıttaki katmanlar belge boyutundan farklıysa (eski kayıt) onların boyutu esas alınır.
    for (const auto& [id, pixels] : snapshot.pixels) {
        documentWidth = pixels.width;
        documentHeight = pixels.height;
        break;
    }

    int nextId = 1;
    for (const Kdata::Layer& layer : snapshot.layers.layers) nextId = std::max(nextId, layer.id + 1);
    nextId = std::max(nextId, snapshot.layers.nextLayerId);
    Kdata::Layer layer;
    layer.id = nextId;
    layer.name = name;
    layer.type = Kdata::LayerType::PIXEL;
    snapshot.layers.layers.push_back(layer);
    snapshot.layers.activeLayerIndex = static_cast<int>(snapshot.layers.layers.size()) - 1;
    snapshot.layers.nextLayerId = nextId + 1;

    Kui::PageSnapshot::Pixels pixels;
    pixels.width = documentWidth;
    pixels.height = documentHeight;
    pixels.rgba.assign(static_cast<std::size_t>(documentWidth) * documentHeight * 4, 0);
    int x = 0, y = 0, width = 0, height = 0;
    fitRect(imageWidth, imageHeight, documentWidth * 0.1f, documentHeight * 0.1f, documentWidth * 0.8f, documentHeight * 0.8f,
            x, y, width, height);
    resampleInto(image.data(), imageWidth, imageHeight, pixels.rgba.data(), documentWidth, documentHeight, x, y, width, height);
    snapshot.pixels[layer.id] = std::move(pixels);

    if (!Kui::ProjectStore::write(folder, pageData, snapshot)) {
        message = tr("Katman hedef belgeye yazılamadı.");
        return false;
    }
    if (request.linked) {
        std::vector<Kui::PageLink> links = Kui::ProjectStore::loadLinks(folder);
        link.layerId = layer.id;
        links.push_back(link);
        Kui::ProjectStore::saveLinks(folder, links);
    }

    // Hedefin sayfa şeridi önizlemesi yeni haliyle.
    std::vector<float> targetComposite;
    int targetWidth = 0, targetHeight = 0;
    Kdata::CropData targetCrop;
    if (renderStoredPage(*target, page, &snapshot, targetComposite, targetWidth, targetHeight, targetCrop)) {
        std::vector<unsigned char> preview;
        int previewWidth = 0, previewHeight = 0;
        downscale(targetComposite, targetWidth, targetHeight, THUMBNAIL_SIDE, preview, previewWidth, previewHeight);
        Kui::ProjectStore::savePreview(folder, preview, previewWidth, previewHeight);
    }
    message = "“" + target->name + tr("” belgesinin ") + std::to_string(pageIndex + 1) + tr(". sayfasına katman olarak aktarıldı") + suffix;
    return true;
}

// Sayfanın bağlantılı içeriği: kaynak sayfa aktarıldığından / son yenilemeden beri kaydedildiyse yeniden
// üretilir. Katman taşındıysa yeni hali katmanın dolu bölgesine sığdırılır. Kaynak bulunamazsa son hali kalır.
// Kaynak diskten okunur (yalnızca kendi kayıtlı pikselleri), bu yüzden döngüsel bağlantı yinelenmez.
void MainUI::refreshPageLinks(Kdata::PageData& page) {
    const std::filesystem::path folder = Kui::ProjectStore::pageFolder(documentProject, page.id);
    std::vector<Kui::PageLink> links = Kui::ProjectStore::loadLinks(folder);
    if (links.empty()) return;

    Kui::PageSnapshot snapshot;
    bool snapshotRead = false, snapshotChanged = false, linksChanged = false;
    for (auto link = links.begin(); link != links.end();) {
        const Kdata::ProjectData* source = leftPanel.getProjectByID(link->sourceProject);
        const long long revision = source != nullptr && !source->isTrashed
            ? Kui::ProjectStore::pageRevision(*source, link->sourcePage) : 0;
        if (revision == 0 || revision == link->revision) {
            ++link;
            continue;
        }
        if (link->layerId >= 0) {
            if (!snapshotRead) snapshotRead = Kui::ProjectStore::read(folder, snapshot);
            if (!snapshotRead) {
                ++link;
                continue;
            }
            const int layerId = link->layerId;
            const bool exists = std::any_of(snapshot.layers.layers.begin(), snapshot.layers.layers.end(),
                                            [layerId](const Kdata::Layer& layer) { return layer.id == layerId; });
            if (!exists) {   // katman silinmiş: bağlantı da kalkar
                link = links.erase(link);
                linksChanged = true;
                continue;
            }
        }

        std::vector<unsigned char> image;
        int imageWidth = 0, imageHeight = 0;
        if (!renderSourcePage(link->sourceProject, link->sourcePage, image, imageWidth, imageHeight)) {
            ++link;
            continue;
        }
        if (link->layerId < 0) {
            if (page.imagePath.empty() || !TextureUtility::savePixelsPng(page.imagePath, image.data(), imageWidth, imageHeight, 4)) {
                ++link;
                continue;
            }
            if (page.width != imageWidth || page.height != imageHeight) {
                page.width = imageWidth;
                page.height = imageHeight;
                appState.pages.structureModified = true;
            }
        } else {
            const auto found = snapshot.pixels.find(link->layerId);
            if (found == snapshot.pixels.end()) {
                ++link;
                continue;
            }
            Kui::PageSnapshot::Pixels& pixels = found->second;
            int boxX = 0, boxY = 0, boxWidth = 0, boxHeight = 0;
            int x = 0, y = 0, width = 0, height = 0;
            if (alphaBounds(pixels.rgba, pixels.width, pixels.height, boxX, boxY, boxWidth, boxHeight)) {
                fitRect(imageWidth, imageHeight, static_cast<float>(boxX), static_cast<float>(boxY), static_cast<float>(boxWidth),
                        static_cast<float>(boxHeight), x, y, width, height);
            } else {
                fitRect(imageWidth, imageHeight, pixels.width * 0.1f, pixels.height * 0.1f, pixels.width * 0.8f,
                        pixels.height * 0.8f, x, y, width, height);
            }
            std::fill(pixels.rgba.begin(), pixels.rgba.end(), static_cast<unsigned char>(0));
            resampleInto(image.data(), imageWidth, imageHeight, pixels.rgba.data(), pixels.width, pixels.height, x, y, width, height);
            snapshotChanged = true;
        }
        std::cout << "[Baglantilar] Yenilendi: " << page.name << " <- proje " << link->sourceProject << "\n";
        link->revision = revision;
        linksChanged = true;
        ++link;
    }
    if (snapshotChanged) Kui::ProjectStore::write(folder, pageProject(page), snapshot);
    if (linksChanged) Kui::ProjectStore::saveLinks(folder, links);
}


// Şablondan yeni sunum: her şablon sayfası bir sayfa olur (zemin rengi ya da görseli + metin katmanları).
// Görsel zeminler proje klasörüne kopyalanır; sayfa önizlemeleri hemen üretilir (şerit metinleri gösterir).
int MainUI::createFromTemplate(const std::string& templateId) {
    const Kui::PresentationTemplate* source = Kui::PresentationTemplates::find(templateId);
    if (source == nullptr || source->pages.empty()) {
        std::cerr << "[Sunum] Sablon bulunamadi: " << templateId << "\n";
        return -1;
    }

    Kdata::ProjectData data(0, leftPanel.getNextUntitledName(), "");
    data.projectWidth = source->width;
    data.projectHeight = source->height;
    data.size = {source->width, source->height};
    data.keepOriginalSize = false;
    data.bgContentMode = 3;
    for (int c = 0; c < 3; ++c) data.bgColor[c] = source->pages.front().background[c];
    data.kvlcmDir = Kui::AppPaths::defaultProjectsDirectory();
    data.createdAt = static_cast<long long>(std::time(nullptr));
    data.isPresentation = true;
    data.pageCount = static_cast<int>(source->pages.size());
    data.textureID = TextureUtility::createSolidColor(data.bgColor[0], data.bgColor[1], data.bgColor[2]);
    const int projectId = leftPanel.addProjectToStack(data);
    Kdata::ProjectData* project = leftPanel.getProjectByID(projectId);
    if (project == nullptr) return -1;

    Kdata::PagesData pages;
    pages.presentation = true;
    for (std::size_t i = 0; i < source->pages.size(); ++i) {
        const Kui::TemplatePage& templatePage = source->pages[i];
        Kdata::PageData page;
        page.id = static_cast<int>(i);
        page.name = tr(templatePage.name);   // hazır şablonların örnek yazıları arayüz dilinde
        page.width = source->width;
        page.height = source->height;
        std::copy(templatePage.background, templatePage.background + 3, page.bgColor);
        const std::filesystem::path folder = Kui::ProjectStore::pageFolder(*project, page.id);
        std::error_code error;
        std::filesystem::create_directories(folder, error);
        if (!templatePage.image.empty()) {
            const std::filesystem::path target = folder / ("sablon_zemin" + Kui::FileDialogs::toUtf8(templatePage.image.extension()));
            std::filesystem::copy_file(templatePage.image, target, std::filesystem::copy_options::overwrite_existing, error);
            if (!error) page.imagePath = Kui::FileDialogs::toUtf8(target);
        }
        if (i == 0) project->imagePath = page.imagePath;

        Kui::PageSnapshot snapshot;
        snapshot.layers = Kdata::WorkspaceStateData{}.layers;   // yalnızca arka plan
        int nextId = 1;
        for (const Kui::TemplateText& text : templatePage.texts) {
            Kdata::Layer layer;
            layer.id = nextId++;
            layer.type = Kdata::LayerType::TEXT;
            layer.text.text = tr(text.text);
            layer.name = layer.text.text.substr(0, std::min<std::size_t>(layer.text.text.size(), 40));
            layer.text.x = text.x;
            layer.text.y = text.y;
            layer.text.boxWidth = text.boxWidth;
            layer.text.style = text.style;
            snapshot.layers.layers.push_back(layer);
        }
        snapshot.layers.nextLayerId = nextId;
        snapshot.layers.activeLayerIndex = static_cast<int>(snapshot.layers.layers.size()) - 1;
        Kui::ProjectStore::write(folder, projectForPage(*project, page), snapshot);

        // Şerit önizlemesi: metinler dahil.
        std::vector<float> composite;
        int compositeWidth = 0, compositeHeight = 0;
        Kdata::CropData crop;
        if (renderStoredPage(*project, page, &snapshot, composite, compositeWidth, compositeHeight, crop)) {
            std::vector<unsigned char> preview;
            int previewWidth = 0, previewHeight = 0;
            downscale(composite, compositeWidth, compositeHeight, THUMBNAIL_SIDE, preview, previewWidth, previewHeight);
            Kui::ProjectStore::savePreview(folder, preview, previewWidth, previewHeight);
        }
        pages.pages.push_back(page);
    }
    pages.nextPageId = static_cast<int>(pages.pages.size());
    pages.activeIndex = 0;
    if (!Kui::ProjectStore::savePages(*project, pages)) {
        std::cerr << "[Sunum] Sablon sayfalari yazilamadi\n";
    }
    leftPanel.saveWorkspace();
    std::cout << "[Sunum] Sablondan sunum olusturuldu: " << source->nameTr << " (" << pages.count() << " sayfa)\n";
    return projectId;
}
