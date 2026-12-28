// =====================================================================
// MainUI — betik eklentileri (Faz 3c): betik sunucusunun arayüz tarafı
// =====================================================================
// Betikler kendi iş parçacıklarında çalışır. Belgeyi okumak için her kare bir anlık görüntü verilir;
// belgeyi değiştiren istekler (sayfa ekle / git / taşı / adlandır, dışa aktar, bildirim, dosya penceresi)
// burada, kare başında ana iş parçacığında uygulanır.

#include "MainUI.h"
#include "Platform/Locale.h"

#include "Export/ImageExporter.h"
#include "Persistence/FileDialogs.h"
#include "Plugin/ScriptHost.h"
#include "Presentation/PresentationAudio.h"
#include "Presentation/PresentationFeature.h"
#include "Render/TransitionRegistry.h"

#include <algorithm>
#include <cctype>
#include <iostream>

using Kcore::tr;

namespace {

std::string lowerText(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// "png,jpg" → {".png", ".jpg"}
std::vector<std::string> splitExtensions(const std::string& list) {
    std::vector<std::string> result;
    std::string current;
    const auto flush = [&] {
        while (!current.empty() && (current.front() == ' ' || current.front() == '.')) current.erase(current.begin());
        while (!current.empty() && current.back() == ' ') current.pop_back();
        if (!current.empty()) result.push_back("." + lowerText(current));
        current.clear();
    };
    for (const char c : list) {
        if (c == ',' || c == ';') flush();
        else current += c;
    }
    flush();
    return result;
}

bool formatFromName(const std::string& name, Kdata::ExportFormat& format) {
    const std::string value = lowerText(name);
    if (value == "png") format = Kdata::ExportFormat::PNG;
    else if (value == "jpg" || value == "jpeg") format = Kdata::ExportFormat::JPEG;
    else if (value == "bmp") format = Kdata::ExportFormat::BMP;
    else if (value == "tga") format = Kdata::ExportFormat::TGA;
    else if (value == "pdf") format = Kdata::ExportFormat::PDF;
    else if (value == "pptx") format = Kdata::ExportFormat::PPTX;
    else if (value == "odp") format = Kdata::ExportFormat::ODP;
    else if (value == "webp") format = Kdata::ExportFormat::WEBP;
    else if (value == "tif" || value == "tiff") format = Kdata::ExportFormat::TIFF;
    else return false;
    return true;
}

std::string pathKey(const std::string& pathUtf8) {
    std::error_code code;
    std::filesystem::path path = std::filesystem::absolute(Kui::FileDialogs::fromUtf8(pathUtf8), code).lexically_normal();
    path.make_preferred();
    return lowerText(Kui::FileDialogs::toUtf8(path));
}

} // namespace

Kplugin::DocumentSnapshot MainUI::scriptSnapshot() const {
    Kplugin::DocumentSnapshot snapshot;
    if (currentMode != AppMode::WORKSPACE || !adjustmentPipeline.isReady()) return snapshot;
    const Kdata::PagesData& pages = appState.pages;
    snapshot.open = true;
    snapshot.documentId = documentProject.id;
    snapshot.pages.reserve(pages.pages.size());
    for (const Kdata::PageData& page : pages.pages) snapshot.pages.emplace_back(page.id, page.name);
    if (pages.valid(pages.activeIndex)) snapshot.activePageId = pages.pages[pages.activeIndex].id;
    snapshot.showing = pages.showing;
    for (const Kdata::PageData& page : pages.pages) {
        if (!page.transition.id.empty()) snapshot.transitions.emplace(page.id, page.transition.id);
    }
    return snapshot;
}

Kplugin::ChangeResult MainUI::applyScriptChange(const Kplugin::DocumentChange& change) {
    using Kind = Kplugin::DocumentChange::Kind;
    Kplugin::ChangeResult result;
    const auto failWith = [&result](std::string message) {
        result.ok = false;
        result.error = std::move(message);
        return result;
    };

    // Belge gerektirmeyenler
    if (change.kind == Kind::NOTIFY) {
        // Görünen bir hata iletisinin (ör. "Proje kaydedilemedi") yerine geçmez.
        const Kdata::DocumentTabsData& documents = appState.documents;
        if (!documents.messageError || documents.message.empty() || ImGui::GetTime() >= documents.messageUntil) {
            showDocumentMessage(change.pluginName + ": " + change.text, false);
        }
        return result;
    }
    if (change.kind == Kind::PICK_OPEN || change.kind == Kind::PICK_SAVE) {
        // Başlıkta eklentinin adı: kullanıcı hangi eklentinin sorduğunu bilir.
        const std::string title = change.pluginName + ": " + (change.text.empty() ? std::string(tr("Dosya seç")) : change.text);
        const std::vector<std::string> extensions = splitExtensions(change.extra);
        if (change.kind == Kind::PICK_OPEN) {
            result.text = Kui::FileDialogs::openFile(documentProject.imagePath, title.c_str(), tr("Dosyalar"), extensions);
        } else {
            const std::string extension = extensions.empty() ? std::string() : extensions.front();
            result.text = Kui::FileDialogs::saveFile("", title.c_str(), extension.empty() ? tr("Dosya") : extension.c_str() + 1,
                                                     extension.c_str());
        }
        return result;
    }

    if (currentMode != AppMode::WORKSPACE || !adjustmentPipeline.isReady()) return failWith(tr("açık belge yok"));
    Kdata::PagesData& pages = appState.pages;
    const auto indexOf = [&pages](int pageId) {
        for (int i = 0; i < pages.count(); ++i) {
            if (pages.pages[i].id == pageId) return i;
        }
        return -1;
    };
    const auto validNumber = [&pages](int number) { return number >= 1 && number <= pages.count(); };
    const std::string range = "1 – " + std::to_string(pages.count());

    // Sunum araçları: arayüzdeki gibi yalnızca Sunum eklentisi kuruluyken ve sunum belgesinde.
    const bool presentationChange = change.kind == Kind::SHOW_START || change.kind == Kind::SHOW_STOP || change.kind == Kind::MUSIC ||
                                    change.kind == Kind::PAGE_SOUND || change.kind == Kind::AUTO_ADVANCE ||
                                    change.kind == Kind::SLIDE_SIZE || change.kind == Kind::TRANSITION;
    if (presentationChange) {
        if (!Kui::PresentationFeature::available()) return failWith(tr("Sunum eklentisi kurulu değil (Eklentiler › Keşfet)"));
        if (!pages.presentation) return failWith(tr("belge sunum değil; önce Dosya › Sunuma çevir"));
    }
    // Ses dosyası projeye kopyalanır (arayüzdeki "Ses ekle..." gibi); boş yol sesi kaldırır.
    const auto importSound = [&](std::string& target, float& volume) {
        std::string imported;
        if (!change.text.empty()) {
            std::string error;
            imported = Kui::PresentationAudio::importFile(documentProject, change.text, error);
            if (imported.empty()) {
                result.ok = false;
                result.error = tr("ses eklenemedi: ") + error;
                return;
            }
        }
        target = imported;
        volume = static_cast<float>(std::clamp(change.value, 0.0, 1.0));
        pages.structureModified = true;
    };

    switch (change.kind) {
        case Kind::SHOW_START:
            if (!validNumber(change.number)) return failWith(tr(std::string("sayfa ") + std::to_string(change.number) + " yok (" + range + ")"));
            if (presentationShow.active()) return failWith(tr("gösterim zaten sürüyor"));
            pages.showRequested = true;
            pages.showFromIndex = change.number - 1;
            return result;
        case Kind::SHOW_STOP:
            presentationShow.stop(appState);
            return result;
        case Kind::MUSIC:
            importSound(pages.settings.musicPath, pages.settings.musicVolume);
            return result;
        case Kind::PAGE_SOUND: {
            const int index = indexOf(change.pageId);
            if (index < 0) return failWith(tr("sayfa artık yok"));
            importSound(pages.pages[index].audioPath, pages.pages[index].audioVolume);
            return result;
        }
        case Kind::AUTO_ADVANCE:
            pages.settings.autoAdvance = static_cast<float>(change.value);
            pages.structureModified = true;
            return result;
        case Kind::SLIDE_SIZE:
            pages.settings.slideWidth = change.number;
            pages.settings.slideHeight = change.second;
            pages.structureModified = true;
            return result;
        case Kind::TRANSITION: {
            const int index = indexOf(change.pageId);
            if (index < 0) return failWith(tr("sayfa artık yok"));
            Kdata::PageTransition next;
            if (!change.text.empty()) {
                const Krender::TransitionDefinition* definition = Krender::TransitionRegistry::find(change.text);
                if (definition == nullptr) return failWith(tr("geçiş bulunamadı: '") + change.text + tr("' (ör. kivilcim.gecisler/solma)"));
                next.id = definition->id;
                next.duration = change.value > 0.0 ? static_cast<float>(change.value) : definition->duration;
                next.direction = pages.pages[index].transition.direction;
                if (!change.extra.empty()) {
                    Krender::TransitionDirection direction = Krender::TransitionDirection::LEFT;
                    if (!Krender::parseDirection(change.extra, direction)) {
                        return failWith(tr("bilinmeyen yön '") + change.extra + "' (sol, sag, yukari, asagi)");
                    }
                    next.direction = static_cast<int>(direction);
                }
            }
            if (!(pages.pages[index].transition == next)) {
                pages.pages[index].transition = next;
                pages.structureModified = true;
            }
            return result;
        }
        case Kind::ADD_PAGE: {
            // Tek sayfalı (sunum olmayan) belgede sayfa şeridi yok: sayfa eklemek sunuma çevirmeyi gerektirir.
            if (!pages.presentation) return failWith(tr("belge sunum değil; önce Dosya › Sunuma çevir"));
            if (change.text.empty()) {
                addBlankPage(pages.count(), false);
                result.pageId = pages.pages.back().id;
                return result;
            }
            if (!Kui::FileDialogs::isSupportedImage(change.text)) return failWith(tr("desteklenmeyen görsel: ") + change.text);
            const int index = addPagesFromImages({change.text}, pages.count());
            if (index < 0) return failWith(tr("görsel eklenemedi: ") + change.text);
            result.pageId = pages.pages[index].id;
            return result;
        }
        case Kind::GO_TO:
            if (!validNumber(change.number)) return failWith(tr(std::string("sayfa ") + std::to_string(change.number) + " yok (" + range + ")"));
            switchPage(change.number - 1);
            return result;
        case Kind::MOVE_PAGE: {
            const int from = indexOf(change.pageId);
            if (from < 0) return failWith(tr("sayfa artık yok"));
            if (!validNumber(change.number)) return failWith(tr("geçersiz hedef ") + std::to_string(change.number) + " (" + range + ")");
            movePage(from, change.number - 1);
            return result;
        }
        case Kind::RENAME_PAGE: {
            const int index = indexOf(change.pageId);
            if (index < 0) return failWith(tr("sayfa artık yok"));
            if (change.text.empty()) return failWith(tr("sayfa adı boş olamaz"));
            if (pages.pages[index].name != change.text) {
                pages.pages[index].name = change.text;
                pages.structureModified = true;
            }
            return result;
        }
        case Kind::EXPORT: {
            const std::filesystem::path target = Kui::FileDialogs::fromUtf8(change.text);
            std::string extension = Kui::FileDialogs::toUtf8(target.extension());
            if (!extension.empty() && extension.front() == '.') extension.erase(0, 1);
            Kdata::ExportFormat format = Kdata::ExportFormat::PDF;
            if (!formatFromName(change.extra.empty() ? extension : change.extra, format)) {
                return failWith(tr("bilinmeyen biçim '") + (change.extra.empty() ? extension : change.extra) +
                                "' (pdf, pptx, odp, png, jpg, webp, tiff, bmp, tga)");
            }
            // Betiğe izin verilen yol tam olarak yazılır: uzantı biçimle uyuşmalı. Belge biçimleri (pdf, pptx,
            // odp) tüm sayfaları, görsel biçimleri yalnızca etkin sayfayı yazar (sayfa başına dosya adları
            // izin verilen yolun dışına çıkardı).
            Kdata::ExportContext& context = appState.editors.exportCtx;
            const Kdata::ExportContext saved = context;
            context.format = format;
            context.folder = Kui::FileDialogs::toUtf8(target.parent_path());
            context.fileName = Kui::FileDialogs::toUtf8(target.stem());
            context.allPages = Kio::ImageExporter::isDocumentFormat(format);
            context.customSize = false;
            context.scale = 1.0f;
            const std::string written = Kui::ExportDialog::outputPath(appState, 0);
            std::string message;
            bool success = false;
            if (pathKey(written) != pathKey(change.text)) {
                message = tr("uzantı biçimle uyuşmuyor (") + std::string(Kio::ImageExporter::extension(format)) + " bekleniyor): " + change.text;
            } else {
                success = writeExport(message);
            }
            context = saved;
            if (!success) return failWith(message);
            std::cout << "[Eklenti] " << change.pluginName << ": " << message << "\n";
            return result;
        }
        default:
            return failWith(tr("bilinmeyen istek"));
    }
}

void MainUI::updateScripts() {
    if (!Kplugin::ScriptHost::running()) {
        // Eklentiler motor başlarken yüklenmiştir; betik sunucusu ilk karede başlar.
        Kplugin::HostCallbacks callbacks;
        callbacks.snapshot = [this] { return scriptSnapshot(); };
        callbacks.apply = [this](const Kplugin::DocumentChange& change) { return applyScriptChange(change); };
        Kplugin::ScriptHost::start(std::move(callbacks));
    }
    Kplugin::ScriptHost::update();
    for (const Kplugin::ScriptMessage& message : Kplugin::ScriptHost::takeMessages()) {
        if (message.kind == Kplugin::ScriptMessage::Kind::LOG) {
            std::cout << "[Eklenti] " << message.pluginName << ": " << message.text << "\n";
            continue;
        }
        std::cout << "[Eklenti] " << message.pluginName << " HATA: " << message.text << "\n";
        showDocumentMessage(message.pluginName + ": " + message.text, true);
    }
}
