// MainUI: otomatik kayıt ve çökme kurtarma.
//
// Otomatik kayıt projenin kaydına dokunmaz; kaydedilmemiş değişiklik varsa ve ayarlardaki süre dolduysa
// değişen sayfaların kopyası kurtarma klasörüne yazılır (Kui::RecoveryStore). GPU'daki etkin sayfa bu
// iş parçacığında indirilir, diske yazma arka plandadır.

#include "MainUI.h"
#include "Platform/Locale.h"

#include "Persistence/ProjectStore.h"
#include "imgui.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>

using Kcore::tr;

void MainUI::resetRecoveryClock() {
    recoveryClock = ImGui::GetTime();
    recoveryRevision = workspaceHistory.getRevision();
    recoveryActivity = false;
}

void MainUI::updateRecovery() {
    const ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsAnyMouseDown() || io.InputQueueCharacters.Size > 0 || recoveryRevision != workspaceHistory.getRevision()) {
        recoveryActivity = true;
    }
    if (recoveryStore.takeFailure()) {
        showDocumentMessage(tr("Otomatik kayıt kopyası yazılamadı. Diskte yer kalmamış olabilir."), true);
    }
    if (!userPrefs.enableAutoSave || !recoveryActivity || !adjustmentPipeline.isReady()) return;

    const double interval = std::clamp(userPrefs.autoSaveIntervalMinutes, 1, 60) * 60.0;
    if (ImGui::GetTime() - recoveryClock < interval) return;
    // Sürükleme, boyama ya da gösterim ortasında takılma olmasın; bir sonraki boş anda yazılır.
    if (ImGui::IsAnyMouseDown() || presentationShow.active() || workspaceClosing || recoveryStore.isBusy()) return;
    if (!workspaceDirty() && !workspaceHistory.hasPendingChange(appState, layerStack)) return;
    writeRecoveryCopy();
}

void MainUI::writeRecoveryCopy() {
    Kdata::PagesData& pages = appState.pages;
    if (!pages.valid(pages.activeIndex) || !adjustmentPipeline.isReady()) return;

    const auto started = std::chrono::steady_clock::now();
    Kui::RecoveryStore::Copy copy;
    copy.project = documentProject;
    captureActiveThumbnail();

    const int activeId = pages.pages[pages.activeIndex].id;
    std::shared_ptr<Kui::PageSnapshot> active;
    if (workspaceHistory.isDirty() || workspaceHistory.hasPendingChange(appState, layerStack)) {
        active = std::make_shared<Kui::PageSnapshot>();
        if (!Kui::ProjectStore::capture(appState, layerStack, *active)) {
            std::cerr << "[Kurtarma] Etkin sayfanin bazi katmanlari indirilemedi\n";
        }
    }
    for (const Kdata::PageData& page : pages.pages) {
        Kui::RecoveryStore::Page entry;
        entry.id = page.id;
        entry.project = pageProject(page);
        if (page.id == activeId && active) {
            entry.content = active;
        } else if (const auto memory = pageMemory.find(page.id); memory != pageMemory.end()) {
            entry.content = memory->second;
        }
        if (previewsToWrite.count(page.id) != 0) {
            if (const auto found = thumbnailPixels.find(page.id); found != thumbnailPixels.end()) {
                entry.preview = found->second.rgba;
                entry.previewWidth = found->second.width;
                entry.previewHeight = found->second.height;
            }
        }
        if (entry.content || !entry.preview.empty()) copy.contents.push_back(std::move(entry));
    }
    copy.pages = pages;
    recoveryStore.write(std::move(copy));
    std::cout << "[Kurtarma] Etkin sayfa "
              << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count()
              << " ms'de indirildi\n";
    resetRecoveryClock();
}

// =====================================================================
// AÇILIŞTA KURTARMA
// =====================================================================

bool MainUI::offerRecovery(int projectId) {
    const auto found = std::find_if(recoveries.begin(), recoveries.end(),
                                    [projectId](const Kui::RecoveryStore::Entry& entry) { return entry.project.id == projectId; });
    if (found == recoveries.end()) return false;
    const Kdata::ProjectData* project = leftPanel.getProjectByID(projectId);
    if (project == nullptr || Kui::ProjectStore::projectFolder(*project) != Kui::ProjectStore::projectFolder(found->project)) return false;
    if (!recoveryDialog.isOpen()) recoveryDialog.open(*found);
    if (currentMode == AppMode::WORKSPACE) showStartScreen();   // soru başlangıç ekranında
    return true;
}

void MainUI::renderRecoveryDialog() {
    if (!recoveryDialog.isOpen() && !recoveryPostponed && !recoveries.empty() && startScreenSettled() &&
        currentMode == AppMode::START_SCREEN && !appState.showPreferences &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
        recoveryDialog.open(recoveries.front());
    }
    const Kui::RecoveryDialog::Choice choice = recoveryDialog.render(ImGui::GetMainViewport()->ID);
    if (choice == Kui::RecoveryDialog::Choice::NONE) return;
    if (choice == Kui::RecoveryDialog::Choice::LATER) {
        recoveryPostponed = true;
        return;
    }

    const Kui::RecoveryStore::Entry entry = recoveryDialog.entry();
    recoveries.erase(std::remove_if(recoveries.begin(), recoveries.end(),
                                    [&entry](const Kui::RecoveryStore::Entry& other) { return other.project.id == entry.project.id; }),
                     recoveries.end());
    if (choice == Kui::RecoveryDialog::Choice::DISCARD) {
        recoveryStore.discard(entry.project.id);
    } else {
        openRecovered(entry);
    }
}

void MainUI::renderFoundProjects() {
    // Kurtarma sorusu önce gelir: kurtarılan proje listeye kendisi eklenebilir.
    const bool recoveryWaiting = !recoveries.empty() && !recoveryPostponed;
    if (projectSearchPending && !recoveryWaiting && !recoveryDialog.isOpen() && startScreenSettled() &&
        currentMode == AppMode::START_SCREEN && !appState.showPreferences &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
        projectSearchPending = false;
        std::vector<Kui::FoundProject> found = Kui::ProjectFinder::scan(leftPanel.getProjectStack());
        std::erase_if(found, [](const Kui::FoundProject& entry) { return entry.dismissed; });
        if (!found.empty()) foundProjectsDialog.open(std::move(found));
    }

    if (foundProjectsDialog.render(ImGui::GetMainViewport()->ID) != Kui::FoundProjectsDialog::Choice::CONFIRM) return;
    for (const Kui::FoundProject& entry : foundProjectsDialog.chosen(false)) Kui::ProjectStore::saveLabel(entry.project, true);
    const std::vector<Kui::FoundProject> selected = foundProjectsDialog.chosen(true);
    if (!selected.empty() && leftPanel.adoptProjects(selected) > 0) {
        leftPanel.showNotice(tr("Bazı projeler eklenemedi: klasörleri taşınamadı. Dosyaları yerinde duruyor."));
    }
}

void MainUI::findUnlistedProjects() {
    std::vector<Kui::FoundProject> found = Kui::ProjectFinder::scan(leftPanel.getProjectStack());
    if (found.empty()) leftPanel.showNotice(tr("Listede olmayan proje bulunamadı."));
    else foundProjectsDialog.open(std::move(found));
}

void MainUI::openRecovered(const Kui::RecoveryStore::Entry& entry) {
    Kdata::ProjectData* project = leftPanel.getProjectByID(entry.project.id);
    int projectId = entry.project.id;
    if (project == nullptr || Kui::ProjectStore::projectFolder(*project) != Kui::ProjectStore::projectFolder(entry.project)) {
        // Kütüphanede yok (liste de hasar görmüş) ya da kimliği başka projede: yeniden eklenir.
        Kdata::ProjectData restored = entry.project;
        if (project != nullptr) restored.id = 0;
        projectId = leftPanel.addProjectToStack(restored);
        leftPanel.saveWorkspace();
    } else if (project->isTrashed) {
        project->isTrashed = false;
        project->trashedAt = 0;
    }

    openingRecovery = &entry;
    openProject(projectId);
    openingRecovery = nullptr;
    if (currentMode == AppMode::WORKSPACE && documentProject.id == projectId) {
        if (projectId != entry.project.id) recoveryStore.discard(entry.project.id);   // içerik artık bellekte, yeni kimlikle
        showDocumentMessage(tr("Kurtarılan hâl açıldı. Kaydedince projenin son kaydının yerine geçer."), false);
    }
}

void MainUI::applyRecovery(const Kui::RecoveryStore::Entry& entry) {
    Kdata::PagesData& pages = appState.pages;
    // Proje yeni kimlikle eklendiyse klasörü boştur; değişmemiş sayfaları da asıl klasöründen gelir.
    const bool moved = Kui::ProjectStore::projectFolder(documentProject) != Kui::ProjectStore::projectFolder(entry.project);
    for (Kdata::PageData& page : pages.pages) {
        const std::filesystem::path folder = Kui::ProjectStore::pageFolder(entry.stored, page.id);
        auto snapshot = std::make_shared<Kui::PageSnapshot>();
        if (Kui::ProjectStore::read(folder, *snapshot) ||
            (moved && Kui::ProjectStore::read(Kui::ProjectStore::pageFolder(entry.project, page.id), *snapshot))) {
            pageMemory[page.id] = std::move(snapshot);
            page.modified = true;
        }
        ThumbnailPixels pixels;
        pixels.rgba = Kui::ProjectStore::loadPreview(folder, pixels.width, pixels.height);
        if (!pixels.rgba.empty()) {
            setPageThumbnail(page, std::move(pixels));
            previewsToWrite.insert(page.id);
        }
    }
    pages.structureModified = true;   // kaydedilmemiş sayılır
}
