#pragma once
#include "Data/WorkspaceStateData.h" // YENİ: Tek Gerçek Kaynak
#include <functional>

#include "imgui.h"

#include "Assistant/AssistantPanel.h"
#include "Layers/ModelDownloadCard.h"

#include "Layers/QuickBaseToolbox.h"
#include "Layers/QuickContextToolbox.h"
#include "Layers/QuickInspectorToolbox.h"
#include "Layers/QuickLeftToolbox.h"
#include "Layers/QuickScriptPanel.h"
#include "Layers/WorkspaceToolboxes.h"
#include "WorkspaceTopPanel.h"

class Workspace {
public:
    Workspace();

    // YENİ: Artık sadece state pointer'ı alarak çalışıyor
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    void setOnCloseCallback(std::function<void()> callback) {
        onClose = callback;
    }

    // Çalışma alanının işletim sistemi penceresinin viewport kimliği (henüz çizilmediyse 0).
    ImGuiID getViewportId() const { return viewportId; }

private:
    std::function<void()> onClose;
    ImGuiID viewportId = 0;
    int sizeSyncFrames = 0;
    int lastPlatformWidth = 0;    // önceki karede GLFW penceresinin boyutu (dışarıdan boyutlanmayı yakalar)
    int lastPlatformHeight = 0;   // gösterime giriş / çıkışta pencere boyutu GLFW'den eşitlenir

    // --- ARAYÜZ BİLEŞENLERİ (Alt paneller) ---
    WorkspaceTopPanel workspaceTopPanel;
    WorkspaceToolboxes additionalToolboxes;     // tuval, sağ araç paneli, katmanlar
    QuickInspectorToolbox quickInspectorToolbox;
    QuickScriptPanel scriptPanel;          // Araçlar › Betik düzenleyici (Özellikler'in yerinde)
    QuickLeftToolbox quickToolbar;
    QuickBaseToolbox baseToolbox;               // sol üst: Baz Bar
    QuickContextToolbox contextToolbox;         // Baz Bar'ın sağı: aktif araca göre bar
    Kui::ModelDownloadCard modelDownloadCard;   // tuvalin sol altı: model indirme
    Kui::AssistantPanel assistantPanel;         // tuvalin sağ altı: kuş yardımcı
};
