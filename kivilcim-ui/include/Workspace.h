#pragma once
#include "Data/WorkspaceStateData.h" // YENİ: Tek Gerçek Kaynak
#include <functional>

#include "Layers/QuickBaseToolbox.h"
#include "Layers/QuickContextToolbox.h"
#include "Layers/QuickInspectorToolbox.h"
#include "Layers/QuickLeftToolbox.h"
#include "Layers/WorkspaceToolboxes.h"
#include "WorkspaceTopPanel.h"
#include "Tools/IsoDepthEditor.h"

class Workspace {
public:
    Workspace();

    // YENİ: Artık sadece state pointer'ı alarak çalışıyor
    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

    void setOnCloseCallback(std::function<void()> callback) {
        onClose = callback;
    }

private:
    std::function<void()> onClose;

    // --- ARAYÜZ BİLEŞENLERİ (Alt paneller) ---
    WorkspaceTopPanel workspaceTopPanel;
    WorkspaceToolboxes additionalToolboxes;     // tuval, sağ araç paneli, katmanlar
    QuickInspectorToolbox quickInspectorToolbox;
    QuickLeftToolbox quickToolbar;
    QuickBaseToolbox baseToolbox;               // sol üst: Baz Bar
    QuickContextToolbox contextToolbox;         // Baz Bar'ın sağı: aktif araca göre bar

    // --- Araçlar ---
    Kivilcim::Tools::IsoDepthEditor isoEditor;
};
