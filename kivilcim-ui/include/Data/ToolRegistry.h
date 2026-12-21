#pragma once

#include "Data/WorkspaceStateData.h"
#include "AssetsManager/IconManager.h"
#include <vector>
#include <string>

namespace UIRegistry {

    // Sol araç paneli (tuval araçları)
    struct ToolUI_Info {
        Kdata::CanvasTool id;
        std::string name;
        std::string tooltip;
        Icon icon;
        std::string info;
    };

    // Sağ araç paneli (ayar araçları): Krender::AdjustmentRegistry'deki her ayar (yerleşik + eklenti).
    struct AdjustmentUI_Info {
        std::string id;          // ayar kimliği
        std::string name;        // ImGui kimliği
        std::string tooltip;     // görünen ad
        Icon icon;
        std::string info;        // açıklama
        bool fromPlugin = false; // yerleşik değil (eklentiden)
        std::string iconFile;    // eklenti ikonu (UTF-8 mutlak yol); boşsa icon kullanılır
    };

    // Baz Bar ve katman paneli (anlık eylemler)
    struct InstantActionUI_Info {
        Kdata::InstantAction id;
        std::string name;
        std::string tooltip;
        Icon icon;
        std::string info;
    };

    // Şekil Bar
    struct ShapeUI_Info {
        Kdata::ShapeType id;
        std::string name;
        std::string tooltip;
        Icon icon;
    };

    // Seçim Bar
    struct SelectionModeUI_Info {
        Kdata::SelectionMode id;
        std::string name;
        std::string tooltip;
        Icon icon;
    };

    class ToolRegistry {
    public:
        static const std::vector<ToolUI_Info>& getCanvasTools();
        static const std::vector<AdjustmentUI_Info>& getAdjustmentTools();
        static const std::vector<InstantActionUI_Info>& getBaseTools();
        static const std::vector<ShapeUI_Info>& getShapeTools();
        static const std::vector<SelectionModeUI_Info>& getSelectionModes();

        // Kayıtlı değilse nullptr döner.
        static const ToolUI_Info* findCanvasTool(Kdata::CanvasTool id);
        static const AdjustmentUI_Info* findAdjustmentTool(const std::string& id);
    };

}
