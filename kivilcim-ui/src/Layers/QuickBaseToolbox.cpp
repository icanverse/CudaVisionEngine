#include "Layers/QuickBaseToolbox.h"
#include "Platform/Locale.h"
#include "Layers/ToolboxIconButton.h"
#include "Data/ToolRegistry.h"

using Kcore::tr;

float QuickBaseToolbox::render(Kdata::WorkspaceStateData* state, const ImVec2& position, float iconSide) {
    if (!state) return 0.0f;

    const auto& availableTools = UIRegistry::ToolRegistry::getBaseTools();

    ToolboxUI::beginBar(tr("Baz Bar"), position, iconSide);

    for (std::size_t i = 0; i < availableTools.size(); ++i) {
        const auto& tool = availableTools[i];

        // Geri al / yinele geçmişe göre etkin olur.
        const bool enabled =
            (tool.id != Kdata::InstantAction::UNDO || state->history.canUndo) &&
            (tool.id != Kdata::InstantAction::REDO || state->history.canRedo);

        ImGui::BeginDisabled(!enabled);
        if (ToolboxUI::toolButton(tool.name.c_str(), tool.icon, iconSide, false, tool.tooltip.c_str())) {
            // Anlık eylemi motorun state'ine ateşle
            state->tools.lastFiredAction = tool.id;
        }
        ImGui::EndDisabled();

        if (i + 1 < availableTools.size()) {
            // Registry ikişerli gruplar halindedir: geri al/yinele, döndür, yakınlaştır, aynala
            if (i % 2 == 1) {
                ToolboxUI::barSeparator(iconSide);
            } else {
                ToolboxUI::barNext();
            }
        }
    }

    return ToolboxUI::endBar();
}
