#include "Presentation/PresentationFeature.h"

#include "Data/WorkspaceStateData.h"
#include "Plugin/FeatureRegistry.h"
#include "Plugins/PluginManagerView.h"
#include "PreferencesPanel.h"

#include <algorithm>

namespace Kui::PresentationFeature {

bool available() {
    return Kplugin::FeatureRegistry::enabled(Kplugin::Features::PRESENTATION);
}

bool hasData(const Kdata::PagesData& pages) {
    const Kdata::PresentationSettings& settings = pages.settings;
    return !settings.musicPath.empty() || settings.autoAdvance > 0.0f || settings.loopShow ||
           std::any_of(pages.pages.begin(), pages.pages.end(),
                       [](const Kdata::PageData& page) { return !page.audioPath.empty() || !page.transition.id.empty() || page.motion.kind != Kdata::PageMotionKind::NONE; });
}

void openPluginPage(Kdata::WorkspaceStateData& state) {
    PluginManagerView::instance().showPlugin(PLUGIN_ID);
    Kivilcim::UI::PreferencesPanel::requestTab(Kivilcim::UI::PreferencesPanel::PLUGINS_TAB);
    state.showPreferences = true;
}

} // namespace Kui::PresentationFeature
