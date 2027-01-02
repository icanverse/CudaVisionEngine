#ifndef KIVILCIM_UI_LAYERS_COMMANDSEARCH_H
#define KIVILCIM_UI_LAYERS_COMMANDSEARCH_H

#include "Data/WorkspaceStateData.h"
#include "Layers/MenuCommands.h"
#include "imgui.h"

#include <string>
#include <vector>

namespace Kui {

    // Ctrl+K: menülerdeki bütün komutları ve sol paneldeki araçları adıyla bulur. Bulunamayan istek kuşa sorulur.
    class CommandSearch {
    public:
        // top: kutunun üst kenarının ortası (ekran). Çalışma alanını kapatma seçildiyse true.
        bool render(Kdata::WorkspaceStateData& state, const ImVec2& top);

        // Sorguya uyan komutlar, en uygunu önce. Türkçe harf ve büyük harf farkı gözetilmez.
        static std::vector<Menu::Command> filter(const std::vector<Menu::Command>& all, const std::string& query);
        static std::vector<Menu::Command> collect(Kdata::WorkspaceStateData& state);
        static bool run(Kdata::WorkspaceStateData& state, const std::string& key);     // çalışma alanını kapat: true

    private:
        static constexpr const char* POPUP_ID = "CommandSearch";

        char query[128] = "";
        std::string filtered;                       // results'ın ait olduğu sorgu
        std::vector<Menu::Command> all, results;
        std::vector<std::string> recent;            // bu oturumda buradan çalıştırılanlar, sonuncu önce
        int selected = 0;
        bool scrollToSelected = false;
    };

} // namespace Kui

#endif // KIVILCIM_UI_LAYERS_COMMANDSEARCH_H
