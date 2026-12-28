#ifndef KIVILCIM_UI_WORKSPACEMENUS_H
#define KIVILCIM_UI_WORKSPACEMENUS_H

#include "Data/WorkspaceStateData.h"

// Çalışma alanının üst menülerinin içerikleri. Başlıkları ve açılır pencereyi WorkspaceTopPanel çizer.
// Uzun listeler alt menülere bölünür; eklenti katkıları her menünün sonunda kendi alt menüsündedir.
namespace Kui::WorkspaceMenus {

    // Çalışma alanını kapatma istendiyse true.
    bool file(Kdata::WorkspaceStateData& state);
    void edit(Kdata::WorkspaceStateData& state);
    void view(Kdata::WorkspaceStateData& state);
    void layer(Kdata::WorkspaceStateData& state);
    void filters(Kdata::WorkspaceStateData& state);
    void tools(Kdata::WorkspaceStateData& state);

} // namespace Kui::WorkspaceMenus

#endif // KIVILCIM_UI_WORKSPACEMENUS_H
