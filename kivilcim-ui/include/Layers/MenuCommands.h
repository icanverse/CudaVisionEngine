#ifndef KIVILCIM_UI_LAYERS_MENUCOMMANDS_H
#define KIVILCIM_UI_LAYERS_MENUCOMMANDS_H

#include <functional>
#include <string>
#include <vector>

// Menü öğeleri ImGui yerine bunlarla yazılır: aynı kod menüyü çizer, komut araması için listeler ve listeden seçileni
// çalıştırır. Menüye eklenen öğe aramada kendiliğinden çıkar.
namespace Kui::Menu {

    struct Command {
        std::string key;            // yol + etiket; listeler arasında değişmez
        std::string label;
        std::string path;           // "Katman › Yeni"
        std::string shortcut;
        std::string info;           // ipucu metni
        bool enabled = true;
        bool selected = false;
    };

    bool begin(const char* label, bool enabled = true);     // alt menü; true dönerse end() çağrılır
    void end();
    bool item(const char* label, const char* shortcut = nullptr, bool selected = false, bool enabled = true);
    bool item(const char* label, const char* shortcut, bool* selected, bool enabled = true);
    void tooltip(const char* format, ...);                  // son öğenin ya da son kapanan alt menünün ipucu
    void separator();

    [[nodiscard]] bool drawing();                           // kaydırıcı, yazı gibi öğeler yalnızca çizerken

    // items'ın bütün öğelerini çizmeden listeler. root: üst menünün adı.
    std::vector<Command> collect(const char* root, const std::function<void()>& items);
    // Anahtarı verilen öğeye tıklanmış gibi çalıştırır.
    void run(const char* root, const std::string& key, const std::function<void()>& items);

} // namespace Kui::Menu

#endif // KIVILCIM_UI_LAYERS_MENUCOMMANDS_H
