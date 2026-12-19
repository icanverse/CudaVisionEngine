#ifndef KIVILCIM_UI_LAYERS_QUICKSCRIPTPANEL_H
#define KIVILCIM_UI_LAYERS_QUICKSCRIPTPANEL_H

#include "Data/WorkspaceStateData.h"
#include "Script/Analyzer.h"
#include "Script/Completion.h"
#include "TextEditor.h"
#include "imgui.h"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Betik paneli (Araçlar › Betik düzenleyici). Özellikler'in yerinde açılır;
// boyut ve konum WorkspaceLayout'tadır.
//
// - Renkli editör (ImGuiColorTextEdit): komutlar, anahtar kelimeler, metin,
//   sayı ve yorumlar ayrı renkte; komutun üstüne gelince imzası ve açıklaması.
// - Her değişiklikte Kscript::Analyzer: hatalı satırlar işaretlenir, altta
//   hata listesi (tıklayınca satıra gider).
// - Öneriler imlecin altında açılır (↑ ↓ seç, Tab / Enter ekle, Esc kapat,
//   Ctrl+Boşluk her zaman aç); çağrı içindeyken üstte imza ipucu.
// - Kullanıcı yazmadıkça betik çalışma alanını izler (ScriptGenerator):
//   düzenleme yoksa editör boş kalır.
// - Çalıştır: betik arka planda başsız motorla (Kheadless) yürür, çıktı alta yazılır.
class QuickScriptPanel {
public:
    QuickScriptPanel();
    ~QuickScriptPanel();

    void render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight);

private:
    TextEditor editor;
    Kscript::Language language = Kscript::Language::TURKISH;
    bool languageApplied = false;

    // Betik kaynağı
    std::string filePath;            // UTF-8; boşsa adsız
    bool userEdited = false;         // kullanıcı yazdı: çalışma alanı artık betiği değiştirmez
    std::string lastGenerated;
    bool dirty = false;              // dosyaya kaydedilmemiş değişiklik

    // Denetim
    Kscript::Analysis analysis;
    double analyzeAt = -1.0;         // bu zamanda yeniden denetle (yazarken gecikmeli)

    // Öneriler
    Kscript::CompletionResult completion;
    int selectedCompletion = 0;
    bool completionVisible = false;
    bool completionForced = false;
    Kscript::SignatureHelp signature;

    // Çalıştırma
    std::thread worker;
    std::atomic<bool> running{false};
    std::atomic<bool> cancelRequested{false};
    std::mutex outputMutex;
    std::vector<std::pair<bool, std::string>> output;   // (hata mı, satır)
    bool outputScrollToEnd = false;

    void applyLanguage(Kscript::Language newLanguage);
    void setText(const std::string& text, bool generated);
    void syncWithWorkspace(const Kdata::WorkspaceStateData& state, bool force);
    void analyzeNow();

    void renderToolbar(Kdata::WorkspaceStateData& state);
    void renderEditor(float height);
    void renderCompletion();
    void renderOutput(float height);

    void updateCompletion(bool force);
    void acceptCompletion();

    void newScript();
    void openScript();
    bool saveScript(bool askPath);
    void runScript();
    void appendOutput(bool error, const std::string& line);
};

#endif // KIVILCIM_UI_LAYERS_QUICKSCRIPTPANEL_H
