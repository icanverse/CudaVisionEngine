#include "Layers/QuickScriptPanel.h"
#include "Platform/Locale.h"

#include "Headless/ScriptRunner.h"
#include "Layers/ToolboxIconButton.h"
#include "Layers/WorkspaceLayout.h"
#include "Persistence/FileDialogs.h"
#include "Processing/ScriptGenerator.h"
#include "Script/CommandRegistry.h"
#include "Script/Lexer.h"
#include "Theme/SircaTheme.h"

#include <algorithm>
#include <cfloat>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>

using Kcore::tr;

namespace {

using Kscript::Language;
using Kui::SircaTheme;

constexpr float HEADER_ICON = 18.0f;
constexpr float OUTPUT_HEIGHT = 120.0f;
constexpr float ANALYZE_DELAY = 0.25;       // yazarken denetim gecikmesi (sn)
constexpr int TAB_SIZE = 4;
constexpr int MAX_VISIBLE_COMPLETIONS = 8;
constexpr const char* FILTER_NAME = "Kıvılcım betiği";

int utf8Length(unsigned char c) {
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

// Editör sütunu (sekme genişletilmiş, UTF-8 karakter) ↔ satır içi bayt.
int columnToByte(const std::string& line, int column) {
    int current = 0;
    std::size_t i = 0;
    while (i < line.size() && current < column) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        current = c == '\t' ? (current / TAB_SIZE + 1) * TAB_SIZE : current + 1;
        i += utf8Length(c);
    }
    return static_cast<int>(std::min(i, line.size()));
}

int byteToColumn(const std::string& line, int byte) {
    int column = 0;
    std::size_t i = 0;
    while (i < line.size() && static_cast<int>(i) < byte) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        column = c == '\t' ? (column / TAB_SIZE + 1) * TAB_SIZE : column + 1;
        i += utf8Length(c);
    }
    return column;
}

// ---------------------------------------------------------------- renklendirme
bool tokenize(const char* begin, const char* end, const char*& outBegin, const char*& outEnd,
              TextEditor::PaletteIndex& color) {
    if (begin >= end) return false;
    const unsigned char c = static_cast<unsigned char>(*begin);
    const char* p = begin;

    if (c == '"') {
        ++p;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) ++p;
            ++p;
        }
        if (p < end) ++p;
        color = TextEditor::PaletteIndex::String;
    } else if ((c >= '0' && c <= '9') || (c == '.' && p + 1 < end && p[1] >= '0' && p[1] <= '9')) {
        ++p;
        while (p < end && ((*p >= '0' && *p <= '9') || *p == '.')) ++p;
        color = TextEditor::PaletteIndex::Number;
    } else if (Kscript::Lexer::isIdentifierStart(c)) {
        ++p;
        while (p < end && Kscript::Lexer::isIdentifierPart(static_cast<unsigned char>(*p))) ++p;
        color = TextEditor::PaletteIndex::Identifier;   // anahtar kelime / komut editör tarafından ayrılır
    } else if (c == '=' || c == '.' || c == ',' || c == ':' || c == '(' || c == ')' || c == '{' || c == '}' ||
               c == ';' || c == '-' || c == '+' || c == '*' || c == '/' || c == '%' || c == '<' || c == '>' || c == '!') {
        ++p;
        color = TextEditor::PaletteIndex::Punctuation;
    } else {
        return false;
    }
    outBegin = begin;
    outEnd = p;
    return true;
}

TextEditor::LanguageDefinition makeLanguage(Language language) {
    TextEditor::LanguageDefinition definition;
    definition.mName = "Kivilcim";
    // Anahtar kelimeler: döngü, işlem, koşul, olay, mantık, doğruluk ve tür adları (resim, metin, fiziksel, ışık, maske …)
    definition.mKeywords = {Kscript::Keywords::LOOP_TURKISH, Kscript::Keywords::LOOP_ENGLISH,
                            Kscript::Keywords::PROCEDURE_TURKISH, Kscript::Keywords::PROCEDURE_ENGLISH,
                            Kscript::Keywords::IF_TURKISH, Kscript::Keywords::IF_ENGLISH, "eğer",
                            Kscript::Keywords::ELSE_TURKISH, Kscript::Keywords::ELSE_ENGLISH, "değilse",
                            Kscript::Keywords::EVENT_TURKISH, Kscript::Keywords::EVENT_ENGLISH,
                            "ve", "and", "veya", "or", "degil", "değil", "not",
                            "dogru", "doğru", "true", "yanlis", "yanlış", "false"};
    // Olay adları: üstüne gelince açıklama
    for (const Kscript::EventInfo& event : Kscript::events()) {
        for (const char* name : {event.turkish, event.english}) {
            definition.mIdentifiers[name].mDeclaration = std::string(Kscript::Keywords::EVENT_TURKISH) + " " + event.name(language) +
                                                         (event.parameterCount > 0 ? "(…)" : "()") + "\n" +
                                                         (language == Language::ENGLISH ? event.docEnglish : event.docTurkish);
        }
    }
    for (const Kscript::TypeKeyword& keyword : Kscript::TYPE_KEYWORDS) {
        definition.mKeywords.insert(keyword.turkish);
        definition.mKeywords.insert(keyword.english);
    }
    // Üstüne gelince imza ve açıklama. Aynı ad birden çok türde olabilir (renk: metin / ışık): hepsi gösterilir.
    for (const Kscript::Command& command : Kscript::CommandRegistry::all()) {
        std::string entry = command.signature(language);
        if (command.kind == Kscript::CommandKind::METHOD) entry = std::string(Kscript::typeName(command.target)) + "." + entry;
        entry += "\n" + std::string(command.doc(language));
        for (const char* name : {command.turkish, command.english}) {
            TextEditor::Identifier& identifier = definition.mIdentifiers[name];
            if (identifier.mDeclaration.find(entry) != std::string::npos) continue;
            identifier.mDeclaration += (identifier.mDeclaration.empty() ? "" : "\n\n") + entry;
        }
    }
    definition.mTokenize = tokenize;
    definition.mSingleLineComment = "#";
    // Çok satırlı yorum ve önişlemci yok: hiç geçmeyecek işaretler verilir (boş dize her yerde eşleşirdi).
    definition.mCommentStart = "\x7f\x7f";
    definition.mCommentEnd = "\x7f\x7e";
    definition.mMultiLineString = std::string(Kscript::Lexer::BLOCK_QUOTE);
    definition.mPreprocChar = '\x01';
    definition.mAutoIndentation = true;
    definition.mCaseSensitive = true;
    return definition;
}

// Sırça temasından editör renkleri
TextEditor::Palette makePalette() {
    const Kui::ThemePalette& palette = SircaTheme::palette();
    const bool light = SircaTheme::mode() == Kdata::UITheme::LIGHT;
    TextEditor::Palette colors{};
    const auto set = [&colors](TextEditor::PaletteIndex index, ImU32 value) { colors[static_cast<unsigned>(index)] = value; };
    using P = TextEditor::PaletteIndex;

    set(P::Default, SircaTheme::u32(palette.text));
    set(P::Identifier, SircaTheme::u32(palette.text));
    set(P::Keyword, SircaTheme::u32(palette.accent));
    set(P::KnownIdentifier, light ? IM_COL32(20, 110, 170, 255) : IM_COL32(110, 198, 236, 255));     // komutlar
    set(P::Number, light ? IM_COL32(130, 70, 200, 255) : IM_COL32(190, 160, 255, 255));
    set(P::String, light ? IM_COL32(40, 130, 60, 255) : IM_COL32(152, 212, 140, 255));
    set(P::CharLiteral, light ? IM_COL32(40, 130, 60, 255) : IM_COL32(152, 212, 140, 255));
    set(P::Punctuation, SircaTheme::u32(palette.textMuted));
    set(P::Preprocessor, SircaTheme::u32(palette.textMuted));
    set(P::PreprocIdentifier, SircaTheme::u32(palette.textMuted));
    set(P::Comment, SircaTheme::u32(palette.textFaint));
    set(P::MultiLineComment, colors[static_cast<unsigned>(P::String)]);   // üç tırnaklı metin
    set(P::Background, IM_COL32(0, 0, 0, 0));
    set(P::Cursor, SircaTheme::u32(palette.accent));
    set(P::Selection, SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.30f)));
    set(P::ErrorMarker, SircaTheme::u32(SircaTheme::withAlpha(palette.danger, 0.28f)));
    set(P::Breakpoint, SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.4f)));
    set(P::LineNumber, SircaTheme::u32(palette.textFaint));
    set(P::CurrentLineFill, light ? IM_COL32(0, 0, 0, 10) : IM_COL32(255, 255, 255, 10));
    set(P::CurrentLineFillInactive, light ? IM_COL32(0, 0, 0, 5) : IM_COL32(255, 255, 255, 5));
    set(P::CurrentLineEdge, SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.18f)));
    return colors;
}

std::string readFile(const std::string& pathUtf8) {
    std::ifstream file(Kui::FileDialogs::fromUtf8(pathUtf8), std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
}

} // namespace

QuickScriptPanel::QuickScriptPanel() {
    editor.SetTabSize(TAB_SIZE);
    editor.SetShowWhitespaces(false);
    applyLanguage(Language::TURKISH);
}

QuickScriptPanel::~QuickScriptPanel() {
    cancelRequested = true;
    if (worker.joinable()) worker.join();
}

void QuickScriptPanel::applyLanguage(Language newLanguage) {
    language = newLanguage;
    editor.SetLanguageDefinition(makeLanguage(language));
    languageApplied = true;
}

void QuickScriptPanel::setText(const std::string& text, bool generated) {
    editor.SetText(text);
    if (generated) lastGenerated = editor.GetText();
    userEdited = !generated;
    completionVisible = false;
    analyzeNow();
}

void QuickScriptPanel::syncWithWorkspace(const Kdata::WorkspaceStateData& state, bool force) {
    if (userEdited && !force) return;
    std::string generated;
    try {
        generated = Kui::ScriptGenerator::fromWorkspace(state, language);
    } catch (const std::exception& exception) {
        // Üretim hatası paneli (ve uygulamayı) düşürmez; bir kez bildirilir.
        if (lastGenerated != "#!") appendOutput(true, std::string(tr("Betik üretilemedi: ")) + exception.what());
        lastGenerated = "#!";
        return;
    }
    if (!force && generated == lastGenerated) return;
    setText(generated, true);
    if (force) dirty = !filePath.empty();
}

void QuickScriptPanel::analyzeNow() {
    analysis = Kscript::Analyzer::analyze(editor.GetText(), language);
    TextEditor::ErrorMarkers markers;
    for (const Kscript::Diagnostic& diagnostic : analysis.diagnostics) {
        std::string& marker = markers[diagnostic.range.line + 1];   // editör satırları 1 tabanlı
        if (!marker.empty()) marker += "\n";
        marker += tr(diagnostic.message);
    }
    editor.SetErrorMarkers(markers);
    analyzeAt = -1.0;
}

void QuickScriptPanel::appendOutput(bool error, const std::string& line) {
    std::lock_guard<std::mutex> lock(outputMutex);
    output.emplace_back(error, line);
    if (output.size() > 2000) output.erase(output.begin(), output.begin() + 500);
    outputScrollToEnd = true;
}

// ---------------------------------------------------------------- dosya
void QuickScriptPanel::newScript() {
    filePath.clear();
    setText("", false);
    dirty = false;
}

void QuickScriptPanel::openScript() {
    const std::string path = Kui::FileDialogs::openFile(filePath, tr("Betik aç"), tr(FILTER_NAME), Kscript::FILE_EXTENSION);
    if (path.empty()) return;
    filePath = path;
    setText(readFile(path), false);
    dirty = false;
    appendOutput(false, tr("Açıldı: ") + path);
}

bool QuickScriptPanel::saveScript(bool askPath) {
    std::string path = filePath;
    if (askPath || path.empty()) {
        path = Kui::FileDialogs::saveFile(filePath.empty() ? std::string("betik") + Kscript::FILE_EXTENSION : filePath,
                                          tr("Betiği kaydet"), tr(FILTER_NAME), Kscript::FILE_EXTENSION);
        if (path.empty()) return false;
    }
    std::ofstream file(Kui::FileDialogs::fromUtf8(path), std::ios::binary | std::ios::trunc);
    const std::string text = editor.GetText();
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!file) {
        appendOutput(true, tr("Kaydedilemedi: ") + path);
        return false;
    }
    filePath = path;
    dirty = false;
    userEdited = true;   // kaydedilen betik artık çalışma alanını izlemez
    appendOutput(false, tr("Kaydedildi: ") + path);
    return true;
}

void QuickScriptPanel::runScript() {
    if (running) {
        cancelRequested = true;
        return;
    }
    analyzeNow();
    if (analysis.hasErrors()) {
        appendOutput(true, tr("Betikte hata var; önce düzeltin."));
        return;
    }
    if (worker.joinable()) worker.join();

    {
        std::lock_guard<std::mutex> lock(outputMutex);
        output.clear();
    }
    const std::string source = editor.GetText();
    const std::string name = filePath.empty() ? std::string(tr("adsız")) : Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(filePath).filename());
    const std::string directory = filePath.empty() ? std::string() : Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(filePath).parent_path());
    const Language runLanguage = language;
    running = true;
    cancelRequested = false;
    appendOutput(false, tr("Çalışıyor…"));

    worker = std::thread([this, source, name, directory, runLanguage]() {
        Kheadless::ScriptRunner::Options options;
        options.language = runLanguage;
        options.log = [this](const std::string& line) {
            const bool error = line.find(": hata: ") != std::string::npos;
            appendOutput(error, error ? tr(line) : line);
        };
        options.cancelled = [this]() { return cancelRequested.load(); };
        options.baseDirectory = directory;   // göreli yollar betiğin yanında aranır (kaydedilmemiş betikte çalışma klasörü)
        Kheadless::ScriptRunner::runSource(source, name, options);
        running = false;
    });
}

// ---------------------------------------------------------------- öneriler
void QuickScriptPanel::updateCompletion(bool force) {
    const TextEditor::Coordinates cursor = editor.GetCursorPosition();
    const std::string lineText = editor.GetCurrentLineText();
    const int byte = columnToByte(lineText, cursor.mColumn);
    const std::string text = editor.GetText();

    completion = Kscript::Completion::complete(text, cursor.mLine, byte, language, force);
    completionVisible = !completion.items.empty();
    completionForced = force;
    selectedCompletion = 0;
    signature = Kscript::Completion::signature(text, cursor.mLine, byte, language);
}

void QuickScriptPanel::acceptCompletion() {
    if (!completionVisible || completion.items.empty()) return;
    const Kscript::CompletionItem& item = completion.items[std::clamp(selectedCompletion, 0, static_cast<int>(completion.items.size()) - 1)];

    const TextEditor::Coordinates cursor = editor.GetCursorPosition();
    const std::string lineText = editor.GetCurrentLineText();
    const int startColumn = byteToColumn(lineText, completion.replaceStart);

    // Kalıp çok satırlıysa alt satırlar mevcut girintiyle başlar.
    std::string insert = item.insertText;
    std::string indent;
    for (char c : lineText) {
        if (c != ' ' && c != '\t') break;
        indent += c;
    }
    if (!indent.empty()) {
        std::string indented;
        for (char c : insert) {
            indented += c;
            if (c == '\n') indented += indent;
        }
        insert = indented;
    }

    editor.SetSelection(TextEditor::Coordinates(cursor.mLine, startColumn), cursor);
    editor.ReplaceSelection(insert);
    if (item.cursorOffset < 0) {
        int offset = -item.cursorOffset;
        // Kalıpta son satırın girintisi de geri alınır (imleç gövdenin içine).
        if (item.kind == Kscript::CompletionItem::Kind::SNIPPET) offset += static_cast<int>(indent.size());
        editor.MoveLeft(offset);
    }
    completionVisible = false;
    userEdited = true;
    dirty = true;
    analyzeAt = ImGui::GetTime() + ANALYZE_DELAY;
    signature = Kscript::Completion::signature(editor.GetText(), editor.GetCursorPosition().mLine,
                                               columnToByte(editor.GetCurrentLineText(), editor.GetCursorPosition().mColumn),
                                               language);
}

// ---------------------------------------------------------------- çizim
void QuickScriptPanel::render(Kdata::WorkspaceStateData* state, float displayWidth, float displayHeight) {
    if (state == nullptr) return;

    const Language wanted = state->editors.script.language == 1 ? Language::ENGLISH : Language::TURKISH;
    if (!languageApplied || wanted != language) {
        applyLanguage(wanted);
        lastGenerated.clear();   // üretilen betik yeni dilde yeniden yazılsın
        analyzeNow();
    }
    editor.SetPalette(makePalette());

    if (state->editors.script.generateRequested) {
        state->editors.script.generateRequested = false;
        if (!userEdited) syncWithWorkspace(*state, true);
    } else {
        syncWithWorkspace(*state, false);   // kullanıcı yazmadıkça çalışma alanını izler
    }

    const float width = WorkspaceLayout::columnWidth(*state);
    const float height = WorkspaceLayout::scriptPanelHeight(*state, displayHeight);
    ImGui::SetCursorPos(ImVec2(displayWidth - width - ToolboxUI::PANEL_MARGIN, WorkspaceLayout::scriptPanelTop()));
    ToolboxUI::pushDockedPanelStyle();
    ImGui::BeginChild("ScriptPanel", ImVec2(width, height), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    renderToolbar(*state);

    const float statusHeight = ImGui::GetTextLineHeightWithSpacing() + 4.0f;
    const float editorHeight = std::max(120.0f, ImGui::GetContentRegionAvail().y - OUTPUT_HEIGHT - statusHeight - 10.0f);
    renderEditor(editorHeight);

    // Durum satırı
    {
        const Kui::ThemePalette& palette = SircaTheme::palette();
        const TextEditor::Coordinates cursor = editor.GetCursorPosition();
        int errors = 0, warnings = 0;
        for (const Kscript::Diagnostic& diagnostic : analysis.diagnostics) {
            (diagnostic.severity == Kscript::Severity::FAILURE ? errors : warnings)++;
        }
        SircaTheme::pushFont(Kui::FontRole::SMALL);
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::Text(tr("Satır %d, Sütun %d"), cursor.mLine + 1, cursor.mColumn + 1);
        ImGui::SameLine(0.0f, 14.0f);
        ImGui::PopStyleColor();
        if (errors > 0) ImGui::TextColored(palette.danger, tr("%d hata"), errors);
        else ImGui::TextColored(palette.textFaint, tr("hata yok"));
        if (warnings > 0) {
            ImGui::SameLine(0.0f, 8.0f);
            ImGui::TextColored(palette.accent, tr("%d uyarı"), warnings);
        }
        ImGui::SameLine(0.0f, 14.0f);
        ImGui::TextColored(palette.textFaint, tr("%s  ·  Ctrl+Boşluk: öneriler"), language == Language::ENGLISH ? "English" : tr("Türkçe"));
        SircaTheme::popFont();
    }

    renderOutput(ImGui::GetContentRegionAvail().y);

    ImGui::EndChild();
    ToolboxUI::popDockedPanelStyle();

    if (analyzeAt >= 0.0 && ImGui::GetTime() >= analyzeAt) analyzeNow();
}

void QuickScriptPanel::renderToolbar(Kdata::WorkspaceStateData& state) {
    const Kui::ThemePalette& palette = SircaTheme::palette();

    SircaTheme::pushFont(Kui::FontRole::SMALL);
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textMuted);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(tr("BETİK"));
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, 10.0f);
    const std::string name = filePath.empty() ? std::string(tr("adsız")) + Kscript::FILE_EXTENSION
                                              : Kui::FileDialogs::toUtf8(Kui::FileDialogs::fromUtf8(filePath).filename());
    ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
    ImGui::AlignTextToFramePadding();
    ImGui::Text("%s%s%s", name.c_str(), dirty ? "  •" : "", userEdited ? "" : tr("  (çalışma alanını izliyor)"));
    ImGui::PopStyleColor();
    SircaTheme::popFont();

    // Sağa yaslı düğmeler
    struct Action {
        const char* id;
        Icon icon;
        const char* tooltip;
    };
    const Action actions[] = {
        {"##ScriptRefresh", Icon::Refresh, tr("Çalışma alanından yeniden üret (yazdıklarınız gider)")},
        {"##ScriptNew", Icon::New_File, tr("Boş betik")},
        {"##ScriptOpen", Icon::Open, tr("Betik aç")},
        {"##ScriptSave", Icon::Save, tr("Kaydet")},
        {"##ScriptSaveAs", Icon::Oversave, tr("Farklı kaydet")},
        {"##ScriptRun", running ? Icon::Stop : Icon::Play, running ? tr("Durdur") : tr("Çalıştır (klasördeki resimlere uygular)")},
        {"##ScriptClose", Icon::Window_Close, tr("Paneli kapat")},
    };
    const float buttonSide = HEADER_ICON + 10.0f;
    const float spacing = 2.0f;
    const float totalWidth = buttonSide * 7.0f + spacing * 6.0f;
    ImGui::SameLine(ImGui::GetContentRegionMax().x - totalWidth);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f, 5.0f));
    for (int i = 0; i < 7; ++i) {
        if (i > 0) ImGui::SameLine(0.0f, spacing);
        const bool highlight = i == 5 && running;
        if (!ToolboxUI::toolButton(actions[i].id, actions[i].icon, HEADER_ICON, highlight, actions[i].tooltip)) continue;
        switch (i) {
            case 0: syncWithWorkspace(state, true); appendOutput(false, tr("Çalışma alanından yeniden üretildi.")); break;
            case 1: newScript(); break;
            case 2: openScript(); break;
            case 3: saveScript(false); break;
            case 4: saveScript(true); break;
            case 5: runScript(); break;
            case 6: state.editors.script.open = false; break;
            default: break;
        }
    }
    ImGui::PopStyleVar();
    ImGui::Dummy(ImVec2(0.0f, 2.0f));
}

void QuickScriptPanel::renderEditor(float height) {
    const Kui::ThemePalette& palette = SircaTheme::palette();
    const ImGuiIO& io = ImGui::GetIO();

    // Öneri listesi açıkken gezinme tuşları editöre gitmez.
    bool consumeKeys = false;
    if (completionVisible && ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows)) {
        const int count = static_cast<int>(completion.items.size());
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) { selectedCompletion = (selectedCompletion + 1) % count; consumeKeys = true; }
        else if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) { selectedCompletion = (selectedCompletion + count - 1) % count; consumeKeys = true; }
        else if (ImGui::IsKeyPressed(ImGuiKey_Tab, false) || ImGui::IsKeyPressed(ImGuiKey_Enter, false) ||
                 ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) { acceptCompletion(); consumeKeys = true; }
        else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) { completionVisible = false; consumeKeys = true; }
    }
    const bool forceCompletion = io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Space, false) &&
                                 ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows);
    if (forceCompletion) consumeKeys = true;

    // Öneri penceresinin üstündeki tıklama editörün imlecini taşımasın.
    const bool overPopup = completionVisible && ImGui::IsMouseHoveringRect(
        ImVec2(editor.GetCursorScreenPosition().x - 4.0f, editor.GetCursorScreenPosition().y + editor.GetLineHeight()),
        ImVec2(editor.GetCursorScreenPosition().x + 380.0f,
               editor.GetCursorScreenPosition().y + editor.GetLineHeight() * (MAX_VISIBLE_COMPLETIONS + 3)));

    editor.SetHandleKeyboardInputs(!consumeKeys);
    editor.SetHandleMouseInputs(!overPopup);

    ImGui::PushStyleColor(ImGuiCol_ChildBg, SircaTheme::withAlpha(palette.frameBg, 0.55f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    Kui::SircaTheme::pushFont(Kui::FontRole::BODY);
    const TextEditor::Coordinates before = editor.GetCursorPosition();
    editor.Render("##ScriptEditor", ImVec2(-FLT_MIN, height), false);
    Kui::SircaTheme::popFont();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();

    editor.SetHandleKeyboardInputs(true);
    editor.SetHandleMouseInputs(true);

    if (editor.IsTextChanged()) {
        if (editor.GetText() != lastGenerated) {
            userEdited = true;
            dirty = true;
        }
        analyzeAt = ImGui::GetTime() + ANALYZE_DELAY;
        updateCompletion(false);
    } else if (forceCompletion) {
        updateCompletion(true);
    } else if (editor.IsCursorPositionChanged() && !(before == editor.GetCursorPosition())) {
        // İmleç başka yere gitti: liste kapanır, imza ipucu güncellenir.
        if (!consumeKeys) completionVisible = false;
        const TextEditor::Coordinates cursor = editor.GetCursorPosition();
        signature = Kscript::Completion::signature(editor.GetText(), cursor.mLine,
                                                   columnToByte(editor.GetCurrentLineText(), cursor.mColumn), language);
    }

    renderCompletion();
}

void QuickScriptPanel::renderCompletion() {
    const Kui::ThemePalette& palette = SircaTheme::palette();
    ImDrawList* drawList = ImGui::GetForegroundDrawList(ImGui::GetWindowViewport());
    const ImVec2 caret = editor.GetCursorScreenPosition();
    const float lineHeight = editor.GetLineHeight();
    if (lineHeight <= 0.0f) return;

    // İmza ipucu: imlecin üstünde
    if (signature.active) {
        ImFont* font = ImGui::GetFont();
        const float size = ImGui::GetFontSize();
        std::vector<std::pair<std::string, bool>> parts;
        parts.emplace_back(signature.commandName + "(", false);
        for (std::size_t i = 0; i < signature.parameters.size(); ++i) {
            parts.emplace_back(signature.parameters[i], static_cast<int>(i) == signature.activeParameter);
            if (i + 1 < signature.parameters.size()) parts.emplace_back(", ", false);
        }
        parts.emplace_back(")", false);
        float textWidth = 0.0f;
        for (const auto& part : parts) textWidth += font->CalcTextSizeA(size, FLT_MAX, 0.0f, part.first.c_str()).x;
        const ImVec2 min(caret.x - 6.0f, caret.y - lineHeight - 10.0f);
        const ImVec2 max(min.x + textWidth + 16.0f, min.y + lineHeight + 6.0f);
        drawList->AddRectFilled(min, max, SircaTheme::u32(palette.popupBg), 6.0f);
        drawList->AddRect(min, max, SircaTheme::u32(palette.borderStrong), 6.0f);
        float x = min.x + 8.0f;
        for (const auto& part : parts) {
            drawList->AddText(ImVec2(x, min.y + 3.0f), SircaTheme::u32(part.second ? palette.accent : palette.textMuted), part.first.c_str());
            x += font->CalcTextSizeA(size, FLT_MAX, 0.0f, part.first.c_str()).x;
        }
    }

    if (!completionVisible || completion.items.empty()) return;

    // Öneri listesi: imlecin altında; seçili öğenin açıklaması en altta.
    const int count = static_cast<int>(completion.items.size());
    selectedCompletion = std::clamp(selectedCompletion, 0, count - 1);
    const int visible = std::min(count, MAX_VISIBLE_COMPLETIONS);
    const int first = std::clamp(selectedCompletion - visible + 1, 0, std::max(0, count - visible));

    const float rowHeight = lineHeight + 4.0f;
    const float width = 380.0f;
    const Kscript::CompletionItem& selected = completion.items[selectedCompletion];
    const float docHeight = selected.documentation.empty() ? 0.0f : lineHeight * 2.2f;
    const ImVec2 min(caret.x - 4.0f, caret.y + lineHeight + 2.0f);
    const ImVec2 max(min.x + width, min.y + rowHeight * visible + docHeight + 8.0f);
    drawList->AddRectFilled(min, max, SircaTheme::u32(palette.popupBg), 8.0f);
    drawList->AddRect(min, max, SircaTheme::u32(palette.borderStrong), 8.0f);

    const bool clicked = ImGui::IsMouseClicked(ImGuiMouseButton_Left) && ImGui::IsMouseHoveringRect(min, max);
    for (int row = 0; row < visible; ++row) {
        const int index = first + row;
        const Kscript::CompletionItem& item = completion.items[index];
        const ImVec2 rowMin(min.x + 4.0f, min.y + 4.0f + rowHeight * row);
        const ImVec2 rowMax(max.x - 4.0f, rowMin.y + rowHeight);
        const bool hovered = ImGui::IsMouseHoveringRect(rowMin, rowMax);
        if (hovered && clicked) {
            selectedCompletion = index;
            acceptCompletion();
            return;
        }
        if (index == selectedCompletion) {
            drawList->AddRectFilled(rowMin, rowMax, SircaTheme::u32(SircaTheme::withAlpha(palette.accent, 0.25f)), 5.0f);
        } else if (hovered) {
            drawList->AddRectFilled(rowMin, rowMax, SircaTheme::u32(palette.buttonHovered), 5.0f);
        }

        // Tür işareti
        const char* tag = "f";
        ImU32 tagColor = IM_COL32(110, 198, 236, 255);
        switch (item.kind) {
            case Kscript::CompletionItem::Kind::METHOD:   tag = "m"; break;
            case Kscript::CompletionItem::Kind::VARIABLE: tag = "x"; tagColor = SircaTheme::u32(palette.text); break;
            case Kscript::CompletionItem::Kind::SNIPPET:
            case Kscript::CompletionItem::Kind::KEYWORD:  tag = "k"; tagColor = SircaTheme::u32(palette.accent); break;
            default: break;
        }
        drawList->AddText(ImVec2(rowMin.x + 6.0f, rowMin.y + 2.0f), tagColor, tag);
        drawList->AddText(ImVec2(rowMin.x + 22.0f, rowMin.y + 2.0f), SircaTheme::u32(palette.text), item.label.c_str());
        const float labelWidth = ImGui::CalcTextSize(item.label.c_str()).x;
        drawList->PushClipRect(ImVec2(rowMin.x + 30.0f + labelWidth, rowMin.y), rowMax, true);
        drawList->AddText(ImVec2(rowMin.x + 34.0f + labelWidth, rowMin.y + 2.0f), SircaTheme::u32(palette.textFaint), item.detail.c_str());
        drawList->PopClipRect();
    }

    if (docHeight > 0.0f) {
        const float y = min.y + 6.0f + rowHeight * visible;
        drawList->AddLine(ImVec2(min.x + 8.0f, y), ImVec2(max.x - 8.0f, y), SircaTheme::u32(palette.border));
        drawList->AddText(ImGui::GetFont(), ImGui::GetFontSize() * 0.92f, ImVec2(min.x + 10.0f, y + 4.0f),
                          SircaTheme::u32(palette.textMuted), selected.documentation.c_str(), nullptr, width - 20.0f);
    }
}

void QuickScriptPanel::renderOutput(float height) {
    const Kui::ThemePalette& palette = SircaTheme::palette();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, SircaTheme::withAlpha(palette.frameBg, 0.35f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 6.0f));
    ImGui::BeginChild("##ScriptOutput", ImVec2(-FLT_MIN, std::max(40.0f, height)), ImGuiChildFlags_AlwaysUseWindowPadding);
    SircaTheme::pushFont(Kui::FontRole::SMALL);

    // Sorunlar (tıklanınca satıra gider)
    for (std::size_t i = 0; i < analysis.diagnostics.size(); ++i) {
        const Kscript::Diagnostic& diagnostic = analysis.diagnostics[i];
        const bool error = diagnostic.severity == Kscript::Severity::FAILURE;
        ImGui::PushID(static_cast<int>(i));
        ImGui::PushStyleColor(ImGuiCol_Text, error ? palette.danger : palette.accent);
        const std::string label = std::string(error ? tr("hata  ") : tr("uyarı  ")) + std::to_string(diagnostic.range.line + 1) + ":" +
                                  std::to_string(diagnostic.range.column + 1) + "  " + tr(diagnostic.message);
        if (ImGui::Selectable(label.c_str(), false)) {
            editor.SetCursorPosition(TextEditor::Coordinates(diagnostic.range.line, 0));
        }
        ImGui::PopStyleColor();
        ImGui::PopID();
    }

    // Çalıştırma çıktısı
    {
        std::lock_guard<std::mutex> lock(outputMutex);
        for (const auto& [error, line] : output) {
            ImGui::PushStyleColor(ImGuiCol_Text, error ? palette.danger : palette.textMuted);
            ImGui::TextUnformatted(line.c_str());
            ImGui::PopStyleColor();
        }
        if (outputScrollToEnd) {
            ImGui::SetScrollHereY(1.0f);
            outputScrollToEnd = false;
        }
    }
    if (analysis.diagnostics.empty() && output.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette.textFaint);
        ImGui::TextWrapped(userEdited || !editor.GetText().empty()
                               ? tr("Sorun yok. Çalıştır: betiği klasördeki resimlere uygular.")
                               : tr("Çalışma alanında düzenleme yok. Ayar ekledikçe betik burada belirir; ya da yazmaya başlayın."));
        ImGui::PopStyleColor();
    }

    SircaTheme::popFont();
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
}
