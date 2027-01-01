#include "Script/Interpreter.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <system_error>

namespace Kscript {

namespace {

namespace fs = std::filesystem;

constexpr int MAX_CALL_DEPTH = 64;

fs::path fromUtf8(const std::string& text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

std::string toUtf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

std::string lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

bool hasExtension(const std::string& pathUtf8, const char* extension) {
    const std::string wanted(extension);
    return pathUtf8.size() >= wanted.size() && lower(pathUtf8.substr(pathUtf8.size() - wanted.size())) == wanted;
}

bool isImageFile(const fs::path& path) {
    const std::u8string raw = path.extension().u8string();   // string() Windows'ta istisna atabilir
    const std::string extension = lower(std::string(raw.begin(), raw.end()));
    if (extension == ".png" || extension == ".jpg" || extension == ".jpeg" || extension == ".webp" || extension == ".bmp" || extension == ".tga" ||
        extension == ".tif" || extension == ".tiff" || extension == ".heic" || extension == ".heif" || extension == ".avif") {
        return true;
    }
    // RAW (Kio::RawDecoder::extensions() ile aynı liste; betik modülü kivilcim-io'ya bağlı değil).
    static const char* const RAW_EXTENSIONS[] = {".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf", ".rw2", ".rwl", ".pef", ".srw", ".3fr", ".fff", ".iiq", ".erf", ".mrw", ".mos", ".kdc", ".dcr", ".x3f"};
    return std::any_of(std::begin(RAW_EXTENSIONS), std::end(RAW_EXTENSIONS),
                       [&extension](const char* candidate) { return extension == candidate; });
}

std::string formatExtension(const std::string& format) {
    const std::string name = lower(format);
    if (name == "jpeg" || name == "jpg") return ".jpg";
    if (name == "webp" || name == "webp-kayipsiz" || name == "webp-lossless") return ".webp";
    if (name == "bmp") return ".bmp";
    if (name == "tga") return ".tga";
    if (name == "pdf") return ".pdf";
    if (name == "tiff" || name == "tif" || name == "tiff16" || name == "tif16") return ".tif";
    return ".png";   // png, png16
}

// Uzantının biçimi (kaydet'te biçim verilmemişse); tanınmayan uzantı png.
std::string formatOf(const fs::path& path) {
    const std::u8string raw = path.extension().u8string();
    const std::string extension = lower(std::string(raw.begin(), raw.end()));
    for (const char* const format : {"jpg", "jpeg", "webp", "bmp", "tga", "tif", "tiff", "pdf"}) {
        if (extension == std::string(".") + format) return format;
    }
    return "png";
}

std::string formatNumber(double value) {
    char text[32];
    // Tam sayılar olduğu gibi (1234567, "Sayfa " + 12); diğerleri en kısa biçimde.
    if (std::floor(value) == value && std::fabs(value) < 1e15) {
        std::snprintf(text, sizeof(text), "%.0f", value);
    } else {
        std::snprintf(text, sizeof(text), "%.10g", value);
    }
    return text;
}

float channel(double value) {
    return static_cast<float>(std::clamp(value, 0.0, 255.0) / 255.0);
}

int alignmentOf(const std::string& side) {
    const std::string name = lower(side);
    if (name == "sol" || name == "left") return 0;
    if (name == "orta" || name == "center" || name == "merkez") return 1;
    if (name == "sag" || name == "sağ" || name == "right") return 2;
    return -1;
}

std::vector<float> toFloats(const std::vector<double>& values) {
    return std::vector<float>(values.begin(), values.end());
}

const char* lightKindName(LightSpec::Kind kind) {
    switch (kind) {
        case LightSpec::Kind::PARALLEL: return "paralel";
        case LightSpec::Kind::SPOT:     return "spot";
        default:                        return "nokta";
    }
}

} // namespace

Interpreter::Interpreter(ImageBackend& imageBackend, Callbacks interpreterCallbacks)
    : backend(imageBackend), callbacks(std::move(interpreterCallbacks)) {}

bool Interpreter::fail(const SourceRange& range, const std::string& message) {
    runtimeErrors.push_back({Severity::FAILURE, range, message});
    return false;
}

const Interpreter::Value* Interpreter::lookup(const std::string& name) const {
    if (!frames.empty()) {
        const auto it = frames.back().find(name);
        if (it != frames.back().end()) return &it->second;
    }
    const auto it = globals.find(name);
    return it == globals.end() ? nullptr : &it->second;
}

void Interpreter::resetGlobals() {
    globals.clear();
    frames.clear();
    runtimeErrors.clear();
    previousImage.reset();
    processed = 0;
    callDepth = 0;
    Value documentValue;
    documentValue.type = ValueType::DOCUMENT;
    globals[DOCUMENT_VARIABLE] = documentValue;
    globals[DOCUMENT_VARIABLE_ENGLISH] = documentValue;
}

Interpreter::Result Interpreter::load(std::string_view source, Language language) {
    unload();
    Result result;
    auto analysis = std::make_unique<Analysis>(Analyzer::analyze(source, language));
    result.diagnostics = analysis->diagnostics;
    if (analysis->hasErrors()) return result;

    resetGlobals();
    for (const auto& statement : analysis->program.statements) {
        if (statement->kind == Statement::Kind::PROCEDURE) procedures[statement->name] = statement.get();
        if (statement->kind == Statement::Kind::EVENT) eventHandlers[statement->name] = statement.get();
    }
    bool ok = true;
    for (const auto& statement : analysis->program.statements) {
        if (statement->kind == Statement::Kind::PROCEDURE || statement->kind == Statement::Kind::EVENT) continue;
        if (!execute(*statement)) {
            ok = false;
            break;
        }
    }
    result.success = ok;
    result.diagnostics.insert(result.diagnostics.end(), runtimeErrors.begin(), runtimeErrors.end());
    runtimeErrors.clear();
    if (!ok) {
        procedures.clear();
        eventHandlers.clear();
        frames.clear();
        globals.clear();
        return result;
    }
    loaded = std::move(analysis);
    return result;
}

bool Interpreter::hasProcedure(const std::string& name) const {
    return procedures.count(name) > 0;
}

int Interpreter::procedureParameterCount(const std::string& name) const {
    const auto it = procedures.find(name);
    return it == procedures.end() ? -1 : static_cast<int>(it->second->parameters.size());
}

bool Interpreter::resolve(std::string& path, bool write, const SourceRange& range) {
    if (!callbacks.resolvePath) return true;
    std::string resolved;
    std::string error;
    if (!callbacks.resolvePath(path, write, resolved, error)) return fail(range, error);
    path = std::move(resolved);
    return true;
}

bool Interpreter::hasEvent(const std::string& name) const {
    const EventInfo* event = findEvent(name);
    return event != nullptr && eventHandlers.count(event->turkish) > 0;
}

Interpreter::Result Interpreter::call(const std::string& procedure, const std::vector<ScriptArgument>& arguments) {
    Result result;
    if (!loaded) {
        result.diagnostics.push_back({Severity::FAILURE, {}, "Betik yüklü değil."});
        return result;
    }
    const auto it = procedures.find(procedure);
    if (it == procedures.end()) {
        result.diagnostics.push_back({Severity::FAILURE, {}, "Betikte '" + procedure + "' işlemi yok."});
        return result;
    }
    return invokeLoaded(*it->second, arguments);
}

Interpreter::Result Interpreter::fire(const std::string& event, const std::vector<ScriptArgument>& arguments) {
    Result result;
    const EventInfo* info = findEvent(event);
    if (!loaded || info == nullptr) {
        result.success = loaded != nullptr;
        if (info == nullptr) result.diagnostics.push_back({Severity::FAILURE, {}, "Bilinmeyen olay '" + event + "'."});
        return result;
    }
    const auto it = eventHandlers.find(info->turkish);
    if (it == eventHandlers.end()) {
        result.success = true;
        return result;
    }
    return invokeLoaded(*it->second, arguments);
}

Interpreter::Result Interpreter::invokeLoaded(const Statement& procedure, const std::vector<ScriptArgument>& arguments) {
    Result result;
    if (arguments.size() != procedure.parameters.size()) {
        result.diagnostics.push_back({Severity::FAILURE, procedure.nameRange,
                                      "'" + procedure.name + "' " + std::to_string(procedure.parameters.size()) + " argüman alır, " +
                                          std::to_string(arguments.size()) + " verildi."});
        return result;
    }
    std::vector<Value> values;
    for (const ScriptArgument& argument : arguments) {
        Value value;
        value.type = argument.type;
        value.number = argument.number;
        value.text = argument.text;
        values.push_back(std::move(value));
    }
    runtimeErrors.clear();
    callDepth = 0;
    frames.clear();
    result.success = invoke(procedure, std::move(values), procedure.nameRange);
    frames.clear();
    result.diagnostics = runtimeErrors;
    runtimeErrors.clear();
    return result;
}

void Interpreter::unload() {
    procedures.clear();
    eventHandlers.clear();
    frames.clear();
    globals.clear();
    previousImage.reset();
    loaded.reset();
}

Interpreter::Result Interpreter::run(std::string_view source, Language language) {
    Result result;
    Analysis analysis = Analyzer::analyze(source, language);
    result.diagnostics = analysis.diagnostics;
    if (analysis.hasErrors()) return result;

    unload();
    resetGlobals();

    bool ok = true;
    for (const auto& statement : analysis.program.statements) {
        if (statement->kind == Statement::Kind::PROCEDURE) continue;   // yalnızca çağrılınca çalışır
        if (!execute(*statement)) {
            ok = false;
            break;
        }
    }

    // Tutamaklar arka uç hâlâ yaşarken bırakılır.
    frames.clear();
    globals.clear();
    previousImage.reset();
    procedures.clear();

    result.success = ok;
    result.processedImages = processed;
    result.diagnostics.insert(result.diagnostics.end(), runtimeErrors.begin(), runtimeErrors.end());
    return result;
}

// Başka bir değişkenin de tuttuğu değişebilir değer kopyalanır: "b = a" sonrası b'yi değiştirmek a'yı etkilemez.
Interpreter::Value Interpreter::detach(const Value& value) {
    Value result = value;
    if (value.type == ValueType::IMAGE && value.image && value.image.use_count() > 2) {
        result.image = wrap(backend.copy(value.image->handle));
    } else if (value.type == ValueType::TEXT && value.textLayer && value.textLayer.use_count() > 2) {
        result.textLayer = std::make_shared<TextSpec>(*value.textLayer);
    } else if (value.type == ValueType::LIGHT && value.light && value.light.use_count() > 2) {
        result.light = std::make_shared<LightSpec>(*value.light);
    } else if (value.type == ValueType::DEPTH && value.depth && value.depth.use_count() > 2) {
        result.depth = std::make_shared<DepthBox>(*value.depth);
    }
    return result;
}

bool Interpreter::convert(Value& value, ValueType to, const Value* reference, const SourceRange& range) {
    if (to == ValueType::ANY || to == ValueType::NONE || value.type == to) return true;
    if (to == ValueType::IMAGE && value.type == ValueType::DEPTH) {
        std::string error;
        const ImageHandle size = reference != nullptr && reference->image ? reference->image->handle : NO_IMAGE;
        const ImageHandle image = backend.depthToImage(value.depth->spec, size, error);
        if (image == NO_IMAGE) return fail(range, "Fiziksel katman resme çevrilemedi: " + error);
        Value converted;
        converted.type = ValueType::IMAGE;
        converted.image = wrap(image);
        value = std::move(converted);
        return true;
    }
    if (to == ValueType::TEXT && value.type == ValueType::STRING) {
        auto text = std::make_shared<TextSpec>();
        text->text = value.text;
        Value converted;
        converted.type = ValueType::TEXT;
        converted.textLayer = std::move(text);
        value = std::move(converted);
        return true;
    }
    return fail(range, std::string(typeName(to)) + " bekleniyor, " + typeName(value.type) + " verildi.");
}

bool Interpreter::execute(const Statement& statement) {
    if (callbacks.cancelled && callbacks.cancelled()) return fail(statement.range, "Kullanıcı durdurdu.");

    switch (statement.kind) {
        case Statement::Kind::PROCEDURE:
        case Statement::Kind::EVENT:
            return true;

        case Statement::Kind::IF: {
            Value condition;
            if (!evaluate(*statement.value, condition)) return false;
            const auto& branch = truthy(condition) ? statement.body : statement.elseBody;
            for (const auto& inner : branch) {
                if (!execute(*inner)) return false;
            }
            return true;
        }

        case Statement::Kind::ASSIGN: {
            Value value;
            if (!evaluate(*statement.value, value)) return false;
            if (value.type == ValueType::NONE) return fail(statement.value->range, "Bu ifade değer döndürmüyor.");
            if (!convert(value, statement.declaredType, nullptr, statement.value->range)) return false;
            // Eski değer önce bırakılır ki use_count yalnızca diğer tutanları saysın. İşlem / olay içinde, en dışta
            // aynı adlı değişken varsa o güncellenir (Analyzer ile aynı kural).
            Scope& current = !frames.empty() && frames.back().count(statement.name) == 0 && globals.count(statement.name) > 0
                                 ? globals
                                 : scope();
            const auto previous = current.find(statement.name);
            if (previous != current.end() && previous->second.image == value.image && previous->second.textLayer == value.textLayer &&
                previous->second.light == value.light && previous->second.depth == value.depth) {
                current.erase(previous);   // a = a.parlak(…): aynı nesne, kopya gerekmez
            }
            Value detached = detach(value);
            value = Value{};
            current[statement.name] = std::move(detached);
            return true;
        }

        case Statement::Kind::EXPRESSION: {
            Value ignored;
            return evaluate(*statement.value, ignored);
        }

        case Statement::Kind::LOOP: {
            Value folder;
            if (!evaluate(*statement.value, folder)) return false;
            if (folder.type != ValueType::STRING) return fail(statement.value->range, "Döngü kaynağı klasör yolu olmalı.");
            if (!resolve(folder.text, false, statement.value->range)) return false;
            const fs::path directory = fromUtf8(folder.text);
            std::error_code error;
            if (!fs::is_directory(directory, error)) return fail(statement.value->range, "Klasör bulunamadı: " + folder.text);

            std::vector<fs::path> files;
            for (const auto& entry : fs::directory_iterator(directory, error)) {
                if (entry.is_regular_file(error) && isImageFile(entry.path())) files.push_back(entry.path());
            }
            std::sort(files.begin(), files.end());
            if (files.empty() && callbacks.print) callbacks.print("Klasörde resim yok: " + folder.text);

            for (std::size_t i = 0; i < files.size(); ++i) {
                if (callbacks.cancelled && callbacks.cancelled()) return fail(statement.range, "Kullanıcı durdurdu.");
                const std::string path = toUtf8(files[i]);
                if (callbacks.progress) callbacks.progress(static_cast<int>(i), static_cast<int>(files.size()), path);

                std::string message;
                const ImageHandle handle = backend.load(path, message);
                if (handle == NO_IMAGE) return fail(statement.value->range, "Okunamadı: " + path + " (" + message + ")");
                Value image;
                image.type = ValueType::IMAGE;
                image.image = wrap(handle);
                image.sourcePath = path;
                scope()[statement.name] = std::move(image);

                for (const auto& inner : statement.body) {
                    if (!execute(*inner)) return false;
                }

                // Bu resim sonraki tur için "önceki" olur (hareket). Döngü değişkeni gövdede
                // değiştirilmiş olabilir: güncel değeri alınır.
                const Value* current = lookup(statement.name);
                previousImage.reset();
                if (current != nullptr && current->type == ValueType::IMAGE && current->image) {
                    previousImage = wrap(backend.copy(current->image->handle));
                }
                ++processed;
            }
            if (callbacks.progress) callbacks.progress(static_cast<int>(files.size()), static_cast<int>(files.size()), "");
            return true;
        }
    }
    return true;
}

bool Interpreter::evaluate(const Expression& expression, Value& out) {
    switch (expression.kind) {
        case Expression::Kind::NUMBER:
            out = Value{};
            out.type = ValueType::NUMBER;
            out.number = expression.number;
            return true;
        case Expression::Kind::STRING:
            out = Value{};
            out.type = ValueType::STRING;
            out.text = expression.text;
            return true;
        case Expression::Kind::NEGATE:
            if (!evaluate(*expression.target, out)) return false;
            if (out.type != ValueType::NUMBER) return fail(expression.range, "'-' yalnızca sayılara uygulanır.");
            out.number = -out.number;
            return true;
        case Expression::Kind::NOT: {
            Value operand;
            if (!evaluate(*expression.target, operand)) return false;
            out = Value{};
            out.type = ValueType::NUMBER;
            out.number = truthy(operand) ? 0.0 : 1.0;
            return true;
        }
        case Expression::Kind::BINARY:
            return binary(expression, out);
        case Expression::Kind::VARIABLE: {
            const Value* value = lookup(expression.text);
            if (value == nullptr) return fail(expression.range, "Tanımsız değişken '" + expression.text + "'.");
            out = *value;
            return true;
        }
        case Expression::Kind::CALL:
            return expression.procedure != nullptr ? callProcedure(expression, out) : callFunction(expression, out);
        case Expression::Kind::METHOD: {
            const Command* command = expression.command;
            if (command == nullptr) return fail(expression.nameRange, "Bilinmeyen komut '" + expression.text + "'.");

            // yak(…).ortam(…).golge(…) zinciri tek ışıklandırma olarak yürür.
            if (command->id == CommandId::ILLUMINATE || isLightingOption(command->id)) {
                const Expression* node = &expression;
                while (node->kind == Expression::Kind::METHOD && node->command != nullptr &&
                       isLightingOption(node->command->id)) {
                    node = node->target.get();
                }
                if (node->kind == Expression::Kind::METHOD && node->command != nullptr && node->command->id == CommandId::ILLUMINATE) {
                    return illuminate(expression, out);
                }
            }

            if (isLayerTransform(command->id)) return placeTransformed(expression, out);

            Value target;
            if (!evaluate(*expression.target, target)) return false;
            // Türü çalışırken belli olan hedef (işlem parametresi): yöntem gerçek türe göre seçilir.
            if (command->target != target.type) {
                command = CommandRegistry::findMethod(expression.text, target.type);
                if (command == nullptr) {
                    return fail(expression.nameRange, "'" + expression.text + "' " + typeName(target.type) + " üzerinde çağrılamaz.");
                }
            }
            return callMethod(expression, *command, target, out);
        }
    }
    return false;
}

bool Interpreter::callProcedure(const Expression& expression, Value& out) {
    const Statement& procedure = *expression.procedure;
    if (callDepth >= MAX_CALL_DEPTH) return fail(expression.nameRange, "İşlemler çok derin iç içe çağrıldı.");
    if (expression.arguments.size() != procedure.parameters.size()) {
        return fail(expression.nameRange, "'" + procedure.name + "' " + std::to_string(procedure.parameters.size()) + " argüman alır.");
    }

    std::vector<Value> arguments;
    for (std::size_t i = 0; i < expression.arguments.size(); ++i) {
        Value value;
        if (!evaluate(*expression.arguments[i], value)) return false;
        arguments.push_back(std::move(value));   // başvuru: işlem çağıranın değerini değiştirir
    }
    out = Value{};
    return invoke(procedure, std::move(arguments), expression.nameRange);
}

bool Interpreter::invoke(const Statement& procedure, std::vector<Value> arguments, const SourceRange& range) {
    if (callDepth >= MAX_CALL_DEPTH) return fail(range, "İşlemler çok derin iç içe çağrıldı.");
    Scope frame;
    for (std::size_t i = 0; i < arguments.size() && i < procedure.parameters.size(); ++i) {
        frame[procedure.parameters[i]] = std::move(arguments[i]);
    }
    frames.push_back(std::move(frame));
    ++callDepth;
    bool ok = true;
    for (const auto& inner : procedure.body) {
        if (!execute(*inner)) {
            ok = false;
            break;
        }
    }
    --callDepth;
    frames.pop_back();
    return ok;
}

bool Interpreter::truthy(const Value& value) {
    switch (value.type) {
        case ValueType::NUMBER: return value.number != 0.0;
        case ValueType::STRING: return !value.text.empty();
        case ValueType::PAGE:   return value.number >= 0.0;
        case ValueType::NONE:   return false;
        default:                return true;
    }
}

std::string Interpreter::describe(const Value& value) {
    switch (value.type) {
        case ValueType::NUMBER: return formatNumber(value.number);
        case ValueType::STRING: return value.text;
        case ValueType::IMAGE:  return "<resim " + value.sourcePath + ">";
        case ValueType::TEXT:   return "<metin \"" + value.textLayer->text + "\">";
        case ValueType::LIGHT:  return std::string("<ışık ") + lightKindName(value.light->kind) + ">";
        case ValueType::MASK:   return "<maske>";
        case ValueType::DEPTH:
            return "<fiziksel " + (value.depth->spec.filePath.empty() ? std::string("tahmin") : value.depth->spec.filePath) + ", " +
                   std::to_string(value.depth->spec.contours.size()) + " hat>";
        case ValueType::DOCUMENT:
            return document != nullptr ? "<belge, " + std::to_string(document->pageCount()) + " sayfa>" : std::string("<belge yok>");
        case ValueType::PAGE: {
            if (document == nullptr) return "<sayfa>";
            const int id = static_cast<int>(value.number);
            return "<sayfa " + std::to_string(document->pageNumber(id)) + " \"" + document->pageName(id) + "\">";
        }
        default: return {};
    }
}

bool Interpreter::binary(const Expression& expression, Value& out) {
    using Op = Expression::Operator;
    const Op op = expression.op;
    Value left;
    if (!evaluate(*expression.target, left)) return false;

    // ve / veya kısa devre: sağ taraf gerekmedikçe değerlendirilmez.
    if (op == Op::AND || op == Op::OR) {
        const bool leftTrue = truthy(left);
        out = Value{};
        out.type = ValueType::NUMBER;
        if ((op == Op::AND && !leftTrue) || (op == Op::OR && leftTrue)) {
            out.number = leftTrue ? 1.0 : 0.0;
            return true;
        }
        Value right;
        if (!evaluate(*expression.arguments.front(), right)) return false;
        out.number = truthy(right) ? 1.0 : 0.0;
        return true;
    }

    Value right;
    if (!evaluate(*expression.arguments.front(), right)) return false;
    out = Value{};
    out.type = ValueType::NUMBER;

    if (op == Op::EQUAL || op == Op::NOT_EQUAL) {
        bool equal = false;
        if (left.type != right.type) {
            equal = false;
        } else if (left.type == ValueType::NUMBER || left.type == ValueType::PAGE) {
            equal = left.number == right.number;
        } else if (left.type == ValueType::STRING) {
            equal = left.text == right.text;
        } else {
            return fail(expression.nameRange, std::string("'") + (op == Op::EQUAL ? "==" : "!=") + "' " + typeName(left.type) +
                                                  " karşılaştıramaz.");
        }
        out.number = (equal == (op == Op::EQUAL)) ? 1.0 : 0.0;
        return true;
    }

    if (op == Op::ADD && (left.type == ValueType::STRING || right.type == ValueType::STRING)) {
        const auto scalar = [](const Value& v) { return v.type == ValueType::NUMBER || v.type == ValueType::STRING; };
        if (!scalar(left) || !scalar(right)) return fail(expression.nameRange, "'+' yazıyı yalnızca sayı ya da yazıyla birleştirir.");
        out.type = ValueType::STRING;
        out.text = describe(left) + describe(right);
        return true;
    }

    if (left.type != ValueType::NUMBER || right.type != ValueType::NUMBER) {
        return fail(expression.nameRange, std::string("Sayılar bekleniyor; ") + typeName(left.type) + " ve " + typeName(right.type) +
                                              " verildi.");
    }
    const double a = left.number;
    const double b = right.number;
    switch (op) {
        case Op::ADD:      out.number = a + b; break;
        case Op::SUBTRACT: out.number = a - b; break;
        case Op::MULTIPLY: out.number = a * b; break;
        case Op::DIVIDE:
            if (b == 0.0) return fail(expression.nameRange, "Sıfıra bölme.");
            out.number = a / b;
            break;
        case Op::REMAINDER:
            if (b == 0.0) return fail(expression.nameRange, "Sıfıra bölme.");
            out.number = std::fmod(a, b);
            if (out.number != 0.0 && ((out.number < 0.0) != (b < 0.0))) out.number += b;   // matematiksel kalan: -1 % 3 = 2
            break;
        case Op::LESS:          out.number = a < b ? 1.0 : 0.0; break;
        case Op::LESS_EQUAL:    out.number = a <= b ? 1.0 : 0.0; break;
        case Op::GREATER:       out.number = a > b ? 1.0 : 0.0; break;
        case Op::GREATER_EQUAL: out.number = a >= b ? 1.0 : 0.0; break;
        default: break;
    }
    return true;
}

bool Interpreter::callFunction(const Expression& expression, Value& out) {
    const Command* command = expression.command;
    if (command == nullptr) return fail(expression.nameRange, "Bilinmeyen komut '" + expression.text + "'.");

    std::vector<Value> values(expression.arguments.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!evaluate(*expression.arguments[i], values[i])) return false;
    }
    const auto number = [&](std::size_t index) {
        return index < values.size() && values[index].type == ValueType::NUMBER ? values[index].number
                                                                                  : command->parameters[index].defaultNumber;
    };

    out = Value{};
    switch (command->id) {
        case CommandId::PRINT: {
            if (callbacks.print) callbacks.print(describe(values.front()));
            return true;
        }
        case CommandId::SETTING: {
            if (document == nullptr) return fail(expression.nameRange, "Ayarlar yalnızca eklenti betiklerinde kullanılır.");
            double settingNumber = 0.0;
            std::string settingText;
            bool isText = false;
            if (!document->readSetting(values.front().text, settingNumber, settingText, isText)) {
                return fail(expression.nameRange, "Ayar bulunamadı: '" + values.front().text + "'.");
            }
            out.type = isText ? ValueType::STRING : ValueType::NUMBER;
            out.number = settingNumber;
            out.text = settingText;
            return true;
        }
        case CommandId::SETTING_WRITE: {
            if (document == nullptr) return fail(expression.nameRange, "Ayarlar yalnızca eklenti betiklerinde kullanılır.");
            const Value& value = values[1];
            if (value.type != ValueType::NUMBER && value.type != ValueType::STRING) {
                return fail(expression.arguments[1]->range, "Ayar değeri sayı ya da yazı olmalı.");
            }
            document->writeSetting(values.front().text, value.number, value.text, value.type == ValueType::STRING);
            return true;
        }
        case CommandId::PICK_OPEN:
        case CommandId::PICK_SAVE: {
            if (document == nullptr) return fail(expression.nameRange, "Dosya penceresi yalnızca eklenti betiklerinde kullanılır.");
            out.type = ValueType::STRING;
            out.text = document->pickFile(values.front().text, values.size() > 1 ? values[1].text : std::string(),
                                          command->id == CommandId::PICK_SAVE);
            return true;
        }
        case CommandId::NOTIFY: {
            if (document != nullptr) {
                document->notify(values.front().text);
            } else if (callbacks.print) {
                callbacks.print(values.front().text);
            }
            return true;
        }
        case CommandId::READ: {
            if (values.front().type != ValueType::STRING) return fail(expression.range, "oku bir dosya yolu ister.");
            std::string path = values.front().text;
            if (!resolve(path, false, expression.range)) return false;
            if (hasExtension(path, ".kdepth")) {
                std::error_code error;
                if (!fs::is_regular_file(fromUtf8(path), error)) return fail(expression.range, "Fiziksel katman dosyası bulunamadı: " + path);
                out.type = ValueType::DEPTH;
                out.depth = std::make_shared<DepthBox>();
                out.depth->spec.filePath = path;
                return true;
            }
            std::string error;
            const ImageHandle image = backend.load(path, error);
            if (image == NO_IMAGE) return fail(expression.range, "Okunamadı: " + path + " (" + error + ")");
            out.type = ValueType::IMAGE;
            out.image = wrap(image);
            out.sourcePath = path;
            return true;
        }
        case CommandId::LUT_IMAGE: {
            const double size = values.empty() ? 33.0 : values.front().number;
            if (!(size >= 2.0 && size <= 129.0) || std::floor(size) != size) {
                return fail(expression.range, "LUT boyutu 2 ile 129 arasında tam sayı olmalı.");
            }
            std::string error;
            const ImageHandle image = backend.createLutImage(static_cast<int>(size), error);
            if (image == NO_IMAGE) return fail(expression.range, error);
            out.type = ValueType::IMAGE;
            out.image = wrap(image);
            return true;
        }
        case CommandId::POINT_LIGHT:
        case CommandId::PARALLEL_LIGHT:
        case CommandId::SPOT_LIGHT: {
            auto light = std::make_shared<LightSpec>();
            if (command->id == CommandId::POINT_LIGHT) {
                light->kind = LightSpec::Kind::POINT;
                light->x = static_cast<float>(number(0));
                light->y = static_cast<float>(number(1));
            } else if (command->id == CommandId::PARALLEL_LIGHT) {
                light->kind = LightSpec::Kind::PARALLEL;
                light->azimuth = static_cast<float>(number(0));
                light->elevation = static_cast<float>(std::clamp(number(1), 1.0, 90.0));
            } else {
                light->kind = LightSpec::Kind::SPOT;
                light->x = static_cast<float>(number(0));
                light->y = static_cast<float>(number(1));
                light->targetX = static_cast<float>(number(2));
                light->targetY = static_cast<float>(number(3));
            }
            out.type = ValueType::LIGHT;
            out.light = std::move(light);
            return true;
        }
        case CommandId::MASK_IMAGE: {
            auto node = std::make_shared<MaskNode>();
            node->kind = MaskNode::Kind::IMAGE;
            node->file = values.empty() ? std::string() : values[0].text;
            if (!resolve(node->file, false, expression.arguments.front()->range)) return false;
            out.type = ValueType::MASK;
            out.mask = std::move(node);
            return true;
        }
        case CommandId::MASK_BOX:
        case CommandId::MASK_ELLIPSE:
        case CommandId::MASK_FREEFORM: {
            auto node = std::make_shared<MaskNode>();
            node->kind = command->id == CommandId::MASK_BOX       ? MaskNode::Kind::BOX
                         : command->id == CommandId::MASK_ELLIPSE ? MaskNode::Kind::ELLIPSE
                                                                  : MaskNode::Kind::FREEFORM;
            for (const Value& value : values) {
                if (value.type != ValueType::NUMBER) return fail(expression.range, "Maske koordinatları sayı olmalı.");
                node->values.push_back(static_cast<float>(value.number));
            }
            if (node->kind == MaskNode::Kind::FREEFORM && (node->values.size() < 6 || node->values.size() % 2 != 0)) {
                return fail(expression.nameRange, "Serbest maske en az 3 nokta (x, y çiftleri) ister.");
            }
            out.type = ValueType::MASK;
            out.mask = std::move(node);
            return true;
        }
        default:
            return fail(expression.nameRange, "'" + expression.text + "' nesne olmadan çağrılamaz.");
    }
}

bool Interpreter::illuminate(const Expression& expression, Value& out) {
    IlluminateSettings settings;
    const Expression* node = &expression;
    while (node->command->id != CommandId::ILLUMINATE) {
        // Dıştaki (sonra yazılan) değer geçerlidir.
        Value amount;
        if (node->arguments.empty()) {
            amount.type = ValueType::NUMBER;
            amount.number = node->command->parameters.front().defaultNumber;
        } else if (!evaluate(*node->arguments.front(), amount)) {
            return false;
        }
        if (amount.type != ValueType::NUMBER) return fail(node->nameRange, "Sayı bekleniyor.");
        float& slot = node->command->id == CommandId::AMBIENT           ? settings.ambient
                      : node->command->id == CommandId::SHADOW_STRENGTH ? settings.shadowStrength
                                                                        : settings.portrait;
        if (slot < 0.0f) slot = static_cast<float>(std::max(0.0, amount.number));
        node = node->target.get();
    }

    Value target;
    if (!evaluate(*node->target, target)) return false;
    if (target.type != ValueType::IMAGE) return fail(node->nameRange, "yak resim üzerinde çağrılır.");
    if (node->arguments.size() < 2) return fail(node->nameRange, "yak(fiziksel, ışık, …) en az bir ışık ister.");

    Value depthValue;
    if (!evaluate(*node->arguments.front(), depthValue)) return false;
    if (depthValue.type != ValueType::DEPTH) {
        return fail(node->arguments.front()->range, std::string("fiziksel katman bekleniyor, ") + typeName(depthValue.type) + " verildi.");
    }
    std::vector<LightSpec> lights;
    for (std::size_t i = 1; i < node->arguments.size(); ++i) {
        Value light;
        if (!evaluate(*node->arguments[i], light)) return false;
        if (light.type != ValueType::LIGHT) {
            return fail(node->arguments[i]->range, std::string("ışık bekleniyor, ") + typeName(light.type) + " verildi.");
        }
        lights.push_back(*light.light);
    }

    std::string error;
    if (!backend.illuminate(target.image->handle, depthValue.depth->spec, lights, settings, error)) {
        return fail(node->nameRange, "Işıklandırma başarısız: " + error);
    }
    out = target;
    return true;
}

bool Interpreter::placeTransformed(const Expression& expression, Value& out) {
    std::vector<LayerTransformStep> steps;
    const Expression* node = &expression;
    for (; node->kind == Expression::Kind::METHOD && node->command != nullptr && isLayerTransform(node->command->id); node = node->target.get()) {
        const Command& command = *node->command;
        std::vector<Value> values(node->arguments.size());
        std::vector<ValueType> types;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (!evaluate(*node->arguments[i], values[i])) return false;
            types.push_back(values[i].type);
        }
        std::vector<int> parameterOf;
        std::string bindError;
        if (!CommandRegistry::bind(command, types, parameterOf, bindError, Language::TURKISH)) return fail(node->nameRange, bindError);

        LayerTransformStep step;
        std::vector<bool> given(command.parameters.size(), false);
        for (const Parameter& parameter : command.parameters) {
            if (parameter.type == ValueType::NUMBER && !parameter.variadic) step.values.push_back(static_cast<float>(parameter.defaultNumber));
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            const Parameter& parameter = command.parameters[parameterOf[i]];
            if (!convert(values[i], parameter.type, nullptr, node->arguments[i]->range)) return false;
            given[parameterOf[i]] = true;
            if (parameter.type == ValueType::STRING) step.preset = values[i].text;
            else if (parameter.variadic) step.values.push_back(static_cast<float>(values[i].number));
            else step.values[command.id == CommandId::WARP ? 0 : parameterOf[i]] = static_cast<float>(values[i].number);
        }
        for (const float value : step.values) {
            if (!std::isfinite(value)) return fail(node->nameRange, "Geçersiz sayı.");
        }
        if (command.id == CommandId::TRANSFORM) {
            if (!given[3]) step.values[3] = step.values[2];
            if (step.values[2] == 0.0f || step.values[3] == 0.0f) return fail(node->nameRange, "Ölçek 0 olamaz.");
        } else if (command.id == CommandId::WARP) {
            step.kind = LayerTransformStep::Kind::PRESET;
        } else {
            step.kind = LayerTransformStep::Kind::MESH;
            if (step.values.size() != 36) return fail(node->nameRange, "Kutudan sonra 16 nokta (32 sayı) gerekir.");
            if (step.values[2] <= step.values[0] || step.values[3] <= step.values[1]) return fail(node->nameRange, "Kutu boş.");
        }
        steps.insert(steps.begin(), std::move(step));   // dıştaki sonra uygulanır
    }
    if (node->kind != Expression::Kind::METHOD || node->command == nullptr || !isTransformable(node->command->id)) {
        return fail(expression.nameRange, "'" + expression.text + "' yalnızca katman(…) ya da ekle(…) ardından kullanılır.");
    }
    Value target;
    if (!evaluate(*node->target, target)) return false;
    if (target.type != ValueType::IMAGE) return fail(node->nameRange, "'" + node->text + "' " + typeName(target.type) + " üzerinde çağrılamaz.");
    return callMethod(*node, *node->command, target, out, steps);
}

bool Interpreter::callMethod(const Expression& expression, const Command& command, Value& target, Value& out,
                             const std::vector<LayerTransformStep>& transforms) {
    // Argümanlar: değerlendir, parametrelere bağla, gerekirse çevir.
    std::vector<Value> values(expression.arguments.size());
    std::vector<ValueType> types(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!evaluate(*expression.arguments[i], values[i])) return false;
        types[i] = values[i].type;
    }
    std::vector<int> parameterOf;
    std::string bindError;
    if (!CommandRegistry::bind(command, types, parameterOf, bindError, Language::TURKISH)) {
        return fail(expression.nameRange, bindError);
    }

    const std::size_t parameterCount = command.parameters.size();
    std::vector<const Value*> byParameter(parameterCount, nullptr);
    std::vector<double> rest;            // değişken sayıdaki sayılar
    std::vector<std::string> restTexts;  // ve yazılar
    MaskRef restMask;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const Parameter& parameter = command.parameters[parameterOf[i]];
        if (!convert(values[i], parameter.type, &target, expression.arguments[i]->range)) return false;
        if (parameter.variadic) {
            if (values[i].type == ValueType::NUMBER) rest.push_back(values[i].number);
            else if (values[i].type == ValueType::STRING) restTexts.push_back(values[i].text);
            else if (values[i].type == ValueType::MASK) restMask = values[i].mask;
            else return fail(expression.arguments[i]->range, std::string("sayı, yazı ya da maske bekleniyor, ") + typeName(values[i].type) + " verildi.");
        } else {
            byParameter[parameterOf[i]] = &values[i];
        }
    }
    const auto number = [&](std::size_t index) {
        const Value* value = index < parameterCount ? byParameter[index] : nullptr;
        return value != nullptr && value->type == ValueType::NUMBER ? value->number : command.parameters[index].defaultNumber;
    };
    const auto string = [&](std::size_t index) {
        const Value* value = index < parameterCount ? byParameter[index] : nullptr;
        return value != nullptr ? value->text : std::string();
    };
    const auto given = [&](std::size_t index) { return index < parameterCount && byParameter[index] != nullptr; };
    const auto f = [&](std::size_t index) { return static_cast<float>(number(index)); };

    // ------------------------------------------------------------------ belge / sayfa
    if (target.type == ValueType::DOCUMENT || target.type == ValueType::PAGE) {
        if (document == nullptr) return fail(expression.nameRange, "Açık belge yok (belge komutları yalnızca eklenti betiklerinde).");
        std::string error;
        out = Value{};
        const auto page = [&](int id) {
            out = Value{};
            out.type = ValueType::PAGE;
            out.number = id;
        };
        const auto wholeNumber = [&](std::size_t index, int& result) {
            const double value = number(index);
            if (std::floor(value) != value) return fail(expression.arguments[index]->range, "Sayfa numarası tam sayı olmalı.");
            result = static_cast<int>(value);
            return true;
        };
        const int pageId = target.type == ValueType::PAGE ? static_cast<int>(target.number) : -1;
        if (target.type == ValueType::PAGE && document->pageNumber(pageId) <= 0) {
            return fail(expression.nameRange, "Sayfa artık yok (silinmiş olabilir).");
        }
        int numberValue = 0;
        switch (command.id) {
            case CommandId::DOC_PAGE_COUNT:
                out.type = ValueType::NUMBER;
                out.number = document->pageCount();
                return true;
            case CommandId::DOC_ACTIVE_PAGE: {
                const int id = document->activePageId();
                if (id < 0) return fail(expression.nameRange, "Açık belge yok.");
                page(id);
                return true;
            }
            case CommandId::DOC_PAGE: {
                if (!wholeNumber(0, numberValue)) return false;
                const int id = document->pageIdAt(numberValue);
                if (id < 0) {
                    return fail(expression.arguments[0]->range, "Sayfa " + std::to_string(numberValue) + " yok (1 – " +
                                                                    std::to_string(document->pageCount()) + ").");
                }
                page(id);
                return true;
            }
            case CommandId::DOC_ADD_PAGE: {
                std::string image = string(0);
                if (!image.empty() && !resolve(image, false, expression.arguments[0]->range)) return false;
                const int id = document->addPage(image, error);
                if (id < 0) return fail(expression.nameRange, "Sayfa eklenemedi: " + error);
                page(id);
                return true;
            }
            case CommandId::DOC_GO:
                if (!wholeNumber(0, numberValue)) return false;
                if (!document->goTo(numberValue, error)) return fail(expression.nameRange, error);
                return true;
            case CommandId::DOC_EXPORT: {
                std::string destination = string(0);
                if (!resolve(destination, true, expression.arguments[0]->range)) return false;
                if (!document->exportDocument(destination, string(1), error)) return fail(expression.nameRange, "Dışa aktarılamadı: " + error);
                return true;
            }
            case CommandId::PAGE_NAME:
                out.type = ValueType::STRING;
                out.text = document->pageName(pageId);
                return true;
            case CommandId::PAGE_INDEX:
                out.type = ValueType::NUMBER;
                out.number = document->pageNumber(pageId);
                return true;
            case CommandId::PAGE_MOVE:
                if (!wholeNumber(0, numberValue)) return false;
                if (!document->movePage(pageId, numberValue, error)) return fail(expression.nameRange, error);
                out = target;
                return true;
            case CommandId::PAGE_RENAME:
                if (!document->renamePage(pageId, string(0), error)) return fail(expression.nameRange, error);
                out = target;
                return true;
            case CommandId::DOC_SHOW_START:
                numberValue = 1;
                if (given(0) && !wholeNumber(0, numberValue)) return false;
                if (!document->startShow(numberValue, error)) return fail(expression.nameRange, error);
                return true;
            case CommandId::DOC_SHOW_STOP:
                if (!document->stopShow(error)) return fail(expression.nameRange, error);
                return true;
            case CommandId::DOC_SHOWING:
                out.type = ValueType::NUMBER;
                out.number = document->showing() ? 1.0 : 0.0;
                return true;
            case CommandId::DOC_MUSIC:
            case CommandId::PAGE_SOUND: {
                std::string file = string(0);
                if (!file.empty() && !resolve(file, false, expression.arguments[0]->range)) return false;
                const double volume = number(1);
                if (!(volume >= 0.0 && volume <= 1.0)) return fail(expression.arguments[1]->range, "Ses düzeyi 0 ile 1 arasında olmalı.");
                const bool ok = command.id == CommandId::DOC_MUSIC ? document->setMusic(file, volume, error)
                                                                   : document->setPageSound(pageId, file, volume, error);
                if (!ok) return fail(expression.nameRange, error);
                if (command.id == CommandId::PAGE_SOUND) out = target;
                return true;
            }
            case CommandId::DOC_AUTO_ADVANCE: {
                const double seconds = number(0);
                if (seconds != 0.0 && !(seconds >= 1.0 && seconds <= 600.0)) {
                    return fail(expression.arguments[0]->range, "Süre 0 (elle) ya da 1 ile 600 saniye arasında olmalı.");
                }
                if (!document->setAutoAdvance(seconds, error)) return fail(expression.nameRange, error);
                return true;
            }
            case CommandId::DOC_SLIDE_SIZE: {
                const double width = number(0), height = number(1);
                const auto valid = [](double side) { return std::floor(side) == side && side >= 16.0 && side <= 8192.0; };
                if (!valid(width)) return fail(expression.arguments[0]->range, "Genişlik 16 ile 8192 arasında tam sayı olmalı.");
                if (!valid(height)) return fail(expression.arguments[1]->range, "Yükseklik 16 ile 8192 arasında tam sayı olmalı.");
                if (!document->setSlideSize(static_cast<int>(width), static_cast<int>(height), error)) return fail(expression.nameRange, error);
                return true;
            }
            case CommandId::PAGE_TRANSITION: {
                const double seconds = number(1);
                if (given(1) && !(seconds >= 0.2 && seconds <= 5.0)) {
                    return fail(expression.arguments[1]->range, "Geçiş süresi 0.2 ile 5 saniye arasında olmalı.");
                }
                if (!document->setTransition(pageId, string(0), seconds, string(2), error)) return fail(expression.nameRange, error);
                out = target;
                return true;
            }
            case CommandId::PAGE_TRANSITION_ID:
                out.type = ValueType::STRING;
                out.text = document->transitionId(pageId);
                return true;
            default:
                return fail(expression.nameRange, "'" + expression.text + "' " + typeName(target.type) + " üzerinde çağrılamaz.");
        }
    }

    // ------------------------------------------------------------------ metin
    if (target.type == ValueType::TEXT) {
        TextSpec& text = *target.textLayer;
        switch (command.id) {
            case CommandId::TEXT_POSITION: text.x = f(0); text.y = f(1); break;
            case CommandId::TEXT_SIZE:     text.size = std::max(1.0f, f(0)); break;
            case CommandId::TEXT_FONT:     text.font = string(0); break;
            case CommandId::TEXT_COLOR:
                text.color[0] = channel(number(0)); text.color[1] = channel(number(1));
                text.color[2] = channel(number(2)); text.color[3] = channel(number(3));
                break;
            case CommandId::TEXT_BOLD:     text.bold = true; break;
            case CommandId::TEXT_ITALIC:   text.italic = true; break;
            case CommandId::TEXT_ALIGN: {
                const int alignment = alignmentOf(string(0));
                if (alignment < 0) return fail(expression.arguments.front()->range, "Hizalama \"sol\", \"orta\" veya \"sag\" olmalı.");
                text.alignment = alignment;
                break;
            }
            case CommandId::TEXT_WIDTH:    text.boxWidth = std::clamp(f(0), 0.0f, 1.0f); break;
            case CommandId::TEXT_OUTLINE:
                text.outline = number(0) > 0.0;
                text.outlineWidth = f(0);
                text.outlineColor[0] = channel(number(1)); text.outlineColor[1] = channel(number(2));
                text.outlineColor[2] = channel(number(3));
                break;
            case CommandId::TEXT_SHADOW:
                text.shadow = true;
                text.shadowX = f(0); text.shadowY = f(1); text.shadowBlur = std::max(0.0f, f(2));
                break;
            default: return fail(expression.nameRange, "'" + expression.text + "' metin üzerinde çağrılamaz.");
        }
        out = target;
        return true;
    }

    // ------------------------------------------------------------------ ışık
    if (target.type == ValueType::LIGHT) {
        LightSpec& light = *target.light;
        switch (command.id) {
            case CommandId::LIGHT_COLOR:
                light.color[0] = channel(number(0)); light.color[1] = channel(number(1)); light.color[2] = channel(number(2));
                break;
            case CommandId::LIGHT_POWER:  light.intensity = std::max(0.0f, f(0)); break;
            case CommandId::LIGHT_HEIGHT: light.height = std::max(0.0f, f(0)); break;
            case CommandId::LIGHT_REACH:  light.radius = std::max(0.01f, f(0)); break;
            case CommandId::LIGHT_CONE:
                light.coneAngle = std::clamp(f(0), 1.0f, 89.0f);
                light.coneSoftness = std::clamp(f(1), 0.0f, 1.0f);
                break;
            default: return fail(expression.nameRange, "'" + expression.text + "' ışık üzerinde çağrılamaz.");
        }
        out = target;
        return true;
    }

    // ------------------------------------------------------------------ maske (değişmez: yeni maske döner)
    if (target.type == ValueType::MASK) {
        auto node = std::make_shared<MaskNode>();
        node->first = target.mask;
        switch (command.id) {
            case CommandId::MASK_UNION:     node->kind = MaskNode::Kind::UNION; break;
            case CommandId::MASK_SUBTRACT:  node->kind = MaskNode::Kind::SUBTRACT; break;
            case CommandId::MASK_INTERSECT: node->kind = MaskNode::Kind::INTERSECT; break;
            case CommandId::MASK_INVERT:    node->kind = MaskNode::Kind::INVERT; break;
            case CommandId::MASK_FEATHER:
                node->kind = MaskNode::Kind::FEATHER;
                node->values.push_back(std::max(0.0f, f(0)));
                break;
            default: return fail(expression.nameRange, "'" + expression.text + "' maske üzerinde çağrılamaz.");
        }
        if (node->kind == MaskNode::Kind::UNION || node->kind == MaskNode::Kind::SUBTRACT || node->kind == MaskNode::Kind::INTERSECT) {
            if (!given(0) || byParameter[0]->type != ValueType::MASK) return fail(expression.nameRange, "Maske bekleniyor.");
            node->second = byParameter[0]->mask;
        }
        out = Value{};
        out.type = ValueType::MASK;
        out.mask = std::move(node);
        return true;
    }

    // ------------------------------------------------------------------ fiziksel katman
    if (target.type == ValueType::DEPTH) {
        if (command.id != CommandId::DEPTH_CONTOUR && command.id != CommandId::DEPTH_REGION) {
            return fail(expression.nameRange, "'" + expression.text + "' fiziksel katman üzerinde çağrılamaz.");
        }
        const std::size_t minimum = command.id == CommandId::DEPTH_REGION ? 6 : 4;
        if (rest.size() < minimum || rest.size() % 2 != 0) {
            return fail(expression.nameRange, std::string("'") + expression.text + "' en az " + std::to_string(minimum / 2) +
                                                  " nokta (x, y çiftleri) ister.");
        }
        DepthSpec::Contour contour;
        contour.level = std::clamp(f(0), 0.0f, 1.0f);
        contour.region = command.id == CommandId::DEPTH_REGION;
        contour.points = toFloats(rest);
        target.depth->spec.contours.push_back(std::move(contour));
        out = target;
        return true;
    }

    // ------------------------------------------------------------------ resim
    if (target.type != ValueType::IMAGE || !target.image) {
        return fail(expression.nameRange, "'" + expression.text + "' " + typeName(target.type) + " üzerinde çağrılamaz.");
    }
    std::string error;
    switch (command.id) {
        case CommandId::SAVE: {
            std::string savePath = string(0);
            if (!resolve(savePath, true, expression.arguments.front()->range)) return false;
            fs::path destination = fromUtf8(savePath);
            const std::string format = !string(1).empty() ? string(1) : formatOf(destination);
            if (!destination.has_extension()) {
                // Klasör: kaynağın adı + formatın uzantısı
                std::error_code ignored;
                fs::create_directories(destination, ignored);
                const fs::path name = target.sourcePath.empty() ? fs::path("cikti") : fromUtf8(target.sourcePath).stem();
                destination /= name;
                destination += formatExtension(format);
            }
            if (!backend.save(target.image->handle, toUtf8(destination), format, static_cast<int>(number(2)), string(3), error)) {
                return fail(expression.nameRange, "Kaydedilemedi: " + toUtf8(destination) + " (" + error + ")");
            }
            if (callbacks.print) callbacks.print("Kaydedildi: " + toUtf8(destination));
            out = target;
            return true;
        }
        case CommandId::ADD_TEXT: {
            if (!given(0) || byParameter[0]->type != ValueType::TEXT) return fail(expression.nameRange, "metin bekleniyor.");
            if (!backend.composeText(target.image->handle, *byParameter[0]->textLayer, transforms, error)) {
                return fail(expression.nameRange, "Metin eklenemedi: " + error);
            }
            out = target;
            return true;
        }
        case CommandId::LUT_SAVE: {
            std::string path = string(0);
            if (!resolve(path, true, expression.arguments.front()->range)) return false;
            fs::path destination = fromUtf8(path);
            if (!destination.has_extension()) destination += ".cube";
            const std::string title = given(1) ? string(1) : toUtf8(destination.stem());
            if (!backend.saveLut(target.image->handle, toUtf8(destination), title, error)) {
                return fail(expression.nameRange, "LUT kaydedilemedi: " + error);
            }
            if (callbacks.print) callbacks.print("Kaydedildi: " + toUtf8(destination));
            out = target;
            return true;
        }
        case CommandId::DEPTH_MAP: {
            out = Value{};
            out.type = ValueType::DEPTH;
            out.depth = std::make_shared<DepthBox>();
            out.depth->source = wrap(backend.copy(target.image->handle));
            out.depth->spec.estimatedFrom = out.depth->source->handle;
            return true;
        }
        case CommandId::SIMILAR_COLOR:
        case CommandId::COLOR_MASK: {
            ColorMaskRequest request;
            request.fromPoint = command.id == CommandId::SIMILAR_COLOR;
            if (request.fromPoint) {
                request.x = f(0);
                request.y = f(1);
                request.contiguous = number(3) != 0.0;
                if (request.x < 0.0f || request.y < 0.0f || request.x > 1.0f || request.y > 1.0f) {
                    return fail(expression.nameRange, "'" + expression.text + "' noktası 0-1 aralığında olmalı.");
                }
            } else {
                for (int c = 0; c < 3; ++c) request.color[c] = channel(number(c));
                request.contiguous = false;
            }
            request.tolerance = std::clamp(f(request.fromPoint ? 2 : 3) / 100.0f, 0.0f, 1.0f);
            MaskRef mask = backend.colorMask(target.image->handle, request, error);
            if (!mask) return fail(expression.nameRange, "'" + expression.text + "' başarısız: " + error);
            out = Value{};
            out.type = ValueType::MASK;
            out.mask = std::move(mask);
            return true;
        }
        case CommandId::ILLUMINATE:
        case CommandId::AMBIENT:
        case CommandId::SHADOW_STRENGTH:
        case CommandId::PORTRAIT_LIGHT:
            return fail(expression.nameRange, "'" + expression.text + "' yalnızca yak(…) zincirinde kullanılır.");
        default:
            break;
    }

    if ((command.id == CommandId::MOTION || command.id == CommandId::MOTION_COLOR || command.id == CommandId::MOTION_ARROWS ||
         command.id == CommandId::NORMAL_MAP) && !previousImage) {
        // İlk resimde önceki yok: hareket sıfırdır; işlem atlanır.
        out = target;
        if (!command.mutates) out.image = wrap(backend.copy(target.image->handle));
        return true;
    }

    // Dosyadan LUT: yol, diğer dosyalar gibi izin denetiminden geçer. Paket ve klasör başvuruları yol değildir.
    const auto resolveLut = [&](std::string& reference, const SourceRange& range) {
        if (reference.rfind("kullanici/", 0) == 0 || !hasExtension(reference, ".cube")) return true;
        return resolve(reference, false, range);
    };

    CallArguments arguments;
    arguments.previous = previousImage ? previousImage->handle : NO_IMAGE;
    arguments.rest = rest;
    arguments.restTexts = std::move(restTexts);
    arguments.mask = restMask;
    arguments.transforms = transforms;
    for (std::string& text : arguments.restTexts) {
        const std::size_t equals = text.find('=');
        if (equals == std::string::npos) continue;
        std::string value = text.substr(equals + 1);
        if (!resolveLut(value, expression.range)) return false;
        text = text.substr(0, equals + 1) + value;
    }
    for (std::size_t p = 0; p < parameterCount; ++p) {
        const Value* value = byParameter[p];
        arguments.numbers.push_back(number(p));
        arguments.strings.push_back(value != nullptr ? value->text : std::string());
        arguments.images.push_back(value != nullptr && value->type == ValueType::IMAGE && value->image ? value->image->handle : NO_IMAGE);
        if (value != nullptr && value->type == ValueType::MASK) arguments.mask = value->mask;
    }

    if (command.id == CommandId::LUT && !resolveLut(arguments.strings[0], expression.arguments.front()->range)) return false;

    if (command.id == CommandId::LAYER && !resolve(arguments.strings[0], false, expression.arguments.front()->range)) return false;

    const ImageHandle result = backend.apply(command.id, target.image->handle, arguments, error);
    if (result == NO_IMAGE) return fail(expression.nameRange, "'" + expression.text + "' başarısız: " + error);

    if (result == target.image->handle) {
        out = target;
    } else {
        out = Value{};
        out.type = ValueType::IMAGE;
        out.image = wrap(result);
        out.sourcePath = target.sourcePath;
    }
    return true;
}

} // namespace Kscript
