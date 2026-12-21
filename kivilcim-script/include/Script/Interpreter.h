#ifndef KIVILCIM_SCRIPT_SCRIPT_INTERPRETER_H
#define KIVILCIM_SCRIPT_SCRIPT_INTERPRETER_H

#include "Script/Analyzer.h"
#include "Script/CommandRegistry.h"
#include "Script/ScriptValues.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Kscript {

    // Bir resim komutunun çalışma anı argümanları (türleri denetlenmiştir).
    struct CallArguments {
        std::vector<double> numbers;        // parametre sırasıyla (eksik isteğe bağlılar varsayılanla)
        std::vector<double> rest;           // değişken sayıdaki son parametrenin sayıları
        std::vector<std::string> strings;   // aynı indeksler; yazı olmayanlar boş
        std::vector<ImageHandle> images;    // aynı indeksler; resim olmayanlar NO_IMAGE
        MaskRef mask;                       // isteğe bağlı maske (yoksa boş: tüm resim)
        ImageHandle previous = NO_IMAGE;    // döngüde bir önceki resim (hareket için)
    };

    // Işıklandırma ayarları; < 0: motorun varsayılanı.
    struct IlluminateSettings {
        float ambient = -1.0f;
        float shadowStrength = -1.0f;
    };

    // Görüntü işlemlerinin yürütüldüğü arka uç. kivilcim-headless CUDA ile
    // uygular; testler CPU taklidiyle.
    class ImageBackend {
    public:
        virtual ~ImageBackend() = default;

        virtual ImageHandle load(const std::string& pathUtf8, std::string& error) = 0;
        // profile: "srgb" (boş da sRGB), "p3", "adobergb".
        virtual bool save(ImageHandle image, const std::string& pathUtf8, const std::string& format, int quality,
                          const std::string& profile, std::string& error) = 0;
        virtual ImageHandle copy(ImageHandle image) = 0;
        virtual void release(ImageHandle image) = 0;

        // mutates komutlar image'ı yerinde değiştirir ve image döner; analizler yeni resim döner.
        // Maske verilmişse etki yalnızca maskenin kapsadığı yere uygulanır. Hata: NO_IMAGE + error.
        virtual ImageHandle apply(CommandId command, ImageHandle image, const CallArguments& arguments, std::string& error) = 0;

        // Metin katmanını resmin üstüne çizer.
        virtual bool composeText(ImageHandle image, const TextSpec& text, std::string& error) = 0;
        // Fiziksel katmanın derinliğiyle ışıkları yakar.
        virtual bool illuminate(ImageHandle image, const DepthSpec& depth, const std::vector<LightSpec>& lights,
                                const IlluminateSettings& settings, std::string& error) = 0;
        // Fiziksel katmanı gri derinlik resmine çevirir (yakın açık). reference: boyut için
        // (NO_IMAGE: dosyanın / tahminin kendi boyutu).
        virtual ImageHandle depthToImage(const DepthSpec& depth, ImageHandle reference, std::string& error) = 0;
    };

    // Betiği çalıştırır. Önce Analyzer'dan geçer; hata varsa çalıştırmaz.
    // Resim, metin, ışık ve fiziksel katman değişkenleri yöntemlerle yerinde değişir;
    // "b = a" kopya alır, işlem parametreleri ise başvurudur (işlem çağıranın resmini değiştirir).
    // Döngü kaynağı klasördür: png / jpg / jpeg / bmp / tga dosyaları ada göre sıralı okunur.
    // kaydet(hedef): hedef uzantısızsa klasördür, dosya kaynağın adıyla yazılır.
    class Interpreter {
    public:
        struct Callbacks {
            std::function<void(const std::string&)> print;                    // yaz(...) ve ilerleme
            std::function<bool()> cancelled;                                   // true: dur
            std::function<void(int done, int total, const std::string&)> progress;
        };

        struct Result {
            bool success = false;
            std::vector<Diagnostic> diagnostics;
            int processedImages = 0;
        };

        Interpreter(ImageBackend& backend, Callbacks callbacks);

        Result run(std::string_view source, Language language);

    private:
        // Arka uç tutamağı: son başvuru gidince bırakılır.
        struct ImageSlot {
            ImageBackend* backend = nullptr;
            ImageHandle handle = NO_IMAGE;
            ImageSlot(ImageBackend* owner, ImageHandle image) : backend(owner), handle(image) {}
            ImageSlot(const ImageSlot&) = delete;
            ImageSlot& operator=(const ImageSlot&) = delete;
            ~ImageSlot() { if (handle != NO_IMAGE) backend->release(handle); }
        };
        using ImageRef = std::shared_ptr<ImageSlot>;

        struct DepthBox {
            DepthSpec spec;
            ImageRef source;            // tahmin kaynağının kopyası (spec.estimatedFrom)
        };

        struct Value {
            ValueType type = ValueType::NONE;
            double number = 0.0;
            std::string text;
            ImageRef image;
            std::string sourcePath;     // resim nereden okundu (kaydet için ad)
            std::shared_ptr<TextSpec> textLayer;
            std::shared_ptr<LightSpec> light;
            MaskRef mask;
            std::shared_ptr<DepthBox> depth;
        };
        using Scope = std::map<std::string, Value>;

        ImageBackend& backend;
        Callbacks callbacks;
        Scope globals;
        std::vector<Scope> frames;      // işlem çağrıları
        ImageRef previousImage;
        std::vector<Diagnostic> runtimeErrors;
        int processed = 0;
        int callDepth = 0;

        Scope& scope() { return frames.empty() ? globals : frames.back(); }
        const Value* lookup(const std::string& name) const;
        ImageRef wrap(ImageHandle handle) { return std::make_shared<ImageSlot>(&backend, handle); }

        bool execute(const Statement& statement);
        bool evaluate(const Expression& expression, Value& out);
        bool callFunction(const Expression& expression, Value& out);
        bool callProcedure(const Expression& expression, Value& out);
        bool callMethod(const Expression& expression, const Command& command, Value& target, Value& out);
        bool illuminate(const Expression& expression, Value& out);
        bool convert(Value& value, ValueType to, const Value* reference, const SourceRange& range);
        Value detach(const Value& value);
        bool fail(const SourceRange& range, const std::string& message);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_INTERPRETER_H
