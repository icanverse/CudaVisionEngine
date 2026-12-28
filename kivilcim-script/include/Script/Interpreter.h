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

    // Katman dönüşümünün bir adımı (yazıldığı sırayla uygulanır).
    struct LayerTransformStep {
        enum class Kind { AFFINE, PRESET, MESH };
        Kind kind = Kind::AFFINE;
        std::string preset;                 // PRESET: komuttaki ad
        // AFFINE: x, y, ölçekX, ölçekY, açı, eksenX, eksenY; PRESET: miktar; MESH: sol, üst, sağ, alt, 16 × (x, y)
        std::vector<float> values;
    };

    // Bir resim komutunun çalışma anı argümanları (türleri denetlenmiştir).
    struct CallArguments {
        std::vector<double> numbers;        // parametre sırasıyla (eksik isteğe bağlılar varsayılanla)
        std::vector<double> rest;           // değişken sayıdaki son parametrenin sayıları
        std::vector<std::string> restTexts; // değişken sayıdaki son parametrenin yazıları (ayar: "anahtar=değer")
        std::vector<std::string> strings;   // aynı indeksler; yazı olmayanlar boş
        std::vector<ImageHandle> images;    // aynı indeksler; resim olmayanlar NO_IMAGE
        MaskRef mask;                       // isteğe bağlı maske (yoksa boş: tüm resim)
        ImageHandle previous = NO_IMAGE;    // döngüde bir önceki resim (hareket için)
        std::vector<LayerTransformStep> transforms;   // katman komutu: konan resmin (ve maskesinin) dönüşümü
    };

    // Işıklandırma ayarları; < 0: motorun varsayılanı.
    struct IlluminateSettings {
        float ambient = -1.0f;
        float shadowStrength = -1.0f;
        float portrait = -1.0f;         // > 0: portre (yumuşak ışık)
    };

    // Görüntüden renge göre maske (benzerRenk, renkMaskesi).
    struct ColorMaskRequest {
        bool fromPoint = true;          // renk (x, y) noktasından alınır; değilse color
        float x = 0.5f;                 // normalize, sol üst köşe
        float y = 0.5f;
        float color[3] = {0.0f, 0.0f, 0.0f};
        float tolerance = 0.12f;        // 0-1
        bool contiguous = true;         // yalnızca noktaya bağlı alan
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
        virtual bool composeText(ImageHandle image, const TextSpec& text, const std::vector<LayerTransformStep>& transforms,
                                 std::string& error) = 0;
        // Fiziksel katmanın derinliğiyle ışıkları yakar.
        virtual bool illuminate(ImageHandle image, const DepthSpec& depth, const std::vector<LightSpec>& lights,
                                const IlluminateSettings& settings, std::string& error) = 0;
        // Fiziksel katmanı gri derinlik resmine çevirir (yakın açık). reference: boyut için
        // (NO_IMAGE: dosyanın / tahminin kendi boyutu).
        virtual ImageHandle depthToImage(const DepthSpec& depth, ImageHandle reference, std::string& error) = 0;

        virtual MaskRef colorMask(ImageHandle, const ColorMaskRequest&, std::string& error) {
            error = "renkle seçim burada kullanılamaz";
            return nullptr;
        }

        // LUT kafesi: tüm renkleri içeren resim ve onun .cube olarak kaydı.
        virtual ImageHandle createLutImage(int, std::string& error) { error = "LUT burada kullanılamaz"; return NO_IMAGE; }
        virtual bool saveLut(ImageHandle, const std::string&, const std::string&, std::string& error) {
            error = "LUT burada kullanılamaz";
            return false;
        }
    };

    // Eklenti betiklerinde açık belge (arayüz uygular; testler taklidiyle). Sayfalar kimlikle tutulur (sırası
    // değişse de aynı sayfa); numaralar 1'den başlar. Çağrılar betik iş parçacığından gelebilir: uygulayan taraf
    // okumaları anlık görüntüden yanıtlar, değişiklikleri ana iş parçacığına kuyruklar.
    class DocumentBackend {
    public:
        virtual ~DocumentBackend() = default;

        virtual int pageCount() = 0;
        virtual int activePageId() = 0;                       // belge yoksa -1
        virtual int pageIdAt(int number) = 0;                 // yoksa -1
        virtual int pageNumber(int pageId) = 0;               // sayfa yoksa 0
        virtual std::string pageName(int pageId) = 0;
        // Yeni sayfanın kimliği; hata: -1 + error. imagePathUtf8 boşsa boş sayfa.
        virtual int addPage(const std::string& imagePathUtf8, std::string& error) = 0;
        virtual bool goTo(int number, std::string& error) = 0;
        virtual bool movePage(int pageId, int number, std::string& error) = 0;
        virtual bool renamePage(int pageId, const std::string& name, std::string& error) = 0;
        virtual bool exportDocument(const std::string& pathUtf8, const std::string& format, std::string& error) = 0;

        // Sunum araçları; uygulamayan sunucu "kullanılamaz" der. Boş yol / kimlik kaldırır.
        virtual bool startShow(int, std::string& error) { return noPresentation(error); }
        virtual bool stopShow(std::string& error) { return noPresentation(error); }
        virtual bool showing() { return false; }
        virtual bool setMusic(const std::string&, double, std::string& error) { return noPresentation(error); }
        virtual bool setAutoAdvance(double, std::string& error) { return noPresentation(error); }
        virtual bool setSlideSize(int, int, std::string& error) { return noPresentation(error); }
        // seconds <= 0: geçişin kendi süresi; direction boş: sayfanın yönü korunur.
        virtual bool setTransition(int, const std::string&, double, const std::string&, std::string& error) { return noPresentation(error); }
        virtual std::string transitionId(int) { return {}; }
        virtual bool setPageSound(int, const std::string&, double, std::string& error) { return noPresentation(error); }

        // Eklenti ayarları: sayı ya da yazı. Yoksa false.
        virtual bool readSetting(const std::string& key, double& number, std::string& text, bool& isText) = 0;
        virtual void writeSetting(const std::string& key, double number, const std::string& text, bool isText) = 0;
        virtual void notify(const std::string& message) = 0;
        // Kullanıcıya dosya penceresi açtırır (açma ya da kaydetme). extensions: "png,jpg" (boş: hepsi).
        // İptal: boş yazı. Seçilen dosya betiğe izinli olur.
        virtual std::string pickFile(const std::string& title, const std::string& extensions, bool save) = 0;

    private:
        static bool noPresentation(std::string& error) {
            error = "sunum komutları burada kullanılamaz";
            return false;
        }
    };

    // Yüklü betikteki bir işleme / olaya dışarıdan verilen argüman.
    struct ScriptArgument {
        ValueType type = ValueType::NONE;   // NUMBER, STRING ya da PAGE (number: sayfa kimliği)
        double number = 0.0;
        std::string text;

        static ScriptArgument ofNumber(double value) { return {ValueType::NUMBER, value, {}}; }
        static ScriptArgument ofText(std::string value) { return {ValueType::STRING, 0.0, std::move(value)}; }
        static ScriptArgument ofPage(int pageId) { return {ValueType::PAGE, static_cast<double>(pageId), {}}; }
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
            // Verilirse her dosya yolu (oku, kaydet, döngü klasörü, sayfaEkle, disaAktar) buradan geçer: izin yoksa
            // false + error; izin varsa resolved kullanılacak yoldur (eklentide göreli yol paket klasörüne çözülür).
            std::function<bool(const std::string& path, bool write, std::string& resolved, std::string& error)> resolvePath;
        };

        struct Result {
            bool success = false;
            std::vector<Diagnostic> diagnostics;
            int processedImages = 0;
        };

        Interpreter(ImageBackend& backend, Callbacks callbacks);

        // Tek seferlik çalıştırma (toplu işlem): en dıştaki deyimler çalışır, sonra her şey bırakılır.
        Result run(std::string_view source, Language language);

        // Eklenti betikleri: açık belge (yoksa belge komutları hata verir). load'dan önce verilir.
        void setDocument(DocumentBackend* documentBackend) { document = documentBackend; }

        // Betiği denetler ve en dıştaki deyimleri bir kez çalıştırır; değişkenler, işlemler ve olaylar yüklü kalır.
        Result load(std::string_view source, Language language);
        [[nodiscard]] bool isLoaded() const { return loaded != nullptr; }
        [[nodiscard]] bool hasProcedure(const std::string& name) const;
        [[nodiscard]] bool hasEvent(const std::string& name) const;       // Türkçe ya da İngilizce ad
        // Yüklü betikteki işlemin parametre sayısı; işlem yoksa -1.
        [[nodiscard]] int procedureParameterCount(const std::string& name) const;
        // Yüklü betikteki işlemi çağırır. Argüman sayısı tutmalı.
        Result call(const std::string& procedure, const std::vector<ScriptArgument>& arguments);
        // Olayı tetikler; betikte bu olay yoksa bir şey yapmadan başarı döner.
        Result fire(const std::string& event, const std::vector<ScriptArgument>& arguments);
        void unload();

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
            // PAGE: number sayfa kimliğidir
        };
        using Scope = std::map<std::string, Value>;

        ImageBackend& backend;
        Callbacks callbacks;
        DocumentBackend* document = nullptr;
        std::unique_ptr<Analysis> loaded;                       // load ile yüklü betik (AST'yi yaşatır)
        std::map<std::string, const Statement*> procedures;     // yüklü betiğin işlemleri
        std::map<std::string, const Statement*> eventHandlers;  // Türkçe olay adı -> gövde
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
        bool resolve(std::string& path, bool write, const SourceRange& range);
        bool invoke(const Statement& procedure, std::vector<Value> arguments, const SourceRange& range);
        Result invokeLoaded(const Statement& procedure, const std::vector<ScriptArgument>& arguments);
        void resetGlobals();
        bool binary(const Expression& expression, Value& out);
        static bool truthy(const Value& value);
        std::string describe(const Value& value);
        bool callMethod(const Expression& expression, const Command& command, Value& target, Value& out,
                        const std::vector<LayerTransformStep>& transforms = {});
        // katman(…).buk(…).donustur(…): adımları toplar, katmanı onlarla bir kez koyar.
        bool placeTransformed(const Expression& expression, Value& out);
        bool illuminate(const Expression& expression, Value& out);
        bool convert(Value& value, ValueType to, const Value* reference, const SourceRange& range);
        Value detach(const Value& value);
        bool fail(const SourceRange& range, const std::string& message);
    };

} // namespace Kscript

#endif // KIVILCIM_SCRIPT_SCRIPT_INTERPRETER_H
