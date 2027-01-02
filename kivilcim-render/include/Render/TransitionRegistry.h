#ifndef KIVILCIM_RENDER_RENDER_TRANSITIONREGISTRY_H
#define KIVILCIM_RENDER_RENDER_TRANSITIONREGISTRY_H

#include "Platform/Locale.h"
#include "Render/AdjustmentRegistry.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Krender {

    // Yönlü geçişlerde hareketin yönü (manifestte YONLU). Sayısal değer çekirdeğe geçer.
    enum class TransitionDirection { LEFT = 0, RIGHT = 1, UP = 2, DOWN = 3 };

    const char* directionKeyword(TransitionDirection direction);   // sol, sag, yukari, asagi
    bool parseDirection(const std::string& word, TransitionDirection& direction);

    // Sayfanın karedeki yeri. Koordinatlar normalize, v = 0 alt kenar. frame: sayfanın kareye sığdırılmış
    // dikdörtgeni (dışı siyah); source: dokunun gösterilen (kırpılmış) bölgesi.
    struct TransitionFit {
        float frame[4] = {0.0f, 0.0f, 1.0f, 1.0f};    // u0, v0, u1, v1
        float source[4] = {0.0f, 0.0f, 1.0f, 1.0f};

        // Oranı koruyarak ortalar. imageWidth / Height: kırpılmış bölgenin piksel boyutu.
        static TransitionFit contain(float imageWidth, float imageHeight, float frameWidth, float frameHeight);
    };

    // Çizilecek tek kare. from / to: normalize koordinatlı, doğrusal süzmeli CUDA dokuları (float4 okunur);
    // out: float4 (RGBA32F) CUDA yüzeyi, satır 0 alt kenar.
    struct TransitionFrame {
        std::uint64_t from = 0;
        std::uint64_t to = 0;
        std::uint64_t out = 0;
        int width = 0;
        int height = 0;
        TransitionFit fromFit;
        TransitionFit toFit;
        float progress = 0.0f;       // 0: yalnızca eski sayfa, 1: yalnızca yeni sayfa
        float seconds = 0.0f;        // geçişin başından beri geçen süre
        TransitionDirection direction = TransitionDirection::LEFT;
        AdjustmentValues values{};
    };

    // Sayfa geçişi: çekirdek eklentisinin GECIS katkısı. CUDA kaynağı ilk kullanımda derlenir.
    //
    //   GECIS solma "Solma" "Fade"
    //     ACIKLAMA "..." "..."
    //     KAYNAK kernels/gecisler.cu
    //     GIRIS solma                      # extern "C" __global__ void solma(KvTransition t, KvParams params)
    //     SURE 0.7                         # önerilen süre (saniye, 0.1-10)
    //     YONLU                            # isteğe bağlı: kullanıcı yön seçer
    //     PPTX fade                        # isteğe bağlı: PowerPoint karşılığı (yoksa fade yazılır)
    //     PARAMETRE ...                    # AYAR'daki gibi; "nötr" değer burada varsayılandır
    //   SON
    struct TransitionDefinition {
        std::string id;               // <eklenti kimliği>/<yerel kimlik>; belgede bu saklanır
        std::string nameTr;
        std::string nameEn;
        std::string descriptionTr;
        std::string descriptionEn;
        std::string pluginId;
        std::string iconFile;
        std::vector<ParameterDefinition> parameters;
        float duration = 0.7f;
        bool directional = false;
        std::string powerPoint;       // boş: karşılığı yok
        std::function<bool(const TransitionFrame&)> render;   // hata: false (eklenti "hatalı" işaretlenir)
        std::function<bool()> prepare;                        // önceden derle (gösterim takılmasın)

        [[nodiscard]] const std::string& description(bool english = Kcore::Locale::english()) const {
            return english && !descriptionEn.empty() ? descriptionEn : descriptionTr;
        }
        [[nodiscard]] const std::string& displayName(bool english = Kcore::Locale::english()) const {
            return english && !nameEn.empty() ? nameEn : nameTr;
        }
        [[nodiscard]] AdjustmentValues defaultValues() const;
    };

    // Geçişlerin kayıt defteri; tanım işaretçileri program boyunca geçerlidir.
    class TransitionRegistry {
    public:
        static bool add(TransitionDefinition definition);
        static void remove(const std::string& id);
        // Güncellenen eklentinin geçişlerini klasöründen yeniden okur (yeniden başlatmadan). Eski tanım işaretçileri geçerli kalır.
        static bool reload(const std::string& pluginId, std::string& error);
        [[nodiscard]] static const TransitionDefinition* find(const std::string& id);
        [[nodiscard]] static std::vector<const TransitionDefinition*> all();
    };

    // Editörde düzenlenen geçiş: kayıtlı değildir, kaynağı arka planda derlenir. Derleme sürerken ya da hata varken
    // son çalışan hali çizilir. Çekirdek bütün değerleri KvParams::tables'tan, probu values[0]'dan okur
    // (Knode::TransitionCodegen::preview). request dışındakiler CUDA bağlamı olan iş parçacığından çağrılır.
    class LiveTransition {
    public:
        LiveTransition();
        ~LiveTransition();
        LiveTransition(const LiveTransition&) = delete;
        LiveTransition& operator=(const LiveTransition&) = delete;

        void request(const std::string& source, const std::string& entry);
        bool update();                                       // her karede; yeni program yüklendiyse true
        bool setParameters(const std::vector<float>& values);

        [[nodiscard]] bool compiling() const;
        [[nodiscard]] bool ready() const;
        [[nodiscard]] bool isCurrent() const;                // istenen kaynak mı çiziliyor
        [[nodiscard]] const std::string& errorText() const;
        // TransitionRenderer ile çizmek için; bu nesne yaşadıkça geçerlidir. probe: MaterialCodegen::probeId ya da -1.
        [[nodiscard]] TransitionDefinition definition(int probe = -1) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

    // İki sayfa görüntüsünü GPU'da tutar ve geçiş karelerini çizer.
    // Tüm işlevler aynı (CUDA bağlamı olan) iş parçacığından çağrılır.
    class TransitionRenderer {
    public:
        enum class Slot { FROM = 0, TO = 1 };

        TransitionRenderer();
        ~TransitionRenderer();
        TransitionRenderer(const TransitionRenderer&) = delete;
        TransitionRenderer& operator=(const TransitionRenderer&) = delete;

        // RGBA 8 bit, satır 0 alt kenar. Hata: false.
        bool setImage(Slot slot, const unsigned char* rgba, int width, int height);
        [[nodiscard]] bool ready() const;

        // frame'in from / to alanları doldurulur; out çağırandan gelir (ör. OpenGL dokusunun yüzeyi).
        bool render(const TransitionDefinition& transition, TransitionFrame frame);
        // Kareyi belleğe çizer (başsız deneme, küçük önizleme). Sığdırma görüntü boyutlarından hesaplanır.
        // gpuMilliseconds: istenirse yalnızca çekirdeğin süresi (kopya hariç).
        bool renderToMemory(const TransitionDefinition& transition, TransitionFrame frame, std::vector<unsigned char>& rgba,
                            double* gpuMilliseconds = nullptr);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

} // namespace Krender

#endif // KIVILCIM_RENDER_RENDER_TRANSITIONREGISTRY_H
