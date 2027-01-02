#ifndef KIVILCIM_UI_PERSISTENCE_PROJECTSTORE_H
#define KIVILCIM_UI_PERSISTENCE_PROJECTSTORE_H

#include "Data/WorkspaceStateData.h"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace Kui {

    class AdjustmentPipeline;
    class LayerStack;

    // Bir sayfanın GPU dışındaki tam kopyası: kayıttan okunmuş ya da etkin sayfadan indirilmiş.
    // Etkin olmayan, kaydedilmemiş değişikliği olan sayfa RAM'de bu haliyle bekler.
    struct PageSnapshot {
        struct Pixels {
            std::vector<unsigned char> rgba;   // satır 0 alt kenar
            int width = 0;
            int height = 0;
        };

        Kdata::LayerData layers;
        Kdata::CropData crop;
        Kdata::AdjustmentContext legacyAdjustments;    // eski kayıtların katmansız ayarları
        std::vector<Kutil::SelectionShape> selection;
        std::unordered_map<int, Pixels> pixels;         // piksel katmanları (katman kimliği)
        std::unordered_map<int, Pixels> masks;          // piksel maskeleri (Kdata::PixelMask::id; rgba yerine tek kanal)
        std::unordered_map<int, std::string> depth;     // fiziksel katmanlar (DepthLayerDocument::save çıktısı)
        bool incomplete = false;                        // kayıttan okunurken bir parçası okunamadı

        [[nodiscard]] std::size_t byteSize() const;
    };

    // Başka bir belgeden aktarılmış, kaynağına bağlı içerik (sayfa klasöründe baglantilar.kvlcm).
    // layerId < 0: sayfanın kendisi (görseli kaynağın çizimidir); değilse piksel katmanı.
    struct PageLink {
        int layerId = -1;
        int sourceProject = 0;
        int sourcePage = 0;
        long long revision = 0;   // kaynak sayfanın son kaydının zamanı (aktarıldığı / yenilendiği an)
    };

    // Belgenin diskteki hali. DAMAGED: bir kısmı okunamıyor, kalanı açılır; ezilmeden önce yedeklenir.
    // NEWER: daha yeni bir Sırça yazmış; açılmaz ve üzerine yazılmaz.
    enum class DocumentState { OK, DAMAGED, NEWER };

    // Projenin klasöründeki künyesi (kunye.kvlcm): liste silinse de adı bulunur.
    struct ProjectLabel {
        std::string name;
        bool unlisted = false;   // kullanıcı kütüphaneden kalıcı sildi ya da eklememeyi seçti; kendiliğinden önerilmez
    };

    // Çalışma alanının diske kaydı.
    //
    // Klasör: <proje klasörü>/kivilcim_<id>/
    //   sayfalar.kvlcm         sayfa listesi (yoksa proje tek sayfadır: eski kayıtlar)
    //   kunye.kvlcm            projenin adı (ProjectLabel)
    //   proje.kvlcm            ilk sayfanın (kimlik 0) katman tanımları + ayarları (KvlcmSerializer, KVLCM_V2)
    //   katman_<id>.png        piksel katmanları (belge boyutunda RGBA)
    //   nesne_<id>.png         akıllı nesnelerin özgün görseli (kendi boyutunda RGBA)
    //   maske_<id>.png         katman ve ayar maskeleri (belge boyutunda gri; id: Kdata::PixelMask)
    //   derinlik_<id>.kdepth   fiziksel katmanlar (Kdepth::DepthLayerDocument::save)
    //   onizleme.png           sayfa şeridinin küçük resmi
    //   sayfa_<id>/            diğer sayfalar, aynı dosyalarla
    // Proje klasörü ProjectData::kvlcmDir'dir; boşsa varsayılan proje klasörü kullanılır.
    class ProjectStore {
    public:
        [[nodiscard]] static std::filesystem::path projectFolder(const Kdata::ProjectData& project);
        [[nodiscard]] static std::filesystem::path pageFolder(const Kdata::ProjectData& project, int pageId);
        [[nodiscard]] static bool exists(const Kdata::ProjectData& project);

        // Bütün sayfaların tanımlarını ve içerik dosyalarının başlıklarını okur (görüntüler çözülmez).
        // Üzerine yazılacak her belge önce buradan geçer.
        [[nodiscard]] static DocumentState inspect(const Kdata::ProjectData& project);
        // Proje klasörünü yanına, tarihli adla kopyalar; kopyanın yolu. Kopyalanamazsa boş.
        [[nodiscard]] static std::filesystem::path backup(const Kdata::ProjectData& project);

        // Etkin sayfayı (state.pages; liste boşsa kimlik 0) kaydeder.
        static bool save(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack);

        // pipeline hazır ve layerStack initialize edilmiş olmalıdır. Etkin sayfanın kaydını yükler; kayıt yoksa false.
        // incomplete: kayıt var ama tamamı yüklenemedi.
        static bool load(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline,
                         bool* incomplete = nullptr);

        // --- Sayfa kopyaları ---
        // Etkin sayfanın içeriğini indirir (piksel ve fiziksel katmanlar, tanımlar, kırpma, seçim).
        static bool capture(const Kdata::WorkspaceStateData& state, const LayerStack& layerStack, PageSnapshot& out);
        // Kopyayı klasöre yazar (proje.kvlcm + içerik dosyaları; artık dosyalar silinir).
        static bool write(const std::filesystem::path& folder, const Kdata::ProjectData& page, const PageSnapshot& snapshot);
        // Klasördeki kaydı okur; kayıt yoksa false.
        static bool read(const std::filesystem::path& folder, PageSnapshot& out);
        // Kopyayı etkin sayfaya kurar (load'ın ikinci yarısı). pipeline ve layerStack hazır olmalı.
        // Bir katman ya da maske kurulamadıysa false (kalanı kurulmuştur).
        static bool restore(Kdata::WorkspaceStateData& state, LayerStack& layerStack, const AdjustmentPipeline& pipeline,
                            const PageSnapshot& snapshot);

        // --- Künye ---
        // Kaydı olan projenin künyesini yazar (aynıysa dokunmaz). Kaydedilmemiş projede bir şey yapmaz.
        static bool saveLabel(const Kdata::ProjectData& project, bool unlisted = false);
        [[nodiscard]] static ProjectLabel loadLabel(const std::filesystem::path& projectFolder);

        // --- Sayfa listesi ---
        // Listeyi yazar (tek sayfalık listede de yazılır). Listede olmayan sayfa_<id> klasörleri silinir.
        static bool savePages(const Kdata::ProjectData& project, const Kdata::PagesData& pages);
        // Listeyi okur; dosya yoksa projenin kendisinden tek sayfa kurar (eski kayıtlar).
        static void loadPages(const Kdata::ProjectData& project, Kdata::PagesData& pages, DocumentState* state = nullptr);
        // Ses dosyasını projenin sesler/ klasörüne kopyalar; kopyanın yolu (UTF-8). Hata: boş + ileti.
        static std::string importAudio(const Kdata::ProjectData& project, const std::string& sourceUtf8, std::string& error);

        // Sayfa şeridinin küçük resmi (satır 0 alt kenar). Yoksa boş.
        // Bağlantılar (sayfa klasöründe). Boş liste dosyayı kaldırır.
        static std::vector<PageLink> loadLinks(const std::filesystem::path& folder);
        static bool saveLinks(const std::filesystem::path& folder, const std::vector<PageLink>& links);
        // Sayfanın son kaydının sürümü (proje.kvlcm zamanı; kayıt yoksa 0).
        [[nodiscard]] static long long pageRevision(const Kdata::ProjectData& project, int pageId);

        static bool savePreview(const std::filesystem::path& folder, const std::vector<unsigned char>& rgba, int width, int height);
        static std::vector<unsigned char> loadPreview(const std::filesystem::path& folder, int& width, int& height);
    };

} // namespace Kui

#endif // KIVILCIM_UI_PERSISTENCE_PROJECTSTORE_H
