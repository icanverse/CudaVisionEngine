#pragma once
#include "imgui.h"

#include <vector>

#include "Data/ProjectData.h"

// Çalışma alanı açıkken başlangıç penceresinin yerini alan çentik.
// Çalışma alanının bulunduğu ekranın üst ortasına yapışır; üzerine gelinince
// aşağı doğru genişleyip son projeleri listeler.
class NotchPanel {
public:
    struct Result {
        bool homeRequested = false;     // başlangıç ekranını geri aç
        int openProjectId = -1;         // listeden seçilen proje
    };

    // hostViewportId: çentiğin hangi ekranda duracağını belirleyen pencere (çalışma alanı).
    Result render(ImGuiID hostViewportId, unsigned int logoTextureId,
                  const Kdata::ProjectData& activeProject,
                  const std::vector<Kdata::ProjectData>& projects);

    // Çentik yeniden görünürken giriş animasyonu baştan oynar.
    void resetAnimation();

    // Başlangıç ekranına dönülürken çentik geri çekilir; tamamlanınca hasExited() true olur.
    void beginExit();
    void cancelExit();
    bool hasExited() const { return isExiting && appearProgress <= 0.0f; }

    // Kapalı çentiğin ekrandaki yeri (x, y, genişlik, yükseklik): başlangıç
    // penceresinin küçülerek aktığı hedef.
    static ImVec4 restingRect(ImGuiID hostViewportId);

private:
    bool isExiting = false;
    float appearProgress = 0.0f;    // 0 → 1, giriş animasyonu
    float expandProgress = 0.0f;    // 0 → 1, son projeler alanı
    float hoverTime = 0.0f;
    float leaveTime = 0.0f;
    bool isHovered = false;
    float logoAspect = 0.0f;        // logo dokusunun en/boy oranı (ilk kullanımda okunur)

    void* shapedWindow = nullptr;   // pencere şekli en son bu pencereye uygulandı
    int shapedWidth = 0;
    int shapedHeight = 0;

    void applyWindowShape(ImGuiViewport* viewport, int width, int height);
};
