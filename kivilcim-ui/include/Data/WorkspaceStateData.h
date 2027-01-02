#pragma once
#include "ProjectData.h"
#include "LayerData.h"
#include "MaskData.h"
#include "RegionData.h"
#include "ToolData.h"
#include "EditorData.h"
#include "ColorToolData.h"
#include "AssistantData.h"
#include "ViewportData.h"
#include "HistoryData.h"
#include "ResourceData.h"
#include "PageData.h"
#include "Platform/Locale.h"
#include "PreferenceData.h"

namespace Kdata {

    struct WorkspaceStateData {

        // 1. Proje ve Katman Hiyerarşisi (Diske Kaydedilenler)
        ProjectData project;
        LayerData layers;

        // 2. Arayüz ve Görünüm (Ekranda Görülenler)
        ViewportData viewport;

        // 3. Etkileşim ve Araçlar (Kullanıcının O An Yaptıkları)
        ToolData tools;
        EditorData editors;
        SelectionData selection;        // aktif seçim (geri al / yinele geçmişine girer)
        CropData crop;                  // tahribatsız kırpma (projeyle kaydedilir)
        CanvasStroke stroke;            // tuvalin bu karedeki fırça / silgi girdisi (geçici)
        TextEditData textEdit;          // metin aracının düzenlediği katman
        ShapeEditData shapeEdit;        // şekil aracının seçili katmanı ve taslağı (geçici)
        GradientEditData gradientEdit;  // degrade aracı (geçici)
        ColorPickInput colorPick;       // renk seçicinin okuduğu yer (geçici)
        TransformEditData transformEdit; // dönüştürme aracı (geçici; dönüşüm katmandadır)
        MoveInput moveInput;            // taşıma aracının sürükleme girdisi (geçici)
        ColorSelectInput colorSelect;   // sihirli değnek tıklaması (geçici)
        MagneticLassoData magnetic;     // manyetik kement oturumu (geçici)
        ColorToolData colorTools;       // histogram, eğri / LUT düzenleyicileri (geçici)

        AssistantData assistant;        // kuş yardımcının ölçüm isteği (geçici)

        // 4. Sistem ve Bellek (Motorun Arka Planı)
        HistoryData history;
        ResourceData resources;
        PreferenceData preferences;

        // 5. Sayfalar (etkin sayfanın belgesi yukarıdakilerdir; project alanları etkin sayfayı gösterir)
        PagesData pages;
        DocumentTabsData documents;     // açık belgeler (sekmeler)


        bool showPreferences = false;
        bool themeToggleRequested = false;   // çalışma alanı üst barındaki tema butonu
        bool saveRequested = false;          // Dosya > Kaydet / Ctrl+S (MainUI işler)

        // Proje ayağa kalktığında ilk verilerle başlatılır
        WorkspaceStateData()
            : project(0, Kcore::tr("Yeni Kıvılcım Projesi")) {

            // Varsayılan bir arkaplan katmanı oluştur
            Layer bgLayer;
            bgLayer.id = 0;
            bgLayer.name = Kcore::tr("Arka plan");
            bgLayer.isBackground = true;
            layers.layers.push_back(bgLayer);
            layers.activeLayerIndex = 0;
        }

        // Uygulama genelinde durumu sıfırlamak için
        void resetState() {
            // Araçları ve Editörleri Sıfırla
            tools.activeCanvasTool = CanvasTool::NONE;
            tools.activeAdjustment.clear();
            tools.activePluginPanel.clear();
            tools.layerStylePanel = false;
            tools.lightEffectsPanel = false;
            editors.lightEffects = LightEffectsContext{};
            editors.activeEditor = ExclusiveEditor::NONE;

            // Katmanları Sıfırla
            layers.activeLayerIndex = -1;
            layers.layers.clear();

            // Seçim ve Maskeleri Sıfırla
            selection.clear();
            tools.retouchCtx.hasSource = tools.retouchCtx.hasOffset = false;
            crop.reset();
            textEdit = TextEditData{};
            shapeEdit = ShapeEditData{};
            gradientEdit = GradientEditData{};
            colorPick = ColorPickInput{};
            transformEdit = TransformEditData{};
            colorTools = ColorToolData{};

            // (Opsiyonel olarak viewport ve history de burada sıfırlanabilir)
            viewport = ViewportData{};
            history.currentStepIndex = -1;
        }
    };

}