#ifndef KIVILCIM_UI_ASSETSMANAGER_ICONMANAGER_H
#define KIVILCIM_UI_ASSETSMANAGER_ICONMANAGER_H

#include <unordered_map>

enum class Icon {
    /// Baz İkonlar
    Copy,
    Delete,
    Folder,
    Download,
    Export,
    File,
    Horizontal_3_Dot,
    Import,
    Recently,
    Save,
    Oversave,
    Share,
    Star,
    Upload,
    Vertical_3_Dot,

    /// Üst Araç Paneli

    // Baz Bar
    Undo,
    Redo,
    Turn_Left,
    Turn_Right,
    Zoom_In,
    Zoom_Out,
    Mirror_Horizontal,
    Mirror_Vertical,

    // Şekil Bar
    Circle,
    Line,
    Square,
    Vector,

    // Çizim Bar
    Erase,

    // Metin Bar
    Text_Size,
    Text_Color,

    /// Sol Araç Paneli
    Brush,
    Color,
    Crop,
    Move,
    Select_Region_Free,
    Select_Region_Rectangle,
    Text,

    /// Sağ Araç Paneli
    // Temel Araçlar
    Contrast,
    Temperature,

    /// Katmanlar Paneli
    // Katmanlar
    Layers_toDown,
    Layers,
    Layers_Add,
    Lock,
    Union,
    Visible,
    Hidden,
    Unlock,

    /// Onay / Iptal
    Accept,
    Cancel,

    /// Ayar Araclari
    Adjustment,
    Hue_Saturation,
    Exposure,
    Shadows_Highlights,
    Blur,
    Sharpen,

    /// Secim Modlari
    Select_New,
    Select_Add,
    Select_Subtract,
    Select_Intersect,

    /// Metin Bicimi
    Align_Left,
    Align_Center,
    Align_Right,
    Bold,
    Italic,

    /// Sekil Modu
    Shape_Stroke,
    Shape_Fill,

    /// Diger Araclar
    Magic_Wand,
    Scale,

    /// Pencere / Uygulama
    Window_Close,
    Window_Minimize,
    Window_Maximize,
    Window_Restore,
    Settings,
    Menu,
    Home,
    Search,
    Info,
    Help,
    Warning,
    Error,
    Notification,
    User,
    Fullscreen,
    Fullscreen_Exit,
    Pin,
    Panel_Left,
    Panel_Right,
    Keyboard,
    Globe,

    /// Genel Arayuz
    Add,
    Remove,
    Chevron_Up,
    Chevron_Down,
    Chevron_Left,
    Chevron_Right,
    Arrow_Up,
    Arrow_Down,
    Arrow_Left,
    Arrow_Right,
    Refresh,
    Filter,
    Sort,
    Link,
    Unlink,

    /// Dosya / Pano
    New_File,
    Open,
    Print,
    Duplicate,
    Rename,
    Image_File,
    Video_File,
    Scene_File,
    Project,
    Cut,
    Paste,

    /// Secim / Duzen
    Select_All,
    Deselect,
    Invert_Selection,
    Lasso_Polygon,
    Quick_Select,
    Transform,
    Rotate_Free,
    Group,
    Ungroup,
    Bring_Front,
    Send_Back,
    Align_Top,
    Align_Middle,
    Align_Bottom,

    /// Gorunum
    Grid,
    Ruler,
    Guides,
    Snap,
    Zoom_Fit,
    Zoom_Actual,
    Hand,
    Compare,
    Histogram,
    Navigator,
    Crosshair,

    /// Araclar
    Pencil,
    Pen,
    Swatches,
    Paint_Bucket,
    Gradient,
    Clone_Stamp,
    Healing,
    Smudge,
    Dodge,
    Burn,
    Sponge,
    Liquify,
    Perspective,
    Measure,
    Straighten,
    Red_Eye,

    /// Ayarlar / Filtreler
    Brightness,
    Saturation,
    Vibrance,
    Levels,
    Curves,
    Color_Balance,
    Gamma,
    Invert,
    Grayscale,
    Threshold,
    Posterize,
    Vignette,
    Noise,
    Denoise,
    Edge_Detect,
    Emboss,
    Retinex,
    Lut_3D,
    Color_Space,
    Color_Isolate,
    Color_Replace,
    Lens_Flare,

    /// Katman Islemleri
    Layer_Up,
    Layer_Delete,
    Layer_Duplicate,
    Layer_Merge,
    Mask,
    Blend_Mode,
    Opacity,
    Adjustment_Layer,

    /// Motor / 3B / Medya
    Optical_Flow,
    Depth_Map,
    Scene_3D,
    Material,
    Light,
    Camera,
    Particles,
    Node_Graph,
    Shader,
    Play,
    Pause,
    Stop,
    Record,
    Gpu,

    /// Metin Bicimi (genisletme)
    Text_Font,
    Text_Underline,
    Text_Strike,
    Text_Outline,
    Text_Shadow,
    Text_Spacing,
};

// Ikonun atlas icindeki UV dikdortgeni. Orijin texture'in ust-sol kosesidir.
struct IconUV {
    float u0 = 0.0f;
    float v0 = 0.0f;
    float u1 = 1.0f;
    float v1 = 1.0f;
};

// Tum arayuz ikonlari tek bir mipmap'li atlas texture'indan cizilir.
// Atlas ve yerlesimi lib-assets/icons/build_icons.py ile uretilir.
class IconManager {
public:
    static void initialize();
    static void shutdown();

    // Atlas texture kimligi; atlas yuklenemediyse 0.
    static unsigned int getAtlasTexture();

    // Ikon atlasta varsa UV dikdortgenini yazar ve true dondurur.
    static bool getUV(Icon id, IconUV& outUV);

private:
    static unsigned int atlasTexture;
    static std::unordered_map<Icon, IconUV> uvCache;
};

#endif // KIVILCIM_UI_ASSETSMANAGER_ICONMANAGER_H
