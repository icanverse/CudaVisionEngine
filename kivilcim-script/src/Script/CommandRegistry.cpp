#include "Script/CommandRegistry.h"

#include <algorithm>
#include <cctype>
#include <cstdio>

namespace Kscript {

namespace {

using K = CommandKind;
using C = CommandCategory;
using T = ValueType;

Parameter number(const char* turkish, const char* english, double fallback, bool optional = true) {
    return {turkish, english, T::NUMBER, optional, fallback};
}
Parameter text(const char* turkish, const char* english, bool optional = false) {
    return {turkish, english, T::STRING, optional, 0.0};
}
Parameter mask() {
    return {"maske", "mask", T::MASK, true, 0.0};
}
Parameter points() {
    return {"noktalar", "points", T::NUMBER, false, 0.0, true};
}
Parameter values() {
    return {"degerler", "values", T::ANY, false, 0.0, true};
}

// Resim ayarı / filtresi: isteğe bağlı maske son argümandır.
Command adjustment(CommandId id, C category, const char* turkish, const char* english, std::vector<Parameter> parameters,
                   const char* docTurkish, const char* docEnglish) {
    parameters.push_back(mask());
    return {id, K::METHOD, category, T::IMAGE, turkish, english, std::move(parameters), T::IMAGE, true, docTurkish, docEnglish};
}

Command method(CommandId id, C category, T target, const char* turkish, const char* english, std::vector<Parameter> parameters,
               T returns, bool mutates, const char* docTurkish, const char* docEnglish) {
    return {id, K::METHOD, category, target, turkish, english, std::move(parameters), returns, mutates, docTurkish, docEnglish};
}

Command function(CommandId id, C category, const char* turkish, const char* english, std::vector<Parameter> parameters,
                 T returns, const char* docTurkish, const char* docEnglish) {
    return {id, K::FUNCTION, category, T::NONE, turkish, english, std::move(parameters), returns, false, docTurkish, docEnglish};
}

std::vector<Command> buildCommands() {
    return {
        // ---------------------------------------------------------------- giriş / çıkış
        function(CommandId::READ, C::INPUT_OUTPUT, "oku", "read", {text("yol", "path")}, T::IMAGE,
                 "Dosyadan resim okur; .kdepth dosyası fiziksel katman olarak okunur.",
                 "Reads an image from a file; a .kdepth file is read as a depth layer."),
        function(CommandId::PRINT, C::INPUT_OUTPUT, "yaz", "print", {{"deger", "value", T::ANY, false, 0.0}}, T::NONE,
                 "Değeri çıktı paneline yazar.", "Writes a value to the output panel."),
        method(CommandId::SAVE, C::INPUT_OUTPUT, T::IMAGE, "kaydet", "save",
               {text("hedef", "target"), text("format", "format", true), number("kalite", "quality", 92.0),
                text("profil", "profile", true)},
               T::IMAGE, true,
               "Resmi kaydeder. Hedef klasörse aynı dosya adıyla yazılır. Format: png, png16, jpeg, webp, webp-kayipsiz, bmp, tga, "
               "tiff, tiff16, pdf (png16 / tiff16: 16 bit); verilmezse uzantıdan. Profil: srgb (varsayılan), p3, adobergb; png / jpeg / webp / tiff'e gömülür.",
               "Saves the image. If the target is a folder the original file name is kept. Format: png, png16, jpeg, webp, webp-lossless, bmp, tga, "
               "tiff, tiff16, pdf (png16 / tiff16: 16 bit); from the extension if omitted. Profile: srgb (default), p3, adobergb; embedded in png / jpeg / webp / tiff."),

        // ---------------------------------------------------------------- ayarlar
        method(CommandId::ADJUST, C::ADJUSTMENT, T::IMAGE, "ayar", "adjust", {text("kimlik", "id"), values()}, T::IMAGE, true,
               "Kayıt defterindeki bir ayarı uygular (yerleşik ya da eklenti). Değerler ayarın parametre sırasıyla; "
               "ya da \"anahtar=değer\" yazılarıyla verilir (eğri ve LUT yalnızca böyle); verilmeyenler etkisiz kalır. Son "
               "değer maske olabilir. Ör. foto.ayar(\"kivilcim.film/film_greni\", 0.4, 1.5), "
               "foto.ayar(\"kivilcim.renk/egriler\", \"rgb=0,0;0.3,0.2;1,1\").",
               "Applies an adjustment from the registry (built-in or plugin). Values follow the adjustment's parameter order; "
               "or are \"key=value\" texts (required for curves and LUTs); missing ones stay neutral. The last value may be "
               "a mask. E.g. photo.adjust(\"kivilcim.film/film_greni\", 0.4, 1.5), "
               "photo.adjust(\"kivilcim.renk/egriler\", \"rgb=0,0;0.3,0.2;1,1\")."),
        adjustment(CommandId::LEVELS, C::ADJUSTMENT, "seviye", "levels",
                   {number("siyah", "black", 0.0, false), number("beyaz", "white", 255.0), number("ortaTon", "midtone", 1.0),
                    text("kanal", "channel", true)},
                   "Seviyeler: siyah ve beyaz noktası (0 … 255), orta ton (0.1 … 9.99, 1 etkisiz). Kanal: rgb (varsayılan), "
                   "kirmizi, yesil, mavi.",
                   "Levels: black and white point (0 … 255), midtone (0.1 … 9.99, 1 = none). Channel: rgb (default), red, green, blue."),
        adjustment(CommandId::AUTO_LEVELS, C::ADJUSTMENT, "otoSeviye", "autoLevels", {number("kanalKanal", "perChannel", 0.0)},
                   "Siyah ve beyaz noktasını histogramdan bulur. kanalKanal 1 ise her kanal ayrı gerilir (renk sapmasını da giderir).",
                   "Finds the black and white points from the histogram. With perChannel 1 each channel is stretched on its own "
                   "(also removes a color cast)."),
        adjustment(CommandId::CURVE, C::ADJUSTMENT, "egri", "curve", {text("noktalar", "points"), text("kanal", "channel", true)},
                   "Ton eğrisi; noktalar 0-1 arasında \"giriş,çıkış;…\". Kanal: rgb (varsayılan), kirmizi, yesil, mavi, parlaklik. "
                   "Ör. foto.egri(\"0,0;0.25,0.2;0.75,0.82;1,1\").",
                   "Tone curve; points are \"input,output;…\" between 0 and 1. Channel: rgb (default), red, green, blue, luminance. "
                   "E.g. photo.curve(\"0,0;0.25,0.2;0.75,0.82;1,1\")."),
        adjustment(CommandId::HUE_CURVE, C::ADJUSTMENT, "tonEgri", "hueCurve", {text("tur", "kind"), text("noktalar", "points")},
                   "Renge göre eğri; yatay eksen renk çemberi (0-1 = 0-360°), 0.5 etkisiz. Tür: ton, doygunluk, parlaklik (tona göre), "
                   "doygunluk_doygunluk, parlaklik_doygunluk.",
                   "Curve by color; the horizontal axis is the hue circle (0-1 = 0-360°), 0.5 = none. Kind: hue, saturation, luminance "
                   "(by hue), saturation_saturation, luminance_saturation."),
        adjustment(CommandId::COLOR_RANGE, C::ADJUSTMENT, "renkAralik", "colorRange",
                   {text("renk", "color"), number("ton", "hue", 0.0), number("doygunluk", "saturation", 0.0),
                    number("parlaklik", "luminance", 0.0)},
                   "Tek renk aralığını ayarlar: ton (-60 … 60 derece), doygunluk ve parlaklık (-100 … 100). Renk: kirmizi, turuncu, "
                   "sari, yesil, turkuaz, mavi, mor, macenta.",
                   "Adjusts one color range: hue (-60 … 60 degrees), saturation and luminance (-100 … 100). Color: red, orange, yellow, "
                   "green, aqua, blue, purple, magenta."),
        adjustment(CommandId::LUT, C::ADJUSTMENT, "lut", "lut", {text("lut", "lut"), number("yogunluk", "strength", 1.0)},
                   "LUT uygular: .cube dosyası, paketteki LUT (\"kivilcim.lutlar/orman\") ya da LUT klasörünüzdeki dosya "
                   "(\"kullanici/ad.cube\").",
                   "Applies a LUT: a .cube file, a LUT from a package (\"kivilcim.lutlar/orman\") or a file in your LUT folder "
                   "(\"kullanici/name.cube\")."),
        function(CommandId::LUT_IMAGE, C::ADJUSTMENT, "lutResim", "lutImage", {number("boyut", "size", 33.0)}, T::IMAGE,
                 "Tüm renkleri içeren etkisiz kafes resmi. Üzerine ayarlar uygulanıp lutKaydet ile .cube yapılır.",
                 "Neutral lattice image holding all colors. Apply adjustments to it and write a .cube with saveLut."),
        method(CommandId::LUT_SAVE, C::ADJUSTMENT, T::IMAGE, "lutKaydet", "saveLut", {text("hedef", "target"), text("ad", "name", true)},
               T::IMAGE, true, "Kafes resmini (lutResim) .cube LUT olarak kaydeder.", "Saves the lattice image (lutImage) as a .cube LUT."),
        adjustment(CommandId::BRIGHTNESS, C::ADJUSTMENT, "parlak", "brightness", {number("miktar", "amount", 0.0, false)},
                   "Parlaklık ekler (-1 … 1, 0 etkisiz).", "Adds brightness (-1 … 1, 0 = none)."),
        adjustment(CommandId::CONTRAST, C::ADJUSTMENT, "kontrast", "contrast", {number("carpan", "factor", 1.0, false)},
                   "Kontrast çarpanı (0 … 2, 1 etkisiz).", "Contrast factor (0 … 2, 1 = none)."),
        adjustment(CommandId::SATURATION, C::ADJUSTMENT, "doygunluk", "saturation", {number("carpan", "factor", 1.0, false)},
                   "Doygunluk çarpanı (0 … 2, 1 etkisiz).", "Saturation factor (0 … 2, 1 = none)."),
        adjustment(CommandId::HUE, C::ADJUSTMENT, "ton", "hue", {number("derece", "degrees", 0.0, false)},
                   "Renk tonunu kaydırır (-180 … 180 derece).", "Shifts the hue (-180 … 180 degrees)."),
        adjustment(CommandId::EXPOSURE, C::ADJUSTMENT, "pozlama", "exposure", {number("ev", "ev", 0.0, false)},
                   "Pozlama (EV, -5 … 5).", "Exposure (EV, -5 … 5)."),
        adjustment(CommandId::GAMMA, C::ADJUSTMENT, "gama", "gamma", {number("gama", "gamma", 1.0, false)},
                   "Gama düzeltmesi (0.1 … 3, 1 etkisiz).", "Gamma correction (0.1 … 3, 1 = none)."),
        adjustment(CommandId::WHITE_BALANCE, C::ADJUSTMENT, "beyazDenge", "whiteBalance",
                   {number("sicaklik", "temperature", 0.0, false), number("renk", "tint", 0.0)},
                   "Beyaz dengesi: sıcaklık ve yeşil-mor renk tonu (-100 … 100).", "White balance: temperature and green-magenta tint (-100 … 100)."),
        adjustment(CommandId::SHADOWS, C::ADJUSTMENT, "koyuAlan", "shadows", {number("miktar", "amount", 0.0, false)},
                   "Koyu alanları açar / koyulaştırır (-1 … 1).", "Lifts or deepens shadows (-1 … 1)."),
        adjustment(CommandId::HIGHLIGHTS, C::ADJUSTMENT, "parlakAlan", "highlights", {number("miktar", "amount", 0.0, false)},
                   "Parlak alanları bastırır / artırır (-1 … 1).", "Recovers or boosts highlights (-1 … 1)."),

        // ---------------------------------------------------------------- filtreler
        adjustment(CommandId::BLUR, C::FILTER, "flu", "blur", {number("yaricap", "radius", 2.0)},
                   "Kutu bulanıklığı (yarıçap piksel).", "Box blur (radius in pixels)."),
        adjustment(CommandId::GAUSSIAN_BLUR, C::FILTER, "gaussFlu", "gaussianBlur", {}, "5×5 Gauss bulanıklığı.", "5×5 Gaussian blur."),
        adjustment(CommandId::SHARPEN, C::FILTER, "keskin", "sharpen", {number("miktar", "amount", 1.0)},
                   "Keskinleştirir (0 … 2).", "Sharpens (0 … 2)."),
        adjustment(CommandId::EMBOSS, C::FILTER, "kabartma", "emboss", {}, "Kabartma etkisi.", "Emboss effect."),
        adjustment(CommandId::RETINEX, C::FILTER, "retinex", "retinex", {number("guc", "strength", 1.0)},
                   "Retinex ile aydınlatma dengeleme.", "Retinex illumination balancing."),

        // ---------------------------------------------------------------- lens
        method(CommandId::PERSPECTIVE, C::FILTER, T::IMAGE, "perspektif", "perspective",
               {number("dikey", "vertical", 0.0), number("yatay", "horizontal", 0.0), number("aci", "angle", 0.0),
                number("kirp", "crop", 1.0), number("olcek", "scale", 1.0)},
               T::IMAGE, true,
               "Birbirine yaklaşan dikey / yatay çizgileri (-100 … 100) ve eğikliği (derece, artı: saat yönü) düzeltir. kirp 0 ise boş kenarlar siyah kalır.",
               "Fixes converging vertical / horizontal lines (-100 … 100) and tilt (degrees, positive: clockwise). With crop 0 empty edges stay black."),
        method(CommandId::DISTORTION, C::FILTER, T::IMAGE, "bozulmaDuzelt", "fixDistortion",
               {number("bozulma", "distortion", 0.0), number("kirmizi", "red", 0.0), number("mavi", "blue", 0.0), number("kirp", "crop", 1.0)},
               T::IMAGE, true,
               "Lens bozulmasını (-100 … 100, artı fıçıyı düzeltir) ve kırmızı / mavi renk saçaklarını elle düzeltir.",
               "Manually fixes lens distortion (-100 … 100, positive fixes barrel) and red / blue color fringes."),
        method(CommandId::LENS_PROFILE, C::FILTER, T::IMAGE, "lensProfili", "lensProfile",
               {text("lens", "lens", true), number("odak", "focal", 0.0), number("diyafram", "aperture", 0.0)},
               T::IMAGE, true,
               "Lensin ölçülmüş bozulmasını, renk sapmasını ve köşe kararmasını düzeltir. Lens verilmezse fotoğrafın çekim bilgisinden bulunur. "
               "Ör. foto.lensProfili(), foto.lensProfili(\"FE 28-70mm f/3.5-5.6 OSS\", 28, 4).",
               "Corrects the measured distortion, fringing and vignetting of the lens. Without a name the lens is found from the photo's "
               "metadata. E.g. photo.lensProfile(), photo.lensProfile(\"FE 28-70mm f/3.5-5.6 OSS\", 28, 4)."),
        adjustment(CommandId::DENOISE, C::FILTER, "gurultuAzalt", "denoise",
                   {number("parlaklik", "luminance", 30.0), number("renk", "color", 30.0), number("ayrinti", "detail", 50.0)},
                   "Parlaklık ve renk gürültüsünü azaltır (0 … 100); ayrıntı yükseldikçe doku korunur.",
                   "Reduces luminance and color noise (0 … 100); a higher detail keeps more texture."),

        // ---------------------------------------------------------------- analiz
        method(CommandId::EDGES, C::ANALYSIS, T::IMAGE, "kenarBul", "edges", {}, T::IMAGE, false,
               "Kenar haritası döndürür (resim değişmez).", "Returns an edge map (image unchanged)."),
        method(CommandId::SOBEL_X, C::ANALYSIS, T::IMAGE, "sobelX", "sobelX", {}, T::IMAGE, false,
               "Yatay Sobel türevi.", "Horizontal Sobel derivative."),
        method(CommandId::SOBEL_Y, C::ANALYSIS, T::IMAGE, "sobelY", "sobelY", {}, T::IMAGE, false,
               "Dikey Sobel türevi.", "Vertical Sobel derivative."),
        method(CommandId::DEPTH_MAP, C::ANALYSIS, T::IMAGE, "mesafeHarita", "depthMap", {}, T::DEPTH, false,
               "Tahmini derinlik: fiziksel katman döndürür (yakın açık, uzak koyu).", "Estimated depth: returns a depth layer (near bright, far dark)."),
        method(CommandId::MOTION, C::ANALYSIS, T::IMAGE, "hareket", "motion", {number("guc", "strength", 1.0)}, T::IMAGE, false,
               "Döngüdeki önceki resme göre hareket haritası.", "Motion map relative to the previous image in the loop."),

        // ---------------------------------------------------------------- görselleştirme
        method(CommandId::MOTION_COLOR, C::VISUALIZATION, T::IMAGE, "hareketRenk", "motionColor", {number("guc", "intensity", 1.0)},
               T::IMAGE, true, "Hareketi renk alanı olarak boyar.", "Paints motion as a color field."),
        method(CommandId::MOTION_ARROWS, C::VISUALIZATION, T::IMAGE, "hareketOk", "motionArrows", {number("guc", "intensity", 1.0)},
               T::IMAGE, true, "Hareketi oklarla gösterir.", "Shows motion as arrows."),
        method(CommandId::NORMAL_MAP, C::VISUALIZATION, T::IMAGE, "normalHarita", "normalMap", {number("guc", "intensity", 1.0)},
               T::IMAGE, true, "Hareketi normal haritası olarak boyar.", "Paints motion as a normal map."),

        // ---------------------------------------------------------------- renk
        adjustment(CommandId::SELECT_COLOR, C::COLOR, "renkSec", "selectColor",
                   {number("ton", "hue", 0.0, false), number("tolerans", "tolerance", 20.0)},
                   "Yalnızca seçilen tonu renkli bırakır, gerisini griye çevirir.", "Keeps only the chosen hue in color, the rest turns gray."),
        adjustment(CommandId::RECOLOR, C::COLOR, "boya", "recolor",
                   {number("ton", "hue", 0.0, false), number("tolerans", "tolerance", 20.0, false), number("yeniTon", "newHue", 0.0, false)},
                   "Seçilen tonu yeni tona boyar.", "Repaints the chosen hue with a new hue."),

        // ---------------------------------------------------------------- birleştirme ve geometri
        adjustment(CommandId::BLEND, C::COMPOSE, "harmanla", "blend",
                   {{"harita", "map", T::IMAGE, false, 0.0}, number("oran", "amount", 0.5), text("kip", "mode", true)},
                   "Başka bir resmi / haritayı (fiziksel katman dahil) orana göre karıştırır. Kip (karışım modu): normal, cozulme, "
                   "koyulastir, carp, renkYakma, dogrusalYakma, koyuRenk, aciklastir, ekran, renkSoldurma, ekleme, acikRenk, kaplama, "
                   "yumusakIsik, sertIsik, canliIsik, dogrusalIsik, noktaIsik, sertKarisim, fark, dislama, cikar, bol, ton, doygunluk, "
                   "renk, parlaklik.",
                   "Mixes another image / map (including a depth layer) by amount. Mode (blend mode): normal, dissolve, darken, multiply, "
                   "colorBurn, linearBurn, darkerColor, lighten, screen, colorDodge, linearDodge, lighterColor, overlay, softLight, "
                   "hardLight, vividLight, linearLight, pinLight, hardMix, difference, exclusion, subtract, divide, hue, saturation, "
                   "color, luminosity."),
        adjustment(CommandId::LAYER, C::COMPOSE, "katman", "layer",
                   {text("dosya", "file"), number("opaklik", "opacity", 1.0), text("kip", "mode", true)},
                   "Resim dosyasını saydamlığıyla birlikte katman olarak üste koyar (resmin boyutuna uydurulur). Kipler harmanla ile "
                   "aynıdır. Ör. foto.katman(\"logo.png\", 0.8, \"carp\").",
                   "Puts an image file on top as a layer, keeping its transparency (fitted to the image size). Modes are the same as "
                   "blend. E.g. photo.layer(\"logo.png\", 0.8, \"multiply\")."),
        method(CommandId::CROP, C::COMPOSE, T::IMAGE, "kes", "crop",
               {number("sol", "left", 0.0, false), number("ust", "top", 0.0, false), number("sag", "right", 1.0, false), number("alt", "bottom", 1.0, false)},
               T::IMAGE, true, "Kırpar; kenarlar 0-1 aralığında (sol üst köşe orijin).", "Crops; edges in 0-1 (top-left origin)."),
        method(CommandId::RESIZE, C::COMPOSE, T::IMAGE, "boyut", "resize", {number("oran", "scale", 1.0, false)}, T::IMAGE, true,
               "Ölçekler (0.5 yarı, 2 iki kat).", "Scales (0.5 half, 2 double)."),

        // ---------------------------------------------------------------- rötuş
        method(CommandId::CLONE, C::COMPOSE, T::IMAGE, "klonla", "clone",
               {{"maske", "mask", T::MASK, false, 0.0}, number("kaymaX", "offsetX", 0.0, false), number("kaymaY", "offsetY", 0.0, false)},
               T::IMAGE, true,
               "Maskenin gösterdiği yere, kayma kadar ötedeki pikselleri kopyalar (kayma resmin genişliğine / yüksekliğine oranla). "
               "Ör. foto.klonla(elips(0.4, 0.4, 0.5, 0.5), 0.2, 0).",
               "Copies the pixels found at the given offset into the masked area (offset as a fraction of width / height). "
               "E.g. photo.clone(ellipse(0.4, 0.4, 0.5, 0.5), 0.2, 0)."),
        method(CommandId::HEAL, C::COMPOSE, T::IMAGE, "iyilestir", "heal",
               {{"maske", "mask", T::MASK, false, 0.0}, number("kaymaX", "offsetX", 0.0), number("kaymaY", "offsetY", 0.0)},
               T::IMAGE, true,
               "Leke giderir: dokuyu kayma kadar öteden alır, rengi maskenin çevresine uydurur. Kayma verilmezse kaynak kendiliğinden bulunur.",
               "Removes a blemish: takes texture from the given offset and matches the color around the mask. Without an offset the "
               "source is found automatically."),
        method(CommandId::CONTENT_FILL, C::COMPOSE, T::IMAGE, "icerikDoldur", "contentFill",
               {{"maske", "mask", T::MASK, false, 0.0}, number("genislet", "expand", 4.0), number("renkUyumu", "colorMatch", 1.0),
                number("tohum", "seed", 1.0)},
               T::IMAGE, true,
               "Maskenin gösterdiği yeri çevresindeki içerikle doldurur. Genişlet: maske bu kadar piksel büyütülür. Renk uyumu 0-1. "
               "Tohum değişince başka bir sonuç denenir.",
               "Fills the masked area with content from its surroundings. Expand: grows the mask by this many pixels. Color match 0-1. "
               "A different seed tries another result."),

        // ---------------------------------------------------------------- katmanlar
        method(CommandId::ADD_TEXT, C::COMPOSE, T::IMAGE, "ekle", "add", {{"metin", "text", T::TEXT, false, 0.0}}, T::IMAGE, true,
               "Metin katmanını resmin üstüne çizer.", "Draws a text layer onto the image."),
        method(CommandId::TRANSFORM, C::COMPOSE, T::IMAGE, "donustur", "transform",
               {number("x", "x", 0.0), number("y", "y", 0.0), number("olcekX", "scaleX", 1.0), number("olcekY", "scaleY", 1.0),
                number("aci", "angle", 0.0), number("eksenX", "pivotX", 0.5), number("eksenY", "pivotY", 0.5)},
               T::IMAGE, true,
               "Konan katmanı kaydırır (0-1), ölçekler (1 aynı, eksi değer aynalar) ve döndürür (derece, saat yönü). Yalnızca "
               "katman(…) ya da ekle(…) ardından; birden çok kez yazılırsa sırayla uygulanır. olcekY verilmezse olcekX. "
               "Ör. foto.katman(\"logo.png\").donustur(0.2, 0.1, 0.5, 0.5, 15).",
               "Moves (0-1), scales (1 = same, negative mirrors) and rotates (degrees, clockwise) the placed layer. Only after "
               "layer(…) or add(…); repeated calls apply in order. scaleY defaults to scaleX. "
               "E.g. photo.layer(\"logo.png\").transform(0.2, 0.1, 0.5, 0.5, 15)."),
        method(CommandId::WARP, C::COMPOSE, T::IMAGE, "buk", "warp", {text("bicim", "shape"), number("miktar", "amount", 0.5)}, T::IMAGE, true,
               "Konan katmanı hazır biçimde büker: yay, kemer, dalga, siskin, buzuk, bayrak, burgu. Miktar -1 … 1. Yalnızca "
               "katman(…) ya da ekle(…) ardından. Ör. foto.ekle(yazi).buk(\"yay\", 0.4).",
               "Warps the placed layer: arc, arch, wave, bulge, pinch, flag, twist. Amount -1 … 1. Only after layer(…) or add(…). "
               "E.g. photo.add(text).warp(\"arc\", 0.4)."),
        method(CommandId::WARP_POINTS, C::COMPOSE, T::IMAGE, "bukNokta", "warpPoints",
               {number("sol", "left", 0.0, false), number("ust", "top", 0.0, false), number("sag", "right", 1.0, false),
                number("alt", "bottom", 1.0, false), points()},
               T::IMAGE, true,
               "Konan katmanı 4×4 noktalı yüzeyle büker: önce kutu (0-1), sonra yukarıdan aşağıya satır satır 16 noktanın x, y'si.",
               "Warps the placed layer with a 4×4 point surface: the box (0-1), then x, y of 16 points row by row from the top."),
        method(CommandId::ILLUMINATE, C::LIGHT, T::IMAGE, "yak", "illuminate",
               {{"fiziksel", "depth", T::DEPTH, false, 0.0}, {"isiklar", "lights", T::LIGHT, false, 0.0, true}}, T::IMAGE, true,
               "Fiziksel katmanın derinliğiyle ışıkları yakar. Ardından .ortam() ve .golge() ile ayarlanır.",
               "Lights the image using the depth layer. Follow with .ambient() and .shadowStrength()."),
        method(CommandId::AMBIENT, C::LIGHT, T::IMAGE, "ortam", "ambient", {number("miktar", "amount", 0.45, false)}, T::IMAGE, true,
               "Işık almayan yerin aydınlığı (yak'tan hemen sonra; 1 değişmez).", "Brightness of unlit areas (right after illuminate; 1 = unchanged)."),
        method(CommandId::SHADOW_STRENGTH, C::LIGHT, T::IMAGE, "golge", "shadowStrength", {number("koyuluk", "strength", 0.8, false)},
               T::IMAGE, true, "Derinlikten düşen gölgenin koyuluğu (yak'tan hemen sonra; 0 gölge yok).",
               "Strength of depth shadows (right after illuminate; 0 = none)."),
        method(CommandId::PORTRAIT_LIGHT, C::LIGHT, T::IMAGE, "portre", "portrait", {number("acik", "on", 1.0)}, T::IMAGE, true,
               "Yüz için yumuşak ışık (yak'tan hemen sonra): küçük girinti çıkıntılar yok sayılır. 0 kapatır.",
               "Soft light for faces (right after illuminate): small bumps are ignored. 0 turns it off."),

        // ---------------------------------------------------------------- metin
        method(CommandId::TEXT_POSITION, C::TEXT, T::TEXT, "konum", "position", {number("x", "x", 0.1, false), number("y", "y", 0.1, false)},
               T::TEXT, true, "Konum (0-1, sol üst köşe orijin).", "Position (0-1, top-left origin)."),
        method(CommandId::TEXT_SIZE, C::TEXT, T::TEXT, "boyut", "size", {number("punto", "points", 48.0, false)}, T::TEXT, true,
               "Yazı boyutu (görüntü pikseli).", "Font size (image pixels)."),
        method(CommandId::TEXT_FONT, C::TEXT, T::TEXT, "font", "font", {text("aile", "family")}, T::TEXT, true,
               "Font ailesi (ör. \"Inter\", \"Segoe UI\").", "Font family (e.g. \"Inter\", \"Segoe UI\")."),
        method(CommandId::TEXT_COLOR, C::TEXT, T::TEXT, "renk", "color",
               {number("k", "r", 255.0, false), number("y", "g", 255.0, false), number("m", "b", 255.0, false), number("opaklik", "alpha", 255.0)},
               T::TEXT, true, "Renk (0-255).", "Color (0-255)."),
        method(CommandId::TEXT_BOLD, C::TEXT, T::TEXT, "kalin", "bold", {}, T::TEXT, true, "Kalın yazı.", "Bold."),
        method(CommandId::TEXT_ITALIC, C::TEXT, T::TEXT, "italik", "italic", {}, T::TEXT, true, "İtalik yazı.", "Italic."),
        method(CommandId::TEXT_ALIGN, C::TEXT, T::TEXT, "hiza", "align", {text("yon", "side")}, T::TEXT, true,
               "Hizalama: \"sol\", \"orta\", \"sag\" (left / center / right).", "Alignment: \"left\", \"center\", \"right\"."),
        method(CommandId::TEXT_WIDTH, C::TEXT, T::TEXT, "genislik", "width", {number("genislik", "width", 0.5, false)}, T::TEXT, true,
               "Kutu genişliği (0-1); satırlar bu genişliğe sarılır.", "Box width (0-1); lines wrap to this width."),
        method(CommandId::TEXT_OUTLINE, C::TEXT, T::TEXT, "kontur", "outline",
               {number("kalinlik", "width", 2.0, false), number("k", "r", 0.0), number("y", "g", 0.0), number("m", "b", 0.0)},
               T::TEXT, true, "Dış çizgi (piksel, renk 0-255).", "Outline (pixels, color 0-255)."),
        method(CommandId::TEXT_SHADOW, C::TEXT, T::TEXT, "golge", "shadow",
               {number("x", "x", 3.0), number("y", "y", 3.0), number("bulanik", "blur", 4.0)},
               T::TEXT, true, "Gölge (kaydırma ve bulanıklık, piksel).", "Shadow (offset and blur, pixels)."),

        // ---------------------------------------------------------------- ışık
        function(CommandId::POINT_LIGHT, C::LIGHT, "nokta", "point", {number("x", "x", 0.5, false), number("y", "y", 0.35, false)}, T::LIGHT,
                 "Nokta ışık (konum 0-1).", "Point light (position 0-1)."),
        function(CommandId::PARALLEL_LIGHT, C::LIGHT, "paralel", "parallel",
                 {number("azimut", "azimuth", 135.0, false), number("aci", "elevation", 35.0, false)}, T::LIGHT,
                 "Güneş gibi paralel ışık (azimut 0 = sağdan, 90 = yukarıdan; açı 90 = tepeden).",
                 "Parallel light like the sun (azimuth 0 = from right, 90 = from top; elevation 90 = overhead)."),
        function(CommandId::SPOT_LIGHT, C::LIGHT, "spot", "spot",
                 {number("x", "x", 0.5, false), number("y", "y", 0.3, false), number("hedefX", "targetX", 0.5, false), number("hedefY", "targetY", 0.65, false)},
                 T::LIGHT, "Spot ışık: konumdan hedefe koni.", "Spot light: cone from position to target."),
        method(CommandId::LIGHT_COLOR, C::LIGHT, T::LIGHT, "renk", "color",
               {number("k", "r", 255.0, false), number("y", "g", 220.0, false), number("m", "b", 170.0, false)}, T::LIGHT, true,
               "Işık rengi (0-255).", "Light color (0-255)."),
        method(CommandId::LIGHT_POWER, C::LIGHT, T::LIGHT, "guc", "power", {number("guc", "power", 1.2, false)}, T::LIGHT, true,
               "Işık yoğunluğu.", "Light intensity."),
        method(CommandId::LIGHT_HEIGHT, C::LIGHT, T::LIGHT, "yukseklik", "height", {number("yukseklik", "height", 0.22, false)}, T::LIGHT, true,
               "Yüzeyden yükseklik (görüntü genişliği cinsinden).", "Height above the surface (in image widths)."),
        method(CommandId::LIGHT_REACH, C::LIGHT, T::LIGHT, "erisim", "reach", {number("erisim", "reach", 0.75, false)}, T::LIGHT, true,
               "Erişim: bu mesafede ışık söner.", "Reach: light fades out at this distance."),
        method(CommandId::LIGHT_CONE, C::LIGHT, T::LIGHT, "koni", "cone", {number("derece", "degrees", 28.0, false), number("yumusaklik", "softness", 0.35)},
               T::LIGHT, true, "Spot koni yarım açısı ve kenar yumuşaklığı.", "Spot cone half angle and edge softness."),

        // ---------------------------------------------------------------- maske
        function(CommandId::MASK_BOX, C::MASK, "kutu", "box",
                 {number("sol", "left", 0.0, false), number("ust", "top", 0.0, false), number("sag", "right", 1.0, false), number("alt", "bottom", 1.0, false)},
                 T::MASK, "Dikdörtgen maske (0-1).", "Rectangle mask (0-1)."),
        function(CommandId::MASK_ELLIPSE, C::MASK, "elips", "ellipse",
                 {number("sol", "left", 0.0, false), number("ust", "top", 0.0, false), number("sag", "right", 1.0, false), number("alt", "bottom", 1.0, false)},
                 T::MASK, "Elips maske (çevreleyen kutu, 0-1).", "Ellipse mask (bounding box, 0-1)."),
        function(CommandId::MASK_FREEFORM, C::MASK, "serbest", "freeform", {points()}, T::MASK,
                 "Serbest (çokgen) maske: x1, y1, x2, y2, … (en az 3 nokta).", "Freeform (polygon) mask: x1, y1, x2, y2, … (at least 3 points)."),
        function(CommandId::MASK_IMAGE, C::MASK, "maskeResmi", "maskImage", {text("dosya", "file")}, T::MASK,
                 "Resim dosyasından maske: beyaz etkili, siyah etkisiz (resmin boyutuna uydurulur).",
                 "Mask from an image file: white is affected, black is not (fitted to the image size)."),
        method(CommandId::SIMILAR_COLOR, C::MASK, T::IMAGE, "benzerRenk", "similarColor",
               {number("x", "x", 0.5, false), number("y", "y", 0.5, false), number("tolerans", "tolerance", 12.0),
                number("bitisik", "contiguous", 1.0)},
               T::MASK, false,
               "Sihirli değnek: noktadaki (0-1) renge benzeyen alanı maske olarak döndürür. Tolerans 0-100. bitisik 0 ise resmin tamamında arar.",
               "Magic wand: returns the area similar to the color at the point (0-1) as a mask. Tolerance 0-100. With contiguous 0 the "
               "whole image is searched."),
        method(CommandId::COLOR_MASK, C::MASK, T::IMAGE, "renkMaskesi", "colorMask",
               {number("k", "r", 0.0, false), number("y", "g", 0.0, false), number("m", "b", 0.0, false), number("tolerans", "tolerance", 12.0)},
               T::MASK, false,
               "Verilen renge (0-255) yakın yerlerin maskesi; gölgedeki aynı renk de seçilir. Tolerans 0-100.",
               "Mask of the areas close to the given color (0-255), including the same color in shade. Tolerance 0-100."),
        method(CommandId::MASK_UNION, C::MASK, T::MASK, "topla", "union", {{"maske", "mask", T::MASK, false, 0.0}}, T::MASK, false,
               "Birleşim.", "Union."),
        method(CommandId::MASK_SUBTRACT, C::MASK, T::MASK, "eksilt", "subtract", {{"maske", "mask", T::MASK, false, 0.0}}, T::MASK, false,
               "Fark: verilen maskeyi çıkarır.", "Difference: removes the given mask."),
        method(CommandId::MASK_INTERSECT, C::MASK, T::MASK, "ortak", "intersect", {{"maske", "mask", T::MASK, false, 0.0}}, T::MASK, false,
               "Kesişim.", "Intersection."),
        method(CommandId::MASK_INVERT, C::MASK, T::MASK, "ters", "invert", {}, T::MASK, false, "Tersi.", "Inverse."),
        method(CommandId::MASK_FEATHER, C::MASK, T::MASK, "yumusak", "feather", {number("piksel", "pixels", 10.0, false)}, T::MASK, false,
               "Kenar yumuşatma (piksel).", "Edge feathering (pixels)."),

        // ---------------------------------------------------------------- fiziksel katman
        method(CommandId::DEPTH_CONTOUR, C::DEPTH, T::DEPTH, "hat", "contour", {number("seviye", "level", 0.5, false), points()}, T::DEPTH, true,
               "İzohips hattı ekler: seviye (0 uzak, 1 yakın) ve x1, y1, x2, y2, …", "Adds a contour line: level (0 far, 1 near) and x1, y1, x2, y2, …"),
        method(CommandId::DEPTH_REGION, C::DEPTH, T::DEPTH, "alan", "region", {number("seviye", "level", 0.5, false), points()}, T::DEPTH, true,
               "Alanı tek derinliğe doldurur: seviye ve x1, y1, …", "Fills a region with one depth: level and x1, y1, …"),

        // ---------------------------------------------------------------- belge (eklenti betikleri)
        // Sayfa numaraları 1'den başlar (arayüzdeki "1 / 4" gibi).
        method(CommandId::DOC_PAGE_COUNT, C::DOCUMENT, T::DOCUMENT, "sayfaSayisi", "pageCount", {}, T::NUMBER, false,
               "Belgedeki sayfa sayısı.", "Number of pages in the document."),
        method(CommandId::DOC_ACTIVE_PAGE, C::DOCUMENT, T::DOCUMENT, "etkinSayfa", "activePage", {}, T::PAGE, false,
               "Ekranda açık olan sayfa.", "The page shown on screen."),
        method(CommandId::DOC_PAGE, C::DOCUMENT, T::DOCUMENT, "sayfa", "page", {number("numara", "number", 1.0, false)}, T::PAGE, false,
               "Numarası verilen sayfa (1'den başlar).", "The page with the given number (starting at 1)."),
        method(CommandId::DOC_ADD_PAGE, C::DOCUMENT, T::DOCUMENT, "sayfaEkle", "addPage", {text("gorsel", "image", true)}, T::PAGE, false,
               "Sona yeni sayfa ekler: boş ya da verilen görselden (eklentinin kendi dosyası ya da kullanıcının seçtiği).",
               "Adds a page at the end: blank or from the given image (the plugin's own file or one the user picked)."),
        method(CommandId::DOC_GO, C::DOCUMENT, T::DOCUMENT, "git", "goTo", {number("numara", "number", 1.0, false)}, T::NONE, false,
               "Numarası verilen sayfaya geçer.", "Switches to the page with the given number."),
        method(CommandId::DOC_EXPORT, C::DOCUMENT, T::DOCUMENT, "disaAktar", "export", {text("yol", "path"), text("bicim", "format", true)},
               T::NONE, false,
               "Tüm sayfaları dışa aktarır (pdf, pptx, odp, png, jpg …; biçim verilmezse uzantıdan). Yol kullanıcının seçtiği yer olmalı.",
               "Exports all pages (pdf, pptx, odp, png, jpg …; format from the extension if omitted). The path must be one the user picked."),
        method(CommandId::PAGE_NAME, C::DOCUMENT, T::PAGE, "ad", "name", {}, T::STRING, false, "Sayfanın adı.", "The page's name."),
        method(CommandId::PAGE_INDEX, C::DOCUMENT, T::PAGE, "numara", "number", {}, T::NUMBER, false,
               "Sayfanın numarası (1'den başlar).", "The page's number (starting at 1)."),
        method(CommandId::PAGE_MOVE, C::DOCUMENT, T::PAGE, "tasi", "moveTo", {number("numara", "number", 1.0, false)}, T::PAGE, true,
               "Sayfayı verilen numaraya taşır.", "Moves the page to the given number."),
        method(CommandId::PAGE_RENAME, C::DOCUMENT, T::PAGE, "adlandir", "rename", {text("ad", "name")}, T::PAGE, true,
               "Sayfayı yeniden adlandırır.", "Renames the page."),
        // Sunum araçları: Sunum eklentisi (OZELLIK sunum) kurulu değilse hata verir.
        method(CommandId::DOC_SHOW_START, C::DOCUMENT, T::DOCUMENT, "gosterimBaslat", "startShow", {number("numara", "number", 1.0)}, T::NONE, false,
               "Tam ekran gösterimi verilen sayfadan (verilmezse baştan) başlatır. Sunum eklentisi gerekir.",
               "Starts the full-screen show from the given page (from the first if omitted). Needs the Presentation plugin."),
        method(CommandId::DOC_SHOW_STOP, C::DOCUMENT, T::DOCUMENT, "gosterimBitir", "stopShow", {}, T::NONE, false,
               "Süren gösterimi bitirir.", "Ends the running show."),
        method(CommandId::DOC_SHOWING, C::DOCUMENT, T::DOCUMENT, "gosterimde", "isShowing", {}, T::NUMBER, false,
               "Gösterim sürüyorsa 1, değilse 0.", "1 while the show is running, otherwise 0."),
        method(CommandId::DOC_MUSIC, C::DOCUMENT, T::DOCUMENT, "muzik", "music", {text("dosya", "file"), number("duzey", "volume", 0.6)}, T::NONE, false,
               "Gösterimin arka plan müziği (wav, mp3, flac; düzey 0-1). Boş yazı müziği kaldırır. Sunum eklentisi gerekir.",
               "Background music of the show (wav, mp3, flac; volume 0-1). Empty text removes it. Needs the Presentation plugin."),
        method(CommandId::DOC_AUTO_ADVANCE, C::DOCUMENT, T::DOCUMENT, "otomatikIlerle", "autoAdvance", {number("saniye", "seconds", 5.0, false)}, T::NONE, false,
               "Gösterimde sayfa başına süre (1-600 sn); 0: elle ilerler. Sunum eklentisi gerekir.",
               "Seconds per page during the show (1-600); 0: advance by hand. Needs the Presentation plugin."),
        method(CommandId::DOC_SLIDE_SIZE, C::DOCUMENT, T::DOCUMENT, "slaytBoyutu", "slideSize",
               {number("genislik", "width", 1920.0, false), number("yukseklik", "height", 1080.0, false)}, T::NONE, false,
               "Yeni boş sayfaların ve PPTX slaytlarının boyutu (16-8192 piksel). Sunum eklentisi gerekir.",
               "Size of new blank pages and PPTX slides (16-8192 pixels). Needs the Presentation plugin."),
        method(CommandId::PAGE_TRANSITION, C::DOCUMENT, T::PAGE, "gecis", "transition",
               {text("kimlik", "id"), number("saniye", "seconds", 0.0), text("yon", "direction", true)}, T::PAGE, true,
               "Sayfanın giriş geçişi, ör. \"kivilcim.gecisler/itme\"; süre verilmezse geçişinki, yön: sol, sag, yukari, asagi. "
               "Boş yazı geçişi kaldırır. Sunum eklentisi gerekir.",
               "The page's entrance transition, e.g. \"kivilcim.gecisler/itme\"; the transition's own length if omitted, direction: "
               "sol (left), sag (right), yukari (up), asagi (down). Empty text removes it. Needs the Presentation plugin."),
        method(CommandId::PAGE_TRANSITION_ID, C::DOCUMENT, T::PAGE, "gecisKimligi", "transitionId", {}, T::STRING, false,
               "Sayfanın giriş geçişinin kimliği; geçiş yoksa boş yazı.", "The id of the page's entrance transition; empty if it has none."),
        method(CommandId::PAGE_SOUND, C::DOCUMENT, T::PAGE, "ses", "sound", {text("dosya", "file"), number("duzey", "volume", 1.0)}, T::PAGE, true,
               "Gösterimde sayfa açılınca çalan ses (wav, mp3, flac; düzey 0-1). Boş yazı sesi kaldırır. Sunum eklentisi gerekir.",
               "Sound played when the page opens in the show (wav, mp3, flac; volume 0-1). Empty text removes it. Needs the Presentation plugin."),
        function(CommandId::SETTING, C::DOCUMENT, "ayarOku", "setting", {text("anahtar", "key")}, T::ANY,
                 "Eklenti ayarını okur (panel denetimlerinin değerleri de buradadır).",
                 "Reads a plugin setting (panel control values live here too)."),
        function(CommandId::SETTING_WRITE, C::DOCUMENT, "ayarYaz", "setSetting", {text("anahtar", "key"), {"deger", "value", T::ANY, false, 0.0}},
                 T::NONE, "Eklenti ayarını yazar (sayı ya da yazı).", "Writes a plugin setting (number or text)."),
        function(CommandId::NOTIFY, C::DOCUMENT, "bildir", "notify", {text("ileti", "message")}, T::NONE,
                 "Ekranın altında kısa bir bildirim gösterir.", "Shows a short notification at the bottom of the screen."),
        function(CommandId::PICK_OPEN, C::DOCUMENT, "dosyaSec", "pickFile", {text("baslik", "title"), text("uzantilar", "extensions", true)},
                 T::STRING, "Kullanıcıya dosya seçtirir (ör. \"png,jpg\"); iptal edilirse boş yazı. Eklenti yalnızca seçilen dosyaları okuyabilir.",
                 "Lets the user pick a file (e.g. \"png,jpg\"); empty if cancelled. A plugin can only read files the user picked."),
        function(CommandId::PICK_SAVE, C::DOCUMENT, "kayitYeriSec", "pickSaveFile", {text("baslik", "title"), text("uzanti", "extension", true)},
                 T::STRING, "Kullanıcıya kaydedilecek yeri seçtirir (ör. \"pdf\"); iptal edilirse boş yazı.",
                 "Lets the user pick where to save (e.g. \"pdf\"); empty if cancelled."),
    };
}

const std::vector<EventInfo> EVENTS = {
    {"acildi", "opened", 0, ValueType::NONE, "Belge açıldığında (eklenti yüklendiğinde açık belge varsa da).",
     "When a document is opened (also on load if one is open)."},
    {"sayfaDegisti", "pageChanged", 1, ValueType::PAGE, "Etkin sayfa değişince; parametre yeni sayfa.",
     "When the active page changes; the parameter is the new page."},
    {"sayfaEklendi", "pageAdded", 1, ValueType::PAGE, "Sayfa eklenince; parametre yeni sayfa.",
     "When a page is added; the parameter is the new page."},
    {"kaydedildi", "saved", 0, ValueType::NONE, "Belge kaydedilince.", "When the document is saved."},
    {"gosterimBasladi", "showStarted", 0, ValueType::NONE, "Tam ekran gösterim başlayınca.", "When the full-screen show starts."},
    {"gosterimBitti", "showEnded", 0, ValueType::NONE, "Tam ekran gösterim bitince.", "When the full-screen show ends."},
    {"ayarDegisti", "settingChanged", 1, ValueType::STRING, "Panel denetimi ya da ayar değişince; parametre anahtar.",
     "When a panel control or setting changes; the parameter is the key."},
};

int editDistance(std::string_view a, std::string_view b) {
    std::vector<int> previous(b.size() + 1), current(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) previous[j] = static_cast<int>(j);
    for (std::size_t i = 1; i <= a.size(); ++i) {
        current[0] = static_cast<int>(i);
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const bool same = std::tolower(static_cast<unsigned char>(a[i - 1])) == std::tolower(static_cast<unsigned char>(b[j - 1]));
            current[j] = std::min({previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (same ? 0 : 1)});
        }
        std::swap(previous, current);
    }
    return previous[b.size()];
}

const char* typeLabel(ValueType type, Language language) {
    if (language == Language::TURKISH) return typeName(type);
    switch (type) {
        case ValueType::NUMBER: return "number";
        case ValueType::STRING: return "string";
        case ValueType::IMAGE:  return "image";
        case ValueType::TEXT:   return "text";
        case ValueType::DEPTH:  return "depth";
        case ValueType::LIGHT:  return "light";
        case ValueType::MASK:   return "mask";
        case ValueType::DOCUMENT: return "document";
        case ValueType::PAGE:   return "page";
        case ValueType::ANY:    return "value";
        default:                return "none";
    }
}

} // namespace

int Command::requiredCount() const {
    int count = 0;
    for (const Parameter& parameter : parameters) if (!parameter.optional) ++count;
    return count;
}

std::string Command::signature(Language language) const {
    std::string result = name(language);
    result += "(";
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const Parameter& parameter = parameters[i];
        if (i > 0) result += ", ";
        result += language == Language::ENGLISH ? parameter.english : parameter.turkish;
        if (parameter.variadic) result += "…";
        if (parameter.optional && parameter.type != ValueType::NUMBER) result += "?";
        result += ": ";
        result += typeLabel(parameter.type, language);
        if (parameter.optional && parameter.type == ValueType::NUMBER) {
            char fallback[32];
            std::snprintf(fallback, sizeof(fallback), " = %g", parameter.defaultNumber);
            result += fallback;
        }
    }
    result += ")";
    return result;
}

const std::vector<EventInfo>& events() {
    return EVENTS;
}

const EventInfo* findEvent(std::string_view name) {
    for (const EventInfo& event : EVENTS) {
        if (name == event.turkish || name == event.english) return &event;
    }
    return nullptr;
}

const std::vector<Command>& CommandRegistry::all() {
    static const std::vector<Command> commands = buildCommands();
    return commands;
}

const Command& CommandRegistry::get(CommandId id) {
    for (const Command& command : all()) if (command.id == id) return command;
    return all().front();
}

const Command* CommandRegistry::findFunction(std::string_view name) {
    for (const Command& command : all()) {
        if (command.kind == CommandKind::FUNCTION && (name == command.turkish || name == command.english)) return &command;
    }
    return nullptr;
}

const Command* CommandRegistry::findMethod(std::string_view name, ValueType target) {
    const Command* first = nullptr;
    for (const Command& command : all()) {
        if (command.kind != CommandKind::METHOD || (name != command.turkish && name != command.english)) continue;
        if (command.target == target) return &command;
        if (first == nullptr) first = &command;
    }
    // Hedef türü bilinmiyorsa (ANY) ada uyan ilk yöntem.
    return target == ValueType::ANY ? first : nullptr;
}

const Command* CommandRegistry::findAny(std::string_view name) {
    for (const Command& command : all()) {
        if (name == command.turkish || name == command.english) return &command;
    }
    return nullptr;
}

bool CommandRegistry::bind(const Command& command, const std::vector<ValueType>& arguments, std::vector<int>& parameterOf,
                           std::string& error, Language language) {
    parameterOf.assign(arguments.size(), -1);
    const int parameterCount = static_cast<int>(command.parameters.size());
    int parameter = 0;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (parameter >= parameterCount) {
            if (command.isVariadic()) {
                parameterOf[i] = parameterCount - 1;
                continue;
            }
            error = std::string("'") + command.name(language) + "' en çok " + std::to_string(parameterCount) +
                    " argüman alır. Kullanım: " + command.signature(language);
            return false;
        }
        // İsteğe bağlı parametreleri atlayıp uyan sonraki parametreye geç (yalnızca tür uymuyorsa).
        int candidate = parameter;
        while (candidate < parameterCount && !assignable(arguments[i], command.parameters[candidate].type) &&
               command.parameters[candidate].optional) {
            ++candidate;
        }
        if (candidate < parameterCount && assignable(arguments[i], command.parameters[candidate].type)) parameter = candidate;
        parameterOf[i] = parameter;
        if (!command.parameters[parameter].variadic) ++parameter;
    }
    // Zorunlular verildi mi?
    for (int p = 0; p < parameterCount; ++p) {
        const Parameter& definition = command.parameters[p];
        if (definition.optional) continue;
        const bool given = std::find(parameterOf.begin(), parameterOf.end(), p) != parameterOf.end();
        if (!given) {
            error = std::string("'") + command.name(language) + "' için '" +
                    (language == Language::ENGLISH ? definition.english : definition.turkish) +
                    "' eksik. Kullanım: " + command.signature(language);
            return false;
        }
    }
    return true;
}

const Command* CommandRegistry::closest(std::string_view name, CommandKind kind, ValueType target, Language language) {
    const Command* best = nullptr;
    int bestDistance = 1 << 20;
    for (const Command& command : all()) {
        if (command.kind != kind) continue;
        if (kind == CommandKind::METHOD && target != ValueType::ANY && command.target != target) continue;
        for (const char* candidate : {command.turkish, command.english}) {
            const int distance = editDistance(name, candidate);
            const bool preferred = (candidate == command.name(language));
            if (distance < bestDistance || (distance == bestDistance && preferred)) {
                bestDistance = distance;
                best = &command;
            }
        }
    }
    const int limit = std::max(2, static_cast<int>(name.size()) / 3);
    return bestDistance <= limit ? best : nullptr;
}

} // namespace Kscript
