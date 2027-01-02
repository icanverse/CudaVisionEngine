#include "Catalog/NodeCatalog.h"

namespace Knode {

namespace {

using C = NodeCategory;
using T = PortType;

PortDefinition num(const char* id, const char* turkish, const char* english, float value, float minimum = 0.0f, float maximum = 0.0f) {
    return {id, turkish, english, T::NUMBER, {value, 0.0f, 0.0f}, minimum, maximum};
}
PortDefinition vec(const char* id, const char* turkish, const char* english, float x = 0.0f, float y = 0.0f, float z = 0.0f) {
    return {id, turkish, english, T::VECTOR, {x, y, z}};
}
PortDefinition col(const char* id, const char* turkish, const char* english, float r, float g, float b) {
    return {id, turkish, english, T::COLOR, {r, g, b}};
}
// Bağlantısızken pikselin kendi UV'si.
PortDefinition uvIn() {
    return {"uv", "UV", "UV", T::VECTOR, {}, 0.0f, 0.0f, "kn_f3(s.uv.x, s.uv.y, 0.0f)"};
}
// Çıkışlar
PortDefinition outNum(const char* id = "deger", const char* turkish = "Değer", const char* english = "Value") {
    return {id, turkish, english, T::NUMBER, {}};
}
PortDefinition outVec(const char* id = "vektor", const char* turkish = "Vektör", const char* english = "Vector") {
    return {id, turkish, english, T::VECTOR, {}};
}
PortDefinition outCol(const char* id = "renk", const char* turkish = "Renk", const char* english = "Color") {
    return {id, turkish, english, T::COLOR, {}};
}

std::vector<NodeDefinition> build() {
    std::vector<NodeDefinition> nodes = {
        // ------------------------------------------------------------- girdi
        {"konum", "Konum", "Position", C::INPUT, {}, {outVec("konum", "Konum", "Position")}, "{o0} = s.position;", IN_SURFACE | IN_IMAGE | IN_TRANSITION,
         "Yüzey noktası. 3D'de nesne uzayında; görselde (u, v, derinlik); geçişte (u × en/boy, v, 0).",
         "Surface point. Object space in 3D; (u, v, depth) on images; (u × aspect, v, 0) in transitions."},
        {"normal", "Normal", "Normal", C::INPUT, {}, {outVec("normal", "Normal", "Normal")}, "{o0} = s.normal;", IN_SURFACE | IN_IMAGE,
         "Yüzey normali. Görselde fiziksel katmanın eğiminden.", "Surface normal. On images from the depth layer slope."},
        {"bakis", "Bakış yönü", "View direction", C::INPUT, {}, {outVec("bakis", "Bakış", "View")}, "{o0} = s.view;", IN_SURFACE | IN_IMAGE,
         "Noktadan kameraya birim yön.", "Unit direction from the point to the camera."},
        {"nesneKonum", "Nesne konumu", "Object position", C::INPUT, {}, {outVec("konum", "Konum", "Position")}, "{o0} = s.objectPosition;", IN_SURFACE,
         "Nesnenin merkezi.", "Centre of the object."},
        {"uv", "UV", "UV", C::INPUT, {}, {outVec("uv", "UV", "UV"), outNum("u", "U", "U"), outNum("v", "V", "V")},
         "{o0} = kn_f3(s.uv.x, s.uv.y, 0.0f); {o1} = s.uv.x; {o2} = s.uv.y;", IN_ALL, "Doku koordinatı (0-1).", "Texture coordinate (0-1)."},
        {"derinlik", "Derinlik", "Depth", C::INPUT, {}, {outNum("derinlik", "Derinlik", "Depth")}, "{o0} = s.depth;", IN_SURFACE | IN_IMAGE,
         "3D'de kameraya uzaklık; görselde fiziksel katman (1 yakın).", "Distance to camera in 3D; depth layer on images (1 near)."},
        {"zaman", "Zaman", "Time", C::INPUT, {}, {outNum("zaman", "Zaman", "Time")}, "{o0} = time;", IN_ALL, "Saniye.", "Seconds."},
        {"girdiRenk", "Girdi rengi", "Input color", C::INPUT, {}, {outCol("renk", "Renk", "Color")}, "{o0} = s.inputColor;", IN_SURFACE | IN_IMAGE,
         "Altındaki renk: görselde birleşim, 3D'de nesnenin rengi.", "Color underneath: the composite on images, the object color in 3D."},
        {"isik", "Işık", "Light", C::INPUT, {}, {outNum("isik", "Işık", "Light")}, "{o0} = s.light;", IN_SURFACE | IN_IMAGE,
         "Dağınık ışık şiddeti (0-1).", "Diffuse light intensity (0-1)."},

        // Sayfa geçişi
        {"eskiSayfa", "Eski sayfa", "Old page", C::INPUT, {uvIn()}, {outCol()}, "{o0} = KN_PAGE_FROM({i0});", IN_TRANSITION,
         "Giden sayfanın rengi. UV bağlanırsa başka yerinden okunur.", "Color of the outgoing page. Connect a UV to read it elsewhere."},
        {"yeniSayfa", "Yeni sayfa", "New page", C::INPUT, {uvIn()}, {outCol()}, "{o0} = KN_PAGE_TO({i0});", IN_TRANSITION,
         "Gelen sayfanın rengi. UV bağlanırsa başka yerinden okunur.", "Color of the incoming page. Connect a UV to read it elsewhere."},
        {"ilerleme", "İlerleme", "Progress", C::INPUT, {},
         {outNum("ilerleme", "İlerleme", "Progress"), outNum("yumusak", "Yumuşak", "Eased"), outNum("tepe", "Tepe", "Peak")},
         "{o0} = KN_PROGRESS; {o1} = kn_smoothstep(0.0f, 1.0f, KN_PROGRESS); {o2} = kn_peak(KN_PROGRESS);", IN_TRANSITION,
         "0 eski, 1 yeni sayfa. Tepe uçlarda 0, ortada 1'dir.", "0 is the old page, 1 the new one. Peak is 0 at both ends and 1 in the middle."},
        {"yon", "Yön", "Direction", C::INPUT, {},
         {outVec("yon", "Yön", "Direction"), outNum("eksen", "Eksen", "Along"), outNum("dik", "Dik", "Across")},
         "{o0} = KN_DIRECTION; {o1} = kn_along(KN_DIRECTION, s.uv); {o2} = kn_across(KN_DIRECTION, s.uv);", IN_TRANSITION,
         "Kullanıcının seçtiği yön. Eksen, yön boyunca 0'dan 1'e gider.", "The direction the user picks. Along goes from 0 to 1 in that direction."},

        // ------------------------------------------------------------- sabit
        {"sayi", "Sayı", "Number", C::CONSTANT, {num("deger", "Değer", "Value", 1.0f)}, {outNum()}, "{o0} = {i0};", IN_ALL,
         "Sabit sayı.", "Constant number."},
        {"renk", "Renk", "Color", C::CONSTANT, {col("renk", "Renk", "Color", 0.1f, 0.9f, 1.0f)}, {outCol()}, "{o0} = {i0};", IN_ALL,
         "Sabit renk (RGB).", "Constant color (RGB)."},
        {"hsvRenk", "HSV renk", "HSV color", C::CONSTANT,
         {num("ton", "Ton", "Hue", 0.55f, 0.0f, 1.0f), num("doygunluk", "Doygunluk", "Saturation", 0.8f, 0.0f, 1.0f), num("parlaklik", "Parlaklık", "Value", 1.0f, 0.0f, 1.0f)},
         {outCol()}, "{o0} = kn_hsvToRgb({i0}, {i1}, {i2});", IN_ALL, "Ton, doygunluk ve parlaklıktan renk.", "Color from hue, saturation and value."},
        {"vektor", "Vektör", "Vector", C::CONSTANT, {vec("vektor", "Vektör", "Vector", 0.0f, 1.0f, 0.0f)}, {outVec()}, "{o0} = {i0};", IN_ALL,
         "Sabit vektör.", "Constant vector."},

        // ------------------------------------------------------------- matematik
        {"topla", "Topla", "Add", C::MATH, {vec("a", "A", "A"), vec("b", "B", "B")}, {outVec("sonuc", "Sonuç", "Result")}, "{o0} = kn_add({i0}, {i1});", IN_ALL,
         "A + B (bileşen bileşen).", "A + B (per component)."},
        {"cikar", "Çıkar", "Subtract", C::MATH, {vec("a", "A", "A"), vec("b", "B", "B")}, {outVec("sonuc", "Sonuç", "Result")}, "{o0} = kn_subtract({i0}, {i1});", IN_ALL,
         "A − B.", "A − B."},
        {"carp", "Çarp", "Multiply", C::MATH, {vec("a", "A", "A", 1.0f, 1.0f, 1.0f), vec("b", "B", "B", 1.0f, 1.0f, 1.0f)}, {outVec("sonuc", "Sonuç", "Result")},
         "{o0} = kn_multiply({i0}, {i1});", IN_ALL, "A × B (bileşen bileşen). Renkleri maskeyle çarpmak için.", "A × B (per component). Multiply colors by masks."},
        {"bol", "Böl", "Divide", C::MATH, {vec("a", "A", "A", 1.0f, 1.0f, 1.0f), vec("b", "B", "B", 1.0f, 1.0f, 1.0f)}, {outVec("sonuc", "Sonuç", "Result")},
         "{o0} = kn_divide({i0}, {i1});", IN_ALL, "A ÷ B (sıfıra bölme 0).", "A ÷ B (division by zero gives 0)."},
        {"karistir", "Karıştır", "Lerp", C::MATH, {col("a", "A", "A", 0.0f, 0.0f, 0.0f), col("b", "B", "B", 1.0f, 1.0f, 1.0f), num("t", "t", "t", 0.5f, 0.0f, 1.0f)},
         {outCol("sonuc", "Sonuç", "Result")}, "{o0} = kn_lerp({i0}, {i1}, {i2});", IN_ALL, "t = 0'da A, 1'de B.", "A at t = 0, B at t = 1."},
        {"yumusakAdim", "Yumuşak adım", "Smoothstep", C::MATH,
         {num("alt", "Alt", "Edge 0", 0.0f), num("ust", "Üst", "Edge 1", 1.0f), num("x", "x", "x", 0.5f)}, {outNum()},
         "{o0} = kn_smoothstep({i0}, {i1}, {i2});", IN_ALL, "Alt ile üst arasında yumuşak 0 → 1 geçiş.", "Smooth 0 → 1 between the edges."},
        {"sinus", "Sinüs", "Sine", C::MATH, {num("x", "x", "x", 0.0f), num("frekans", "Frekans", "Frequency", 1.0f), num("faz", "Faz", "Phase", 0.0f)}, {outNum()},
         "{o0} = kn_sine({i0}, {i1}, {i2});", IN_ALL, "sin(x · frekans + faz), −1 … 1.", "sin(x · frequency + phase), −1 … 1."},
        {"us", "Üs", "Power", C::MATH, {num("taban", "Taban", "Base", 0.5f), num("us", "Üs", "Exponent", 2.0f)}, {outNum()},
         "{o0} = kn_power({i0}, {i1});", IN_ALL, "Tabanın üssü (taban 0'dan küçükse 0).", "Base to the exponent (negative base gives 0)."},
        {"kesir", "Kesir", "Fraction", C::MATH, {num("x", "x", "x", 0.0f)}, {outNum()}, "{o0} = kn_fract({i0});", IN_ALL,
         "x − taban(x): tekrar eden desenler için.", "x − floor(x): for repeating patterns."},
        {"taban", "Taban", "Floor", C::MATH, {num("x", "x", "x", 0.0f)}, {outNum()}, "{o0} = floorf({i0});", IN_ALL, "Aşağı yuvarlar.", "Rounds down."},
        {"sinirla", "Sınırla", "Saturate", C::MATH, {num("x", "x", "x", 0.0f)}, {outNum()}, "{o0} = kn_clamp01({i0});", IN_ALL, "0 … 1 aralığına sıkıştırır.", "Clamps to 0 … 1."},
        {"tersCevir", "Ters çevir", "One minus", C::MATH, {num("x", "x", "x", 0.0f)}, {outNum()}, "{o0} = 1.0f - {i0};", IN_ALL, "1 − x.", "1 − x."},
        {"uzunluk", "Uzunluk", "Length", C::MATH, {vec("v", "Vektör", "Vector")}, {outNum()}, "{o0} = kn_length({i0});", IN_ALL, "Vektörün uzunluğu.", "Length of the vector."},
        {"noktaCarpim", "Nokta çarpım", "Dot product", C::MATH, {vec("a", "A", "A", 0.0f, 0.0f, 1.0f), vec("b", "B", "B", 0.0f, 0.0f, 1.0f)}, {outNum()},
         "{o0} = kn_dot({i0}, {i1});", IN_ALL, "A · B.", "A · B."},
        {"ayir", "Ayır", "Split", C::MATH, {vec("v", "Vektör", "Vector")}, {outNum("x", "X", "X"), outNum("y", "Y", "Y"), outNum("z", "Z", "Z")},
         "{o0} = {i0}.x; {o1} = {i0}.y; {o2} = {i0}.z;", IN_ALL, "Bileşenlerine ayırır (renkte r, g, b).", "Splits into components (r, g, b for colors)."},
        {"birlestir", "Birleştir", "Combine", C::MATH, {num("x", "X", "X", 0.0f), num("y", "Y", "Y", 0.0f), num("z", "Z", "Z", 0.0f)}, {outVec()},
         "{o0} = kn_f3({i0}, {i1}, {i2});", IN_ALL, "Üç sayıdan vektör / renk.", "Vector / color from three numbers."},

        {"sayiTopla", "Sayı topla", "Add numbers", C::MATH, {num("a", "A", "A", 0.0f), num("b", "B", "B", 0.0f)}, {outNum()}, "{o0} = {i0} + {i1};", IN_ALL, "A + B.", "A + B."},
        {"sayiCarp", "Sayı çarp", "Multiply numbers", C::MATH, {num("a", "A", "A", 1.0f), num("b", "B", "B", 1.0f)}, {outNum()}, "{o0} = {i0} * {i1};", IN_ALL, "A × B.", "A × B."},
        {"aralik", "Aralık", "Range", C::MATH, {num("x", "x", "x", 0.5f), num("bas", "Baş", "From", 0.0f), num("son", "Son", "To", 1.0f)}, {outNum()},
         "{o0} = {i1} + ({i2} - {i1}) * {i0};", IN_ALL, "x 0 iken Baş, 1 iken Son.", "From at x = 0, To at x = 1."},
        {"gecisMaskesi", "Geçiş maskesi", "Transition mask", C::MATH,
         {num("desen", "Desen", "Pattern", 0.5f, 0.0f, 1.0f), num("yumusaklik", "Yumuşaklık", "Softness", 0.15f, 0.005f, 1.0f)},
         {outNum("maske", "Maske", "Mask"), outNum("kenar", "Kenar", "Edge")},
         "{o0} = kn_revealMask({i0}, {i1}, KN_PROGRESS); {o1} = 4.0f * {o0} * (1.0f - {o0});", IN_TRANSITION,
         "Desenin küçük olduğu yer önce açılır. Başta tam 0, sonda tam 1'dir; Kenar sınır boyunca parlar.",
         "Small pattern values are revealed first. Exactly 0 at the start and 1 at the end; Edge glows along the border."},

        // ------------------------------------------------------------- uv
        {"uvDonustur", "UV dönüştür", "Transform UV", C::MATH,
         {uvIn(), vec("kaydir", "Kaydır", "Shift"), num("yakinlastir", "Yakınlaştır", "Zoom", 1.0f), num("dondur", "Döndür", "Rotate", 0.0f)},
         {outVec("uv", "UV", "UV")}, "{o0} = kn_transformUv({i0}, {i1}, {i2}, {i3}, KN_ASPECT);", IN_ALL,
         "Ortaya göre kaydırır, yakınlaştırır ve döndürür (derece).", "Shifts, zooms and rotates (degrees) around the center."},
        {"uvBlok", "UV blokla", "Block UV", C::MATH, {uvIn(), num("sayi", "Blok sayısı", "Blocks", 40.0f, 2.0f, 400.0f)}, {outVec("uv", "UV", "UV")},
         "{o0} = kn_blockUv({i0}, {i1}, KN_ASPECT);", IN_ALL, "Kare bloklara böler: her blok tek renk olur.", "Splits into square blocks: each block gets one color."},

        // ------------------------------------------------------------- gürültü
        {"beyazGurultu", "Beyaz gürültü", "White noise", C::NOISE,
         {vec("konum", "Konum", "Position"), num("olcek", "Ölçek", "Scale", 20.0f), num("zaman", "Zaman", "Time", 0.0f)}, {outNum()},
         "{o0} = kn_whiteNoise({i0}, {i1}, {i2});", IN_ALL, "Her noktada rastgele 0-1. Zaman bağlanırsa kaynar.", "Random 0-1 per point. Boils when time is connected."},
        {"karma", "Karma", "Hash", C::NOISE, {vec("konum", "Konum", "Position")}, {outNum()}, "{o0} = kn_hash3({i0});", IN_ALL,
         "Konumdan sabit rastgele sayı.", "Stable random number from a position."},

        {"yumusakGurultu", "Yumuşak gürültü", "Smooth noise", C::NOISE,
         {vec("konum", "Konum", "Position"), num("olcek", "Ölçek", "Scale", 6.0f), num("ayrinti", "Ayrıntı", "Detail", 4.0f, 1.0f, 8.0f), num("zaman", "Zaman", "Time", 0.0f)},
         {outNum()}, "{o0} = kn_softNoise({i0}, {i1}, {i2}, {i3});", IN_ALL,
         "Bulut, damar ve leke gibi doğal dokular (0-1).", "Natural patterns such as clouds, veins and stains (0-1)."},
        {"dokuKabartma", "Doku kabartması", "Texture relief", C::NOISE,
         {vec("konum", "Konum", "Position"), num("olcek", "Ölçek", "Scale", 60.0f), num("ayrinti", "Ayrıntı", "Detail", 3.0f, 1.0f, 8.0f), num("siddet", "Şiddet", "Strength", 1.0f)},
         {outNum("isik", "Işık", "Light")}, "{o0} = kn_noiseRelief({i0}, {i1}, {i2}, {i3});", IN_ALL,
         "Pürüzlü yüzeyin ışığı: renkle çarpın (1 düz yüzey).", "Light of a rough surface: multiply with a color (1 is flat)."},
        {"hucre", "Hücre", "Cells", C::NOISE, {vec("konum", "Konum", "Position"), num("olcek", "Ölçek", "Scale", 8.0f)},
         {outNum("uzaklik", "Uzaklık", "Distance"), outNum("kenar", "Kenar", "Edge"), outNum("rastgele", "Rastgele", "Random")},
         "const float3 cells = kn_cells({i0}, {i1}); {o0} = cells.x; {o1} = cells.y; {o2} = cells.z;", IN_ALL,
         "Vitray / taş gibi hücreler. Kenar 0 sınırdır; Rastgele her hücrede sabittir.", "Cells like stained glass or stone. Edge is 0 at borders; Random is constant per cell."},

        // ------------------------------------------------------------- desen
        {"taramaCizgisi", "Tarama çizgisi", "Scanlines", C::PATTERN,
         {num("y", "Yükseklik", "Height", 0.0f), num("zaman", "Zaman", "Time", 0.0f), num("frekans", "Frekans", "Frequency", 20.0f), num("hiz", "Hız", "Speed", -8.0f)},
         {outNum("maske", "Maske", "Mask")}, "{o0} = kn_scanline({i0}, {i1}, {i2}, {i3});", IN_ALL,
         "Yükseklik boyunca akan keskin çizgiler.", "Sharp lines flowing along the height."},
        {"tronIzgara", "Tron ızgara", "Tron grid", C::PATTERN,
         {vec("konum", "Konum", "Position"), num("boyut", "Boyut", "Size", 0.5f), num("kalinlik", "Kalınlık", "Thickness", 0.02f)},
         {outNum("maske", "Maske", "Mask")}, "{o0} = kn_tronGrid({i0}, {i1}, {i2});", IN_ALL, "Uzayda 3B ızgara çizgileri.", "3D grid lines in space."},
        {"radar", "Radar", "Radar ping", C::PATTERN,
         {vec("konum", "Konum", "Position"), vec("merkez", "Merkez", "Center"), num("zaman", "Zaman", "Time", 0.0f), num("frekans", "Frekans", "Frequency", 10.0f), num("hiz", "Hız", "Speed", 5.0f)},
         {outNum("maske", "Maske", "Mask")}, "{o0} = kn_radarPing({i0}, {i1}, {i2}, {i3}, {i4});", IN_ALL, "Merkezden yayılan halkalar.", "Rings spreading from the center."},
        {"voksel", "Voksel", "Voxel", C::PATTERN, {vec("konum", "Konum", "Position"), num("izgara", "Izgara", "Grid", 10.0f)},
         {outNum()}, "{o0} = kn_voxel({i0}, {i1});", IN_ALL, "Retro küp hücreler (0.6-0.9).", "Retro cube cells (0.6-0.9)."},
        {"siviAkis", "Sıvı akış", "Liquid flow", C::PATTERN,
         {vec("konum", "Konum", "Position"), num("zaman", "Zaman", "Time", 0.0f), num("hiz", "Hız", "Speed", 3.0f), num("frekans", "Frekans", "Frequency", 15.0f)},
         {outNum("maske", "Maske", "Mask")}, "{o0} = kn_liquidFlow({i0}, {i1}, {i2}, {i3});", IN_ALL, "Akışkan cam dalgaları.", "Liquid glass waves."},
        {"lidar", "LiDAR", "LiDAR", C::PATTERN,
         {vec("konum", "Konum", "Position"), vec("sensor", "Sensör", "Sensor", 0.0f, 1.0f, -8.0f), num("zaman", "Zaman", "Time", 0.0f), num("frekans", "Frekans", "Frequency", 5.0f),
          num("hiz", "Hız", "Speed", 10.0f), num("keskinlik", "Keskinlik", "Sharpness", 30.0f)},
         {outNum("maske", "Maske", "Mask")}, "{o0} = kn_lidar({i0}, {i1}, {i2}, {i3}, {i4}, {i5});", IN_ALL, "Sensörden yayılan tarama dalgası.", "Scan wave from the sensor."},

        // ------------------------------------------------------------- ışık
        {"fresnel", "Fresnel", "Fresnel", C::LIGHT, {vec("normal", "Normal", "Normal", 0.0f, 0.0f, -1.0f), vec("bakis", "Bakış", "View", 0.0f, 0.0f, -1.0f), num("us", "Üs", "Power", 3.0f)},
         {outNum("kenar", "Kenar", "Rim")}, "{o0} = kn_fresnel({i0}, {i1}, {i2});", IN_ALL, "Kenarlarda artan parıltı (kalkan efekti).", "Glow rising at the edges (shield effect)."},
        {"celGolge", "Cel gölge", "Cel shading", C::LIGHT, {num("isik", "Işık", "Light", 1.0f, 0.0f, 1.0f), num("bant", "Bant", "Bands", 4.0f, 1.0f, 12.0f)},
         {outNum("isik", "Işık", "Light")}, "{o0} = kn_celShade({i0}, {i1});", IN_ALL, "Işığı basamaklara böler (çizgi film).", "Quantizes light into bands (toon)."},

        // ------------------------------------------------------------- efekt (renk → renk)
        {"parlama", "Parlama", "Glow", C::EFFECT, {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f), num("zaman", "Zaman", "Time", 0.0f), num("hiz", "Hız", "Speed", 4.0f)},
         {outCol()}, "{o0} = kn_glow({i0}, {i1}, {i2});", IN_ALL, "Nefes alan parlama.", "Breathing glow."},
        {"negatif", "Negatif", "Negative", C::EFFECT, {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f)}, {outCol()}, "{o0} = kn_negative({i0});", IN_ALL,
         "Rengi tersine çevirir.", "Inverts the color."},
        {"disko", "Disko", "RGB disco", C::EFFECT, {col("renk", "Renk", "Color", 1.0f, 1.0f, 1.0f), num("zaman", "Zaman", "Time", 0.0f)}, {outCol()},
         "{o0} = kn_disco({i0}, {i1});", IN_ALL, "Kanallar farklı hızda yanıp söner.", "Channels pulse at different rates."},
        {"erime", "Erime", "Dissolve", C::EFFECT,
         {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f), vec("konum", "Konum", "Position"), num("zaman", "Zaman", "Time", 0.0f), num("hiz", "Hız", "Speed", 0.5f), col("kenarRenk", "Kenar rengi", "Edge color", 1.0f, 0.4f, 0.0f)},
         {outCol()}, "{o0} = kn_dissolve({i0}, {i1}, {i2}, {i3}, {i4});", IN_ALL, "Gürültüyle eriyip yanan kenar.", "Noise dissolve with a burning edge."},
        {"glitch", "Glitch", "Glitch", C::EFFECT,
         {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f), vec("konum", "Konum", "Position"), num("zaman", "Zaman", "Time", 0.0f), num("olcek", "Ölçek", "Scale", 10.0f)},
         {outCol()}, "{o0} = kn_glitch({i0}, {i1}, {i2}, {i3});", IN_ALL, "Kuantum hologram bozulması.", "Quantum hologram glitch."},
        {"tvKarinca", "TV karıncası", "Static TV", C::EFFECT,
         {col("renk", "Renk", "Color", 1.0f, 1.0f, 1.0f), vec("konum", "Konum", "Position"), num("zaman", "Zaman", "Time", 0.0f), num("olcek", "Ölçek", "Scale", 15.0f)},
         {outCol()}, "{o0} = kn_staticTv({i0}, {i1}, {i2}, {i3});", IN_ALL, "Bozuk televizyon karıncalanması.", "Broken TV static."},
        {"matrisTitreme", "Matris titremesi", "Matrix jitter", C::EFFECT,
         {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f), vec("konum", "Konum", "Position"), num("zaman", "Zaman", "Time", 0.0f), num("siddet", "Şiddet", "Intensity", 5.0f)},
         {outCol()}, "{o0} = kn_matrixJitter({i0}, {i1}, {i2}, {i3});", IN_ALL, "Şerit şerit çakan bozulma.", "Band-wise flicker."},
        {"dogrusalSis", "Doğrusal sis", "Linear fog", C::EFFECT,
         {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f), num("derinlik", "Derinlik", "Depth", 0.0f), num("baslangic", "Başlangıç", "Start", 5.0f), num("bitis", "Bitiş", "End", 15.0f),
          col("sisRenk", "Sis rengi", "Fog color", 0.0f, 0.0f, 0.2f)},
         {outCol()}, "{o0} = kn_linearFog({i0}, {i1}, {i2}, {i3}, {i4});", IN_ALL, "Başlangıçtan bitişe sise gömülür.", "Fades into fog from start to end."},
        {"usselSis", "Üssel sis", "Exponential fog", C::EFFECT,
         {col("renk", "Renk", "Color", 0.5f, 0.5f, 0.5f), num("derinlik", "Derinlik", "Depth", 0.0f), num("yogunluk", "Yoğunluk", "Density", 0.1f), col("sisRenk", "Sis rengi", "Fog color", 0.0f, 0.0f, 0.2f),
          num("us", "Üs", "Exponent", 2.0f, 1.0f, 4.0f)},
         {outCol()}, "{o0} = kn_exponentialFog({i0}, {i1}, {i2}, {i3}, {i4});", IN_ALL, "Yoğunluğa göre üssel sis.", "Exponential fog by density."},

        // ------------------------------------------------------------- çıkış
        {OUTPUT_NODE, "Materyal çıkışı", "Material output", C::OUTPUT,
         {col("renk", "Temel renk", "Base color", 0.8f, 0.8f, 0.8f), col("isima", "Işıma", "Emission", 0.0f, 0.0f, 0.0f), num("opaklik", "Opaklık", "Opacity", 1.0f, 0.0f, 1.0f)},
         {}, "", IN_ALL, "Temel renk ışıkla çarpılır, ışıma eklenir.", "Base color is lit, emission is added."},
    };
    return nodes;
}

} // namespace

int NodeDefinition::inputIndex(std::string_view port) const {
    for (std::size_t i = 0; i < inputs.size(); ++i) if (port == inputs[i].id) return static_cast<int>(i);
    return -1;
}

int NodeDefinition::outputIndex(std::string_view port) const {
    for (std::size_t i = 0; i < outputs.size(); ++i) if (port == outputs[i].id) return static_cast<int>(i);
    return -1;
}

const std::vector<NodeDefinition>& NodeCatalog::all() {
    static const std::vector<NodeDefinition> nodes = build();
    return nodes;
}

const NodeDefinition* NodeCatalog::find(std::string_view id) {
    for (const NodeDefinition& node : all()) if (id == node.id) return &node;
    return nullptr;
}

const char* NodeCatalog::categoryName(NodeCategory category, Language language) {
    const bool english = language == Language::ENGLISH;
    switch (category) {
        case NodeCategory::INPUT:    return english ? "Input" : "Girdi";
        case NodeCategory::CONSTANT: return english ? "Constant" : "Sabit";
        case NodeCategory::MATH:     return english ? "Math" : "Matematik";
        case NodeCategory::NOISE:    return english ? "Noise" : "Gürültü";
        case NodeCategory::PATTERN:  return english ? "Pattern" : "Desen";
        case NodeCategory::LIGHT:    return english ? "Light" : "Işık";
        case NodeCategory::EFFECT:   return english ? "Effect" : "Efekt";
        default:                     return english ? "Output" : "Çıkış";
    }
}

} // namespace Knode
