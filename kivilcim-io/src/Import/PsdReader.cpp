#include "Import/PsdReader.h"

#include "PsdDescriptor.h"
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace Kio {

namespace {

using Psd::Stream;
using Psd::Value;

constexpr int MAX_SIDE = 300000;                    // PSB sınırı
constexpr std::uint64_t MAX_PIXELS = 1ull << 30;    // tek katman / görüntü
constexpr std::uint16_t RESOURCE_RESOLUTION = 1005;
constexpr std::uint16_t RESOURCE_GLOBAL_ANGLE = 1037;
constexpr std::uint16_t RESOURCE_ICC = 1039;
constexpr std::uint16_t RESOURCE_VERSION_INFO = 1057;

enum class Mode { GRAY = 1, INDEXED = 2, RGB = 3, CMYK = 4, DUOTONE = 8, LAB = 9 };

struct Header {
    bool wide = false;      // PSB: uzunluklar 64 bit
    int channels = 0;
    int width = 0;
    int height = 0;
    int bits = 8;
    Mode mode = Mode::RGB;
};

// PSB'de uzunluğu 64 bit olan ek bilgi anahtarları
constexpr std::array WIDE_KEYS = {"LMsk", "Lr16", "Lr32", "Layr", "Mt16", "Mt32", "Mtrn", "Alph", "FMsk", "lnk2", "FEid", "FXid", "PxSD"};

// Ayar katmanları ile desen / degrade dolguları
constexpr std::array ADJUSTMENT_KEYS = {"levl", "curv", "expA", "vibA", "hue ", "hue2", "blnc", "blwh", "phfl", "mixr", "clrL", "nvrt",
                                        "post", "thrs", "grdm", "selc", "brit", "CgEd", "GdFl", "PtFl"};

Header readHeader(Stream& stream) {
    Header header;
    if (stream.key() != "8BPS") throw std::runtime_error("PSD dosyası değil");
    const int version = stream.u16();
    if (version != 1 && version != 2) throw std::runtime_error("PSD sürümü desteklenmiyor");
    header.wide = version == 2;
    stream.skip(6);
    header.channels = stream.u16();
    header.height = static_cast<int>(stream.u32());
    header.width = static_cast<int>(stream.u32());
    header.bits = stream.u16();
    header.mode = static_cast<Mode>(stream.u16());
    if (header.width <= 0 || header.height <= 0 || header.width > MAX_SIDE || header.height > MAX_SIDE ||
        static_cast<std::uint64_t>(header.width) * header.height > MAX_PIXELS) throw std::runtime_error("PSD boyutu geçersiz");
    if (header.bits != 8 && header.bits != 16 && header.bits != 32) throw std::runtime_error("PSD bit derinliği desteklenmiyor");
    switch (header.mode) {
        case Mode::GRAY: case Mode::INDEXED: case Mode::RGB: case Mode::CMYK: case Mode::DUOTONE: case Mode::LAB: break;
        default: throw std::runtime_error("PSD renk kipi desteklenmiyor");
    }
    return header;
}

// Renk kanalı sayısı (alfa hariç)
int colorChannels(Mode mode) {
    return mode == Mode::CMYK ? 4 : mode == Mode::RGB || mode == Mode::LAB ? 3 : 1;
}

bool unpackRow(const unsigned char* in, std::size_t size, unsigned char* out, std::size_t expected) {
    std::size_t i = 0, o = 0;
    while (i < size && o < expected) {
        const int n = static_cast<signed char>(in[i++]);
        if (n >= 0) {
            const std::size_t length = static_cast<std::size_t>(n) + 1;
            if (i + length > size) return false;
            std::memcpy(out + o, in + i, std::min(length, expected - o));
            i += length;
            o += length;
        } else if (n != -128) {
            if (i >= size) return false;
            const std::size_t length = static_cast<std::size_t>(1 - n);
            std::memset(out + o, in[i++], std::min(length, expected - o));
            o += length;
        }
    }
    return o >= expected;
}

// Ham baytlar (büyük uçlu, satır satır) → örnekler 0-1
struct Plane {
    int width = 0;
    int height = 0;
    std::vector<float> values;
};

Plane toPlane(const std::vector<unsigned char>& bytes, int width, int height, int bits) {
    Plane plane{width, height, {}};
    const std::size_t count = static_cast<std::size_t>(width) * height;
    plane.values.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (bits == 8) {
            plane.values[i] = bytes[i] / 255.0f;
        } else if (bits == 16) {
            plane.values[i] = static_cast<float>((bytes[i * 2] << 8) | bytes[i * 2 + 1]) / 65535.0f;
        } else {
            const std::uint32_t word = (static_cast<std::uint32_t>(bytes[i * 4]) << 24) | (static_cast<std::uint32_t>(bytes[i * 4 + 1]) << 16) |
                                       (static_cast<std::uint32_t>(bytes[i * 4 + 2]) << 8) | bytes[i * 4 + 3];
            const float value = std::bit_cast<float>(word);
            plane.values[i] = std::isfinite(value) ? value : 0.0f;
        }
    }
    return plane;
}

void decodeZip(const unsigned char* in, std::size_t size, std::vector<unsigned char>& bytes, int width, int height, int bits, bool predicted) {
    const int written = stbi_zlib_decode_buffer(reinterpret_cast<char*>(bytes.data()), static_cast<int>(bytes.size()),
                                                reinterpret_cast<const char*>(in), static_cast<int>(size));
    if (written < 0 || static_cast<std::size_t>(written) != bytes.size()) throw std::runtime_error("kanal açılamadı (ZIP)");
    if (!predicted) return;
    const std::size_t rowBytes = static_cast<std::size_t>(width) * (bits / 8);
    std::vector<unsigned char> row(rowBytes);
    for (int y = 0; y < height; ++y) {
        unsigned char* p = bytes.data() + y * rowBytes;
        if (bits == 8) {
            for (int x = 1; x < width; ++x) p[x] = static_cast<unsigned char>(p[x] + p[x - 1]);
        } else if (bits == 16) {
            for (int x = 1; x < width; ++x) {
                const int value = ((p[x * 2] << 8) | p[x * 2 + 1]) + ((p[x * 2 - 2] << 8) | p[x * 2 - 1]);
                p[x * 2] = static_cast<unsigned char>(value >> 8);
                p[x * 2 + 1] = static_cast<unsigned char>(value);
            }
        } else {   // 32 bit: bayt düzlemleri ayrı, fark bütün satır boyunca
            for (std::size_t i = 1; i < rowBytes; ++i) p[i] = static_cast<unsigned char>(p[i] + p[i - 1]);
            for (int x = 0; x < width; ++x) {
                for (int b = 0; b < 4; ++b) row[static_cast<std::size_t>(x) * 4 + b] = p[static_cast<std::size_t>(b) * width + x];
            }
            std::memcpy(p, row.data(), rowBytes);
        }
    }
}

// Sıkıştırma türü okunmuş kanal verisi
Plane readPlane(Stream& stream, int compression, int width, int height, const Header& header) {
    const std::uint64_t rowBytes = static_cast<std::uint64_t>(width) * (header.bits / 8);
    if (static_cast<std::uint64_t>(width) * height > MAX_PIXELS) throw std::runtime_error("katman çok büyük");
    std::vector<unsigned char> bytes(static_cast<std::size_t>(rowBytes * height));
    if (compression == 0) {
        std::memcpy(bytes.data(), stream.take(bytes.size()), bytes.size());
    } else if (compression == 1) {
        std::vector<std::uint32_t> lengths(height);
        for (std::uint32_t& length : lengths) length = header.wide ? stream.u32() : stream.u16();
        for (int y = 0; y < height; ++y) {
            if (!unpackRow(stream.take(lengths[y]), lengths[y], bytes.data() + y * rowBytes, static_cast<std::size_t>(rowBytes))) {
                throw std::runtime_error("kanal açılamadı (RLE)");
            }
        }
    } else if (compression == 2 || compression == 3) {
        if (bytes.size() > 0x7FFFFFFF || stream.remaining() > 0x7FFFFFFF) throw std::runtime_error("katman çok büyük");
        const std::size_t size = stream.remaining();
        decodeZip(stream.take(size), size, bytes, width, height, header.bits, compression == 3);
    } else {
        throw std::runtime_error("bilinmeyen sıkıştırma");
    }
    return toPlane(bytes, width, height, header.bits);
}

float encodeSrgb(float linear) {
    linear = std::clamp(linear, 0.0f, 1.0f);
    return linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
}

// Dosyadaki renk örnekleri → kodlanmış RGB 0-1
std::array<float, 3> toRgb(const Header& header, const float* c) {
    switch (header.mode) {
        case Mode::CMYK:   // PSD'de 1 mürekkepsiz demektir
            return {c[0] * c[3], c[1] * c[3], c[2] * c[3]};
        case Mode::LAB: {
            const float l = c[0] * 100.0f, a = c[1] * 255.0f - 128.0f, b = c[2] * 255.0f - 128.0f;
            const auto inverse = [](float t) { return t > 6.0f / 29.0f ? t * t * t : (t - 4.0f / 29.0f) * 3.0f * 36.0f / 841.0f; };
            const float fy = (l + 16.0f) / 116.0f;
            const float x = 0.9642f * inverse(fy + a / 500.0f), y = inverse(fy), z = 0.8249f * inverse(fy - b / 200.0f);   // D50
            return {encodeSrgb(3.1338561f * x - 1.6168667f * y - 0.4906146f * z), encodeSrgb(-0.9787684f * x + 1.9161415f * y + 0.0334540f * z),
                    encodeSrgb(0.0719453f * x - 0.2289914f * y + 1.4052427f * z)};
        }
        case Mode::RGB:
            if (header.bits == 32) return {encodeSrgb(c[0]), encodeSrgb(c[1]), encodeSrgb(c[2])};   // doğrusal
            return {c[0], c[1], c[2]};
        default: {
            const float gray = header.bits == 32 ? encodeSrgb(c[0]) : c[0];
            return {gray, gray, gray};
        }
    }
}

unsigned char toByte(float value) {
    return static_cast<unsigned char>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
}

// Genel ışığın açısı (derece); yoksa Photoshop'un varsayılanı
float globalAngle(Stream stream) {
    while (stream.remaining() >= 12) {
        stream.key();
        const std::uint16_t id = stream.u16();
        stream.pascal(2);
        const std::uint32_t size = stream.u32();
        Stream body = stream.part(size);
        if (size % 2 != 0 && stream.remaining() > 0) stream.skip(1);
        if (id == RESOURCE_GLOBAL_ANGLE && size >= 4) return static_cast<float>(std::clamp(body.i32(), -360, 360));
    }
    return 120.0f;
}

void readResources(Stream stream, double& resolution, std::vector<unsigned char>& icc, bool& hasMerged) {
    while (stream.remaining() >= 12) {
        stream.key();                       // "8BIM", "MeSa" ...
        const std::uint16_t id = stream.u16();
        stream.pascal(2);
        const std::uint32_t size = stream.u32();
        Stream body = stream.part(size);
        if (size % 2 != 0 && stream.remaining() > 0) stream.skip(1);
        if (id == RESOURCE_RESOLUTION && size >= 4) {
            const double value = body.u32() / 65536.0;
            if (value >= 1.0 && value <= 100000.0) resolution = value;
        } else if (id == RESOURCE_ICC) {
            const unsigned char* data = body.take(size);
            icc.assign(data, data + size);
        } else if (id == RESOURCE_VERSION_INFO && size >= 5) {
            body.u32();
            hasMerged = body.u8() != 0;
        }
    }
}

// Katman kaydının, kanal verisi okunana kadar gereken parçaları
struct Record {
    struct Channel {
        int id = 0;
        std::uint64_t length = 0;
    };
    PsdLayer layer;
    std::vector<Channel> channels;
    int section = 0;                // lsct: 1 açık grup, 2 kapalı grup, 3 grubun alt sınırı
    bool solidColor = false;
    std::array<float, 3> color{};
    std::string smartId;
};

double channelOf(const Value& color, const char* name) { return std::clamp(color.numberOf(name) / 255.0, 0.0, 1.0); }

void readSmartObject(Stream& body, Record& record) {
    if (body.key() != "soLD") return;
    body.u32();                     // sürüm
    body.u32();                     // tanımlayıcı sürümü
    const Value object = Psd::readDescriptor(body);
    const Value* id = object.find("Idnt");
    const Value* corners = object.find("nonAffineTransform");
    const Value* affine = object.find("Trnf");
    if (id == nullptr || affine == nullptr || affine->items.size() != 8) return;
    record.smartId = id->text;
    bool plain = true;
    for (int i = 0; i < 8; ++i) {
        record.layer.corners[i] = affine->items[i].second.number;
        if (corners != nullptr && corners->items.size() == 8 && std::fabs(corners->items[i].second.number - record.layer.corners[i]) > 0.5) plain = false;
    }
    if (const Value* warp = object.find("warp")) {
        const Value* style = warp->find("warpStyle");
        if (style != nullptr && style->text != "warpNone") plain = false;
    }
    if (const Value* quilt = object.find("quiltWarp"); quilt != nullptr && quilt->find("warpStyle") != nullptr && quilt->find("warpStyle")->text != "warpNone") plain = false;
    if (const Value* filters = object.find("filterFX"); filters != nullptr && filters->numberOf("enab", 1.0) != 0.0) plain = false;
    record.layer.smartPlain = plain;
}

// Stil rengi: RGB, gri, HSB ya da CMYK (profilsiz yaklaşık)
void effectColor(const Value& effect, const char* name, float (&color)[3]) {
    const Value* value = effect.find(name);
    if (value == nullptr) return;
    const auto percent = [&](const char* key) { return static_cast<float>(std::clamp(value->numberOf(key) / 100.0, 0.0, 1.0)); };
    if (value->find("Rd  ") != nullptr) {
        color[0] = static_cast<float>(channelOf(*value, "Rd  "));
        color[1] = static_cast<float>(channelOf(*value, "Grn "));
        color[2] = static_cast<float>(channelOf(*value, "Bl  "));
    } else if (value->find("Gry ") != nullptr) {
        color[0] = color[1] = color[2] = 1.0f - percent("Gry ");        // mürekkep yüzdesi
    } else if (value->find("Cyn ") != nullptr) {
        const float black = 1.0f - percent("Blck");
        color[0] = (1.0f - percent("Cyn ")) * black;
        color[1] = (1.0f - percent("Mgnt")) * black;
        color[2] = (1.0f - percent("Ylw ")) * black;
    } else if (value->find("Brgh") != nullptr) {
        const float hue = static_cast<float>(value->numberOf("H   ") / 60.0), saturation = percent("Strt"), bright = percent("Brgh");
        for (int c = 0; c < 3; ++c) {
            const float turn = std::fmod(hue + (c == 0 ? 0.0f : c == 1 ? 4.0f : 2.0f) + 12.0f, 6.0f);
            color[c] = bright * (1.0f - saturation * std::clamp(2.0f - std::fabs(turn - 3.0f), 0.0f, 1.0f));
        }
    }
}

bool enabledEffect(const Value& effect) { return effect.type == "Objc" && effect.numberOf("enab", 0.0) != 0.0; }

// "lfx2" / "lmfx": açık stiller. Yeni Photoshop aynı türden birkaç tane yazabilir ("dropShadowMulti"); en üstteki alınır.
void readEffects(const Value& effects, PsdLayer& layer) {
    if (effects.numberOf("masterFXSwitch", 1.0) == 0.0) return;
    using Kind = PsdLayer::Effect::Kind;
    const auto add = [&](const Value& source, const std::string& name) {
        PsdLayer::Effect effect;
        bool supported = true;
        effect.opacity = static_cast<float>(std::clamp(source.numberOf("Opct", 100.0) / 100.0, 0.0, 1.0));
        effect.size = static_cast<float>(std::clamp(source.numberOf("blur"), 0.0, 5000.0));
        effect.distance = static_cast<float>(std::clamp(source.numberOf("Dstn"), 0.0, 30000.0));
        effect.amount = static_cast<float>(std::clamp(source.numberOf("Ckmt") / 100.0, 0.0, 1.0));
        effect.angle = static_cast<float>(std::clamp(source.numberOf("lagl", 120.0), -360.0, 360.0));
        effect.globalAngle = source.numberOf("uglg") != 0.0;
        effectColor(source, "Clr ", effect.color);
        const auto word = [&](const char* key) {
            const Value* value = source.find(key);
            return value != nullptr ? value->text : std::string();
        };
        if (name == "DrSh") effect.kind = Kind::SHADOW;
        else if (name == "IrSh") effect.kind = Kind::INNER_SHADOW;
        else if (name == "OrGl") {
            effect.kind = Kind::GLOW;
            supported = source.find("Grad") == nullptr;
        } else if (name == "IrGl") {
            effect.kind = Kind::INNER_GLOW;
            supported = source.find("Grad") == nullptr && word("glwS") != "SrcC";
        } else if (name == "SoFi") effect.kind = Kind::COLOR;
        else if (name == "FrFX") {
            effect.kind = Kind::STROKE;
            effect.size = static_cast<float>(std::clamp(source.numberOf("Sz  "), 0.0, 5000.0));
            effect.position = word("Styl") == "InsF" ? 1 : word("Styl") == "CtrF" ? 2 : 0;
            supported = word("PntT").empty() || word("PntT") == "SClr";
        } else if (name == "ebbl") {
            effect.kind = Kind::BEVEL;
            effectColor(source, "hglC", effect.color);
            effectColor(source, "sdwC", effect.color2);
            effect.opacity = static_cast<float>(std::clamp((source.numberOf("hglO", 75.0) + source.numberOf("sdwO", 75.0)) / 200.0, 0.0, 1.0));
            effect.amount = static_cast<float>(std::clamp(source.numberOf("srgR", 100.0) / 100.0, 0.0, 10.0));
            if (word("bvlD") == "Out ") effect.angle += 180.0f;
            supported = (word("bvlS").empty() || word("bvlS") == "InrB") && (word("bvlT").empty() || word("bvlT") == "SfBL");
            if (word("bvlD") == "Out " && effect.globalAngle) supported = false;     // çukur + genel ışık: açı sonradan değişir
        } else supported = false;
        const bool taken = std::any_of(layer.effects.begin(), layer.effects.end(), [&](const PsdLayer::Effect& other) { return other.kind == effect.kind; });
        if (supported && !taken) layer.effects.push_back(effect);
        else layer.otherEffects = true;
    };
    static constexpr std::array<std::pair<const char*, const char*>, 5> LISTS = {{
        {"dropShadowMulti", "DrSh"}, {"innerShadowMulti", "IrSh"}, {"frameFXMulti", "FrFX"}, {"solidFillMulti", "SoFi"}, {"gradientFillMulti", "GrFl"}}};
    for (const auto& [list, name] : LISTS) {
        const Value* many = effects.find(list);
        if (many == nullptr) continue;
        for (const auto& [unused, item] : many->items) {
            if (enabledEffect(item)) add(item, name);
        }
    }
    for (const auto& [name, value] : effects.items) {
        const bool listed = std::any_of(LISTS.begin(), LISTS.end(), [&](const auto& list) { return name == list.second && effects.find(list.first) != nullptr; });
        if (!listed && enabledEffect(value)) add(value, name);
    }
}

void readLayerBlock(const std::string& key, Stream body, Record& record) {
    PsdLayer& layer = record.layer;
    if (key == "luni") {
        layer.name = body.unicode();
    } else if (key == "lsct" || key == "lsdk") {
        record.section = static_cast<int>(body.u32());
        if (body.remaining() >= 8) {
            body.key();
            layer.blend = body.key();
        }
    } else if (key == "iOpa") {
        layer.fillOpacity = body.u8() / 255.0f;
    } else if (key == "TySh" || key == "tySh") {
        layer.kind = PsdLayer::Kind::TEXT;
    } else if (key == "vscg" || key == "vstk" || key == "vogk") {
        if (layer.kind == PsdLayer::Kind::PIXEL || layer.kind == PsdLayer::Kind::FILL) layer.kind = PsdLayer::Kind::SHAPE;
    } else if (key == "SoCo") {
        body.u32();
        const Value fill = Psd::readDescriptor(body);
        if (const Value* color = fill.find("Clr "); color != nullptr && color->find("Rd  ") != nullptr) {
            record.solidColor = true;
            record.color = {static_cast<float>(channelOf(*color, "Rd  ")), static_cast<float>(channelOf(*color, "Grn ")),
                            static_cast<float>(channelOf(*color, "Bl  "))};
        }
        if (layer.kind == PsdLayer::Kind::PIXEL) layer.kind = PsdLayer::Kind::FILL;
    } else if (key == "SoLd" || key == "SoLE") {
        layer.kind = PsdLayer::Kind::SMART_OBJECT;
        readSmartObject(body, record);
    } else if (key == "lfx2" || key == "lmfx") {
        body.u32();
        body.u32();
        const Value effects = Psd::readDescriptor(body);
        layer.effects.clear();          // ikisi de varsa sonraki (lmfx) tamdır
        layer.otherEffects = false;
        readEffects(effects, layer);
    } else if (std::any_of(ADJUSTMENT_KEYS.begin(), ADJUSTMENT_KEYS.end(), [&](const char* known) { return key == known; })) {
        layer.kind = PsdLayer::Kind::ADJUSTMENT;
        layer.adjustment = key;
    }
}

bool isWideKey(const std::string& key) {
    return std::any_of(WIDE_KEYS.begin(), WIDE_KEYS.end(), [&](const char* known) { return key == known; });
}

Record readRecord(Stream& stream, const Header& header) {
    Record record;
    PsdLayer& layer = record.layer;
    const auto box = [](Stream& from, int& left, int& top, int& width, int& height) {
        top = from.i32();
        left = from.i32();
        const std::int64_t bottom = from.i32(), right = from.i32();
        if (bottom - top > MAX_SIDE || right - left > MAX_SIDE) throw std::runtime_error("katman kutusu geçersiz");
        width = static_cast<int>(std::max<std::int64_t>(right - left, 0));
        height = static_cast<int>(std::max<std::int64_t>(bottom - top, 0));
    };
    box(stream, layer.left, layer.top, layer.width, layer.height);
    const int channelCount = stream.u16();
    for (int i = 0; i < channelCount; ++i) {
        Record::Channel channel;
        channel.id = stream.i16();
        channel.length = stream.length(header.wide);
        record.channels.push_back(channel);
    }
    stream.skip(4);                 // "8BIM"
    layer.blend = stream.key();
    const float opacity = stream.u8() / 255.0f;
    layer.clipped = stream.u8() != 0;
    layer.visible = (stream.u8() & 2) == 0;
    stream.skip(1);

    Stream extra = stream.part(stream.u32());
    if (Stream mask = extra.part(extra.u32()); mask.remaining() >= 18) {
        layer.mask.exists = true;
        box(mask, layer.mask.left, layer.mask.top, layer.mask.width, layer.mask.height);
        layer.mask.outside = mask.u8();
        layer.mask.enabled = (mask.u8() & 2) == 0;
    }
    extra.skip(extra.u32());        // karışım aralıkları
    layer.name = extra.pascal(4);
    while (extra.remaining() >= 12) {
        const std::string signature = extra.key();
        if (signature != "8BIM" && signature != "8B64") break;
        const std::string key = extra.key();
        const std::uint64_t length = extra.length(header.wide && isWideKey(key));
        Stream body = extra.part(length);
        if (length % 2 != 0 && extra.remaining() > 0) extra.skip(1);
        try {
            readLayerBlock(key, body, record);
        } catch (const std::runtime_error&) {
            // Anlaşılmayan ek bilgi katmanın kendisini düşürmez; pikselleri yine okunur.
        }
    }
    layer.opacity = opacity;
    return record;
}

void readChannels(Stream& stream, Record& record, const Header& header) {
    PsdLayer& layer = record.layer;
    const int colors = colorChannels(header.mode);
    std::array<Plane, 4> planes;
    Plane alpha;
    bool complete = true;
    for (const Record::Channel& channel : record.channels) {
        Stream data = stream.part(channel.length);
        const bool isMask = channel.id == -2;
        const bool wanted = isMask || channel.id == -1 || (channel.id >= 0 && channel.id < colors);
        const int width = isMask ? layer.mask.width : layer.width;
        const int height = isMask ? layer.mask.height : layer.height;
        if (!wanted || channel.length < 2 || width <= 0 || height <= 0) continue;
        const int compression = data.u16();
        Plane plane = readPlane(data, compression, width, height, header);
        if (isMask) {
            layer.mask.values.resize(plane.values.size());
            std::transform(plane.values.begin(), plane.values.end(), layer.mask.values.begin(), toByte);
        } else if (channel.id == -1) {
            alpha = std::move(plane);
        } else {
            planes[channel.id] = std::move(plane);
        }
    }
    for (int c = 0; c < colors; ++c) complete = complete && !planes[c].values.empty();
    if (!complete || layer.width <= 0 || layer.height <= 0) return;

    const std::size_t count = static_cast<std::size_t>(layer.width) * layer.height;
    layer.rgba.resize(count * 4);
    for (std::size_t i = 0; i < count; ++i) {
        float samples[4] = {};
        for (int c = 0; c < colors; ++c) samples[c] = planes[c].values[i];
        const std::array<float, 3> rgb = toRgb(header, samples);
        for (int c = 0; c < 3; ++c) layer.rgba[i * 4 + c] = toByte(rgb[c]);
        layer.rgba[i * 4 + 3] = alpha.values.empty() ? 255 : toByte(alpha.values[i]);
    }
}

// Katman kayıtları + kanalları → gruplara bağlanmış liste
void readLayers(Stream& stream, const Header& header, PsdDocument& document, std::vector<std::string>& smartIds) {
    const int count = std::abs(static_cast<int>(stream.i16()));
    std::vector<Record> records;
    records.reserve(count);
    for (int i = 0; i < count; ++i) records.push_back(readRecord(stream, header));
    for (Record& record : records) readChannels(stream, record, header);

    std::vector<std::size_t> open;      // alt sınırı görülen grupların ilk üyesi
    for (Record& record : records) {
        PsdLayer& layer = record.layer;
        if (record.section == 3) {
            open.push_back(document.layers.size());
            continue;
        }
        if (record.section == 1 || record.section == 2) {
            layer.kind = PsdLayer::Kind::GROUP;
            layer.expanded = record.section == 1;
            layer.rgba.clear();
            const int self = static_cast<int>(document.layers.size());
            const std::size_t first = open.empty() ? document.layers.size() : open.back();
            if (!open.empty()) open.pop_back();
            for (std::size_t i = first; i < document.layers.size(); ++i) {
                if (document.layers[i].parent < 0) document.layers[i].parent = self;
            }
        } else if (layer.rgba.empty() && record.solidColor && layer.kind == PsdLayer::Kind::FILL) {
            layer.left = layer.top = 0;
            layer.width = document.width;
            layer.height = document.height;
            layer.rgba.resize(static_cast<std::size_t>(layer.width) * layer.height * 4);
            for (std::size_t i = 0; i < layer.rgba.size(); i += 4) {
                for (int c = 0; c < 3; ++c) layer.rgba[i + c] = toByte(record.color[c]);
                layer.rgba[i + 3] = 255;
            }
        }
        smartIds.push_back(record.smartId);
        document.layers.push_back(std::move(layer));
    }
}

// Gömülü akıllı nesne dosyaları
void readLinkedFiles(Stream stream, PsdDocument& document) {
    while (stream.remaining() >= 16) {
        const std::uint64_t length = stream.u64();
        Stream entry = stream.part(length);
        if (length % 4 != 0) stream.skip(std::min<std::uint64_t>(4 - length % 4, stream.remaining()));
        const std::string kind = entry.key();
        const std::uint32_t version = entry.u32();
        (void)version;
        PsdDocument::File file;
        file.id = entry.pascal(1);
        file.name = entry.unicode();
        entry.skip(8);                      // dosya türü, oluşturan
        const std::uint64_t size = entry.u64();
        if (entry.u8() != 0) {
            entry.u32();
            Psd::readDescriptor(entry);
        }
        if (kind != "liFD") continue;       // dış dosyaya bağlı
        const unsigned char* data = entry.take(size);
        file.bytes.assign(data, data + size);
        document.files.push_back(std::move(file));
    }
}

struct Sections {
    Header header;
    Stream resources;
    Stream layers;
    Stream merged;
};

Sections split(const std::vector<unsigned char>& bytes) {
    Stream stream(bytes.data(), bytes.size());
    const Header header = readHeader(stream);
    stream.skip(stream.u32());              // renk kipi verisi
    Stream resources = stream.part(stream.u32());
    Stream layers = stream.part(stream.length(header.wide));
    return {header, resources, layers, stream};
}

} // namespace

bool PsdReader::isPsd(const std::vector<unsigned char>& bytes) {
    return bytes.size() > 26 && std::memcmp(bytes.data(), "8BPS", 4) == 0;
}

bool PsdReader::decodeMerged(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error) {
    try {
        Sections sections = split(bytes);
        const Header& header = sections.header;
        double resolution = 72.0;
        bool real = true;
        readResources(sections.resources, resolution, image.iccProfile, real);
        if (header.mode == Mode::CMYK || header.mode == Mode::LAB) image.iccProfile.clear();   // RGB'ye burada çevriliyor

        // Birleşik görüntünün alfası varsa katman sayısı eksi yazılır; diğer ek kanallar seçim kanallarıdır.
        bool transparent = false;
        if (sections.layers.remaining() >= 4) {
            Stream layers = sections.layers;
            const std::uint64_t length = layers.length(header.wide);
            if (length >= 2) transparent = layers.i16() < 0;
            else {
                layers.skip(layers.u32());
                while (layers.remaining() >= 12) {
                    layers.key();
                    const std::string key = layers.key();
                    const std::uint64_t size = layers.length(header.wide && isWideKey(key));
                    Stream body = layers.part(size);
                    if (size % 4 != 0) layers.skip(std::min<std::uint64_t>(4 - size % 4, layers.remaining()));
                    if ((key == "Lr16" || key == "Lr32") && body.remaining() >= 2) transparent = body.i16() < 0;
                    if (key == "Mt16" || key == "Mt32" || key == "Mtrn") transparent = true;
                }
            }
        }
        if (header.mode == Mode::INDEXED) throw std::runtime_error("paletli PSD desteklenmiyor");
        const int colors = colorChannels(header.mode);
        if (header.channels < colors) throw std::runtime_error("PSD kanalları eksik");
        const int used = colors + (transparent && header.channels > colors ? 1 : 0);

        Stream& stream = sections.merged;
        const int compression = stream.u16();
        std::vector<Plane> planes;
        if (compression == 1) {   // bütün kanalların satır uzunlukları önde
            const std::uint64_t entry = header.wide ? 4 : 2;
            Stream lengths = stream.part(entry * header.channels * header.height);
            const std::uint64_t rowBytes = static_cast<std::uint64_t>(header.width) * (header.bits / 8);
            for (int c = 0; c < used; ++c) {
                std::vector<unsigned char> plane(static_cast<std::size_t>(rowBytes * header.height));
                for (int y = 0; y < header.height; ++y) {
                    const std::uint32_t length = header.wide ? lengths.u32() : lengths.u16();
                    if (!unpackRow(stream.take(length), length, plane.data() + y * rowBytes, static_cast<std::size_t>(rowBytes))) {
                        throw std::runtime_error("görüntü açılamadı (RLE)");
                    }
                }
                planes.push_back(toPlane(plane, header.width, header.height, header.bits));
            }
        } else if (compression == 0) {
            for (int c = 0; c < used; ++c) planes.push_back(readPlane(stream, 0, header.width, header.height, header));
        } else {
            throw std::runtime_error("birleşik görüntünün sıkıştırması desteklenmiyor");
        }

        image.width = header.width;
        image.height = header.height;
        image.channels = used > colors ? 4 : 3;
        image.bitsPerSample = header.bits == 8 ? 8 : 16;
        const std::size_t count = static_cast<std::size_t>(header.width) * header.height;
        if (image.bitsPerSample == 8) image.samples8.resize(count * image.channels);
        else image.samples16.resize(count * image.channels);
        for (std::size_t i = 0; i < count; ++i) {
            float samples[4] = {};
            for (int c = 0; c < colors; ++c) samples[c] = planes[c].values[i];
            const std::array<float, 3> rgb = toRgb(header, samples);
            float pixel[4] = {rgb[0], rgb[1], rgb[2], 1.0f};
            if (image.channels == 4) {   // Photoshop saydam yerleri beyazla karıştırıp yazar
                const float a = std::clamp(planes[colors].values[i], 0.0f, 1.0f);
                for (int c = 0; c < 3 && a > 0.0f; ++c) pixel[c] = (pixel[c] - (1.0f - a)) / a;
                pixel[3] = a;
            }
            for (int c = 0; c < image.channels; ++c) {
                const float value = std::clamp(pixel[c], 0.0f, 1.0f);
                if (image.bitsPerSample == 8) image.samples8[i * image.channels + c] = toByte(value);
                else image.samples16[i * image.channels + c] = static_cast<std::uint16_t>(value * 65535.0f + 0.5f);
            }
        }
        return true;
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

bool PsdReader::decodeLayers(const std::vector<unsigned char>& bytes, PsdDocument& document, std::string& error) {
    document = PsdDocument{};
    try {
        Sections sections = split(bytes);
        const Header& header = sections.header;
        document.width = header.width;
        document.height = header.height;
        document.bits = header.bits;
        readResources(sections.resources, document.resolution, document.iccProfile, document.hasMerged);
        document.approximateColor = header.mode == Mode::CMYK;
        if (header.mode == Mode::CMYK || header.mode == Mode::LAB) document.iccProfile.clear();   // RGB'ye burada çevrildi
        Stream& stream = sections.layers;
        if (stream.remaining() < 4) return true;

        std::vector<std::string> smartIds;
        const std::uint64_t length = stream.length(header.wide);
        if (length >= 2) {
            Stream layers = stream.part(length);
            readLayers(layers, header, document, smartIds);
        }
        if (stream.remaining() >= 4) stream.skip(stream.u32());   // genel maske
        while (stream.remaining() >= 12) {
            const std::string signature = stream.key();
            if (signature != "8BIM" && signature != "8B64") break;
            const std::string key = stream.key();
            const std::uint64_t size = stream.length(header.wide && isWideKey(key));
            Stream body = stream.part(size);
            if (size % 4 != 0) stream.skip(std::min<std::uint64_t>(4 - size % 4, stream.remaining()));
            if ((key == "Lr16" || key == "Lr32" || key == "Layr") && document.layers.empty() && size >= 2) {
                readLayers(body, header, document, smartIds);   // 16 ve 32 bit belgelerin katmanları buradadır
            } else if (key == "lnk2" || key == "lnkD" || key == "lnk3") {
                try {
                    readLinkedFiles(body, document);
                } catch (const std::runtime_error&) {
                    // Gömülü dosya okunamadı: katman pikselleriyle açılır.
                }
            }
        }
        const float lightAngle = globalAngle(sections.resources);
        for (PsdLayer& layer : document.layers) {
            for (PsdLayer::Effect& effect : layer.effects) {
                if (effect.globalAngle) effect.angle = lightAngle;
            }
        }
        for (std::size_t i = 0; i < document.layers.size(); ++i) {
            if (smartIds[i].empty()) continue;
            for (std::size_t f = 0; f < document.files.size(); ++f) {
                if (document.files[f].id == smartIds[i]) document.layers[i].smartSource = static_cast<int>(f);
            }
        }
        return true;
    } catch (const std::exception& exception) {
        document = PsdDocument{};
        error = exception.what();
        return false;
    }
}

} // namespace Kio
