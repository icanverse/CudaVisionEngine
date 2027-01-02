#include "Export/ImageExporter.h"

#include "Codec/ImageCodecs.h"
#include "Codec/WebpCodec.h"

#include "stb_image_resize.h"
#include "stb_image_write.h"

#include <algorithm>
#include <thread>
#include <cctype>
#include <iterator>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <locale>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace Kio {

namespace {

void appendBytes(void* context, void* data, int size) {
    auto* buffer = static_cast<std::vector<unsigned char>*>(context);
    const auto* bytes = static_cast<const unsigned char*>(data);
    buffer->insert(buffer->end(), bytes, bytes + size);
}

bool writeFile(const std::string& pathUtf8, const std::vector<unsigned char>& bytes, std::string& error) {
    // UTF-8 yol: Windows'ta Türkçe karakterli yollar da açılır (stb'nin fopen'ı açamazdı).
    const std::filesystem::path path(std::u8string(pathUtf8.begin(), pathUtf8.end()));
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        error = "Dosya yazılamadı: " + pathUtf8;
        return false;
    }
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) {
        error = "Dosya yazılamadı: " + pathUtf8;
        return false;
    }
    return true;
}

// 8 bit PNG'ye iCCP parçası ekler (IHDR'den hemen sonra).
std::vector<unsigned char> embedPngIcc(const std::vector<unsigned char>& png, const std::vector<unsigned char>& icc) {
    if (png.size() < 33) return png;
    // IHDR: 8 bayt imza + 25 bayt parça. iCCP gövdesi encodePng16'nın ürettiğiyle aynı; oradan alınır.
    RawImage probe;
    probe.width = 1; probe.height = 1; probe.channels = 1; probe.bitsPerSample = 16;
    probe.samples16 = {0};
    probe.iccProfile = icc;
    const std::vector<unsigned char> sample = ImageCodecs::encodePng16(probe, 0);
    // sample: imza(8) + IHDR(25) + iCCP(...) + IDAT + IEND → iCCP parçasını kopyala
    std::size_t at = 33;
    std::vector<unsigned char> chunk;
    while (at + 12 <= sample.size()) {
        const std::uint32_t length = (static_cast<std::uint32_t>(sample[at]) << 24) | (sample[at + 1] << 16) |
                                     (sample[at + 2] << 8) | sample[at + 3];
        if (std::equal(sample.begin() + at + 4, sample.begin() + at + 8, "iCCP")) {
            chunk.assign(sample.begin() + at, sample.begin() + at + 12 + length);
            break;
        }
        at += 12 + length;
    }
    if (chunk.empty()) return png;
    std::vector<unsigned char> out(png.begin(), png.begin() + 33);
    out.insert(out.end(), chunk.begin(), chunk.end());
    out.insert(out.end(), png.begin() + 33, png.end());
    return out;
}

// JPEG'e APP2 ICC_PROFILE parçaları ekler (SOI'den hemen sonra; 65519 baytlık dilimler).
std::vector<unsigned char> embedJpegIcc(const std::vector<unsigned char>& jpeg, const std::vector<unsigned char>& icc) {
    if (jpeg.size() < 2) return jpeg;
    constexpr std::size_t SLICE = 65519;
    const std::size_t total = (icc.size() + SLICE - 1) / SLICE;
    if (total == 0 || total > 255) return jpeg;
    std::vector<unsigned char> out(jpeg.begin(), jpeg.begin() + 2);
    for (std::size_t i = 0; i < total; ++i) {
        const std::size_t begin = i * SLICE;
        const std::size_t size = std::min(SLICE, icc.size() - begin);
        const std::size_t length = size + 16;
        out.insert(out.end(), {0xFF, 0xE2, static_cast<unsigned char>(length >> 8), static_cast<unsigned char>(length & 0xFF)});
        const char* tag = "ICC_PROFILE";
        out.insert(out.end(), tag, tag + 12);   // sondaki 0 dahil
        out.push_back(static_cast<unsigned char>(i + 1));
        out.push_back(static_cast<unsigned char>(total));
        out.insert(out.end(), icc.begin() + begin, icc.begin() + begin + size);
    }
    out.insert(out.end(), jpeg.begin() + 2, jpeg.end());
    return out;
}

// Tek sayfalık PDF: görüntü JPEG olarak gömülür.
// Gömülecek, kodlanmış bir sayfa görüntüsü.
struct EncodedPage {
    std::vector<unsigned char> bytes;   // JPEG (PDF ve şeffaflıksız sunum) ya da PNG
    bool png = false;
    int width = 0;
    int height = 0;
};

// Her sayfa kendi boyutunda (dpi'ye göre punto); görüntü JPEG (DCTDecode).
std::vector<unsigned char> buildPdf(const std::vector<EncodedPage>& pages, int dpi) {
    std::vector<unsigned char> pdf;
    std::vector<std::size_t> offsets;
    const auto text = [&pdf](const std::string& value) { pdf.insert(pdf.end(), value.begin(), value.end()); };
    const auto begin = [&](int number) {
        if (static_cast<int>(offsets.size()) < number) offsets.resize(number, 0);
        offsets[number - 1] = pdf.size();
        text(std::to_string(number) + " 0 obj\n");
    };
    const auto number = [](double value) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out.setf(std::ios::fixed);
        out.precision(2);
        out << value;
        return out.str();
    };

    // Nesneler: 1 katalog, 2 sayfalar, sonra her sayfa için 3 nesne (sayfa, görüntü, içerik).
    const int count = static_cast<int>(pages.size());
    std::string kids;
    for (int i = 0; i < count; ++i) kids += std::to_string(3 + i * 3) + " 0 R ";

    text("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    begin(1);
    text("<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    begin(2);
    text("<< /Type /Pages /Kids [" + kids + "] /Count " + std::to_string(count) + " >>\nendobj\n");

    for (int i = 0; i < count; ++i) {
        const EncodedPage& page = pages[i];
        const int pageObject = 3 + i * 3;
        const std::string width = number(page.width * 72.0 / std::max(dpi, 1));
        const std::string height = number(page.height * 72.0 / std::max(dpi, 1));

        begin(pageObject);
        text("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 " + width + " " + height + "] /Resources << /XObject << /Im0 " +
             std::to_string(pageObject + 1) + " 0 R >> >> /Contents " + std::to_string(pageObject + 2) + " 0 R >>\nendobj\n");

        begin(pageObject + 1);
        text("<< /Type /XObject /Subtype /Image /Width " + std::to_string(page.width) + " /Height " +
             std::to_string(page.height) + " /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length " +
             std::to_string(page.bytes.size()) + " >>\nstream\n");
        pdf.insert(pdf.end(), page.bytes.begin(), page.bytes.end());
        text("\nendstream\nendobj\n");

        const std::string content = "q " + width + " 0 0 " + height + " 0 0 cm /Im0 Do Q";
        begin(pageObject + 2);
        text("<< /Length " + std::to_string(content.size()) + " >>\nstream\n" + content + "\nendstream\nendobj\n");
    }

    const std::size_t xref = pdf.size();
    text("xref\n0 " + std::to_string(offsets.size() + 1) + "\n0000000000 65535 f \n");
    for (std::size_t offset : offsets) {
        char line[24];
        std::snprintf(line, sizeof(line), "%010zu 00000 n \n", offset);
        text(line);
    }
    text("trailer\n<< /Size " + std::to_string(offsets.size() + 1) + " /Root 1 0 R >>\nstartxref\n" +
         std::to_string(xref) + "\n%%EOF\n");
    return pdf;
}

// ---------------------------------------------------------------- ZIP (sıkıştırmasız)
class StoredZip {
public:
    void add(const std::string& name, const std::vector<unsigned char>& data) {
        Entry entry{name, crc32(data), static_cast<std::uint32_t>(data.size()), static_cast<std::uint32_t>(bytes.size())};
        u32(0x04034b50); u16(20); u16(0); u16(0); u16(DOS_TIME); u16(DOS_DATE);
        u32(entry.crc); u32(entry.size); u32(entry.size);
        u16(static_cast<std::uint16_t>(name.size())); u16(0);
        bytes.insert(bytes.end(), name.begin(), name.end());
        bytes.insert(bytes.end(), data.begin(), data.end());
        entries.push_back(std::move(entry));
    }

    void add(const std::string& name, const std::string& text) {
        add(name, std::vector<unsigned char>(text.begin(), text.end()));
    }

    std::vector<unsigned char> finish() {
        const std::uint32_t directoryOffset = static_cast<std::uint32_t>(bytes.size());
        for (const Entry& entry : entries) {
            u32(0x02014b50); u16(20); u16(20); u16(0); u16(0); u16(DOS_TIME); u16(DOS_DATE);
            u32(entry.crc); u32(entry.size); u32(entry.size);
            u16(static_cast<std::uint16_t>(entry.name.size())); u16(0); u16(0); u16(0); u16(0); u32(0);
            u32(entry.offset);
            bytes.insert(bytes.end(), entry.name.begin(), entry.name.end());
        }
        const std::uint32_t directorySize = static_cast<std::uint32_t>(bytes.size()) - directoryOffset;
        u32(0x06054b50); u16(0); u16(0);
        u16(static_cast<std::uint16_t>(entries.size())); u16(static_cast<std::uint16_t>(entries.size()));
        u32(directorySize); u32(directoryOffset); u16(0);
        return std::move(bytes);
    }

private:
    static constexpr std::uint16_t DOS_TIME = 0;                              // 00:00
    static constexpr std::uint16_t DOS_DATE = ((2026 - 1980) << 9) | (1 << 5) | 1;

    struct Entry {
        std::string name;
        std::uint32_t crc;
        std::uint32_t size;
        std::uint32_t offset;
    };

    static std::uint32_t crc32(const std::vector<unsigned char>& data) {
        static std::uint32_t table[256] = {};
        static bool ready = false;
        if (!ready) {
            for (std::uint32_t i = 0; i < 256; ++i) {
                std::uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                table[i] = c;
            }
            ready = true;
        }
        std::uint32_t crc = 0xFFFFFFFFu;
        for (unsigned char byte : data) crc = table[(crc ^ byte) & 0xFFu] ^ (crc >> 8);
        return crc ^ 0xFFFFFFFFu;
    }

    void u16(std::uint16_t v) { bytes.push_back(v & 0xFF); bytes.push_back(v >> 8); }
    void u32(std::uint32_t v) { u16(static_cast<std::uint16_t>(v & 0xFFFF)); u16(static_cast<std::uint16_t>(v >> 16)); }

    std::vector<unsigned char> bytes;
    std::vector<Entry> entries;
};

// Slayt boyutu (inç): görüntü dpi'ye göre, 1-56 inç aralığına orantılı sığdırılır.
void slideInches(int width, int height, int dpi, double& slideWidth, double& slideHeight) {
    slideWidth = static_cast<double>(width) / std::max(dpi, 1);
    slideHeight = static_cast<double>(height) / std::max(dpi, 1);
    const double shrink = std::min(1.0, 56.0 / std::max(slideWidth, slideHeight));
    slideWidth *= shrink;
    slideHeight *= shrink;
    const double grow = std::max(1.0, 1.0 / std::min(slideWidth, slideHeight));
    slideWidth = std::min(56.0, slideWidth * grow);
    slideHeight = std::min(56.0, slideHeight * grow);
}

// Görüntü slayta oranıyla sığdırılır ve ortalanır (EMU ya da cm: birim çağıranın).
void fitInSlide(int width, int height, double slideWidth, double slideHeight, double& x, double& y, double& w, double& h) {
    const double scale = std::min(slideWidth / std::max(width, 1), slideHeight / std::max(height, 1));
    w = width * scale;
    h = height * scale;
    x = (slideWidth - w) * 0.5;
    y = (slideHeight - h) * 0.5;
}

constexpr const char* XML_HEADER = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
constexpr const char* NS_PRESENTATION =
    " xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\""
    " xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\""
    " xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"";
constexpr const char* EMPTY_TREE =
    "<p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>";

std::string relationships(const std::string& body) {
    return std::string(XML_HEADER) +
           "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">" + body +
           "</Relationships>";
}

std::string relationship(const char* id, const char* type, const std::string& target) {
    return std::string("<Relationship Id=\"") + id + "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/" +
           type + "\" Target=\"" + target + "\"/>";
}

std::string themeXml() {
    std::string colors;
    const char* accents[] = {"4F81BD", "C0504D", "9BBB59", "8064A2", "4BACC6", "F79646"};
    for (int i = 0; i < 6; ++i) {
        colors += "<a:accent" + std::to_string(i + 1) + "><a:srgbClr val=\"" + accents[i] + "\"/></a:accent" +
                  std::to_string(i + 1) + ">";
    }
    const std::string fill = "<a:solidFill><a:schemeClr val=\"phClr\"/></a:solidFill>";
    const std::string line = "<a:ln w=\"9525\">" + fill + "</a:ln>";
    const std::string effect = "<a:effectStyle><a:effectLst/></a:effectStyle>";
    const std::string font = "<a:latin typeface=\"Calibri\"/><a:ea typeface=\"\"/><a:cs typeface=\"\"/>";
    return std::string(XML_HEADER) +
           "<a:theme xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" name=\"Kivilcim\"><a:themeElements>"
           "<a:clrScheme name=\"Kivilcim\"><a:dk1><a:sysClr val=\"windowText\" lastClr=\"000000\"/></a:dk1>"
           "<a:lt1><a:sysClr val=\"window\" lastClr=\"FFFFFF\"/></a:lt1><a:dk2><a:srgbClr val=\"1F497D\"/></a:dk2>"
           "<a:lt2><a:srgbClr val=\"EEECE1\"/></a:lt2>" + colors +
           "<a:hlink><a:srgbClr val=\"0000FF\"/></a:hlink><a:folHlink><a:srgbClr val=\"800080\"/></a:folHlink></a:clrScheme>"
           "<a:fontScheme name=\"Kivilcim\"><a:majorFont>" + font + "</a:majorFont><a:minorFont>" + font +
           "</a:minorFont></a:fontScheme><a:fmtScheme name=\"Kivilcim\">"
           "<a:fillStyleLst>" + fill + fill + fill + "</a:fillStyleLst>"
           "<a:lnStyleLst>" + line + line + line + "</a:lnStyleLst>"
           "<a:effectStyleLst>" + effect + effect + effect + "</a:effectStyleLst>"
           "<a:bgFillStyleLst>" + fill + fill + fill + "</a:bgFillStyleLst>"
           "</a:fmtScheme></a:themeElements></a:theme>";
}

// Sunuma gömülecek ses dosyası (aynı dosya bir kez gömülür).
struct MediaFile {
    std::string name;     // media1.mp3
    std::vector<unsigned char> bytes;
};

// Bir slayttaki ses: medya dosyası, düzey, süre; müzik tüm slaytlarda sürer.
struct SlideAudio {
    int media = -1;
    float volume = 1.0f;
    float seconds = 0.0f;
    bool music = false;
    bool loop = false;
};

std::string officeRelationship(const std::string& id, const char* typeUrl, const std::string& target) {
    return "<Relationship Id=\"" + id + "\" Type=\"" + typeUrl + "\" Target=\"" + target + "\"/>";
}

// Slayt dışında duran medya nesnesinin küçük gri kare afişi (PowerPoint nesne için görüntü ister).
std::vector<unsigned char> posterPng() {
    std::vector<unsigned char> pixels(16 * 16 * 4);
    for (std::size_t i = 0; i < pixels.size(); i += 4) {
        pixels[i] = pixels[i + 1] = pixels[i + 2] = 128;
        pixels[i + 3] = 255;
    }
    std::vector<unsigned char> bytes;
    stbi_write_png_to_func(appendBytes, &bytes, 16, 16, 4, pixels.data(), 16 * 4);
    return bytes;
}

// Ses nesnesi ve gösterimde kendiliğinden çalma zamanlaması (PowerPoint'in "Otomatik başlat" / "Slaytlar
// boyunca çal" çıktısıyla aynı yapı).
std::string audioPicture(int spid, int index, const std::string& off, const std::string& ext) {
    const std::string k = std::to_string(index);
    return "<p:pic><p:nvPicPr><p:cNvPr id=\"" + std::to_string(spid) + "\" name=\"Ses " + k +
           "\"><a:hlinkClick r:id=\"\" action=\"ppaction://media\"/></p:cNvPr><p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr>"
           "<p:nvPr><a:audioFile r:link=\"rIdA" + k + "\"/><p:extLst><p:ext uri=\"{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}\">"
           "<p14:media xmlns:p14=\"http://schemas.microsoft.com/office/powerpoint/2010/main\" r:embed=\"rIdM" + k +
           "\"/></p:ext></p:extLst></p:nvPr></p:nvPicPr>"
           "<p:blipFill><a:blip r:embed=\"rIdP\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>"
           "<p:spPr><a:xfrm>" + off + ext + "</a:xfrm><a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>";
}

std::string audioTiming(const std::vector<SlideAudio>& audio, int firstSpid) {
    int id = 5;
    std::string calls;
    for (std::size_t j = 0; j < audio.size(); ++j) {
        const std::string spid = std::to_string(firstSpid + static_cast<int>(j));
        // Bu yalnızca "çal" komutunun süresi; çalmayı p:audio düğümü sürdürür. Müzik slaydı bekletmesin diye 1 ms:
        // "indefinite" yazılınca OnlyOffice otomatik ilerlemiyor ve ilk tıklamayı yutuyordu.
        const std::string duration = audio[j].music || audio[j].seconds <= 0.0f
            ? std::string("1") : std::to_string(static_cast<long long>(std::llround(audio[j].seconds * 1000.0f)));
        calls += "<p:par><p:cTn id=\"" + std::to_string(id++) + "\" presetID=\"1\" presetClass=\"mediacall\" presetSubtype=\"0\" fill=\"hold\" nodeType=\"" +
                 (j == 0 ? "afterEffect" : "withEffect") + "\"><p:stCondLst><p:cond delay=\"0\"/></p:stCondLst><p:childTnLst>"
                 "<p:cmd type=\"call\" cmd=\"playFrom(0.0)\"><p:cBhvr><p:cTn id=\"" + std::to_string(id++) + "\" dur=\"" + duration +
                 "\" fill=\"hold\"/><p:tgtEl><p:spTgt spid=\"" + spid + "\"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>";
    }
    std::string nodes;
    for (std::size_t j = 0; j < audio.size(); ++j) {
        const SlideAudio& clip = audio[j];
        const std::string spid = std::to_string(firstSpid + static_cast<int>(j));
        const std::string volume = std::to_string(static_cast<int>(std::lround(std::clamp(clip.volume, 0.0f, 1.0f) * 100000.0f)));
        nodes += "<p:audio><p:cMediaNode vol=\"" + volume + "\"" + (clip.music ? std::string(" numSld=\"999\"") : std::string()) +
                 "><p:cTn id=\"" + std::to_string(id++) + "\" fill=\"hold\" display=\"0\"" +
                 (clip.loop ? std::string(" repeatCount=\"indefinite\"") : std::string()) +
                 "><p:stCondLst><p:cond delay=\"indefinite\"/></p:stCondLst>" +
                 (clip.music ? std::string("<p:endCondLst><p:cond evt=\"onStopAudio\" delay=\"0\"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:endCondLst>")
                             : std::string()) +
                 "</p:cTn><p:tgtEl><p:spTgt spid=\"" + spid + "\"/></p:tgtEl></p:cMediaNode></p:audio>";
    }
    return "<p:timing><p:tnLst><p:par><p:cTn id=\"1\" dur=\"indefinite\" restart=\"never\" nodeType=\"tmRoot\"><p:childTnLst>"
           "<p:seq concurrent=\"1\" nextAc=\"seek\"><p:cTn id=\"2\" dur=\"indefinite\" nodeType=\"mainSeq\"><p:childTnLst>"
           "<p:par><p:cTn id=\"3\" fill=\"hold\"><p:stCondLst><p:cond delay=\"indefinite\"/><p:cond evt=\"onBegin\" delay=\"0\"><p:tn val=\"2\"/></p:cond></p:stCondLst><p:childTnLst>"
           "<p:par><p:cTn id=\"4\" fill=\"hold\"><p:stCondLst><p:cond delay=\"0\"/></p:stCondLst><p:childTnLst>" + calls +
           "</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>"
           "</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt=\"onPrev\" delay=\"0\"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>"
           "<p:nextCondLst><p:cond evt=\"onNext\" delay=\"0\"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>" + nodes +
           "</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>";
}

std::string mediaContentType(const std::string& name) {
    const std::string extension = name.substr(name.rfind('.') + 1);
    if (extension == "mp3") return "audio/mpeg";
    if (extension == "wav") return "audio/wav";
    if (extension == "flac") return "audio/flac";
    return "application/octet-stream";
}

// Geçişin p:transition içindeki öğesi.
std::string transitionElement(const PresentationOptions::Transition& transition) {
    const std::string& kind = transition.kind;
    if (kind == "fadeBlack") return "<p:fade thruBlk=\"1\"/>";
    if (kind == "push" || kind == "wipe" || kind == "cover" || kind == "pull") {
        const char* const directions[] = {"l", "r", "u", "d"};
        return "<p:" + kind + " dir=\"" + directions[std::clamp(transition.direction, 0, 3)] + "\"/>";
    }
    for (const char* plain : {"dissolve", "circle", "zoom", "blinds", "checker", "split", "wedge", "wheel"}) {
        if (kind == plain) return "<p:" + kind + "/>";
    }
    return "<p:fade/>";
}

// Slaydın geçişi ve otomatik ilerlemesi (advanceSeconds 0: yalnızca tıklamayla). Kesin süre PowerPoint 2010
// uzantısındadır (p14:dur); onu bilmeyen okuyucu Fallback'teki yavaş / orta / hızlı değerini kullanır.
std::string slideTransition(const PresentationOptions::Transition& transition, float advanceSeconds) {
    const auto milliseconds = [](float seconds) { return std::to_string(static_cast<long long>(std::llround(seconds * 1000.0f))); };
    const std::string advance = advanceSeconds > 0.0f ? " advClick=\"1\" advTm=\"" + milliseconds(advanceSeconds) + "\"" : std::string();
    if (transition.kind.empty()) return advance.empty() ? std::string() : "<p:transition" + advance + "/>";

    const std::string speed = transition.seconds < 0.6f ? "fast" : transition.seconds < 1.0f ? "med" : "slow";
    const std::string element = transitionElement(transition);
    const std::string open = "<p:transition spd=\"" + speed + "\"";
    return "<mc:AlternateContent xmlns:mc=\"http://schemas.openxmlformats.org/markup-compatibility/2006\">"
           "<mc:Choice xmlns:p14=\"http://schemas.microsoft.com/office/powerpoint/2010/main\" Requires=\"p14\">" +
           open + " p14:dur=\"" + milliseconds(std::max(transition.seconds, 0.01f)) + "\"" + advance + ">" + element + "</p:transition></mc:Choice>"
           "<mc:Fallback>" + open + advance + ">" + element + "</p:transition></mc:Fallback></mc:AlternateContent>";
}

// PowerPoint sunumu: slayt boyutu ilk sayfadan (ya da seçenekten); her sayfa bir slayt, görüntü slayta oranıyla
// sığar. Sesler (media) ve otomatik geçiş seçeneklerden.
std::vector<unsigned char> buildPptx(const std::vector<EncodedPage>& pages, int dpi,
                                     const PresentationOptions& options = {}, const std::vector<MediaFile>& media = {},
                                     const std::vector<std::vector<SlideAudio>>& slideAudio = {}) {
    double slideWidth = 0.0, slideHeight = 0.0;
    if (options.slideWidth > 0 && options.slideHeight > 0) {
        slideInches(options.slideWidth, options.slideHeight, dpi, slideWidth, slideHeight);
    } else {
        slideInches(pages.front().width, pages.front().height, dpi, slideWidth, slideHeight);
    }
    const double slideCx = std::round(slideWidth * 914400.0);
    const double slideCy = std::round(slideHeight * 914400.0);
    const auto emu = [](double value) { return std::to_string(static_cast<long long>(std::llround(value))); };

    std::string overrides;
    std::string slideIds;
    std::string presentationRels = relationship("rId1", "slideMaster", "slideMasters/slideMaster1.xml") +
                                   relationship("rId2", "theme", "theme/theme1.xml");
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const std::string n = std::to_string(i + 1);
        overrides += "<Override PartName=\"/ppt/slides/slide" + n +
                     ".xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>";
        slideIds += "<p:sldId id=\"" + std::to_string(256 + i) + "\" r:id=\"rIdS" + n + "\"/>";
        presentationRels += std::string("<Relationship Id=\"rIdS") + n +
                            "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"slides/slide" +
                            n + ".xml\"/>";
    }

    // Ses uzantıları (her biri bir kez) ve gösterim ayarları (döngü).
    std::string mediaTypes;
    for (const MediaFile& file : media) {
        const std::string extension = file.name.substr(file.name.rfind('.') + 1);
        if (mediaTypes.find("Extension=\"" + extension + "\"") != std::string::npos) continue;
        mediaTypes += "<Default Extension=\"" + extension + "\" ContentType=\"" + mediaContentType(file.name) + "\"/>";
    }
    presentationRels += relationship("rId3", "presProps", "presProps.xml");

    StoredZip zip;
    zip.add("[Content_Types].xml", std::string(XML_HEADER) +
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Default Extension=\"png\" ContentType=\"image/png\"/>"
        "<Default Extension=\"jpeg\" ContentType=\"image/jpeg\"/>" + mediaTypes +
        "<Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>"
        "<Override PartName=\"/ppt/slideMasters/slideMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml\"/>"
        "<Override PartName=\"/ppt/slideLayouts/slideLayout1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>"
        + overrides +
        "<Override PartName=\"/ppt/theme/theme1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.theme+xml\"/>"
        "<Override PartName=\"/ppt/presProps.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presProps+xml\"/>"
        "</Types>");
    zip.add("_rels/.rels", relationships(relationship("rId1", "officeDocument", "ppt/presentation.xml")));

    zip.add("ppt/presentation.xml", std::string(XML_HEADER) + "<p:presentation" + NS_PRESENTATION + ">"
        "<p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rId1\"/></p:sldMasterIdLst>"
        "<p:sldIdLst>" + slideIds + "</p:sldIdLst>"
        "<p:sldSz cx=\"" + emu(slideCx) + "\" cy=\"" + emu(slideCy) + "\"/><p:notesSz cx=\"6858000\" cy=\"9144000\"/></p:presentation>");
    zip.add("ppt/_rels/presentation.xml.rels", relationships(presentationRels));
    zip.add("ppt/presProps.xml", std::string(XML_HEADER) + "<p:presentationPr" + NS_PRESENTATION + ">" +
        (options.loopShow ? "<p:showPr loop=\"1\" showNarration=\"1\"><p:present/><p:sldAll/><p:penClr><a:prstClr val=\"red\"/></p:penClr></p:showPr>" : "") +
        "</p:presentationPr>");

    zip.add("ppt/slideMasters/slideMaster1.xml", std::string(XML_HEADER) + "<p:sldMaster" + NS_PRESENTATION + ">"
        "<p:cSld><p:spTree>" + EMPTY_TREE + "</p:spTree></p:cSld>"
        "<p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\""
        " accent4=\"accent4\" accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>"
        "<p:sldLayoutIdLst><p:sldLayoutId id=\"2147483649\" r:id=\"rId1\"/></p:sldLayoutIdLst></p:sldMaster>");
    zip.add("ppt/slideMasters/_rels/slideMaster1.xml.rels", relationships(
        relationship("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml") +
        relationship("rId2", "theme", "../theme/theme1.xml")));

    zip.add("ppt/slideLayouts/slideLayout1.xml", std::string(XML_HEADER) + "<p:sldLayout" + NS_PRESENTATION +
        " type=\"blank\" preserve=\"1\"><p:cSld name=\"Blank\"><p:spTree>" + EMPTY_TREE + "</p:spTree></p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>");
    zip.add("ppt/slideLayouts/_rels/slideLayout1.xml.rels", relationships(
        relationship("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")));

    for (std::size_t i = 0; i < pages.size(); ++i) {
        const EncodedPage& page = pages[i];
        const std::string n = std::to_string(i + 1);
        const std::string imageName = "image" + n + (page.png ? ".png" : ".jpeg");
        double x = 0.0, y = 0.0, w = 0.0, h = 0.0;
        fitInSlide(page.width, page.height, slideCx, slideCy, x, y, w, h);

        // Bu slaydın sesleri: nesneler slaydın sağ dışında, alt alta.
        const std::vector<SlideAudio> noAudio;
        const std::vector<SlideAudio>& audio = i < slideAudio.size() ? slideAudio[i] : noAudio;
        std::string audioShapes;
        std::string audioRels;
        float longest = 0.0f;
        for (std::size_t j = 0; j < audio.size(); ++j) {
            const std::string k = std::to_string(j + 1);
            const double side = 457200.0;   // 0,5 inç
            audioShapes += audioPicture(3 + static_cast<int>(j), static_cast<int>(j) + 1,
                                        "<a:off x=\"" + emu(slideCx + side * 0.5) + "\" y=\"" + emu(side * 1.2 * j) + "\"/>",
                                        "<a:ext cx=\"" + emu(side) + "\" cy=\"" + emu(side) + "\"/>");
            const std::string target = "../media/" + media[audio[j].media].name;
            audioRels += officeRelationship("rIdA" + k, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/audio", target) +
                         officeRelationship("rIdM" + k, "http://schemas.microsoft.com/office/2007/relationships/media", target);
            if (!audio[j].music) longest = std::max(longest, audio[j].seconds);
        }
        if (!audio.empty()) audioRels += relationship("rIdP", "image", "../media/ses_afis.png");

        // Otomatik ilerleme: saniye; sayfa sesini beklemek isteniyorsa en az sesin süresi kadar.
        const float advance = options.autoAdvance <= 0.0f ? 0.0f
            : options.advanceAfterAudio ? std::max(options.autoAdvance, longest) : options.autoAdvance;
        const std::string transition = slideTransition(
            i < options.pageTransitions.size() ? options.pageTransitions[i] : PresentationOptions::Transition{}, advance);

        zip.add("ppt/slides/slide" + n + ".xml", std::string(XML_HEADER) + "<p:sld" + NS_PRESENTATION + "><p:cSld><p:spTree>" +
            EMPTY_TREE +
            "<p:pic><p:nvPicPr><p:cNvPr id=\"2\" name=\"Kivilcim " + n + "\"/><p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>"
            "<p:blipFill><a:blip r:embed=\"rId2\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>"
            "<p:spPr><a:xfrm><a:off x=\"" + emu(x) + "\" y=\"" + emu(y) + "\"/><a:ext cx=\"" + emu(w) + "\" cy=\"" + emu(h) + "\"/></a:xfrm>"
            "<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>" + audioShapes +
            "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>" + transition +
            (audio.empty() ? std::string() : audioTiming(audio, 3)) + "</p:sld>");
        zip.add("ppt/slides/_rels/slide" + n + ".xml.rels", relationships(
            relationship("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml") +
            relationship("rId2", "image", "../media/" + imageName) + audioRels));
        zip.add("ppt/media/" + imageName, page.bytes);
    }

    for (const MediaFile& file : media) zip.add("ppt/media/" + file.name, file.bytes);
    if (!media.empty()) zip.add("ppt/media/ses_afis.png", posterPng());

    zip.add("ppt/theme/theme1.xml", themeXml());
    return zip.finish();
}

// OpenDocument sunumu (LibreOffice Impress): slayt boyutu ilk sayfadan, her sayfa bir slayt.
std::vector<unsigned char> buildOdp(const std::vector<EncodedPage>& pages, int dpi) {
    double slideWidth = 0.0, slideHeight = 0.0;
    slideInches(pages.front().width, pages.front().height, dpi, slideWidth, slideHeight);
    const auto cm = [](double inches) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out.setf(std::ios::fixed);
        out.precision(3);
        out << inches * 2.54 << "cm";
        return out.str();
    };

    const std::string office = "urn:oasis:names:tc:opendocument:xmlns:";
    std::string manifestImages;
    std::string slides;
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const EncodedPage& page = pages[i];
        const std::string n = std::to_string(i + 1);
        const std::string imagePath = "Pictures/image" + n + (page.png ? ".png" : ".jpg");
        manifestImages += "<manifest:file-entry manifest:full-path=\"" + imagePath + "\" manifest:media-type=\"" +
                          (page.png ? "image/png" : "image/jpeg") + "\"/>";
        double x = 0.0, y = 0.0, w = 0.0, h = 0.0;
        fitInSlide(page.width, page.height, slideWidth, slideHeight, x, y, w, h);
        slides += "<draw:page draw:name=\"Kivilcim " + n + "\" draw:master-page-name=\"Default\">"
                  "<draw:frame svg:x=\"" + cm(x) + "\" svg:y=\"" + cm(y) + "\" svg:width=\"" + cm(w) + "\" svg:height=\"" + cm(h) + "\">"
                  "<draw:image xlink:href=\"" + imagePath + "\" xlink:type=\"simple\" xlink:show=\"embed\" xlink:actuate=\"onLoad\"/>"
                  "</draw:frame></draw:page>";
    }

    StoredZip zip;
    zip.add("mimetype", std::string("application/vnd.oasis.opendocument.presentation"));   // ilk ve sıkıştırmasız olmalı
    zip.add("META-INF/manifest.xml", std::string(XML_HEADER) +
        "<manifest:manifest xmlns:manifest=\"" + office + "manifest:1.0\" manifest:version=\"1.2\">"
        "<manifest:file-entry manifest:full-path=\"/\" manifest:version=\"1.2\" manifest:media-type=\"application/vnd.oasis.opendocument.presentation\"/>"
        "<manifest:file-entry manifest:full-path=\"content.xml\" manifest:media-type=\"text/xml\"/>"
        "<manifest:file-entry manifest:full-path=\"styles.xml\" manifest:media-type=\"text/xml\"/>"
        + manifestImages + "</manifest:manifest>");
    zip.add("styles.xml", std::string(XML_HEADER) +
        "<office:document-styles xmlns:office=\"" + office + "office:1.0\" xmlns:style=\"" + office + "style:1.0\""
        " xmlns:fo=\"" + office + "xsl-fo-compatible:1.0\" xmlns:draw=\"" + office + "drawing:1.0\" office:version=\"1.2\">"
        "<office:styles/><office:automatic-styles>"   // office:styles olmadan Impress sayfa boyutunu yok sayıyor
        "<style:page-layout style:name=\"PM1\"><style:page-layout-properties fo:margin-top=\"0cm\" fo:margin-bottom=\"0cm\""
        " fo:margin-left=\"0cm\" fo:margin-right=\"0cm\" fo:page-width=\"" + cm(slideWidth) + "\" fo:page-height=\"" + cm(slideHeight) + "\"/>"
        "</style:page-layout></office:automatic-styles><office:master-styles>"
        "<style:master-page style:name=\"Default\" style:page-layout-name=\"PM1\"/></office:master-styles></office:document-styles>");
    zip.add("content.xml", std::string(XML_HEADER) +
        "<office:document-content xmlns:office=\"" + office + "office:1.0\" xmlns:draw=\"" + office + "drawing:1.0\""
        " xmlns:svg=\"" + office + "svg-compatible:1.0\" xmlns:presentation=\"" + office + "presentation:1.0\""
        " xmlns:xlink=\"http://www.w3.org/1999/xlink\" office:version=\"1.2\"><office:body><office:presentation>"
        + slides + "</office:presentation></office:body></office:document-content>");
    for (std::size_t i = 0; i < pages.size(); ++i) {
        zip.add("Pictures/image" + std::to_string(i + 1) + (pages[i].png ? ".png" : ".jpg"), pages[i].bytes);
    }
    return zip.finish();
}

} // namespace

const char* ImageExporter::extension(ExportFormat format) {
    switch (format) {
        case ExportFormat::JPEG: return ".jpg";
        case ExportFormat::BMP: return ".bmp";
        case ExportFormat::TGA: return ".tga";
        case ExportFormat::TIFF: return ".tif";
        case ExportFormat::WEBP: return ".webp";
        case ExportFormat::PDF: return ".pdf";
        case ExportFormat::PPTX: return ".pptx";
        case ExportFormat::ODP: return ".odp";
        default: return ".png";
    }
}

bool ImageExporter::supportsTransparency(ExportFormat format) {
    return format == ExportFormat::PNG || format == ExportFormat::TGA || format == ExportFormat::TIFF ||
           format == ExportFormat::WEBP || format == ExportFormat::PPTX || format == ExportFormat::ODP;
}

bool ImageExporter::supportsIcc(ExportFormat format) {
    return format == ExportFormat::PNG || format == ExportFormat::JPEG || format == ExportFormat::TIFF ||
           format == ExportFormat::WEBP;
}

bool ImageExporter::supportsHighBitDepth(ExportFormat format) {
    return format == ExportFormat::PNG || format == ExportFormat::TIFF;
}

namespace {

// 8 bitlik yol: kırp, hedef boyuta örnekle, gerekirse beyaz zemine düzleştir. Satır 0 üst kenar.
bool preparePixels(const std::vector<float>& rgbaBottomUp, int sourceWidth, int sourceHeight, const ImageExporter::CropRect& crop,
                   int outputWidth, int outputHeight, bool alpha, std::vector<unsigned char>& pixels, int& components,
                   std::string& error) {
    if (sourceWidth <= 0 || sourceHeight <= 0 ||
        rgbaBottomUp.size() < static_cast<std::size_t>(sourceWidth) * sourceHeight * 4) {
        error = "Dışa aktarılacak görüntü hazır değil.";
        return false;
    }
    if (outputWidth <= 0 || outputHeight <= 0 || outputWidth > 30000 || outputHeight > 30000) {
        error = "Geçersiz çıktı boyutu.";
        return false;
    }
    const int left = std::clamp(static_cast<int>(std::lround(crop.left * sourceWidth)), 0, sourceWidth - 1);
    const int top = std::clamp(static_cast<int>(std::lround(crop.top * sourceHeight)), 0, sourceHeight - 1);
    const int right = std::clamp(static_cast<int>(std::lround(crop.right * sourceWidth)), left + 1, sourceWidth);
    const int bottom = std::clamp(static_cast<int>(std::lround(crop.bottom * sourceHeight)), top + 1, sourceHeight);
    const int cropWidth = right - left;
    const int cropHeight = bottom - top;

    std::vector<unsigned char> cropped(static_cast<std::size_t>(cropWidth) * cropHeight * 4);
    for (int y = 0; y < cropHeight; ++y) {
        const int sourceRow = sourceHeight - 1 - (top + y);
        const float* in = &rgbaBottomUp[(static_cast<std::size_t>(sourceRow) * sourceWidth + left) * 4];
        unsigned char* out = &cropped[static_cast<std::size_t>(y) * cropWidth * 4];
        for (int i = 0; i < cropWidth * 4; ++i) out[i] = static_cast<unsigned char>(std::clamp(in[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    }
    if (cropWidth == outputWidth && cropHeight == outputHeight) {
        pixels = std::move(cropped);
    } else {
        pixels.resize(static_cast<std::size_t>(outputWidth) * outputHeight * 4);
        if (!stbir_resize_uint8_srgb(cropped.data(), cropWidth, cropHeight, 0, pixels.data(), outputWidth, outputHeight, 0, 4, 3, 0)) {
            error = "Görüntü yeniden boyutlandırılamadı.";
            return false;
        }
    }
    components = 4;
    if (!alpha) {
        std::vector<unsigned char> rgb(static_cast<std::size_t>(outputWidth) * outputHeight * 3);
        for (std::size_t i = 0, count = static_cast<std::size_t>(outputWidth) * outputHeight; i < count; ++i) {
            const float a = pixels[i * 4 + 3] / 255.0f;
            for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = static_cast<unsigned char>(pixels[i * 4 + c] * a + 255.0f * (1.0f - a) + 0.5f);
        }
        pixels = std::move(rgb);
        components = 3;
    }
    return true;
}

// Belge biçimi için sayfa görüntüsünü kodlar: PDF her zaman JPEG; sunumda şeffaflık korunuyorsa PNG.
bool encodePage(ExportFormat format, const std::vector<unsigned char>& pixels, int components, int width, int height,
                bool alpha, int quality, EncodedPage& page) {
    page = EncodedPage{};
    page.width = width;
    page.height = height;
    page.png = format != ExportFormat::PDF && alpha;
    const int ok = page.png
        ? stbi_write_png_to_func(appendBytes, &page.bytes, width, height, components, pixels.data(), width * components)
        : stbi_write_jpg_to_func(appendBytes, &page.bytes, width, height, components, pixels.data(), std::clamp(quality, 1, 100));
    return ok != 0 && !page.bytes.empty();
}

std::vector<unsigned char> buildDocument(ExportFormat format, const std::vector<EncodedPage>& pages, int dpi) {
    if (pages.empty()) return {};
    if (format == ExportFormat::PDF) return buildPdf(pages, dpi);
    if (format == ExportFormat::PPTX) return buildPptx(pages, dpi);
    return buildOdp(pages, dpi);
}

} // namespace

bool ImageExporter::isDocumentFormat(ExportFormat format) {
    return format == ExportFormat::PDF || format == ExportFormat::PPTX || format == ExportFormat::ODP;
}

DocumentWriter::DocumentWriter(ExportFormat format, int quality, bool keepTransparency, int dpi)
    : format(format), quality(quality), alpha(keepTransparency && ImageExporter::supportsTransparency(format)), dpi(dpi) {}

bool DocumentWriter::addPage(const ImageExporter::Page& page, std::string& error) {
    if (!ImageExporter::isDocumentFormat(format)) {
        error = "Çok sayfalı çıktı yalnızca PDF, PPTX ve ODP'de.";
        return false;
    }
    if (page.rgba == nullptr) {
        error = "Sayfa görüntüsü hazır değil.";
        return false;
    }
    std::vector<unsigned char> pixels;
    int components = 0;
    if (!preparePixels(*page.rgba, page.width, page.height, page.crop, page.outputWidth, page.outputHeight, alpha, pixels,
                       components, error)) {
        return false;
    }
    EncodedPage item;
    if (!encodePage(format, pixels, components, page.outputWidth, page.outputHeight, alpha, quality, item)) {
        error = "Görüntü kodlanamadı.";
        return false;
    }
    encoded.push_back(std::move(item.bytes));
    widths.push_back(item.width);
    heights.push_back(item.height);
    png.push_back(item.png);
    return true;
}

bool DocumentWriter::finish(const std::string& pathUtf8, std::string& error) {
    std::vector<EncodedPage> pages(encoded.size());
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        pages[i].bytes = std::move(encoded[i]);
        pages[i].width = widths[i];
        pages[i].height = heights[i];
        pages[i].png = png[i];
    }
    encoded.clear();
    std::vector<unsigned char> bytes;
    if (format == ExportFormat::PPTX) {
        // Sesler: her dosya bir kez okunur; müzik ilk slayta, sayfa sesleri kendi slaytlarına.
        std::vector<MediaFile> media;
        std::vector<std::string> mediaPaths;
        std::vector<std::vector<SlideAudio>> slideAudio(pages.size());
        const auto mediaIndex = [&](const std::string& pathUtf8) -> int {
            for (std::size_t i = 0; i < mediaPaths.size(); ++i) if (mediaPaths[i] == pathUtf8) return static_cast<int>(i);
            const std::filesystem::path path(std::u8string(pathUtf8.begin(), pathUtf8.end()));
            std::ifstream file(path, std::ios::binary);
            if (!file) return -1;
            MediaFile item;
            item.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            if (item.bytes.empty()) return -1;
            const std::u8string extension8 = path.extension().u8string();
            std::string extension(extension8.begin(), extension8.end());
            for (char& c : extension) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            item.name = "media" + std::to_string(media.size() + 1) + (extension.empty() ? std::string(".bin") : extension);
            media.push_back(std::move(item));
            mediaPaths.push_back(pathUtf8);
            return static_cast<int>(media.size()) - 1;
        };
        const auto add = [&](std::size_t slide, const PresentationOptions::Clip& clip, bool music) -> bool {
            if (clip.pathUtf8.empty() || slide >= slideAudio.size()) return true;
            const int index = mediaIndex(clip.pathUtf8);
            if (index < 0) {
                const std::filesystem::path path(std::u8string(clip.pathUtf8.begin(), clip.pathUtf8.end()));
                const std::u8string name = path.filename().u8string();
                error = "Ses dosyası okunamadı: " + std::string(name.begin(), name.end());
                return false;
            }
            slideAudio[slide].push_back({index, clip.volume, clip.seconds, music, music && presentation.musicLoop});
            return true;
        };
        if (!add(0, presentation.music, true)) return false;
        for (std::size_t i = 0; i < presentation.pageAudio.size(); ++i) {
            if (!add(i, presentation.pageAudio[i], false)) return false;
        }
        bytes = buildPptx(pages, dpi, presentation, media, slideAudio);
    } else {
        bytes = buildDocument(format, pages, dpi);
    }
    if (bytes.empty()) {
        error = "Belge oluşturulamadı.";
        return false;
    }
    return writeFile(pathUtf8, bytes, error);
}

bool ImageExporter::exportImage(const std::vector<float>& rgbaBottomUp, int sourceWidth, int sourceHeight,
                                const CropRect& crop, ExportFormat format, int outputWidth, int outputHeight,
                                int quality, bool keepTransparency, int dpi, const std::string& pathUtf8,
                                std::string& error, int bitDepth, const std::vector<unsigned char>& iccProfile,
                                bool lossless, const InkConverter& toInk) {
    if (sourceWidth <= 0 || sourceHeight <= 0 ||
        rgbaBottomUp.size() < static_cast<std::size_t>(sourceWidth) * sourceHeight * 4) {
        error = "Dışa aktarılacak görüntü hazır değil.";
        return false;
    }
    if (outputWidth <= 0 || outputHeight <= 0 || outputWidth > 30000 || outputHeight > 30000) {
        error = "Geçersiz çıktı boyutu.";
        return false;
    }
    if (format == ExportFormat::WEBP && std::max(outputWidth, outputHeight) > WebpCodec::MAX_SIDE) {
        error = "WebP'nin bir kenarı en çok 16383 piksel olabilir. Boyutu küçültün ya da başka bir biçim seçin.";
        return false;
    }

    // Kırpma bölgesi (kaynak pikseli, üst-sol orijin)
    const int left = std::clamp(static_cast<int>(std::lround(crop.left * sourceWidth)), 0, sourceWidth - 1);
    const int top = std::clamp(static_cast<int>(std::lround(crop.top * sourceHeight)), 0, sourceHeight - 1);
    const int right = std::clamp(static_cast<int>(std::lround(crop.right * sourceWidth)), left + 1, sourceWidth);
    const int bottom = std::clamp(static_cast<int>(std::lround(crop.bottom * sourceHeight)), top + 1, sourceHeight);
    const int cropWidth = right - left;
    const int cropHeight = bottom - top;

    // TIFF ve 16 bit PNG: float'ta kırp, örnekle, düzleştir; sonra 8/16 bite nicemle.
    if (format == ExportFormat::TIFF || (format == ExportFormat::PNG && bitDepth == 16)) {
        std::vector<float> region(static_cast<std::size_t>(cropWidth) * cropHeight * 4);
        for (int y = 0; y < cropHeight; ++y) {
            const int sourceRow = sourceHeight - 1 - (top + y);
            const float* in = &rgbaBottomUp[(static_cast<std::size_t>(sourceRow) * sourceWidth + left) * 4];
            float* out = &region[static_cast<std::size_t>(y) * cropWidth * 4];
            for (int i = 0; i < cropWidth * 4; ++i) out[i] = std::clamp(in[i], 0.0f, 1.0f);
        }
        std::vector<float> sized;
        if (cropWidth == outputWidth && cropHeight == outputHeight) {
            sized = std::move(region);
        } else {
            sized.resize(static_cast<std::size_t>(outputWidth) * outputHeight * 4);
            if (!stbir_resize_float_generic(region.data(), cropWidth, cropHeight, 0, sized.data(), outputWidth, outputHeight, 0,
                                            4, 3, 0, STBIR_EDGE_CLAMP, STBIR_FILTER_DEFAULT, STBIR_COLORSPACE_LINEAR, nullptr)) {
                error = "Görüntü yeniden boyutlandırılamadı.";
                return false;
            }
        }
        const bool cmyk = toInk && format == ExportFormat::TIFF;
        const bool keepAlpha = keepTransparency && !cmyk;
        RawImage raw;
        raw.width = outputWidth;
        raw.height = outputHeight;
        raw.channels = keepAlpha || cmyk ? 4 : 3;
        raw.isCmyk = cmyk;
        raw.bitsPerSample = bitDepth == 16 ? 16 : 8;
        raw.iccProfile = iccProfile;
        const std::size_t count = static_cast<std::size_t>(outputWidth) * outputHeight;
        const float maximum = raw.bitsPerSample == 16 ? 65535.0f : 255.0f;
        if (raw.bitsPerSample == 16) raw.samples16.resize(count * raw.channels);
        else raw.samples8.resize(count * raw.channels);
        if (cmyk) {
            const std::size_t workers = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 8);
            std::vector<std::thread> threads;
            for (std::size_t w = 0; w < workers; ++w) {
                threads.emplace_back([&, w] {
                    std::vector<float> rgb(static_cast<std::size_t>(outputWidth) * 3), ink(static_cast<std::size_t>(outputWidth) * 4);
                    for (std::size_t y = w; y < static_cast<std::size_t>(outputHeight); y += workers) {
                        const float* in = &sized[y * outputWidth * 4];
                        for (int x = 0; x < outputWidth; ++x) {
                            const float a = std::clamp(in[x * 4 + 3], 0.0f, 1.0f);
                            for (int c = 0; c < 3; ++c) rgb[x * 3 + c] = std::clamp(in[x * 4 + c], 0.0f, 1.0f) * a + (1.0f - a);
                        }
                        toInk(rgb.data(), ink.data(), static_cast<std::size_t>(outputWidth));
                        const std::size_t start = y * outputWidth * 4;
                        for (std::size_t i = 0; i < ink.size(); ++i) {
                            const float q = std::clamp(ink[i], 0.0f, 1.0f) * maximum + 0.5f;
                            if (raw.bitsPerSample == 16) raw.samples16[start + i] = static_cast<std::uint16_t>(q);
                            else raw.samples8[start + i] = static_cast<std::uint8_t>(q);
                        }
                    }
                });
            }
            for (std::thread& thread : threads) thread.join();
        }
        for (std::size_t i = 0; i < count && !cmyk; ++i) {
            const float a = std::clamp(sized[i * 4 + 3], 0.0f, 1.0f);
            for (int c = 0; c < raw.channels; ++c) {
                float v = std::clamp(sized[i * 4 + c], 0.0f, 1.0f);
                if (!keepAlpha) v = v * a + (1.0f - a);   // beyaz zemine düzleştir
                const float q = v * maximum + 0.5f;
                if (raw.bitsPerSample == 16) raw.samples16[i * raw.channels + c] = static_cast<std::uint16_t>(q);
                else raw.samples8[i * raw.channels + c] = static_cast<std::uint8_t>(q);
            }
        }
        const std::vector<unsigned char> encoded = format == ExportFormat::TIFF ? ImageCodecs::encodeTiff(raw, dpi)
                                                                                : ImageCodecs::encodePng16(raw, dpi);
        if (encoded.empty()) {
            error = "Görüntü kodlanamadı.";
            return false;
        }
        return writeFile(pathUtf8, encoded, error);
    }

    // 8 bit: kırp, örnekle, düzleştir (şeffaflık yoksa beyaz zemine).
    const bool alpha = keepTransparency && supportsTransparency(format);
    std::vector<unsigned char> pixels;
    int components = 4;
    if (!preparePixels(rgbaBottomUp, sourceWidth, sourceHeight, crop, outputWidth, outputHeight, alpha, pixels, components, error)) {
        return false;
    }

    std::vector<unsigned char> bytes;
    int ok = 0;
    const int jpegQuality = std::clamp(quality, 1, 100);
    switch (format) {
        case ExportFormat::PNG:
            ok = stbi_write_png_to_func(appendBytes, &bytes, outputWidth, outputHeight, components, pixels.data(),
                                        outputWidth * components);
            if (ok && !iccProfile.empty()) bytes = embedPngIcc(bytes, iccProfile);
            break;
        case ExportFormat::JPEG:
            ok = stbi_write_jpg_to_func(appendBytes, &bytes, outputWidth, outputHeight, components, pixels.data(), jpegQuality);
            if (ok && !iccProfile.empty()) bytes = embedJpegIcc(bytes, iccProfile);
            break;
        case ExportFormat::BMP:
            ok = stbi_write_bmp_to_func(appendBytes, &bytes, outputWidth, outputHeight, components, pixels.data());
            break;
        case ExportFormat::TGA:
            ok = stbi_write_tga_to_func(appendBytes, &bytes, outputWidth, outputHeight, components, pixels.data());
            break;
        case ExportFormat::PDF:
        case ExportFormat::PPTX:
        case ExportFormat::ODP: {
            EncodedPage page;
            ok = encodePage(format, pixels, components, outputWidth, outputHeight, alpha, quality, page);
            if (ok) bytes = buildDocument(format, {page}, dpi);
            break;
        }
        case ExportFormat::WEBP:
            bytes = WebpCodec::encode(pixels, outputWidth, outputHeight, components, quality, lossless, iccProfile);
            ok = !bytes.empty();
            break;
        case ExportFormat::TIFF:
            break;   // yukarıda yazıldı
    }
    if (!ok || bytes.empty()) {
        error = "Görüntü kodlanamadı.";
        return false;
    }
    return writeFile(pathUtf8, bytes, error);
}

} // namespace Kio
