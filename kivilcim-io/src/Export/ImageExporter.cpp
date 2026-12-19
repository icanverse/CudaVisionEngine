#include "Export/ImageExporter.h"

#include "Codec/ImageCodecs.h"

#include "stb_image_resize.h"
#include "stb_image_write.h"

#include <algorithm>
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
std::vector<unsigned char> buildPdf(const std::vector<unsigned char>& jpeg, int width, int height, int dpi) {
    const double pageWidth = width * 72.0 / std::max(dpi, 1);
    const double pageHeight = height * 72.0 / std::max(dpi, 1);

    std::vector<unsigned char> pdf;
    std::vector<std::size_t> offsets;
    const auto text = [&pdf](const std::string& value) { pdf.insert(pdf.end(), value.begin(), value.end()); };
    const auto object = [&](const std::string& body) {
        offsets.push_back(pdf.size());
        text(std::to_string(offsets.size()) + " 0 obj\n" + body + "\nendobj\n");
    };

    std::ostringstream size;
    size.setf(std::ios::fixed);
    size.precision(2);
    size << pageWidth << " " << pageHeight;

    text("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    object("<< /Type /Catalog /Pages 2 0 R >>");
    object("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    object("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 " + size.str() +
           "] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>");

    offsets.push_back(pdf.size());
    text("4 0 obj\n<< /Type /XObject /Subtype /Image /Width " + std::to_string(width) + " /Height " +
         std::to_string(height) + " /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length " +
         std::to_string(jpeg.size()) + " >>\nstream\n");
    pdf.insert(pdf.end(), jpeg.begin(), jpeg.end());
    text("\nendstream\nendobj\n");

    const std::string content = "q " + size.str().substr(0, size.str().find(' ')) + " 0 0 " +
                                size.str().substr(size.str().find(' ') + 1) + " 0 0 cm /Im0 Do Q";
    object("<< /Length " + std::to_string(content.size()) + " >>\nstream\n" + content + "\nendstream");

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

// Tek slaytlık PowerPoint sunumu: slayt görüntüyle aynı en-boy oranında, görüntü slaytı kaplar.
std::vector<unsigned char> buildPptx(const std::vector<unsigned char>& image, bool png, int width, int height, int dpi) {
    double slideWidth = 0.0, slideHeight = 0.0;
    slideInches(width, height, dpi, slideWidth, slideHeight);
    const std::string cx = std::to_string(static_cast<long long>(std::llround(slideWidth * 914400.0)));
    const std::string cy = std::to_string(static_cast<long long>(std::llround(slideHeight * 914400.0)));
    const std::string imageName = png ? "image1.png" : "image1.jpeg";

    StoredZip zip;
    zip.add("[Content_Types].xml", std::string(XML_HEADER) +
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Default Extension=\"png\" ContentType=\"image/png\"/>"
        "<Default Extension=\"jpeg\" ContentType=\"image/jpeg\"/>"
        "<Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>"
        "<Override PartName=\"/ppt/slideMasters/slideMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml\"/>"
        "<Override PartName=\"/ppt/slideLayouts/slideLayout1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>"
        "<Override PartName=\"/ppt/slides/slide1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>"
        "<Override PartName=\"/ppt/theme/theme1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.theme+xml\"/>"
        "</Types>");
    zip.add("_rels/.rels", relationships(relationship("rId1", "officeDocument", "ppt/presentation.xml")));

    zip.add("ppt/presentation.xml", std::string(XML_HEADER) + "<p:presentation" + NS_PRESENTATION + ">"
        "<p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rId1\"/></p:sldMasterIdLst>"
        "<p:sldIdLst><p:sldId id=\"256\" r:id=\"rId2\"/></p:sldIdLst>"
        "<p:sldSz cx=\"" + cx + "\" cy=\"" + cy + "\"/><p:notesSz cx=\"6858000\" cy=\"9144000\"/></p:presentation>");
    zip.add("ppt/_rels/presentation.xml.rels", relationships(
        relationship("rId1", "slideMaster", "slideMasters/slideMaster1.xml") +
        relationship("rId2", "slide", "slides/slide1.xml") +
        relationship("rId3", "theme", "theme/theme1.xml")));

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

    zip.add("ppt/slides/slide1.xml", std::string(XML_HEADER) + "<p:sld" + NS_PRESENTATION + "><p:cSld><p:spTree>" +
        EMPTY_TREE +
        "<p:pic><p:nvPicPr><p:cNvPr id=\"2\" name=\"Kivilcim\"/><p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>"
        "<p:blipFill><a:blip r:embed=\"rId2\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>"
        "<p:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"" + cx + "\" cy=\"" + cy + "\"/></a:xfrm>"
        "<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>"
        "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>");
    zip.add("ppt/slides/_rels/slide1.xml.rels", relationships(
        relationship("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml") +
        relationship("rId2", "image", "../media/" + imageName)));

    zip.add("ppt/theme/theme1.xml", themeXml());
    zip.add("ppt/media/" + imageName, image);
    return zip.finish();
}

// Tek slaytlık OpenDocument sunumu (LibreOffice Impress).
std::vector<unsigned char> buildOdp(const std::vector<unsigned char>& image, bool png, int width, int height, int dpi) {
    double slideWidth = 0.0, slideHeight = 0.0;
    slideInches(width, height, dpi, slideWidth, slideHeight);
    std::ostringstream w, h;
    w.imbue(std::locale::classic());
    h.imbue(std::locale::classic());
    w.setf(std::ios::fixed);
    h.setf(std::ios::fixed);
    w.precision(3);
    h.precision(3);
    w << slideWidth * 2.54 << "cm";
    h << slideHeight * 2.54 << "cm";
    const std::string imagePath = png ? "Pictures/image1.png" : "Pictures/image1.jpg";
    const std::string mediaType = png ? "image/png" : "image/jpeg";

    const std::string office = "urn:oasis:names:tc:opendocument:xmlns:";
    StoredZip zip;
    zip.add("mimetype", std::string("application/vnd.oasis.opendocument.presentation"));   // ilk ve sıkıştırmasız olmalı
    zip.add("META-INF/manifest.xml", std::string(XML_HEADER) +
        "<manifest:manifest xmlns:manifest=\"" + office + "manifest:1.0\" manifest:version=\"1.2\">"
        "<manifest:file-entry manifest:full-path=\"/\" manifest:version=\"1.2\" manifest:media-type=\"application/vnd.oasis.opendocument.presentation\"/>"
        "<manifest:file-entry manifest:full-path=\"content.xml\" manifest:media-type=\"text/xml\"/>"
        "<manifest:file-entry manifest:full-path=\"styles.xml\" manifest:media-type=\"text/xml\"/>"
        "<manifest:file-entry manifest:full-path=\"" + imagePath + "\" manifest:media-type=\"" + mediaType + "\"/>"
        "</manifest:manifest>");
    zip.add("styles.xml", std::string(XML_HEADER) +
        "<office:document-styles xmlns:office=\"" + office + "office:1.0\" xmlns:style=\"" + office + "style:1.0\""
        " xmlns:fo=\"" + office + "xsl-fo-compatible:1.0\" xmlns:draw=\"" + office + "drawing:1.0\" office:version=\"1.2\">"
        "<office:styles/><office:automatic-styles>"   // office:styles olmadan Impress sayfa boyutunu yok sayıyor"
        "<style:page-layout style:name=\"PM1\"><style:page-layout-properties fo:margin-top=\"0cm\" fo:margin-bottom=\"0cm\""
        " fo:margin-left=\"0cm\" fo:margin-right=\"0cm\" fo:page-width=\"" + w.str() + "\" fo:page-height=\"" + h.str() + "\"/>"
        "</style:page-layout></office:automatic-styles><office:master-styles>"
        "<style:master-page style:name=\"Default\" style:page-layout-name=\"PM1\"/></office:master-styles></office:document-styles>");
    zip.add("content.xml", std::string(XML_HEADER) +
        "<office:document-content xmlns:office=\"" + office + "office:1.0\" xmlns:draw=\"" + office + "drawing:1.0\""
        " xmlns:svg=\"" + office + "svg-compatible:1.0\" xmlns:presentation=\"" + office + "presentation:1.0\""
        " xmlns:xlink=\"http://www.w3.org/1999/xlink\" office:version=\"1.2\"><office:body><office:presentation>"
        "<draw:page draw:name=\"Kivilcim\" draw:master-page-name=\"Default\">"
        "<draw:frame svg:x=\"0cm\" svg:y=\"0cm\" svg:width=\"" + w.str() + "\" svg:height=\"" + h.str() + "\">"
        "<draw:image xlink:href=\"" + imagePath + "\" xlink:type=\"simple\" xlink:show=\"embed\" xlink:actuate=\"onLoad\"/>"
        "</draw:frame></draw:page></office:presentation></office:body></office:document-content>");
    zip.add(imagePath, image);
    return zip.finish();
}

} // namespace

const char* ImageExporter::extension(ExportFormat format) {
    switch (format) {
        case ExportFormat::JPEG: return ".jpg";
        case ExportFormat::BMP: return ".bmp";
        case ExportFormat::TGA: return ".tga";
        case ExportFormat::TIFF: return ".tif";
        case ExportFormat::PDF: return ".pdf";
        case ExportFormat::PPTX: return ".pptx";
        case ExportFormat::ODP: return ".odp";
        default: return ".png";
    }
}

bool ImageExporter::supportsTransparency(ExportFormat format) {
    return format == ExportFormat::PNG || format == ExportFormat::TGA || format == ExportFormat::TIFF ||
           format == ExportFormat::PPTX || format == ExportFormat::ODP;
}

bool ImageExporter::supportsIcc(ExportFormat format) {
    return format == ExportFormat::PNG || format == ExportFormat::JPEG || format == ExportFormat::TIFF;
}

bool ImageExporter::supportsHighBitDepth(ExportFormat format) {
    return format == ExportFormat::PNG || format == ExportFormat::TIFF;
}

bool ImageExporter::exportImage(const std::vector<float>& rgbaBottomUp, int sourceWidth, int sourceHeight,
                                const CropRect& crop, ExportFormat format, int outputWidth, int outputHeight,
                                int quality, bool keepTransparency, int dpi, const std::string& pathUtf8,
                                std::string& error, int bitDepth, const std::vector<unsigned char>& iccProfile) {
    if (sourceWidth <= 0 || sourceHeight <= 0 ||
        rgbaBottomUp.size() < static_cast<std::size_t>(sourceWidth) * sourceHeight * 4) {
        error = "Dışa aktarılacak görüntü hazır değil.";
        return false;
    }
    if (outputWidth <= 0 || outputHeight <= 0 || outputWidth > 30000 || outputHeight > 30000) {
        error = "Geçersiz çıktı boyutu.";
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
        const bool keepAlpha = keepTransparency;
        RawImage raw;
        raw.width = outputWidth;
        raw.height = outputHeight;
        raw.channels = keepAlpha ? 4 : 3;
        raw.bitsPerSample = bitDepth == 16 ? 16 : 8;
        raw.iccProfile = iccProfile;
        const std::size_t count = static_cast<std::size_t>(outputWidth) * outputHeight;
        const float maximum = raw.bitsPerSample == 16 ? 65535.0f : 255.0f;
        if (raw.bitsPerSample == 16) raw.samples16.resize(count * raw.channels);
        else raw.samples8.resize(count * raw.channels);
        for (std::size_t i = 0; i < count; ++i) {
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

    // float RGBA (alt-üst) → RGBA8 (üst-alt)
    std::vector<unsigned char> cropped(static_cast<std::size_t>(cropWidth) * cropHeight * 4);
    for (int y = 0; y < cropHeight; ++y) {
        const int sourceRow = sourceHeight - 1 - (top + y);
        const float* in = &rgbaBottomUp[(static_cast<std::size_t>(sourceRow) * sourceWidth + left) * 4];
        unsigned char* out = &cropped[static_cast<std::size_t>(y) * cropWidth * 4];
        for (int i = 0; i < cropWidth * 4; ++i) {
            out[i] = static_cast<unsigned char>(std::clamp(in[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }

    std::vector<unsigned char> pixels;
    if (cropWidth == outputWidth && cropHeight == outputHeight) {
        pixels = std::move(cropped);
    } else {
        pixels.resize(static_cast<std::size_t>(outputWidth) * outputHeight * 4);
        if (!stbir_resize_uint8_srgb(cropped.data(), cropWidth, cropHeight, 0, pixels.data(), outputWidth, outputHeight,
                                     0, 4, 3, 0)) {
            error = "Görüntü yeniden boyutlandırılamadı.";
            return false;
        }
    }

    // Şeffaflık yoksa beyaz zemine düzleştir.
    const bool alpha = keepTransparency && supportsTransparency(format);
    int components = 4;
    if (!alpha) {
        std::vector<unsigned char> rgb(static_cast<std::size_t>(outputWidth) * outputHeight * 3);
        for (std::size_t i = 0, count = static_cast<std::size_t>(outputWidth) * outputHeight; i < count; ++i) {
            const float a = pixels[i * 4 + 3] / 255.0f;
            for (int c = 0; c < 3; ++c) {
                rgb[i * 3 + c] = static_cast<unsigned char>(pixels[i * 4 + c] * a + 255.0f * (1.0f - a) + 0.5f);
            }
        }
        pixels = std::move(rgb);
        components = 3;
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
        case ExportFormat::PDF: {
            std::vector<unsigned char> jpeg;
            ok = stbi_write_jpg_to_func(appendBytes, &jpeg, outputWidth, outputHeight, components, pixels.data(), jpegQuality);
            if (ok) bytes = buildPdf(jpeg, outputWidth, outputHeight, dpi);
            break;
        }
        case ExportFormat::PPTX:
        case ExportFormat::ODP: {
            // Şeffaflık korunuyorsa PNG, değilse (daha küçük) JPEG gömülür.
            std::vector<unsigned char> image;
            ok = alpha ? stbi_write_png_to_func(appendBytes, &image, outputWidth, outputHeight, components, pixels.data(),
                                                outputWidth * components)
                       : stbi_write_jpg_to_func(appendBytes, &image, outputWidth, outputHeight, components, pixels.data(),
                                                jpegQuality);
            if (ok) {
                bytes = format == ExportFormat::PPTX ? buildPptx(image, alpha, outputWidth, outputHeight, dpi)
                                                             : buildOdp(image, alpha, outputWidth, outputHeight, dpi);
            }
            break;
        }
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
