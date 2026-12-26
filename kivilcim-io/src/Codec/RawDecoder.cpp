#include "Codec/RawDecoder.h"

#include <algorithm>
#include <cctype>
#include <memory>

#ifdef KIVILCIM_RAW
#include "libraw/libraw.h"
#endif

namespace Kio {

const std::vector<std::string>& RawDecoder::extensions() {
    static const std::vector<std::string> list = {
        ".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf", ".rw2",
        ".rwl", ".pef", ".srw", ".3fr", ".fff", ".iiq", ".erf", ".mrw", ".mos", ".kdc", ".dcr", ".x3f"};
    return list;
}

bool RawDecoder::isRawExtension(const std::string& extension) {
    if (!supported()) return false;
    std::string lower = extension;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (!lower.empty() && lower[0] != '.') lower.insert(lower.begin(), '.');
    const auto& list = extensions();
    return std::find(list.begin(), list.end(), lower) != list.end();
}

bool RawDecoder::isRawPath(const std::string& pathUtf8) {
    const std::size_t dot = pathUtf8.find_last_of('.');
    const std::size_t slash = pathUtf8.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return false;
    return isRawExtension(pathUtf8.substr(dot));
}

#ifdef KIVILCIM_RAW

bool RawDecoder::supported() { return true; }

std::string RawDecoder::version() { return LibRaw::version(); }

bool RawDecoder::decode(const std::vector<unsigned char>& bytes, bool halfSize, RawImage& image,
                        int& fullWidth, int& fullHeight, std::string& error) {
    // LibRaw nesnesi büyük (yüzlerce KB): yığında değil öbekte.
    auto processor = std::make_unique<LibRaw>();
    libraw_output_params_t& params = processor->imgdata.params;
    params.output_bps = 16;
    params.output_color = 1;          // sRGB
    params.gamm[0] = 1.0 / 2.4;       // sRGB ton eğrisi (LibRaw varsayılanı BT.709: 0.45 / 4.5)
    params.gamm[1] = 12.92;
    params.use_camera_wb = 1;
    params.use_camera_matrix = 1;
    params.user_qual = 3;             // AHD
    params.half_size = halfSize ? 1 : 0;

    const auto fail = [&](int code) {
        error = std::string("RAW: ") + libraw_strerror(code);
        return false;
    };
    int code = processor->open_buffer(bytes.data(), bytes.size());
    if (code != LIBRAW_SUCCESS) return fail(code);

    const libraw_image_sizes_t& sizes = processor->imgdata.sizes;
    const bool swap = (sizes.flip & 4) != 0;
    fullWidth = swap ? sizes.height : sizes.width;
    fullHeight = swap ? sizes.width : sizes.height;

    if ((code = processor->unpack()) != LIBRAW_SUCCESS) return fail(code);
    if ((code = processor->dcraw_process()) != LIBRAW_SUCCESS) return fail(code);

    libraw_processed_image_t* processed = processor->dcraw_make_mem_image(&code);
    if (processed == nullptr) return fail(code);
    std::unique_ptr<libraw_processed_image_t, void (*)(libraw_processed_image_t*)> guard(processed, LibRaw::dcraw_clear_mem);
    if (processed->type != LIBRAW_IMAGE_BITMAP || processed->colors != 3 || processed->bits != 16) {
        error = "RAW: beklenmeyen çıktı biçimi";
        return false;
    }
    image.width = processed->width;
    image.height = processed->height;
    image.channels = 3;
    image.bitsPerSample = 16;
    image.iccProfile.clear();
    const auto* samples = reinterpret_cast<const unsigned short*>(processed->data);
    image.samples16.assign(samples, samples + static_cast<std::size_t>(image.width) * image.height * 3);
    image.samples8.clear();
    return true;
}

bool RawDecoder::readInfo(const std::vector<unsigned char>& bytes, PhotoInfo& info) {
    auto processor = std::make_unique<LibRaw>();
    if (processor->open_buffer(bytes.data(), bytes.size()) != LIBRAW_SUCCESS) return false;
    const libraw_data_t& data = processor->imgdata;
    info.cameraMaker = data.idata.make;
    info.cameraModel = data.idata.model;
    info.lensModel = data.lens.Lens;
    if (info.lensModel.empty()) info.lensModel = data.lens.makernotes.Lens;
    info.focalLength = data.other.focal_len;
    info.focalLength35 = data.lens.FocalLengthIn35mmFormat;
    info.aperture = data.other.aperture;
    return true;
}

#else

bool RawDecoder::readInfo(const std::vector<unsigned char>&, PhotoInfo&) { return false; }

bool RawDecoder::supported() { return false; }

std::string RawDecoder::version() { return {}; }

bool RawDecoder::decode(const std::vector<unsigned char>&, bool, RawImage&, int&, int&, std::string& error) {
    error = "RAW desteği bu derlemede kapalı (KIVILCIM_RAW)";
    return false;
}

#endif

} // namespace Kio
