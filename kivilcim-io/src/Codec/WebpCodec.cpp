#include "Codec/WebpCodec.h"

#include <webp/decode.h>
#include <webp/demux.h>
#include <webp/encode.h>
#include <webp/mux.h>

#include <algorithm>
#include <cstring>
#include <memory>

namespace Kio {

namespace {

std::vector<unsigned char> readIcc(const WebPDemuxer* demuxer) {
    std::vector<unsigned char> profile;
    WebPChunkIterator chunk;
    if ((WebPDemuxGetI(demuxer, WEBP_FF_FORMAT_FLAGS) & ICCP_FLAG) != 0 && WebPDemuxGetChunk(demuxer, "ICCP", 1, &chunk)) {
        profile.assign(chunk.chunk.bytes, chunk.chunk.bytes + chunk.chunk.size);
        WebPDemuxReleaseChunkIterator(&chunk);
    }
    return profile;
}

bool firstFrame(const WebPData& data, RawImage& image) {
    WebPAnimDecoderOptions options;
    if (!WebPAnimDecoderOptionsInit(&options)) return false;
    options.color_mode = MODE_RGBA;
    const std::unique_ptr<WebPAnimDecoder, decltype(&WebPAnimDecoderDelete)> decoder(WebPAnimDecoderNew(&data, &options),
                                                                                    &WebPAnimDecoderDelete);
    WebPAnimInfo info;
    std::uint8_t* pixels = nullptr;   // çözücünün belleği
    int timestamp = 0;
    if (!decoder || !WebPAnimDecoderGetInfo(decoder.get(), &info) || !WebPAnimDecoderGetNext(decoder.get(), &pixels, &timestamp)) return false;
    image.width = static_cast<int>(info.canvas_width);
    image.height = static_cast<int>(info.canvas_height);
    image.channels = 4;
    image.samples8.assign(pixels, pixels + static_cast<std::size_t>(image.width) * image.height * 4);
    return true;
}

} // namespace

bool WebpCodec::isWebp(const std::vector<unsigned char>& bytes) {
    return bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 && std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
}

bool WebpCodec::decode(const std::vector<unsigned char>& bytes, RawImage& image, std::string& error) {
    WebPBitstreamFeatures features;
    if (WebPGetFeatures(bytes.data(), bytes.size(), &features) != VP8_STATUS_OK || features.width <= 0 || features.height <= 0) {
        error = "bozuk WebP";
        return false;
    }
    image = RawImage{};
    image.bitsPerSample = 8;
    const WebPData data{bytes.data(), bytes.size()};
    bool decoded = false;
    if (features.has_animation) {
        decoded = firstFrame(data, image);
    } else {
        image.width = features.width;
        image.height = features.height;
        image.channels = features.has_alpha ? 4 : 3;
        const int stride = image.width * image.channels;
        image.samples8.resize(static_cast<std::size_t>(stride) * image.height);
        const auto into = features.has_alpha ? WebPDecodeRGBAInto : WebPDecodeRGBInto;
        decoded = into(bytes.data(), bytes.size(), image.samples8.data(), image.samples8.size(), stride) != nullptr;
    }
    if (!decoded) {
        error = "WebP çözülemedi";
        return false;
    }
    if (const std::unique_ptr<WebPDemuxer, decltype(&WebPDemuxDelete)> demuxer(WebPDemux(&data), &WebPDemuxDelete); demuxer) {
        image.iccProfile = readIcc(demuxer.get());
    }
    return true;
}

std::vector<unsigned char> WebpCodec::encode(const std::vector<unsigned char>& pixels, int width, int height, int components,
                                             int quality, bool lossless, const std::vector<unsigned char>& iccProfile) {
    if (width <= 0 || height <= 0 || width > MAX_SIDE || height > MAX_SIDE || (components != 3 && components != 4) ||
        pixels.size() < static_cast<std::size_t>(width) * height * components) {
        return {};
    }
    WebPConfig config;
    WebPPicture picture;
    if (!WebPConfigPreset(&config, WEBP_PRESET_DEFAULT, static_cast<float>(std::clamp(quality, 0, 100))) || !WebPPictureInit(&picture)) return {};
    if (lossless) {
        if (!WebPConfigLosslessPreset(&config, 6)) return {};
        config.exact = 1;   // tam saydam piksellerin rengi de aynen kalır
    }
    config.thread_level = 1;

    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    picture.use_argb = lossless ? 1 : 0;
    picture.width = width;
    picture.height = height;
    picture.writer = WebPMemoryWrite;
    picture.custom_ptr = &writer;
    const auto import = components == 4 ? WebPPictureImportRGBA : WebPPictureImportRGB;
    const bool encoded = import(&picture, pixels.data(), width * components) != 0 && WebPEncode(&config, &picture) != 0;
    WebPPictureFree(&picture);
    std::vector<unsigned char> result;
    if (encoded) result.assign(writer.mem, writer.mem + writer.size);
    WebPMemoryWriterClear(&writer);
    if (result.empty() || iccProfile.empty()) return result;

    // Renk profili kapsayıcıya ayrı parça olarak girer.
    const WebPData image{result.data(), result.size()};
    const WebPData profile{iccProfile.data(), iccProfile.size()};
    const std::unique_ptr<WebPMux, decltype(&WebPMuxDelete)> mux(WebPMuxCreate(&image, 0), &WebPMuxDelete);
    WebPData assembled;
    WebPDataInit(&assembled);
    if (!mux || WebPMuxSetChunk(mux.get(), "ICCP", &profile, 0) != WEBP_MUX_OK || WebPMuxAssemble(mux.get(), &assembled) != WEBP_MUX_OK) {
        return {};
    }
    std::vector<unsigned char> withProfile(assembled.bytes, assembled.bytes + assembled.size);
    WebPDataClear(&assembled);
    return withProfile;
}

} // namespace Kio
