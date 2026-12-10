#include "Video/Demuxer.h"
#include <iostream>

Demuxer::Demuxer(const std::string& filepath) {
    // 1. FFmpeg Format Context oluştur
    fmtCtx = avformat_alloc_context();

    // 2. MP4/MKV dosyasını aç
    if (avformat_open_input(&fmtCtx, filepath.c_str(), nullptr, nullptr) != 0) {
        std::cerr << "[Demuxer] HATA: Video dosyasi acilamadi -> " << filepath << std::endl;
        return;
    }

    // 3. İçindeki stream (video/ses) bilgilerini ayrıştır
    if (avformat_find_stream_info(fmtCtx, nullptr) < 0) {
        std::cerr << "[Demuxer] HATA: Stream bilgileri okunamadi!" << std::endl;
        return;
    }

    // 4. Sadece Video stream'ini bul
    for (unsigned int i = 0; i < fmtCtx->nb_streams; i++) {
        if (fmtCtx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            videoStreamIndex = i;
            break;
        }
    }

    if (videoStreamIndex == -1) {
        std::cerr << "[Demuxer] HATA: Dosyada video akisi bulunamadi!" << std::endl;
        return;
    }

    // 5. Paketleri tutacağımız belleği ayır
    packet = av_packet_alloc();

    // 6. Kodeğe göre uygun Annex-B bitstream filtresini seç
    AVCodecID codecId = fmtCtx->streams[videoStreamIndex]->codecpar->codec_id;
    const char* bsfName = nullptr;

    if (codecId == AV_CODEC_ID_H264) {
        bsfName = "h264_mp4toannexb";
    } else if (codecId == AV_CODEC_ID_HEVC) {
        bsfName = "hevc_mp4toannexb";
    } else {
        std::cerr << "[Demuxer] HATA: Desteklenmeyen video kodegi! (Codec ID: " << codecId << ")" << std::endl;
        return;
    }

    const AVBitStreamFilter* bsf = av_bsf_get_by_name(bsfName);
    if (!bsf) {
        std::cerr << "[Demuxer] HATA: Bitstream filtresi bulunamadi -> " << bsfName << std::endl;
        return;
    }

    if (av_bsf_alloc(bsf, &bsfContext) < 0 ||
        avcodec_parameters_copy(bsfContext->par_in, fmtCtx->streams[videoStreamIndex]->codecpar) < 0 ||
        av_bsf_init(bsfContext) < 0) {
        std::cerr << "[Demuxer] HATA: Bitstream filtresi baslatilamadi!" << std::endl;
        av_bsf_free(&bsfContext);
        return;
    }

    std::cout << "[Demuxer] Video basariyla yuklendi! Cozunurluk: "
              << getWidth() << "x" << getHeight()
              << " | Filtre: " << bsfName << std::endl;
}

Demuxer::~Demuxer() {
    if (bsfContext) av_bsf_free(&bsfContext);
    if (packet) av_packet_free(&packet);
    if (fmtCtx) avformat_close_input(&fmtCtx);
}

int Demuxer::getWidth() const {
    if (videoStreamIndex == -1 || !fmtCtx) return 0;
    return fmtCtx->streams[videoStreamIndex]->codecpar->width;
}

int Demuxer::getHeight() const {
    if (videoStreamIndex == -1 || !fmtCtx) return 0;
    return fmtCtx->streams[videoStreamIndex]->codecpar->height;
}

bool Demuxer::readPacket(uint8_t** data, int* size) {
    if (!fmtCtx || !bsfContext || !packet) return false;

    while (av_read_frame(fmtCtx, packet) >= 0) {
        if (packet->stream_index == videoStreamIndex) {
            if (av_bsf_send_packet(bsfContext, packet) == 0) {
                if (av_bsf_receive_packet(bsfContext, packet) == 0) {
                    *data = packet->data;
                    *size = packet->size;
                    return true;
                }
            }
        }
        av_packet_unref(packet);
    }
    return false;
}

void Demuxer::freePacket() {
    if (packet) {
        av_packet_unref(packet);
    }
}

// Demuxer.cpp
bool Demuxer::isHevc() const {
    if (videoStreamIndex == -1 || !fmtCtx) return false;
    return fmtCtx->streams[videoStreamIndex]->codecpar->codec_id == AV_CODEC_ID_HEVC;
}