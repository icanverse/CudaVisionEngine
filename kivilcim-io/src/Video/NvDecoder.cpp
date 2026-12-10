#include "Video/NvDecoder.h"
#include <iostream>

// =========================================================================
// 1. SEQUENCE CALLBACK: Parser videonun formatını çözdüğünde otomatik tetiklenir
// =========================================================================
int CUDAAPI NvDecoder::HandleVideoSequenceProc(void* pUserData, CUVIDEOFORMAT* pVideoFormat) {
    NvDecoder* pDec = static_cast<NvDecoder*>(pUserData);

    pDec->m_width = pVideoFormat->coded_width;
    pDec->m_height = pVideoFormat->coded_height;

    CUVIDDECODECREATEINFO videoDecodeCreateInfo = {};
    videoDecodeCreateInfo.CodecType = pVideoFormat->codec;
    videoDecodeCreateInfo.ulWidth = pVideoFormat->coded_width;
    videoDecodeCreateInfo.ulHeight = pVideoFormat->coded_height;
    videoDecodeCreateInfo.ulNumDecodeSurfaces = pVideoFormat->min_num_decode_surfaces + 3;
    videoDecodeCreateInfo.ChromaFormat = pVideoFormat->chroma_format;
    videoDecodeCreateInfo.bitDepthMinus8 = pVideoFormat->bit_depth_luma_minus8;
    videoDecodeCreateInfo.OutputFormat = cudaVideoSurfaceFormat_NV12;
    videoDecodeCreateInfo.ulTargetWidth = pVideoFormat->coded_width;
    videoDecodeCreateInfo.ulTargetHeight = pVideoFormat->coded_height;
    videoDecodeCreateInfo.ulNumOutputSurfaces = 2;
    videoDecodeCreateInfo.ulCreationFlags = cudaVideoCreate_PreferCUVID;

    CUresult res = cuvidCreateDecoder(&pDec->m_hDecoder, &videoDecodeCreateInfo);
    if (res != CUDA_SUCCESS) {
        std::cerr << "[NVDEC] HATA: Decoder olusturulamadi! CUresult: " << res << std::endl;
        return 0;
    }

    std::cout << "[NVDEC] Donanim Cozucu Ateslendi! Format: NV12 | BitDepth: "
              << (pVideoFormat->bit_depth_luma_minus8 + 8)
              << " | Cozunurluk: " << pDec->m_width << "x" << pDec->m_height << std::endl;

    return videoDecodeCreateInfo.ulNumDecodeSurfaces;
}

// =========================================================================
// 2. DECODE CALLBACK: Donanıma "Pikselleri VRAM'de Çöz!" emrini verdiğimiz yer
// =========================================================================
int CUDAAPI NvDecoder::HandlePictureDecodeProc(void* pUserData, CUVIDPICPARAMS* pPicParams) {
    NvDecoder* pDec = static_cast<NvDecoder*>(pUserData);
    CUresult res = cuvidDecodePicture(pDec->m_hDecoder, pPicParams);
    if (res != CUDA_SUCCESS) {
        std::cerr << "[NVDEC] HATA: cuvidDecodePicture basarisiz! CUresult: " << res << std::endl;
        return 0;
    }
    return 1;
}

// =========================================================================
// 3. DISPLAY CALLBACK: Çözülmüş kare VRAM'de hazır olduğunda tetiklenir
// =========================================================================
int CUDAAPI NvDecoder::HandlePictureDisplayProc(void* pUserData, CUVIDPARSERDISPINFO* pDispInfo) {
    NvDecoder* pDec = static_cast<NvDecoder*>(pUserData);

    std::lock_guard<std::mutex> lock(pDec->m_queueMutex);
    pDec->m_frameQueue.emplace(pDispInfo->picture_index);

    return 1;
}

// =========================================================================
// CLASS METOTLARI
// =========================================================================
NvDecoder::NvDecoder(cudaVideoCodec codec) {
    cuInit(0);
    CUdevice device;
    cuDeviceGet(&device, 0);

    cuDevicePrimaryCtxRetain(&m_cuContext, device);
    cuCtxSetCurrent(m_cuContext);

    CUVIDPARSERPARAMS parserParams = {};
    parserParams.CodecType = codec;
    parserParams.ulMaxNumDecodeSurfaces = 20;
    parserParams.ulMaxDisplayDelay = 4;
    parserParams.pUserData = this;
    parserParams.pfnSequenceCallback = HandleVideoSequenceProc;
    parserParams.pfnDecodePicture = HandlePictureDecodeProc;
    parserParams.pfnDisplayPicture = HandlePictureDisplayProc;

    CUresult res = cuvidCreateVideoParser(&m_hParser, &parserParams);
    if (res != CUDA_SUCCESS) {
        std::cerr << "[NVDEC] HATA: cuvidCreateVideoParser basarisiz! CUresult: " << res << std::endl;
    } else {
        std::cout << "[NVDEC] Parser olusturuldu. Codec: " << codec << std::endl;
    }
}

NvDecoder::~NvDecoder() {
    if (m_hParser) cuvidDestroyVideoParser(m_hParser);
    if (m_hDecoder) cuvidDestroyDecoder(m_hDecoder);

    if (m_cuContext) {
        CUdevice device;
        cuDeviceGet(&device, 0);
        cuDevicePrimaryCtxRelease(device);
    }
}

void NvDecoder::decodePacket(const uint8_t* data, int size) {
    CUVIDSOURCEDATAPACKET packet = {};
    packet.payload = data;
    packet.payload_size = size;

    CUresult res = cuvidParseVideoData(m_hParser, &packet);
    if (res != CUDA_SUCCESS) {
        std::cerr << "[NVDEC] HATA: cuvidParseVideoData basarisiz! CUresult: " << res << std::endl;
    }
}

bool NvDecoder::getDecodedFrame(CUdeviceptr* pFrameData, unsigned int* pPitch) {
    std::lock_guard<std::mutex> lock(m_queueMutex);
    if (m_frameQueue.empty()) return false;

    int picIndex = m_frameQueue.front();
    m_frameQueue.pop();

    CUVIDPROCPARAMS vpp = {};
    vpp.progressive_frame = 1;

    CUresult res = cuvidMapVideoFrame(m_hDecoder, picIndex, pFrameData, pPitch, &vpp);
    if (res != CUDA_SUCCESS) {
        std::cerr << "[NVDEC] HATA: cuvidMapVideoFrame basarisiz! CUresult: " << res << std::endl;
        return false;
    }

    return true;
}