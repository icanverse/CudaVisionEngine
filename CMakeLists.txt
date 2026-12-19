cmake_minimum_required(VERSION 3.28)

# =========================================================================
# CUDA ARCHITECTURE
# project() çağrısından ÖNCE olmalı
# =========================================================================

if(WIN32)

    set(CMAKE_CUDA_COMPILER
            "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0/bin/nvcc.exe")
    set(CMAKE_CUDA_ARCHITECTURES 89)

elseif(UNIX)

    set(CMAKE_CUDA_COMPILER
            "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_ARCHITECTURES 87)

endif()
# =========================================================================
# PROJE
# =========================================================================

project(CudaVisionEngine
        LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Temel Sistem Bağımlılıkları
find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)

# =========================================================================
# BAĞIMLILIKLARIN İNDİRİLMESİ (FetchContent)
# =========================================================================
include(FetchContent)

# 1. GLFW (Arayüz ve Pencere Yönetimi İçin)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.3.8
)
FetchContent_MakeAvailable(glfw)

# 2. FFmpeg (video çözme: Demuxer, NvDecoder, NetworkStream, video benchmark'ı)
# Ana uygulama ve KivilcimHeadless FFmpeg kullanmaz; video parçaları bu seçeneğin arkasındadır.
option(KIVILCIM_VIDEO "Video çözme parçalarını (FFmpeg + NVDEC) derle" OFF)

if(KIVILCIM_VIDEO)
    if(WIN32)
        # Sabit sürüm: FFmpeg 9.1 kararlı dalı, LGPL, paylaşımlı (BtbN/FFmpeg-Builds ay sonu derlemesi).
        # Sürümü değiştirirken etiketi, dosya adını ve SHA256'yı birlikte güncelleyin.
        set(KIVILCIM_FFMPEG_TAG  "autobuild-2026-11-30-12-45")
        set(KIVILCIM_FFMPEG_FILE "ffmpeg-n9.1-7-gb19b76de55-win64-lgpl-shared-9.1.zip")
        set(KIVILCIM_FFMPEG_SHA256 "6a8af335105d39a89a4314b03d913e5e2d37a54301ba3c88e9d4a02b04fdced7")
        FetchContent_Declare(
                ffmpeg_bins
                URL "https://github.com/BtbN/FFmpeg-Builds/releases/download/${KIVILCIM_FFMPEG_TAG}/${KIVILCIM_FFMPEG_FILE}"
                URL_HASH SHA256=${KIVILCIM_FFMPEG_SHA256}
        )
        FetchContent_MakeAvailable(ffmpeg_bins)
        FetchContent_GetProperties(ffmpeg_bins)
        set(FFMPEG_DIR ${ffmpeg_bins_SOURCE_DIR})
    else()
        # Linux (Jetson Orin, DGX Spark): sistemde kurulu FFmpeg (pkg-config)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(FFMPEG REQUIRED libavcodec libavformat libavutil libswscale)
    endif()
    message(STATUS "Kivilcim: video parcalari ACIK (FFmpeg + NVDEC)")
else()
    message(STATUS "Kivilcim: video parcalari KAPALI (-DKIVILCIM_VIDEO=ON ile acilir)")
endif()

# =========================================================================
# MODÜLLERİN (SUBDIRECTORIES) EKLENMESİ
# =========================================================================
add_subdirectory(kivilcim-core)
add_subdirectory(kivilcim-utility)
add_subdirectory(kivilcim-vision)
add_subdirectory(kivilcim-depth)
add_subdirectory(kivilcim-lighting)
add_subdirectory(kivilcim-nodegraph)
add_subdirectory(kivilcim-io)
add_subdirectory(kivilcim-script)
add_subdirectory(kivilcim-headless)
add_subdirectory(kivilcim-graphics)
add_subdirectory(kivilcim-ui)
add_subdirectory(kivilcim-test)