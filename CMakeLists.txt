cmake_minimum_required(VERSION 3.28)

# =========================================================================
# CUDA ARCHITECTURE
# project() çağrısından ÖNCE olmalı
# =========================================================================

if(WIN32)
    set(CMAKE_CUDA_COMPILER
            "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0/bin/nvcc.exe")
elseif(UNIX)
    set(CMAKE_CUDA_COMPILER
            "/usr/local/cuda/bin/nvcc")
endif()

# Mimari seçimi:
#   -DCMAKE_CUDA_ARCHITECTURES=...   elle verilirse her zaman o kullanılır.
#   KIVILCIM_CUDA_DAGITIM=OFF        (varsayılan, geliştirme) derleyen makinedeki GPU ("native").
#                                    GPU'suz makinede elle mimari ya da dağıtım seçeneği gerekir.
#   KIVILCIM_CUDA_DAGITIM=ON         dağıtım listesi:
#     x64  : 75 (RTX 20), 80 (A100), 86 (RTX 30), 89 (RTX 40), 90 (H100), 120 (RTX 50) makine kodu
#            + compute_90 PTX: B200 (100), Thor (110) ve sonraki kartlar ilk açılışta PTX'ten derlenir.
#     arm64: 87 (Jetson Orin), 90 (Grace Hopper), 121 (DGX Spark) makine kodu
#            + compute_87 PTX (Thor ve sonrası).
# Makine kodu yalnızca aynı ana sürümün aynı ya da daha yeni alt sürümünde çalışır (sm_80 -> 8.6, 8.9);
# PTX yalnızca kendi sürümünden yeni kartlarda çalışır.
option(KIVILCIM_CUDA_DAGITIM "CUDA kodunu dağıtım mimari listesiyle derle" OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(KIVILCIM_CUDA_DAGITIM)
        if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
            set(CMAKE_CUDA_ARCHITECTURES "87;90-real;121-real")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90;120-real")
        endif()
    else()
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
endif()
message(STATUS "Kivilcim: CUDA mimarileri = ${CMAKE_CUDA_ARCHITECTURES}")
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
# ÇALIŞMA ZAMANI VARLIKLARI
# resources/ altındaki çalışma zamanı dosyalarını exe'nin yanına (resources/) kopyalar;
# yalnızca değişenler kopyalanır. Kod bunları Kcore::Resources ile bulur. sirca_kus/ gibi
# tanıtım dosyaları çalışma zamanında gerekmediği için kopyalanmaz.
# =========================================================================
function(kivilcim_copy_resources target)
    set(src "${CMAKE_SOURCE_DIR}/resources")
    set(dst "$<TARGET_FILE_DIR:${target}>/resources")
    add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "${dst}/icons"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/font" "${dst}/font"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/cursor" "${dst}/cursor"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/scenes" "${dst}/scenes"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${src}/icons/sirca_icons_atlas.png" "${dst}/icons/"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${src}/logo.png" "${src}/KAYNAKLAR.md" "${dst}/"
            COMMENT "Calisma zamani varliklari kopyalaniyor (${target})"
    )
endfunction()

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