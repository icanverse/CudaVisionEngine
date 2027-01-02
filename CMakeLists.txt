cmake_minimum_required(VERSION 3.28)

# =========================================================================
# CUDA ARCHITECTURE
# project() çağrısından ÖNCE olmalı
# =========================================================================

# nvcc yolu sabit değil: -DCMAKE_CUDA_COMPILER ya da CUDACXX verilirse o kullanılır; yoksa
# CUDA_PATH (Windows kurulumu tanımlar), /usr/local/cuda (Linux, JetPack) ve PATH aranır.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
    find_program(KIVILCIM_NVCC nvcc
            HINTS "$ENV{CUDA_PATH}/bin" "$ENV{CUDA_HOME}/bin" "/usr/local/cuda/bin")
    if(KIVILCIM_NVCC)
        set(CMAKE_CUDA_COMPILER "${KIVILCIM_NVCC}")
    endif()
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

# Sürümün tek yeri: arayüz, exe bilgisi ve paket buradan okur (Platform/AppVersion.h, sirca.rc).
project(CudaVisionEngine
        VERSION 0.9.0
        LANGUAGES CXX CUDA)
set(KIVILCIM_SURUM_ASAMASI "beta")   # kararlı sürümde boş
string(STRIP "${CudaVisionEngine_VERSION} ${KIVILCIM_SURUM_ASAMASI}" KIVILCIM_SURUM_METNI)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Arayüz (CudaVisionEngine: GLFW + OpenGL + ImGui). Kapalıyken yalnızca KivilcimHeadless derlenir;
# ekransız sunucularda (H100, DGX) GLFW / OpenGL / X11 gerekmez.
option(KIVILCIM_ARAYUZ "Arayüzü (GLFW, OpenGL, ImGui) derle; kapalıysa yalnızca başsız motor" ON)

# Temel Sistem Bağımlılıkları
find_package(CUDAToolkit REQUIRED)
if(KIVILCIM_ARAYUZ)
    find_package(OpenGL REQUIRED)
    message(STATUS "Kivilcim: arayuz ACIK")
else()
    message(STATUS "Kivilcim: arayuz KAPALI (yalnizca KivilcimHeadless)")
endif()

# =========================================================================
# BAĞIMLILIKLARIN İNDİRİLMESİ (FetchContent)
# =========================================================================
include(FetchContent)

# 1. GLFW (Arayüz ve Pencere Yönetimi İçin)
if(KIVILCIM_ARAYUZ)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.3.8
)
FetchContent_MakeAvailable(glfw)
endif()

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

# 3. LibRaw (fotoğraf makinesi RAW dosyaları: CR2, CR3, NEF, ARW, RAF, ORF, RW2, DNG ...)
# Kaynak koddan statik derlenir. Lisans: LGPL-2.1 / CDDL-1.0 çift lisans; statik bağlama için
# CDDL-1.0 seçildi (dosya düzeyinde copyleft: LibRaw dosyaları kendi lisansında kalır).
# İsteğe bağlı parçalar kapalı: zlib (Deflate DNG), libjpeg (kayıplı DNG), RawSpeed, DNG SDK.
option(KIVILCIM_RAW "RAW okumayı (LibRaw) derle" ON)

if(KIVILCIM_RAW)
    # Sürümü değiştirirken sürüm ve SHA256'yı birlikte güncelleyin.
    set(KIVILCIM_LIBRAW_VERSION "0.22.3")
    set(KIVILCIM_LIBRAW_SHA256 "7edf96c5b70cff88980a02ab0fc8af125cb6a4a377985573c654439d9d02355c")
    FetchContent_Declare(
            libraw
            URL "https://github.com/LibRaw/LibRaw/archive/refs/tags/${KIVILCIM_LIBRAW_VERSION}.tar.gz"
            URL_HASH SHA256=${KIVILCIM_LIBRAW_SHA256}
    )
    FetchContent_MakeAvailable(libraw)   # LibRaw'ın CMakeLists'i yok: yalnızca kaynak indirilir
    file(GLOB_RECURSE KIVILCIM_LIBRAW_SOURCES "${libraw_SOURCE_DIR}/src/*.cpp")
    list(FILTER KIVILCIM_LIBRAW_SOURCES EXCLUDE REGEX "_ph\\.cpp$")   # başka dosyalarca içerilenler
    add_library(kivilcim-libraw STATIC ${KIVILCIM_LIBRAW_SOURCES})
    target_include_directories(kivilcim-libraw PUBLIC "${libraw_SOURCE_DIR}")
    target_compile_definitions(kivilcim-libraw
            PUBLIC LIBRAW_NODLL
            PRIVATE LIBRAW_BUILDLIB _CRT_SECURE_NO_WARNINGS)
    set_target_properties(kivilcim-libraw PROPERTIES CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_options(kivilcim-libraw PRIVATE /W0 /EHsc)
    else()
        target_compile_options(kivilcim-libraw PRIVATE -w)
        target_link_libraries(kivilcim-libraw PRIVATE m)
    endif()
    message(STATUS "Kivilcim: RAW okuma ACIK (LibRaw ${KIVILCIM_LIBRAW_VERSION})")
else()
    message(STATUS "Kivilcim: RAW okuma KAPALI")
endif()

# 4. libwebp (WebP okuma ve yazma). Google, BSD-3-Clause; kaynak koddan statik derlenir, araçları derlenmez.
# Sürümü değiştirirken sürüm ve SHA256'yı birlikte güncelleyin.
set(KIVILCIM_LIBWEBP_VERSION "1.6.0")
set(KIVILCIM_LIBWEBP_SHA256 "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564")
foreach(part ANIM_UTILS CWEBP DWEBP GIF2WEBP IMG2WEBP VWEBP WEBPINFO WEBPMUX EXTRAS)
    set(WEBP_BUILD_${part} OFF CACHE BOOL "" FORCE)
endforeach()
set(WEBP_BUILD_LIBWEBPMUX ON CACHE BOOL "" FORCE)   # renk profili (ICC)
FetchContent_Declare(
        libwebp
        URL "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${KIVILCIM_LIBWEBP_VERSION}.tar.gz"
        URL_HASH SHA256=${KIVILCIM_LIBWEBP_SHA256}
)
FetchContent_MakeAvailable(libwebp)

# 5. ONNX Runtime + DirectML (yapay zekâ modellerini yerelde çalıştırır). Microsoft; MIT ve DirectML dağıtım lisansı.
# NuGet paketleri zip'tir, derlenmez. DirectML paketi bütün platformları içerdiği için 200 MB'tır; programa tek DLL girer.
if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$")
    option(KIVILCIM_YAPAY_ZEKA "Yapay zekâ çalıştırıcısını (ONNX Runtime + DirectML) ekle" ON)
else()
    set(KIVILCIM_YAPAY_ZEKA OFF)
endif()
if(KIVILCIM_YAPAY_ZEKA)
    # Sürümü değiştirirken sürüm ve SHA256'yı birlikte güncelleyin.
    FetchContent_Declare(
            onnxruntime
            URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg"
            URL_HASH SHA256=57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681
            DOWNLOAD_NAME onnxruntime.zip
    )
    FetchContent_Declare(
            directml
            URL "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg"
            URL_HASH SHA256=4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9
            DOWNLOAD_NAME directml.zip
    )
    FetchContent_MakeAvailable(onnxruntime directml)   # CMakeLists'leri yok: yalnızca açılır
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
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/eklentiler" "${dst}/eklentiler"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/materyaller" "${dst}/materyaller"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/gecis_grafikleri" "${dst}/gecis_grafikleri"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/lensfun" "${dst}/lensfun"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/dil" "${dst}/dil"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/kus" "${dst}/kus"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${src}/lisanslar" "${dst}/lisanslar"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${dst}/simge"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${src}/simge/sirca_256.png" "${dst}/simge/"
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
add_subdirectory(kivilcim-plugin)
add_subdirectory(kivilcim-render)
add_subdirectory(kivilcim-inference)
add_subdirectory(kivilcim-assistant)
add_subdirectory(kivilcim-headless)
if(KIVILCIM_ARAYUZ)
    add_subdirectory(kivilcim-graphics)
    add_subdirectory(kivilcim-ui)
endif()
add_subdirectory(kivilcim-test)