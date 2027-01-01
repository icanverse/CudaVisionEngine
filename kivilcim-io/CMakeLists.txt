# kivilcim-io/CMakeLists.txt

find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE IO_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)
# Video parçaları (FFmpeg + NVDEC) yalnızca KIVILCIM_VIDEO açıkken derlenir.
if(NOT KIVILCIM_VIDEO)
    list(FILTER IO_SOURCES EXCLUDE REGEX "/src/Video/")
endif()
# Pencere hedefleri (GLFW + OpenGL) yalnızca arayüzlü derlemede.
if(NOT KIVILCIM_ARAYUZ)
    list(FILTER IO_SOURCES EXCLUDE REGEX "/src/Glfw[^/]*\\.cpp$")
endif()

# Klasör boşsa hata vermemesi için dummy dosya kontrolü
if(NOT IO_SOURCES)
    set(IO_SOURCES "dummy.cpp")
    file(WRITE "${CMAKE_CURRENT_SOURCE_DIR}/dummy.cpp" "// Geçici dosya\n")
endif()

add_library(kivilcim-io STATIC
        ${IO_SOURCES}
)

# Ortak özellikler
set_target_properties(kivilcim-io PROPERTIES
        CXX_STANDARD 20
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-io PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-io PUBLIC
        kivilcim-core
        CUDA::cuda_driver
)
if(KIVILCIM_ARAYUZ)
    target_link_libraries(kivilcim-io PUBLIC glfw OpenGL::GL)
endif()

# RAW okuma (LibRaw, kök CMake'te KIVILCIM_RAW)
if(KIVILCIM_RAW)
    target_link_libraries(kivilcim-io PRIVATE kivilcim-libraw)
    target_compile_definitions(kivilcim-io PRIVATE KIVILCIM_RAW=1)
endif()

# Yazdırma (GDI), HEIC / AVIF (WIC)
if(WIN32)
    target_link_libraries(kivilcim-io PRIVATE gdi32 winspool windowscodecs ole32)
endif()

# WebP (libwebp, kök CMake)
target_link_libraries(kivilcim-io PRIVATE webp webpdemux libwebpmux)
target_include_directories(kivilcim-io PRIVATE "${libwebp_SOURCE_DIR}/src")

# stb_image*.h (third_party/stb, public domain)
target_include_directories(kivilcim-io PUBLIC "${CMAKE_SOURCE_DIR}/third_party/stb")

# =========================================================================
# FFMPEG & NVDEC BAĞLANTISI (yalnızca KIVILCIM_VIDEO açıkken)
# =========================================================================
if(NOT KIVILCIM_VIDEO)
    return()
endif()

target_compile_definitions(kivilcim-io PUBLIC KIVILCIM_VIDEO=1)

if(WIN32)
    # WINDOWS (RTX 4070) İÇİN AYARLAR
    target_include_directories(kivilcim-io PUBLIC
            "${FFMPEG_DIR}/include"
    )

    find_library(AVCODEC_LIBRARY NAMES avcodec PATHS "${FFMPEG_DIR}/lib" REQUIRED NO_DEFAULT_PATH)
    find_library(AVFORMAT_LIBRARY NAMES avformat PATHS "${FFMPEG_DIR}/lib" REQUIRED NO_DEFAULT_PATH)
    find_library(AVUTIL_LIBRARY NAMES avutil PATHS "${FFMPEG_DIR}/lib" REQUIRED NO_DEFAULT_PATH)

    find_library(NVCUVID_LIBRARY NAMES nvcuvid
            PATHS
            "${CMAKE_SOURCE_DIR}/lib"
            "${CMAKE_SOURCE_DIR}/lib/x64"
            "${CUDAToolkit_LIBRARY_DIR}"
            REQUIRED
    )

    target_link_libraries(kivilcim-io PUBLIC
            "${NVCUVID_LIBRARY}"
            "${AVCODEC_LIBRARY}"
            "${AVFORMAT_LIBRARY}"
            "${AVUTIL_LIBRARY}"
    )
else()
    # LINUX / JETSON ORİN İÇİN AYARLAR
    # Ana CMake'teki pkg_check_modules ile bulunan FFMPEG değişkenlerini kullanıyoruz
    target_include_directories(kivilcim-io PUBLIC
            ${FFMPEG_INCLUDE_DIRS}
    )

    target_link_libraries(kivilcim-io PUBLIC
            nvcuvid
            ${FFMPEG_LIBRARIES}
    )
endif()