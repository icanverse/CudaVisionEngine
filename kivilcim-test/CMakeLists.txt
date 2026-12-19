cmake_minimum_required(VERSION 3.28)

project(kivilcim-test LANGUAGES CXX CUDA)

# =========================================================================
# BENCHMARK HEDEFI
# Motorun performans/kararlilik olcumleri icin bagimsiz calistirilabilir.
# Arayuz (kivilcim-ui) gerektirmez. Video cozme kullandigi icin yalnizca
# KIVILCIM_VIDEO acikken olusur.
# =========================================================================

if(NOT KIVILCIM_VIDEO)
    return()
endif()

add_executable(kivilcim-benchmark
        src/Benchmark/VideoBenchmark.cpp
)

# =========================================================================
# TARGET PROPERTIES
# =========================================================================

set_target_properties(kivilcim-benchmark PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

# =========================================================================
# INCLUDE
# =========================================================================

target_include_directories(kivilcim-benchmark
        PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# =========================================================================
# DEPENDENCIES
# =========================================================================

target_link_libraries(kivilcim-benchmark
        PRIVATE
        kivilcim-vision
        kivilcim-io
        CUDA::cudart
)

# FFmpeg DLL'lerini exe'nin yanina kopyala (Windows'ta calismasi icin gerekir)
if(WIN32)
    file(GLOB KIVILCIM_FFMPEG_DLLS "${FFMPEG_DIR}/bin/*.dll")
    add_custom_command(TARGET kivilcim-benchmark POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${KIVILCIM_FFMPEG_DLLS} "$<TARGET_FILE_DIR:kivilcim-benchmark>"
            COMMENT "FFmpeg DLL'leri kopyalaniyor"
    )
endif()
