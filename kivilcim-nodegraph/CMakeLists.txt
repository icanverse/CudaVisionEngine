cmake_minimum_required(VERSION 3.28)

project(kivilcim-nodegraph LANGUAGES CXX)

# =========================================================================
# kivilcim-nodegraph
#   Düğüm grafiği (Knode): shader düğümlerini birbirine bağlayarak materyal
#   üretir. Grafik modeli, düğüm kataloğu, CUDA kod üretici ve .kvlcm-materyal
#   dosyası saf C++'tır; üretilen kaynak çalışırken NVRTC ile derlenir
#   (statik bağlı: ayrıca DLL gerekmez) ve sürücü API'siyle yüklenir.
#   Bağlamlar: editör önizlemesi, görsel katmanı, 3D yüzey (G-tamponu).
#   Bağımlılık yönü: core <- nodegraph <- ui / graphics
# =========================================================================

find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE NODEGRAPH_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

# Cihaz kütüphanesi programa gömülür; .cuh değişince yeniden gömülür.
set(KNODE_LIBRARY_CUH "${CMAKE_CURRENT_SOURCE_DIR}/kernels/KnodeLibrary.cuh")
set(KNODE_KERNELS_CUH "${CMAKE_CURRENT_SOURCE_DIR}/kernels/KnodeKernels.cuh")
set(KNODE_EMBEDDED_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/KnodeEmbeddedSources.cpp")

add_custom_command(
        OUTPUT "${KNODE_EMBEDDED_CPP}"
        COMMAND "${CMAKE_COMMAND}"
                -DLIBRARY=${KNODE_LIBRARY_CUH}
                -DKERNELS=${KNODE_KERNELS_CUH}
                -DOUTPUT=${KNODE_EMBEDDED_CPP}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSources.cmake"
        DEPENDS "${KNODE_LIBRARY_CUH}" "${KNODE_KERNELS_CUH}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSources.cmake"
        COMMENT "Knode cihaz kütüphanesi gömülüyor"
        VERBATIM
)

add_library(kivilcim-nodegraph STATIC
        ${NODEGRAPH_SOURCES}
        "${KNODE_EMBEDDED_CPP}"
)

set_target_properties(kivilcim-nodegraph PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-nodegraph
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        # Cihaz kütüphanesi nvcc ile derlenen kodda da kullanılabilir (ray tracer, testler).
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)

target_link_libraries(kivilcim-nodegraph
        PUBLIC
        kivilcim-core
        CUDA::cudart
        PRIVATE
        CUDA::cuda_driver
        CUDA::nvrtc
)

# NVRTC DLL'lerini (nvrtc64_*.dll, nvrtc-builtins64_*.dll) hedefin yanına kopyalar;
# program CUDA araç seti PATH'te olmayan makinede de açılır. CUDA 13'te DLL'ler
# bin/x64 altında, önceki sürümlerde bin altındadır.
function(knode_copy_runtime target)
    if(NOT WIN32)
        return()
    endif()
    file(GLOB KNODE_NVRTC_DLLS
            "${CUDAToolkit_BIN_DIR}/nvrtc64_*.dll"
            "${CUDAToolkit_BIN_DIR}/nvrtc-builtins64_*.dll"
            "${CUDAToolkit_BIN_DIR}/x64/nvrtc64_*.dll"
            "${CUDAToolkit_BIN_DIR}/x64/nvrtc-builtins64_*.dll"
    )
    if(NOT KNODE_NVRTC_DLLS)
        message(WARNING "kivilcim-nodegraph: NVRTC DLL'leri bulunamadı (${CUDAToolkit_BIN_DIR}); program CUDA bin klasörünü PATH'te arar.")
        return()
    endif()
    add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${KNODE_NVRTC_DLLS} "$<TARGET_FILE_DIR:${target}>"
            COMMENT "NVRTC DLL'leri kopyalanıyor"
            VERBATIM
    )
endfunction()
