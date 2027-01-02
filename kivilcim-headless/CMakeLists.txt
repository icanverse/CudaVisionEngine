cmake_minimum_required(VERSION 3.28)

project(kivilcim-headless LANGUAGES CXX CUDA)

# =========================================================================
# kivilcim-headless
#   Arayüzsüz motor: Kıvılcım betiklerini (.kvlcm-betik) çalıştırır.
#   - kivilcim-headless (kütüphane): CUDA görüntü arka ucu (EngineFactory) ve
#     betik çalıştırıcı; arayüz de betik çalıştırmak için kullanabilir.
#   - KivilcimHeadless (çalıştırılabilir): komut satırı.
#   Bağımlılık yönü: core, utility, vision, depth, lighting, io, script <- headless
# =========================================================================

find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE HEADLESS_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Headless/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Headless/*.cu"
)

add_library(kivilcim-headless STATIC
        ${HEADLESS_SOURCES}
)

set_target_properties(kivilcim-headless PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-headless
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-headless
        PUBLIC
        kivilcim-script
        kivilcim-core
        kivilcim-utility
        kivilcim-vision
        kivilcim-depth
        kivilcim-lighting
        kivilcim-io
        kivilcim-render
        CUDA::cudart
)

add_executable(KivilcimHeadless
        "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
)

set_target_properties(KivilcimHeadless PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
)

target_link_libraries(KivilcimHeadless
        PRIVATE
        kivilcim-headless
        kivilcim-assistant
        kivilcim-nodegraph
)

if(WIN32)
    # CommandLineToArgvW (UTF-8 argümanlar)
    target_link_libraries(KivilcimHeadless PRIVATE shell32)
endif()

# Metin katmanı fontları, programla gelen eklentiler -> exe/resources
kivilcim_copy_resources(KivilcimHeadless)
# Çekirdek eklentileri NVRTC ile derlenir: DLL'ler exe'nin yanına
knode_copy_runtime(KivilcimHeadless)
