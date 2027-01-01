cmake_minimum_required(VERSION 3.28)

project(kivilcim-render LANGUAGES CXX CUDA)

# =========================================================================
# kivilcim-render  (belge işleme çekirdeği)
#   Ayar kayıt defteri: her ayar kimlikle kaydolur (ayar.parlaklik_kontrast vb.),
#   parametre tanımlarını ve uygulama fonksiyonunu taşır. Arayüz (AdjustmentPipeline)
#   ve başsız motor (CudaImageBackend) aynı kayıtları çağırır; ayarın anlamı tek yerde.
#   Yerleşik ayarlar gömülü bir manifestle (kivilcim.yerlesik) Kplugin üzerinden kaydolur;
#   eklentilerin AYAR katkıları aynı kayıt defterine gelir. Çekirdek eklentileri (KADEME
#   cekirdek) NVRTC ile derlenip sürücü API'siyle çalıştırılır (KernelProgram).
#   UI içermez. Bağımlılık yönü: core, vision, plugin <- render <- headless, ui
# =========================================================================

file(GLOB_RECURSE RENDER_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

add_library(kivilcim-render STATIC
        ${RENDER_SOURCES}
)

set_target_properties(kivilcim-render PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-render
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-render
        PUBLIC
        kivilcim-core
        kivilcim-depth
        kivilcim-plugin
        PRIVATE
        kivilcim-vision
        CUDA::cudart
        CUDA::cuda_driver
        CUDA::nvrtc
)

if(MSVC)
    target_compile_options(kivilcim-render PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()
