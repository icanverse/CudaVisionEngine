cmake_minimum_required(VERSION 3.28)

project(kivilcim-lighting LANGUAGES CXX CUDA)

# =========================================================================
# kivilcim-lighting  (eklenti)
#   Sanal ışıklandırma: fiziksel katmanın derinliğinden yüzey normali,
#   dağınık + parlama aydınlatması ve derinlikten düşen gölgeler.
#   UI içermez; Sırça'daki ışık editörü ve ışık katmanı bu modülü kullanır.
#   Bağımlılık yönü: core <- lighting <- ui
# =========================================================================

file(GLOB_RECURSE LIGHTING_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

add_library(kivilcim-lighting STATIC
        ${LIGHTING_SOURCES}
)

set_target_properties(kivilcim-lighting PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-lighting
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-lighting
        PUBLIC
        kivilcim-core
        CUDA::cudart
)

if(MSVC)
    target_compile_options(kivilcim-lighting PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()
