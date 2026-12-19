cmake_minimum_required(VERSION 3.28)

project(kivilcim-utility LANGUAGES CXX CUDA)

# =========================================================================
# kivilcim-utility
#   Alan yardimcilari: ROI tipleri, secimden maske uretimi, koordinat
#   donusumleri. Vision, UI ve ileride yapay zeka modulleri tarafindan
#   kullanilir. Bagimlilik yonu: core <- utility <- vision / ui / ai
# =========================================================================

file(GLOB_RECURSE UTILITY_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

add_library(kivilcim-utility STATIC
        ${UTILITY_SOURCES}
)

set_target_properties(kivilcim-utility PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-utility
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-utility
        PUBLIC
        kivilcim-core
)
