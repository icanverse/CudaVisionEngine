cmake_minimum_required(VERSION 3.28)

project(kivilcim-depth LANGUAGES CXX CUDA)

# =========================================================================
# kivilcim-depth  (eklenti)
#   Fiziksel derinlik katmanı motoru: tek görüntüden derinlik tahmini,
#   derinlikten izohips çıkarma ve izohips/alanlardan derinlik üretme.
#   UI içermez; Sırça'daki editör bu modülü kullanır.
# =========================================================================

# =========================================================================
# SOURCE DOSYALARI
# =========================================================================

file(GLOB_RECURSE DEPTH_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

# =========================================================================
# TARGET
# =========================================================================

add_library(kivilcim-depth STATIC
        ${DEPTH_SOURCES}
)

# =========================================================================
# TARGET PROPERTIES
# =========================================================================

set_target_properties(kivilcim-depth PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

# =========================================================================
# INCLUDE
# =========================================================================

target_include_directories(kivilcim-depth
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# =========================================================================
# DEPENDENCIES
# =========================================================================

target_link_libraries(kivilcim-depth
        PUBLIC
        kivilcim-core
        kivilcim-utility
        kivilcim-vision
        CUDA::cudart
)
