cmake_minimum_required(VERSION 3.28)

project(kivilcim-test LANGUAGES CXX CUDA)

# =========================================================================
# BENCHMARK HEDEFI
# Motorun performans/kararlilik olcumleri icin bagimsiz calistirilabilir.
# Arayuz (kivilcim-ui) gerektirmez.
# =========================================================================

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
