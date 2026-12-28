cmake_minimum_required(VERSION 3.28)

project(kivilcim-core LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_library(kivilcim-core STATIC
    src/Cuda/CudaError.cpp
        include/Cuda/HardwareInfoData.h
        include/Cuda/HardwareDetector.h
        src/Cuda/HardwareDetector.cpp
        include/Cuda/HardwareDetector.h
        include/Cuda/GpuCheck.h
        src/Cuda/GpuCheck.cpp
        include/Cuda/GpuMemory.h
        src/Cuda/GpuMemory.cpp
        src/Cuda/GpuProbe.cu
        include/Platform/FatalDialog.h
        src/Platform/FatalDialog.cpp
        include/Platform/Locale.h
        src/Platform/Locale.cpp
        include/Platform/AppLog.h
        src/Platform/AppLog.cpp
        include/Platform/Resources.h
        src/Platform/Resources.cpp
        include/Platform/DisplayProfile.h
        src/Platform/DisplayProfile.cpp
        include/Platform/DisplayScale.h
        src/Platform/DisplayScale.cpp
)

# Kullanıcıya gösterilen Türkçe metinler UTF-8 olarak derlenir (sistem kod sayfasından bağımsız).
if(MSVC)
    set_source_files_properties(src/Cuda/GpuCheck.cpp src/Platform/FatalDialog.cpp src/Platform/AppLog.cpp src/Platform/Locale.cpp
            PROPERTIES COMPILE_OPTIONS "/utf-8")
endif()

add_library(Kivilcim::Core ALIAS kivilcim-core)

target_compile_features(kivilcim-core PUBLIC cxx_std_20)

configure_file(AppVersion.h.in "${CMAKE_BINARY_DIR}/generated/Platform/AppVersion.h" @ONLY)

target_include_directories(kivilcim-core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/generated>"
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>"
)

target_link_libraries(kivilcim-core
    PUBLIC
        CUDA::cudart
)

# HardwareDetector'ın monitör bilgisi GLFW ister; başsız derlemede (KIVILCIM_ARAYUZ=OFF) GLFW yoktur.
if(WIN32)
    target_link_libraries(kivilcim-core PRIVATE gdi32 dbghelp)   # GetICMProfileW (DisplayProfile); çağrı yığını ve döküm (AppLog)
endif()

if(KIVILCIM_ARAYUZ)
    target_link_libraries(kivilcim-core PRIVATE glfw)
    target_compile_definitions(kivilcim-core PRIVATE KIVILCIM_GLFW=1)
endif()

set_target_properties(kivilcim-core PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
)
