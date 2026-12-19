# kivilcim-graphics/CMakeLists.txt
project(kivilcim-graphics)

file(GLOB_RECURSE GRAPHICS_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

if(NOT GRAPHICS_SOURCES)
    set(GRAPHICS_SOURCES "dummy.cpp")
    file(WRITE "${CMAKE_CURRENT_SOURCE_DIR}/dummy.cpp" "// Geçici dosya\n")
endif()

add_library(kivilcim-graphics STATIC ${GRAPHICS_SOURCES})

# Derleme standartlarını C++20 ve CUDA 20 olarak sabitliyoruz
set_target_properties(kivilcim-graphics PROPERTIES
        CXX_STANDARD 20
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-graphics
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"

        PRIVATE
        "${CMAKE_SOURCE_DIR}/third_party/stb"
)

# OpenGL'e ve Çekirdeğe bağlı
target_link_libraries(kivilcim-graphics PUBLIC
        kivilcim-vision
        kivilcim-io
        OpenGL::GL
        glfw
)