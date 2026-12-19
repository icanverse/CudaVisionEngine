cmake_minimum_required(VERSION 3.28)

project(kivilcim-script LANGUAGES CXX)

# =========================================================================
# kivilcim-script
#   Kıvılcım betik dili: sözcük ayırıcı, ayrıştırıcı, denetleyici, öneri ve
#   yorumlayıcı. Saf C++ (GPU yok); görüntü işlemleri soyut ImageBackend
#   üzerinden yürür. Editör (kivilcim-ui) renklendirme / hata / öneri için,
#   başsız motor (kivilcim-headless) çalıştırmak için kullanır.
#   Bağımlılık yönü: script <- ui / headless
# =========================================================================

file(GLOB_RECURSE SCRIPT_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

add_library(kivilcim-script STATIC
        ${SCRIPT_SOURCES}
)

set_target_properties(kivilcim-script PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-script
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
