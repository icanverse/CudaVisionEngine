cmake_minimum_required(VERSION 3.28)

project(kivilcim-assistant LANGUAGES CXX)

# =========================================================================
# kivilcim-assistant  (Kassist, arayüzdeki "kuş")
#   Kullanıcının yazdığı isteği programın özelliklerine çevirir: özellik kataloğu
#   (resources/kus), küçük yerel dil modeli (metin → vektör → özellik) ve yön / miktar
#   kuralları. Metin üretmez, ağa çıkmaz, görüntüye dokunmaz; bulunanı çağıran uygular.
#   Dış kütüphane yok. WishPlanner ayar değerlerini kivilcim-render ölçümünden alır.
#   Bağımlılık yönü: core, plugin, render <- assistant <- headless, ui
# =========================================================================

file(GLOB_RECURSE ASSISTANT_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

add_library(kivilcim-assistant STATIC
        ${ASSISTANT_SOURCES}
)

set_target_properties(kivilcim-assistant PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-assistant
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-assistant
        PUBLIC
        kivilcim-core
        kivilcim-plugin
        kivilcim-render
)

if(MSVC)
    target_compile_options(kivilcim-assistant PRIVATE /utf-8)
endif()
