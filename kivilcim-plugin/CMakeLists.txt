cmake_minimum_required(VERSION 3.28)

project(kivilcim-plugin LANGUAGES CXX)

# =========================================================================
# kivilcim-plugin  (Kplugin, kullanıcıya görünen adı "Eklentiler")
#   Eklenti paketlerini bulur, manifestlerini (.kvlcm-eklenti) okur, motor API sürümünü,
#   arka ucu ve paket özetini denetler, katkıları kayıt defterlerine işler. Katkıların
#   anlamını bilmez: her genişletme noktası (AYAR, ICERIK, ...) bir işleyiciyle kaydolur
#   (ör. Krender AYAR'ı ayar kayıt defterine bağlar). Hata veren eklenti uygulamayı
#   çökertmez; "hatalı" işaretlenip devre dışı kalır. Kullanıcı eklentilerini kurar / kaldırır
#   (PluginInstaller: klasör ya da zip) ve aç/kapat tercihini saklar.
#   Arayüz ve CUDA içermez. Bağımlılık yönü: core <- plugin <- render, headless, ui
# =========================================================================

file(GLOB_RECURSE PLUGIN_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

add_library(kivilcim-plugin STATIC
        ${PLUGIN_SOURCES}
)

set_target_properties(kivilcim-plugin PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-plugin
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

find_package(Threads REQUIRED)

# Betik kademesi (ScriptHost) eklenti betiklerini kivilcim-script yorumlayıcısıyla çalıştırır.
target_link_libraries(kivilcim-plugin
        PUBLIC
        kivilcim-core
        kivilcim-script
        Threads::Threads
)

if(MSVC)
    target_compile_options(kivilcim-plugin PRIVATE /utf-8)
endif()

# Kaldırılan eklenti Geri Dönüşüm Kutusu'na taşınır (SHFileOperationW).
if(WIN32)
    target_link_libraries(kivilcim-plugin PRIVATE shell32)
    # Keşfet sekmesi: katalog ve paket indirme (Download.cpp).
    target_link_libraries(kivilcim-plugin PRIVATE winhttp)
endif()
