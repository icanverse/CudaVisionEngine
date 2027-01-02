cmake_minimum_required(VERSION 3.28)

project(kivilcim-inference LANGUAGES CXX)

# =========================================================================
# kivilcim-inference  (Kinfer)
#   Yapay zekâ modellerini (ONNX) yerelde çalıştırır: konu maskesi, kenar inceltme ve derinlik.
#   Çalıştırıcı ONNX Runtime + DirectML'dir, böylece ekran kartı markasına bağlı değildir. DLL'ler programla
#   gelir ve ilk kullanımda yüklenir; modeller gelmez, kullanıcı onaylayınca iner (ModelStore).
#   Arayüz ve CUDA içermez. Bağımlılık yönü: core <- plugin (indirme, özet) <- inference <- ui
# =========================================================================

file(GLOB_RECURSE INFERENCE_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

add_library(kivilcim-inference STATIC
        ${INFERENCE_SOURCES}
)

set_target_properties(kivilcim-inference PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
)

target_include_directories(kivilcim-inference
        PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(kivilcim-inference
        PUBLIC
        kivilcim-core
        kivilcim-plugin
)

if(MSVC)
    target_compile_options(kivilcim-inference PRIVATE /utf-8)
endif()

if(KIVILCIM_YAPAY_ZEKA)
    target_compile_definitions(kivilcim-inference PRIVATE KIVILCIM_YAPAY_ZEKA)
    target_include_directories(kivilcim-inference PRIVATE
            "${onnxruntime_SOURCE_DIR}/build/native/include"
            "${directml_SOURCE_DIR}/include"
    )
    target_link_libraries(kivilcim-inference PRIVATE dxgi)
endif()

# Çalıştırıcı DLL'lerini hedefin yanına kopyalar.
function(kinfer_copy_runtime target)
    if(NOT KIVILCIM_YAPAY_ZEKA)
        return()
    endif()
    add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${onnxruntime_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.dll"
            "${directml_SOURCE_DIR}/bin/x64-win/DirectML.dll"
            "$<TARGET_FILE_DIR:${target}>"
            COMMENT "ONNX Runtime ve DirectML kopyalanıyor"
    )
endfunction()
