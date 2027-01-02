set(IMGUI_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ImGUI"
)

set(IMGUI_BACKENDS_DIR
        "${IMGUI_DIR}/backends"
)

set(IMGUI_SOURCES
        "${IMGUI_DIR}/imgui.cpp"
        "${IMGUI_DIR}/imgui_demo.cpp"
        "${IMGUI_DIR}/imgui_draw.cpp"
        "${IMGUI_DIR}/imgui_tables.cpp"
        "${IMGUI_DIR}/imgui_widgets.cpp"

        "${IMGUI_BACKENDS_DIR}/imgui_impl_glfw.cpp"
        "${IMGUI_BACKENDS_DIR}/imgui_impl_opengl3.cpp"

        # ImGuiColorTextEdit (BalazsJako, MIT; ImGui 1.92 uyumlu sürüm + Kıvılcım eki: imleç konumu)
        "${IMGUI_DIR}/extras/TextEditor.cpp"

        # imgui-node-editor (thedmd, MIT; develop dalı, ImGui 1.92 uyumlu) — Materyal grafiği tuvali
        "${IMGUI_DIR}/extras/node-editor/imgui_node_editor.cpp"
        "${IMGUI_DIR}/extras/node-editor/imgui_node_editor_api.cpp"
        "${IMGUI_DIR}/extras/node-editor/imgui_canvas.cpp"
        "${IMGUI_DIR}/extras/node-editor/crude_json.cpp"

        include/Data/LayerData.h
        include/Data/WorkspaceStateData.h
        include/Data/ToolData.h
        include/Data/MaskData.h
        include/Data/EditorData.h
        include/Data/ViewportData.h
        include/Data/HistoryData.h
        include/Data/ResourceData.h
        include/Data/PreferenceData.h

        src/ToolRegistry.cpp
        include/Data/ToolRegistry.h

        src/PreferencesPanel.cpp
        include/PreferencesPanel.h

        src/Layers/QuickInspectorToolbox.cpp
        include/Layers/QuickInspectorToolbox.h
)

file(GLOB_RECURSE UI_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

add_executable(CudaVisionEngine
        "${CMAKE_SOURCE_DIR}/main.cpp"
        "${CMAKE_SOURCE_DIR}/main.h"

        ${UI_SOURCES}
        ${IMGUI_SOURCES}
)

target_include_directories(CudaVisionEngine PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${IMGUI_DIR}"
        "${IMGUI_BACKENDS_DIR}"
        "${IMGUI_DIR}/extras"
        "${CMAKE_SOURCE_DIR}/third_party/miniaudio"   # sunum sesleri (kamu malı ya da MIT-0)
)

target_link_libraries(CudaVisionEngine PRIVATE
        kivilcim-core
        kivilcim-utility
        kivilcim-depth
        kivilcim-lighting
        kivilcim-nodegraph
        kivilcim-io
        kivilcim-script
        kivilcim-assistant
        kivilcim-headless
        kivilcim-graphics
        kivilcim-vision
        kivilcim-render
        kivilcim-inference
        glfw
        OpenGL::GL
)
if (WIN32)
    target_link_libraries(CudaVisionEngine PRIVATE dwmapi)   # çentik penceresinin saydamlığı
    enable_language(RC)
    configure_file(sirca.rc.in "${CMAKE_CURRENT_BINARY_DIR}/sirca.rc" @ONLY)
    target_sources(CudaVisionEngine PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/sirca.rc")   # program simgesi ve sürüm bilgisi
endif ()

# NVRTC DLL'leri (Materyal grafiği) programın yanına
knode_copy_runtime(CudaVisionEngine)
# ONNX Runtime ve DirectML (arka plan silme)
kinfer_copy_runtime(CudaVisionEngine)

# Fontlar, ikon atlası, imleç, logo, sahneler -> exe/resources
kivilcim_copy_resources(CudaVisionEngine)
