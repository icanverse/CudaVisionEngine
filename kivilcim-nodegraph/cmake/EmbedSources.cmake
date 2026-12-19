# =========================================================================
# Cihaz kaynaklarını (kernels/*.cuh) C++ dizilerine gömer.
#   cmake -DLIBRARY=... -DKERNELS=... -DOUTPUT=... -P EmbedSources.cmake
# MSVC'nin dize sabiti sınırına takılmamak için bayt dizisi olarak yazılır.
# =========================================================================

function(knode_embed_array input name out_var)
    file(READ "${input}" content HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${content}")
    string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],)(0x[0-9a-f][0-9a-f],))" "\\1\n    " bytes "${bytes}")
    set(${out_var} "const unsigned char ${name}[] = {\n    ${bytes}0x00\n};\n" PARENT_SCOPE)
endfunction()

knode_embed_array("${LIBRARY}" "LIBRARY_SOURCE" library_array)
knode_embed_array("${KERNELS}" "KERNELS_SOURCE" kernels_array)

file(WRITE "${OUTPUT}.tmp"
"// Üretildi: cmake/EmbedSources.cmake (elle düzenlemeyin)
#include \"Runtime/EmbeddedSources.h\"

namespace Knode {
namespace {
${library_array}
${kernels_array}
} // namespace

const char* EmbeddedSources::library() { return reinterpret_cast<const char*>(LIBRARY_SOURCE); }
const char* EmbeddedSources::kernels() { return reinterpret_cast<const char*>(KERNELS_SOURCE); }

} // namespace Knode
")
# İçerik değişmediyse dosyaya dokunulmaz (gereksiz yeniden derleme olmaz).
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUTPUT}.tmp")
