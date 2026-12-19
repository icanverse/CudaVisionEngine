#ifndef KIVILCIM_NODEGRAPH_RUNTIME_EMBEDDEDSOURCES_H
#define KIVILCIM_NODEGRAPH_RUNTIME_EMBEDDEDSOURCES_H

namespace Knode {

    // kernels/ altındaki cihaz kaynakları; derleme sırasında programa gömülür
    // (cmake/EmbedSources.cmake). NVRTC bunları başlık olarak alır.
    struct EmbeddedSources {
        [[nodiscard]] static const char* library();   // KnodeLibrary.cuh
        [[nodiscard]] static const char* kernels();   // KnodeKernels.cuh
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_RUNTIME_EMBEDDEDSOURCES_H
