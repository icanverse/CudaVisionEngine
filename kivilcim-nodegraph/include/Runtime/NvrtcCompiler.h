#ifndef KIVILCIM_NODEGRAPH_RUNTIME_NVRTCCOMPILER_H
#define KIVILCIM_NODEGRAPH_RUNTIME_NVRTCCOMPILER_H

#include <string>
#include <vector>

namespace Knode {

    struct CompileResult {
        bool success = false;
        bool isPtx = false;              // true: PTX (sürücü yükleyince derler), false: CUBIN
        std::vector<char> binary;
        std::string log;                 // NVRTC çıktısı (hata / uyarı)
        double milliseconds = 0.0;
    };

    // Üretilmiş materyal kaynağını NVRTC ile derler. Kütüphane ve çekirdek
    // başlıkları gömülü kaynaklardan verilir. Önce cihazın mimarisine CUBIN
    // denenir; NVRTC o mimariyi tanımıyorsa (daha yeni GPU) PTX'e düşülür.
    // İş parçacığı güvenlidir (CUDA bağlamı gerekmez).
    class NvrtcCompiler {
    public:
        [[nodiscard]] static CompileResult compile(const std::string& source, int computeMajor, int computeMinor);
    };

} // namespace Knode

#endif // KIVILCIM_NODEGRAPH_RUNTIME_NVRTCCOMPILER_H
