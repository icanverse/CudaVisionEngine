#include "Runtime/NvrtcCompiler.h"

#include "Codegen/MaterialCodegen.h"
#include "Runtime/EmbeddedSources.h"

#include <nvrtc.h>

#include <algorithm>
#include <chrono>

namespace Knode {

namespace {

bool run(const std::string& source, const std::string& architecture, bool cubin, CompileResult& result) {
    const char* headers[] = {EmbeddedSources::library(), EmbeddedSources::kernels()};
    const char* names[] = {MaterialCodegen::LIBRARY_HEADER, MaterialCodegen::KERNELS_HEADER};

    nvrtcProgram program = nullptr;
    if (nvrtcCreateProgram(&program, source.c_str(), "materyal.cu", 2, headers, names) != NVRTC_SUCCESS) {
        result.log = "NVRTC programı oluşturulamadı.";
        return false;
    }
    const std::string archOption = "--gpu-architecture=" + architecture;
    const char* options[] = {"--std=c++17", "--use_fast_math", archOption.c_str()};
    const nvrtcResult status = nvrtcCompileProgram(program, 3, options);

    std::size_t logSize = 0;
    nvrtcGetProgramLogSize(program, &logSize);
    result.log.assign(logSize, '\0');
    if (logSize > 0) nvrtcGetProgramLog(program, result.log.data());
    while (!result.log.empty() && (result.log.back() == '\0' || result.log.back() == '\n')) result.log.pop_back();

    bool ok = status == NVRTC_SUCCESS;
    if (ok) {
        std::size_t size = 0;
        ok = (cubin ? nvrtcGetCUBINSize(program, &size) : nvrtcGetPTXSize(program, &size)) == NVRTC_SUCCESS;
        result.binary.resize(size);
        if (ok) ok = (cubin ? nvrtcGetCUBIN(program, result.binary.data()) : nvrtcGetPTX(program, result.binary.data())) == NVRTC_SUCCESS;
        result.isPtx = !cubin;
    } else if (result.log.empty()) {
        result.log = nvrtcGetErrorString(status);
    }
    nvrtcDestroyProgram(&program);
    return ok;
}

} // namespace

CompileResult NvrtcCompiler::compile(const std::string& source, int computeMajor, int computeMinor) {
    CompileResult result;
    const auto start = std::chrono::steady_clock::now();
    const std::string version = std::to_string(computeMajor) + std::to_string(computeMinor);

    // NVRTC'nin desteklediği mimariler: cihazınki listede yoksa PTX (en yeni desteklenen).
    int count = 0;
    nvrtcGetNumSupportedArchs(&count);
    std::vector<int> architectures(static_cast<std::size_t>(count));
    if (count > 0) nvrtcGetSupportedArchs(architectures.data());
    const int wanted = computeMajor * 10 + computeMinor;
    bool supported = false;
    int newest = 0;
    for (const int architecture : architectures) {
        supported = supported || architecture == wanted;
        if (architecture <= wanted) newest = std::max(newest, architecture);
    }

    if (supported) {
        result.success = run(source, "sm_" + version, true, result);
    } else if (newest > 0) {
        result.success = run(source, "compute_" + std::to_string(newest), false, result);
    } else {
        result.log = "Bu GPU'nun mimarisi (sm_" + version + ") NVRTC tarafından desteklenmiyor.";
    }
    result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace Knode
