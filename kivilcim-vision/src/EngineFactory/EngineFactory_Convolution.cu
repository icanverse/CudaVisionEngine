#include "OperationWrapper.cuh"
#include "EngineFactory/EngineFactory.cuh"

EngineFactory& EngineFactory::applyBoxBlur() {
    OperationWrapper::applyBoxBlur(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data); // Sıfır maliyetle kopyalama!
    return *this;
}

EngineFactory& EngineFactory::applySharpen() {
    OperationWrapper::applySharpen(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory& EngineFactory::applyEdgeDetection() {
    OperationWrapper::applyEdgeDetection(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory& EngineFactory::applyGaussianBlur5x5() {
    OperationWrapper::applyGaussianBlur5x5(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory& EngineFactory::applySobelX() {
    OperationWrapper::applySobelX(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory& EngineFactory::applySobelY() {
    OperationWrapper::applySobelY(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory& EngineFactory::applyEmboss() {
    OperationWrapper::applyEmboss(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory &EngineFactory::applyGaussianBlurVChannel() {
    OperationWrapper::applyGaussianBlurVChannel(d_data, d_temp_data, width, height, channels);
    std::swap(d_data, d_temp_data);
    return *this;
}

// smoothing2D paylasimli bellegi (16 + 2r)^2 float kullanir; 48 KB sinirinin altinda kalmak icin yaricap kisitlanir.
constexpr int MAX_BOX_BLUR_RADIUS = 40;

EngineFactory& EngineFactory::applyBoxBlur(int radius) {
    if (radius <= 0) return *this;
    if (radius > MAX_BOX_BLUR_RADIUS) radius = MAX_BOX_BLUR_RADIUS;

    OperationWrapper::smoothing2D(d_data, d_temp_data, width, height, channels, radius * 2 + 1);
    std::swap(d_data, d_temp_data);
    return *this;
}

EngineFactory& EngineFactory::applySharpen(float amount) {
    if (amount <= 0.0f) return *this;

    // amount = 1 mevcut applySharpen() cekirdegiyle aynidir.
    const float kernel[9] = {
        0.0f,    -amount,               0.0f,
       -amount,   1.0f + 4.0f * amount, -amount,
        0.0f,    -amount,               0.0f
    };
    OperationWrapper::applyConvolution(d_data, d_temp_data, width, height, channels, 3, kernel);
    std::swap(d_data, d_temp_data);
    return *this;
}
