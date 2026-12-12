#include "EngineFactory/EngineFactory.cuh"
#include "OperationWrapper.cuh"

EngineFactory& EngineFactory::applyTemperature(float temperature) {
    OperationWrapper::temperatureAdjustment(d_data, width, height, channels, temperature);
    return *this;
}

EngineFactory& EngineFactory::applyShadowsHighlights(float shadowAmount, float highlightAmount) {
    OperationWrapper::shadowsHighlightsAdjustment(d_data, width, height, channels, shadowAmount, highlightAmount);
    return *this;
}

EngineFactory& EngineFactory::applyGamma(float gamma) {
    OperationWrapper::gammaCorrectionAdjustment(d_data, width, height, channels, gamma);
    return *this;
}

// --- HSV verisinde calisanlar (rgbToHsv sonrasi) ---

EngineFactory& EngineFactory::applyBrightness(float value) {
    OperationWrapper::brightnessAdjustment(d_data, width, height, channels, value);
    return *this;
}

EngineFactory& EngineFactory::applyContrast(float factor, float midpoint) {
    OperationWrapper::contrastAdjustment(d_data, width, height, channels, factor, midpoint);
    return *this;
}

EngineFactory& EngineFactory::applySaturation(float factor) {
    OperationWrapper::saturationAdjustment(d_data, width, height, channels, factor);
    return *this;
}

EngineFactory& EngineFactory::applyHueShift(float degrees) {
    OperationWrapper::hueShiftAdjustment(d_data, width, height, channels, degrees);
    return *this;
}

EngineFactory& EngineFactory::applyLightness(float lightness) {
    OperationWrapper::lightnessAdjustment(d_data, width, height, channels, lightness);
    return *this;
}

// --- RGB verisinde calisanlar ---

EngineFactory& EngineFactory::applyTint(float tint) {
    OperationWrapper::tintAdjustment(d_data, width, height, channels, tint);
    return *this;
}

EngineFactory& EngineFactory::applyExposure(float ev) {
    OperationWrapper::exposureAdjustment(d_data, width, height, channels, ev);
    return *this;
}

EngineFactory& EngineFactory::applyBrightnessRgb(float value) {
    OperationWrapper::brightnessAdjustmentRgb(d_data, width, height, channels, value);
    return *this;
}

EngineFactory& EngineFactory::applyContrastRgb(float factor, float midpoint) {
    OperationWrapper::contrastAdjustmentRgb(d_data, width, height, channels, factor, midpoint);
    return *this;
}

EngineFactory& EngineFactory::applyShadowsHighlightsRgb(float shadowAmount, float highlightAmount) {
    OperationWrapper::shadowsHighlightsAdjustmentRgb(d_data, width, height, channels, shadowAmount, highlightAmount);
    return *this;
}

EngineFactory& EngineFactory::applyGammaRgb(float gamma) {
    OperationWrapper::gammaCorrectionAdjustmentRgb(d_data, width, height, channels, gamma);
    return *this;
}
