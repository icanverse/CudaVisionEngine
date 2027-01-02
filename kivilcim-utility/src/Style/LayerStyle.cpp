#include "Style/LayerStyle.h"

#include <bit>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace Kutil {

namespace {

void setColor(float (&color)[3], float r, float g, float b) {
    color[0] = r;
    color[1] = g;
    color[2] = b;
}

} // namespace

std::array<StyleEffect, STYLE_COUNT> LayerStyles::defaults() {
    std::array<StyleEffect, STYLE_COUNT> list;
    const auto at = [&](StyleKind kind) -> StyleEffect& { return list[static_cast<std::size_t>(kind)]; };
    StyleEffect& shadow = at(StyleKind::SHADOW);
    shadow.opacity = 0.6f;
    shadow.size = 24.0f;
    shadow.distance = 16.0f;
    StyleEffect& innerShadow = at(StyleKind::INNER_SHADOW);
    innerShadow.opacity = 0.6f;
    innerShadow.size = 16.0f;
    innerShadow.distance = 8.0f;
    StyleEffect& glow = at(StyleKind::GLOW);
    setColor(glow.color, 1.0f, 0.92f, 0.65f);
    glow.opacity = 0.8f;
    glow.size = 40.0f;
    StyleEffect& innerGlow = at(StyleKind::INNER_GLOW);
    setColor(innerGlow.color, 1.0f, 0.92f, 0.65f);
    innerGlow.opacity = 0.7f;
    innerGlow.size = 24.0f;
    StyleEffect& stroke = at(StyleKind::STROKE);
    setColor(stroke.color, 1.0f, 1.0f, 1.0f);
    stroke.size = 6.0f;
    setColor(at(StyleKind::COLOR).color, 0.9f, 0.15f, 0.15f);
    StyleEffect& bevel = at(StyleKind::BEVEL);
    setColor(bevel.color, 1.0f, 1.0f, 1.0f);
    bevel.opacity = 0.75f;
    bevel.size = 12.0f;
    bevel.amount = 0.6f;
    StyleEffect& neon = at(StyleKind::NEON);
    setColor(neon.color, 1.0f, 0.08f, 0.14f);
    neon.size = 120.0f;
    neon.distance = 8.0f;
    neon.amount = 0.8f;
    StyleEffect& rim = at(StyleKind::RIM);
    setColor(rim.color, 1.0f, 0.1f, 0.16f);
    setColor(rim.color2, 0.05f, 0.85f, 1.0f);
    rim.size = 60.0f;
    rim.angle = 30.0f;
    rim.amount = 0.25f;
    return list;
}

bool LayerStyles::active() const {
    if (fillOpacity < 1.0f) return true;
    for (const StyleEffect& effect : effects) {
        if (effect.enabled && effect.opacity > 0.0f) return true;
    }
    return false;
}

std::uint64_t LayerStyles::signature() const {
    if (!active()) return 0;
    std::uint64_t key = 1469598103934665603ull;
    const auto mix = [&](std::uint32_t value) { key = (key ^ value) * 1099511628211ull; };
    const auto number = [&](float value) { mix(std::bit_cast<std::uint32_t>(value)); };
    number(fillOpacity);
    for (const StyleEffect& effect : effects) {
        mix(effect.enabled ? 1u : 0u);
        if (!effect.enabled) continue;
        for (const float value : effect.color) number(value);
        for (const float value : effect.color2) number(value);
        for (const float value : {effect.opacity, effect.size, effect.distance, effect.angle, effect.amount}) number(value);
        mix(static_cast<std::uint32_t>(effect.mode));
    }
    return key | 1ull;
}

std::string LayerStyles::encode(StyleKind kind, const StyleEffect& effect) {
    std::ostringstream line;
    line << std::setprecision(9) << static_cast<int>(kind) << " " << effect.enabled;
    for (const float value : effect.color) line << " " << value;
    for (const float value : effect.color2) line << " " << value;
    line << " " << effect.opacity << " " << effect.size << " " << effect.distance << " " << effect.angle << " " << effect.amount
         << " " << effect.mode;
    return line.str();
}

bool LayerStyles::decode(const std::string& line, LayerStyles& styles) {
    std::istringstream values(line);
    int kind = -1, enabled = 0;
    values >> kind >> enabled;
    if (!values || kind < 0 || kind >= STYLE_COUNT) return false;
    StyleEffect effect;
    for (float& value : effect.color) values >> value;
    for (float& value : effect.color2) values >> value;
    values >> effect.opacity >> effect.size >> effect.distance >> effect.angle >> effect.amount >> effect.mode;
    if (!values) return false;
    for (const float value : {effect.opacity, effect.size, effect.distance, effect.angle, effect.amount}) {
        if (!std::isfinite(value)) return false;
    }
    effect.enabled = enabled != 0;
    styles.effects[static_cast<std::size_t>(kind)] = effect;
    return true;
}

} // namespace Kutil
