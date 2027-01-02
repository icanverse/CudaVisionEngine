#include "PsdDescriptor.h"

#include <bit>
#include <stdexcept>

namespace Kio::Psd {

namespace {

constexpr int MAX_DEPTH = 32;

void appendUtf8(std::string& text, std::uint32_t code) {
    if (code < 0x80) {
        text += static_cast<char>(code);
    } else if (code < 0x800) {
        text += static_cast<char>(0xC0 | (code >> 6));
        text += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        text += static_cast<char>(0xE0 | (code >> 12));
        text += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        text += static_cast<char>(0x80 | (code & 0x3F));
    } else {
        text += static_cast<char>(0xF0 | (code >> 18));
        text += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
        text += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        text += static_cast<char>(0x80 | (code & 0x3F));
    }
}

// Tanımlayıcı kimliği: uzunluk 0 ise dört harf, değilse o kadar harf.
std::string identifier(Stream& stream) {
    const std::uint32_t length = stream.u32();
    const unsigned char* text = stream.take(length == 0 ? 4 : length);
    return std::string(reinterpret_cast<const char*>(text), length == 0 ? 4 : length);
}

Value readValue(Stream& stream, const std::string& type, int depth);

Value readReference(Stream& stream) {
    Value value;
    for (std::uint32_t count = stream.u32(); count > 0; --count) {
        const std::string form = stream.key();
        if (form == "prop") { stream.unicode(); identifier(stream); identifier(stream); }
        else if (form == "Clss") { stream.unicode(); identifier(stream); }
        else if (form == "Enmr") { stream.unicode(); identifier(stream); identifier(stream); identifier(stream); }
        else if (form == "rele") { stream.unicode(); identifier(stream); stream.u32(); }
        else if (form == "Idnt" || form == "indx") stream.u32();
        else if (form == "name") { stream.unicode(); identifier(stream); stream.unicode(); }
        else throw std::runtime_error("bilinmeyen başvuru türü");
    }
    return value;
}

Value readValue(Stream& stream, const std::string& type, int depth) {
    if (depth > MAX_DEPTH) throw std::runtime_error("tanımlayıcı çok derin");
    Value value;
    if (type == "Objc" || type == "GlbO") {
        value = readDescriptor(stream, depth + 1);
    } else if (type == "VlLs") {
        for (std::uint32_t count = stream.u32(); count > 0; --count) {
            const std::string itemType = stream.key();
            value.items.emplace_back(std::string(), readValue(stream, itemType, depth + 1));
        }
    } else if (type == "doub") {
        value.number = stream.f64();
    } else if (type == "UntF") {
        value.text = stream.key();
        value.number = stream.f64();
    } else if (type == "UnFl") {
        value.text = stream.key();
        for (std::uint32_t count = stream.u32(); count > 0; --count) {
            Value item;
            item.type = "doub";
            item.number = stream.f64();
            value.items.emplace_back(std::string(), item);
        }
    } else if (type == "TEXT") {
        value.text = stream.unicode();
    } else if (type == "enum") {
        identifier(stream);
        value.text = identifier(stream);
    } else if (type == "long") {
        value.number = stream.i32();
    } else if (type == "comp") {
        value.number = static_cast<double>(static_cast<std::int64_t>(stream.u64()));
    } else if (type == "bool") {
        value.number = stream.u8();
    } else if (type == "type" || type == "GlbC") {
        stream.unicode();
        value.text = identifier(stream);
    } else if (type == "alis" || type == "tdta" || type == "Pth ") {
        stream.skip(stream.u32());
    } else if (type == "obj ") {
        value = readReference(stream);
    } else if (type == "ObAr") {
        stream.u32();
        value = readDescriptor(stream, depth + 1);
    } else {
        throw std::runtime_error("bilinmeyen tanımlayıcı türü");
    }
    value.type = type;
    return value;
}

} // namespace

void Stream::seek(std::size_t position) {
    if (position > size) throw std::runtime_error("dosya eksik");
    at = position;
}

const unsigned char* Stream::take(std::uint64_t count) {
    if (count > size - at) throw std::runtime_error("dosya eksik");
    const unsigned char* start = data + at;
    at += static_cast<std::size_t>(count);
    return start;
}

Stream Stream::part(std::uint64_t count) {
    const unsigned char* start = take(count);
    return Stream(start, static_cast<std::size_t>(count));
}

std::uint8_t Stream::u8() { return *take(1); }

std::uint16_t Stream::u16() {
    const unsigned char* p = take(2);
    return static_cast<std::uint16_t>((p[0] << 8) | p[1]);
}

std::uint32_t Stream::u32() {
    const unsigned char* p = take(4);
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) | (static_cast<std::uint32_t>(p[2]) << 8) | p[3];
}

std::uint64_t Stream::u64() {
    const std::uint64_t high = u32();
    return (high << 32) | u32();
}

double Stream::f64() { return std::bit_cast<double>(u64()); }

std::string Stream::key() { return std::string(reinterpret_cast<const char*>(take(4)), 4); }

std::string Stream::pascal(std::size_t alignment) {
    const std::size_t length = u8();
    std::string text(reinterpret_cast<const char*>(take(length)), length);
    const std::size_t total = length + 1;
    if (alignment > 1 && total % alignment != 0) skip(alignment - total % alignment);
    return text;
}

std::string Stream::unicode() {
    const std::uint32_t count = u32();
    Stream units = part(static_cast<std::uint64_t>(count) * 2);
    std::string text;
    while (units.remaining() >= 2) {
        std::uint32_t code = units.u16();
        if (code >= 0xD800 && code < 0xDC00 && units.remaining() >= 2) {
            const std::uint32_t low = units.u16();
            code = low >= 0xDC00 && low < 0xE000 ? 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00) : 0xFFFD;
        } else if (code >= 0xD800 && code < 0xE000) {
            code = 0xFFFD;
        }
        if (code != 0) appendUtf8(text, code);
    }
    return text;
}

const Value* Value::find(const std::string& name) const {
    for (const auto& [key, value] : items) {
        if (key == name) return &value;
    }
    return nullptr;
}

double Value::numberOf(const std::string& name, double fallback) const {
    const Value* value = find(name);
    return value != nullptr ? value->number : fallback;
}

Value readDescriptor(Stream& stream, int depth) {
    Value object;
    object.type = "Objc";
    stream.unicode();
    object.text = identifier(stream);
    for (std::uint32_t count = stream.u32(); count > 0; --count) {
        std::string name = identifier(stream);
        const std::string type = stream.key();
        object.items.emplace_back(std::move(name), readValue(stream, type, depth));
    }
    return object;
}

} // namespace Kio::Psd
