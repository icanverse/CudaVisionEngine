#ifndef KIVILCIM_IO_SRC_IMPORT_PSDDESCRIPTOR_H
#define KIVILCIM_IO_SRC_IMPORT_PSDDESCRIPTOR_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace Kio::Psd {

    // Büyük uçlu okuyucu; sınırın dışına çıkınca std::runtime_error fırlatır (PsdReader yakalar).
    class Stream {
    public:
        Stream(const unsigned char* data, std::size_t size) : data(data), size(size) {}

        [[nodiscard]] std::size_t position() const { return at; }
        [[nodiscard]] std::size_t remaining() const { return size - at; }
        void seek(std::size_t position);
        void skip(std::uint64_t count) { (void)take(count); }
        const unsigned char* take(std::uint64_t count);
        Stream part(std::uint64_t count);                       // sonraki count bayt; okuyucu onların ötesine geçer
        std::uint8_t u8();
        std::uint16_t u16();
        std::uint32_t u32();
        std::uint64_t u64();
        std::int16_t i16() { return static_cast<std::int16_t>(u16()); }
        std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
        double f64();
        std::uint64_t length(bool wide) { return wide ? u64() : u32(); }
        std::string key();                                      // dört harf
        std::string pascal(std::size_t alignment);              // uzunluk baytı dahil hizalanır
        std::string unicode();                                  // u32 sayı + UTF-16 → UTF-8

    private:
        const unsigned char* data;
        std::size_t size;
        std::size_t at = 0;
    };

    // Photoshop tanımlayıcısı ("descriptor"): adlı değerler ağacı.
    struct Value {
        std::string type;                                       // "doub", "TEXT", "Objc", "VlLs" ...
        double number = 0.0;
        std::string text;                                       // TEXT, enum değeri, nesne sınıfı
        std::vector<std::pair<std::string, Value>> items;       // Objc: adlı, VlLs: adsız

        [[nodiscard]] const Value* find(const std::string& name) const;
        [[nodiscard]] double numberOf(const std::string& name, double fallback = 0.0) const;
    };
    Value readDescriptor(Stream& stream, int depth = 0);

} // namespace Kio::Psd

#endif // KIVILCIM_IO_SRC_IMPORT_PSDDESCRIPTOR_H
