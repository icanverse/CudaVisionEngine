#pragma once

// Arayüz dili. Kaynak dil Türkçedir: koddaki Türkçe metin çevirinin anahtarıdır, tr("...") ile yazılır.
// Çeviriler `resources/dil/<dil>.kvlcm-dil` dosyasındadır; her satır `"Türkçe" = "Çeviri"`, `#` yorumdur.
//   - Çevirisi olmayan metin Türkçe gösterilir (tools/dil_denetle.py eksikleri bulur).
//   - printf biçimli metinlerde %d / %s sırası çeviride de aynı kalmalıdır.
//   - "Aç##kimlik" yazılabilir: yalnızca ## öncesi çevrilir.
//   - İçine ad ya da sayı giren hazır iletiler (motor hataları) kalıpla eşleşir: "'{}' işlemi yok." Çeviride {}
//     sırayla, {0} {1} numarayla yerine konur. Kalıba yalnızca std::string alan tr bakar.
// Statik tabloya tr() yazma: tablo bir kez kurulur, dil değişince eski kalır. Gösterirken çevir.

#include <string>

namespace Kcore {

    class Locale {
    public:
        // "tr_TR" ya da "en_US". Dosyası okunamazsa Türkçe kalır ve false döner.
        // Eski dönüşler geçerli kalır; iş parçacıkları aynı anda tr() çağırabilir.
        static bool setLanguage(const std::string& code);
        static const std::string& language();
        static bool english();
        // Windows arayüz dili Türkçe ise "tr_TR", değilse "en_US" (ilk açılış).
        static std::string systemLanguage();
    };

    // Dönen metin program boyunca geçerlidir.
    const char* tr(const char* text);
    // Hazır ileti: önce tam eşleşme, sonra kalıplar.
    std::string tr(const std::string& text);

} // namespace Kcore
