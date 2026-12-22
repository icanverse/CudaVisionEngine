#pragma once

#include <string>

namespace Kui {

    // Sunum sesleri (miniaudio). Üç kanal: arka plan müziği, sayfa sesi ve düzenlerken dinleme.
    // Her kanalda aynı anda tek ses çalar; yeni ses eskisini durdurur. Ses aygıtı ilk kullanımda açılır;
    // açılamazsa çalma istekleri sessizce false döner (uygulama sessiz çalışmaya devam eder).
    class AudioPlayer {
    public:
        enum class Channel { MUSIC = 0, PAGE, PREVIEW, COUNT };

        static AudioPlayer& instance();

        // Desteklenen biçimler: WAV, MP3, FLAC.
        static bool isSupported(const std::string& pathUtf8);
        static const char* const* extensions();   // dosya seçicide; nullptr ile biter

        bool play(Channel channel, const std::string& pathUtf8, float volume, bool loop, std::string* error = nullptr);
        void stop(Channel channel);
        void stopAll();
        [[nodiscard]] bool isPlaying(Channel channel) const;
        [[nodiscard]] const std::string& currentPath(Channel channel) const;
        void setVolume(Channel channel, float volume);

        // Her kare: müzik kısma (sayfa sesi çalarken) ve biten seslerin kapatılması.
        void update(bool duckMusic);

        // Sesin süresi (saniye); okunamazsa 0.
        static float durationSeconds(const std::string& pathUtf8);

        ~AudioPlayer();
        AudioPlayer(const AudioPlayer&) = delete;
        AudioPlayer& operator=(const AudioPlayer&) = delete;

    private:
        AudioPlayer() = default;
        bool ensureEngine();

        struct Impl;
        Impl* impl = nullptr;
    };

} // namespace Kui
