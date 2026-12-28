#include "Audio/AudioPlayer.h"
#include "Platform/Locale.h"

#include "Persistence/FileDialogs.h"

// miniaudio (third_party/miniaudio, kamu malı ya da MIT-0): yalnızca çalma ve çözme gerekir.
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#include "miniaudio.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <iostream>

using Kcore::tr;

namespace Kui {

namespace {

constexpr float DUCK_LEVEL = 0.25f;     // sayfa sesi çalarken müziğin oranı
constexpr const char* EXTENSIONS[] = {"wav", "mp3", "flac", nullptr};

std::string lowerExtension(const std::string& pathUtf8) {
    const std::string extension = FileDialogs::toUtf8(FileDialogs::fromUtf8(pathUtf8).extension());
    std::string lower;
    for (const char c : extension) {
        if (c != '.') lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return lower;
}

} // namespace

struct AudioPlayer::Impl {
    ma_engine engine{};
    bool engineReady = false;
    bool engineFailed = false;

    struct Slot {
        ma_sound sound{};
        bool loaded = false;
        std::string path;
        float volume = 1.0f;
    };
    std::array<Slot, static_cast<std::size_t>(Channel::COUNT)> slots;
    float musicDuck = 1.0f;

    void release(Slot& slot) {
        if (!slot.loaded) return;
        ma_sound_stop(&slot.sound);
        ma_sound_uninit(&slot.sound);
        slot.loaded = false;
        slot.path.clear();
    }
};

AudioPlayer& AudioPlayer::instance() {
    static AudioPlayer player;
    return player;
}

AudioPlayer::~AudioPlayer() {
    if (impl == nullptr) return;
    for (Impl::Slot& slot : impl->slots) impl->release(slot);
    if (impl->engineReady) ma_engine_uninit(&impl->engine);
    delete impl;
}

bool AudioPlayer::isSupported(const std::string& pathUtf8) {
    const std::string extension = lowerExtension(pathUtf8);
    for (const char* const* known = EXTENSIONS; *known != nullptr; ++known) {
        if (extension == *known) return true;
    }
    return false;
}

const char* const* AudioPlayer::extensions() {
    return EXTENSIONS;
}

bool AudioPlayer::ensureEngine() {
    if (impl == nullptr) impl = new Impl();
    if (impl->engineReady) return true;
    if (impl->engineFailed) return false;
    if (ma_engine_init(nullptr, &impl->engine) != MA_SUCCESS) {
        std::cerr << "[Ses] Ses aygiti acilamadi; sesler calinmayacak.\n";
        impl->engineFailed = true;
        return false;
    }
    impl->engineReady = true;
    return true;
}

bool AudioPlayer::play(Channel channel, const std::string& pathUtf8, float volume, bool loop, std::string* error) {
    if (!ensureEngine()) {
        if (error) *error = tr("Ses aygıtı açılamadı.");
        return false;
    }
    Impl::Slot& slot = impl->slots[static_cast<std::size_t>(channel)];
    impl->release(slot);

    const std::wstring path = FileDialogs::fromUtf8(pathUtf8).wstring();
    // Uzun müzik akışla çözülür (belleğe tamamen alınmaz); kısa sesler önceden çözülür.
    const ma_uint32 flags = channel == Channel::MUSIC ? MA_SOUND_FLAG_STREAM : MA_SOUND_FLAG_DECODE;
    if (ma_sound_init_from_file_w(&impl->engine, path.c_str(), flags, nullptr, nullptr, &slot.sound) != MA_SUCCESS) {
        if (error) *error = tr("Ses dosyası açılamadı (WAV, MP3, FLAC desteklenir).");
        std::cerr << "[Ses] Acilamadi: " << pathUtf8 << "\n";
        return false;
    }
    slot.loaded = true;
    slot.path = pathUtf8;
    slot.volume = std::clamp(volume, 0.0f, 1.0f);
    ma_sound_set_looping(&slot.sound, loop ? MA_TRUE : MA_FALSE);
    ma_sound_set_volume(&slot.sound, slot.volume * (channel == Channel::MUSIC ? impl->musicDuck : 1.0f));
    ma_sound_start(&slot.sound);
    return true;
}

void AudioPlayer::stop(Channel channel) {
    if (impl == nullptr) return;
    impl->release(impl->slots[static_cast<std::size_t>(channel)]);
}

void AudioPlayer::stopAll() {
    if (impl == nullptr) return;
    for (Impl::Slot& slot : impl->slots) impl->release(slot);
}

bool AudioPlayer::isPlaying(Channel channel) const {
    if (impl == nullptr) return false;
    const Impl::Slot& slot = impl->slots[static_cast<std::size_t>(channel)];
    return slot.loaded && ma_sound_is_playing(&slot.sound) == MA_TRUE;
}

const std::string& AudioPlayer::currentPath(Channel channel) const {
    static const std::string empty;
    if (impl == nullptr) return empty;
    return impl->slots[static_cast<std::size_t>(channel)].path;
}

void AudioPlayer::setVolume(Channel channel, float volume) {
    if (impl == nullptr) return;
    Impl::Slot& slot = impl->slots[static_cast<std::size_t>(channel)];
    slot.volume = std::clamp(volume, 0.0f, 1.0f);
    if (slot.loaded) ma_sound_set_volume(&slot.sound, slot.volume * (channel == Channel::MUSIC ? impl->musicDuck : 1.0f));
}

void AudioPlayer::update(bool duckMusic) {
    if (impl == nullptr || !impl->engineReady) return;
    for (std::size_t i = 0; i < impl->slots.size(); ++i) {
        Impl::Slot& slot = impl->slots[i];
        if (slot.loaded && ma_sound_at_end(&slot.sound) == MA_TRUE && ma_sound_is_looping(&slot.sound) == MA_FALSE) {
            impl->release(slot);
        }
    }
    const bool voiceOn = isPlaying(Channel::PAGE) || isPlaying(Channel::PREVIEW);
    const float target = duckMusic && voiceOn ? DUCK_LEVEL : 1.0f;
    // Yumuşak geçiş (kare başına %15).
    impl->musicDuck += (target - impl->musicDuck) * 0.15f;
    if (std::abs(impl->musicDuck - target) < 0.01f) impl->musicDuck = target;
    Impl::Slot& music = impl->slots[static_cast<std::size_t>(Channel::MUSIC)];
    if (music.loaded) ma_sound_set_volume(&music.sound, music.volume * impl->musicDuck);
}

float AudioPlayer::durationSeconds(const std::string& pathUtf8) {
    ma_decoder decoder;
    const std::wstring path = FileDialogs::fromUtf8(pathUtf8).wstring();
    if (ma_decoder_init_file_w(path.c_str(), nullptr, &decoder) != MA_SUCCESS) return 0.0f;
    ma_uint64 frames = 0;
    float seconds = 0.0f;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &frames) == MA_SUCCESS && decoder.outputSampleRate > 0) {
        seconds = static_cast<float>(static_cast<double>(frames) / decoder.outputSampleRate);
    }
    ma_decoder_uninit(&decoder);
    return seconds;
}

} // namespace Kui
