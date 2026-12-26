#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif

    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif

    #include <windows.h>
#endif

#include <GLFW/glfw3.h>

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

#include "TextureUtility/TextureUtility.h"
#include "Import/ImageReader.h"

#include "stb_image.h"
#include "stb_image_resize.h"
#include "stb_image_write.h"

namespace {

void configureLinearTexture() {
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_S,
        GL_CLAMP_TO_EDGE
    );
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_T,
        GL_CLAMP_TO_EDGE
    );
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_LINEAR
    );
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_LINEAR
    );
}

} // namespace

unsigned int TextureUtility::loadTextureFromFile(
    const char* filename
) {
    int width = 0;
    int height = 0;
    int channels = 0;

    stbi_set_flip_vertically_on_load_thread(true);

    unsigned char* data = stbi_load(
        filename,
        &width,
        &height,
        &channels,
        4
    );

    if (!data) {
        std::cerr
            << "[TextureUtility] Gorsel yuklenemedi: "
            << filename
            << std::endl;
        return 0;
    }

    GLuint textureID = 0;
    glGenTextures(1, &textureID);
    glBindTexture(GL_TEXTURE_2D, textureID);
    configureLinearTexture();

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        data
    );

    stbi_image_free(data);
    return textureID;
}

unsigned int TextureUtility::loadMipmappedTextureFromFile(
    const char* filename,
    int& outWidth,
    int& outHeight
) {
    outWidth = 0;
    outHeight = 0;

    int width = 0;
    int height = 0;
    int channels = 0;

    // UV'ler ust-sol orijinli hesaplandigi icin gorsel cevrilmez.
    stbi_set_flip_vertically_on_load_thread(false);

    unsigned char* basePixels = stbi_load(
        filename,
        &width,
        &height,
        &channels,
        4
    );

    if (!basePixels) {
        std::cerr
            << "[TextureUtility] Gorsel yuklenemedi: "
            << filename
            << std::endl;
        return 0;
    }

    GLuint textureID = 0;
    glGenTextures(1, &textureID);
    glBindTexture(GL_TEXTURE_2D, textureID);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        basePixels
    );

    // glGenerateMipmap OpenGL 3.0 ister; GLFW'nin sundugu gl.h 1.1 seviyesinde
    // oldugu icin mipmap zinciri CPU'da uretilip her seviye ayri yuklenir.
    std::vector<unsigned char> previousLevel(
        basePixels,
        basePixels + static_cast<std::size_t>(width) * height * 4
    );
    stbi_image_free(basePixels);

    int levelWidth = width;
    int levelHeight = height;
    int level = 0;

    while (levelWidth > 1 || levelHeight > 1) {
        const int nextWidth = std::max(1, levelWidth / 2);
        const int nextHeight = std::max(1, levelHeight / 2);

        std::vector<unsigned char> nextLevel(
            static_cast<std::size_t>(nextWidth) * nextHeight * 4
        );

        stbir_resize_uint8(
            previousLevel.data(),
            levelWidth,
            levelHeight,
            0,
            nextLevel.data(),
            nextWidth,
            nextHeight,
            0,
            4
        );

        ++level;
        glTexImage2D(
            GL_TEXTURE_2D,
            level,
            GL_RGBA,
            nextWidth,
            nextHeight,
            0,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            nextLevel.data()
        );

        previousLevel.swap(nextLevel);
        levelWidth = nextWidth;
        levelHeight = nextHeight;
    }

    outWidth = width;
    outHeight = height;
    return textureID;
}

unsigned int TextureUtility::loadThumbnailFromFile(
    const std::string& path,
    int targetWidth,
    int targetHeight,
    int& outOriginalWidth,
    int& outOriginalHeight
) {
    unsigned char* resizedPixels = loadResizedPixels(
        path,
        targetWidth,
        targetHeight,
        outOriginalWidth,
        outOriginalHeight
    );

    if (!resizedPixels) {
        return 0;
    }

    const unsigned int textureID = createTextureFromPixels(
        resizedPixels,
        targetWidth,
        targetHeight
    );

    std::free(resizedPixels);
    return textureID;
}

namespace {

// Görseli Kio::ImageReader ile okuyup bayt tampona çevirir (stbi_image_free / free ile bırakılır).
// maxSide > 0 ise uzun kenar ona küçültülerek okunur (RAW'da yarım boyut çözme: küçük resimler hızlı);
// özgün boyut original* ile döner.
unsigned char* decodeToBytes(const std::string& path, int channels, int& width, int& height, int maxSide = 0,
                             int* originalWidth = nullptr, int* originalHeight = nullptr) {
    Kio::FloatImage image;
    std::string error;
    int fullWidth = 0, fullHeight = 0;
    const bool ok = maxSide > 0
        ? Kio::ImageReader::readFitted(path, maxSide, channels, true, image, fullWidth, fullHeight, error)
        : Kio::ImageReader::read(path, channels, true, image, error);
    if (maxSide <= 0) { fullWidth = image.width; fullHeight = image.height; }
    if (originalWidth != nullptr) *originalWidth = fullWidth;
    if (originalHeight != nullptr) *originalHeight = fullHeight;
    if (!ok) {
        std::cerr << "[TextureUtility] Gorsel okunamadi: " << path << " (" << error << ")" << std::endl;
        return nullptr;
    }
    const std::size_t count = image.pixels.size();
    auto* bytes = static_cast<unsigned char*>(std::malloc(count));
    if (bytes == nullptr) return nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = image.pixels[i] < 0.0f ? 0.0f : (image.pixels[i] > 1.0f ? 1.0f : image.pixels[i]);
        bytes[i] = static_cast<unsigned char>(v * 255.0f + 0.5f);
    }
    width = image.width;
    height = image.height;
    return bytes;
}

} // namespace

unsigned char* TextureUtility::loadResizedPixels(
    const std::string& path,
    int targetWidth,
    int targetHeight,
    int& outOriginalWidth,
    int& outOriginalHeight
) {
    outOriginalWidth = 0;
    outOriginalHeight = 0;

    if (targetWidth <= 0 || targetHeight <= 0) {
        std::cerr
            << "[TextureUtility] Gecersiz yeniden boyutlandirma: "
            << targetWidth
            << "x"
            << targetHeight
            << std::endl;
        return nullptr;
    }

    int width = 0;
    int height = 0;
    int channels = 0;

    // Kio::ImageReader: TIFF ve 16 bit PNG de açılır, UTF-8 yol (satır 0 alt kenar).
    // Hedefin iki katına kadar küçültülmüş okunur (kalite korunur, RAW küçük resimleri hızlı).
    int originalWidth = 0;
    int originalHeight = 0;
    unsigned char* sourcePixels = decodeToBytes(path, 4, width, height, std::max(targetWidth, targetHeight) * 2,
                                                &originalWidth, &originalHeight);
    channels = 4;

    if (!sourcePixels) {
        std::cerr
            << "[TextureUtility] Gorsel yuklenemedi: "
            << path
            << std::endl;
        return nullptr;
    }

    const std::size_t resizedByteCount =
        static_cast<std::size_t>(targetWidth)
        * static_cast<std::size_t>(targetHeight)
        * 4;

    auto* resizedPixels = static_cast<unsigned char*>(
        std::malloc(resizedByteCount)
    );

    if (!resizedPixels) {
        std::cerr
            << "[TextureUtility] Piksel bellegi ayrilamadi: "
            << path
            << std::endl;

        stbi_image_free(sourcePixels);
        return nullptr;
    }

    const int resizeSucceeded = stbir_resize_uint8(
        sourcePixels,
        width,
        height,
        0,
        resizedPixels,
        targetWidth,
        targetHeight,
        0,
        4
    );

    stbi_image_free(sourcePixels);

    if (!resizeSucceeded) {
        std::cerr
            << "[TextureUtility] Yeniden boyutlandirma basarisiz: "
            << path
            << std::endl;

        std::free(resizedPixels);
        return nullptr;
    }

    outOriginalWidth = originalWidth;
    outOriginalHeight = originalHeight;
    return resizedPixels;
}

unsigned char* TextureUtility::loadFittedPixels(
    const std::string& path,
    int maxSide,
    int channels,
    int& outWidth,
    int& outHeight,
    int& outOriginalWidth,
    int& outOriginalHeight
) {
    outWidth = 0;
    outHeight = 0;
    outOriginalWidth = 0;
    outOriginalHeight = 0;

    if (maxSide <= 0 || (channels != 3 && channels != 4)) {
        std::cerr << "[TextureUtility] Gecersiz proxy istegi: " << path << std::endl;
        return nullptr;
    }

    int width = 0;
    int height = 0;
    int fileChannels = 0;

    unsigned char* sourcePixels = decodeToBytes(path, channels, width, height);
    fileChannels = channels;

    if (!sourcePixels) {
        std::cerr << "[TextureUtility] Gorsel yuklenemedi: " << path << std::endl;
        return nullptr;
    }

    outOriginalWidth = width;
    outOriginalHeight = height;

    const int longSide = std::max(width, height);
    if (longSide <= maxSide) {
        // Kucultme gerekmiyor. stb varsayilan malloc/free kullandigi icin
        // tampon dogrudan dondurulur (ek kopya ve bellek tepesi olmaz).
        outWidth = width;
        outHeight = height;
        return sourcePixels;
    }

    const double scale = static_cast<double>(maxSide) / static_cast<double>(longSide);
    const int targetWidth = std::max(1, static_cast<int>(width * scale + 0.5));
    const int targetHeight = std::max(1, static_cast<int>(height * scale + 0.5));

    auto* fittedPixels = static_cast<unsigned char*>(std::malloc(
        static_cast<std::size_t>(targetWidth) * static_cast<std::size_t>(targetHeight) *
        static_cast<std::size_t>(channels)
    ));

    if (!fittedPixels) {
        std::cerr << "[TextureUtility] Proxy bellegi ayrilamadi: " << path << std::endl;
        stbi_image_free(sourcePixels);
        return nullptr;
    }

    const int resizeSucceeded = stbir_resize_uint8(
        sourcePixels, width, height, 0,
        fittedPixels, targetWidth, targetHeight, 0,
        channels
    );
    stbi_image_free(sourcePixels);

    if (!resizeSucceeded) {
        std::cerr << "[TextureUtility] Proxy kucultme basarisiz: " << path << std::endl;
        std::free(fittedPixels);
        return nullptr;
    }

    outWidth = targetWidth;
    outHeight = targetHeight;
    return fittedPixels;
}

bool TextureUtility::savePixelsPng(
    const std::string& path,
    const unsigned char* pixels,
    int width,
    int height,
    int channels
) {
    if (pixels == nullptr || width <= 0 || height <= 0 || channels < 1 || channels > 4) {
        return false;
    }

    // Son satirdan geriye dogru yazilir. stb'nin cevirme ayari genel bir degiskendir; kurtarma kopyasi
    // arka planda yazilirken ana is parcacigi da PNG yazabildigi icin kullanilmaz.
    const int stride = width * channels;
    const unsigned char* top = pixels + static_cast<std::size_t>(height - 1) * stride;
    const int written = stbi_write_png(path.c_str(), width, height, channels, top, -stride);

    if (!written) {
        std::cerr << "[TextureUtility] PNG yazilamadi: " << path << std::endl;
    }
    return written != 0;
}

unsigned int TextureUtility::createTextureFromPixels(
    const unsigned char* pixels,
    int width,
    int height
) {
    if (!pixels || width <= 0 || height <= 0) {
        std::cerr
            << "[TextureUtility] Gecersiz texture piksel verisi."
            << std::endl;
        return 0;
    }

    GLuint textureID = 0;
    glGenTextures(1, &textureID);
    glBindTexture(GL_TEXTURE_2D, textureID);
    configureLinearTexture();

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        pixels
    );

    return textureID;
}

unsigned int TextureUtility::createSolidColor(
    float red,
    float green,
    float blue
) {
    const unsigned char pixel[4] = {
        static_cast<unsigned char>(red * 255.0f),
        static_cast<unsigned char>(green * 255.0f),
        static_cast<unsigned char>(blue * 255.0f),
        255
    };

    GLuint textureID = 0;
    glGenTextures(1, &textureID);
    glBindTexture(GL_TEXTURE_2D, textureID);

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_NEAREST
    );
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_NEAREST
    );

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        1,
        1,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        pixel
    );

    return textureID;
}

void TextureUtility::deleteTexture(unsigned int textureId) {
    if (textureId == 0) {
        return;
    }

    const GLuint id = textureId;
    glDeleteTextures(1, &id);
}
