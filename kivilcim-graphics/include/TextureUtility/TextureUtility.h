#pragma once

#include <string>

class TextureUtility {
public:
    // Dosyadaki gorseli OpenGL texture olarak yukler.
    static unsigned int loadTextureFromFile(const char* filename);

    // Dosyadaki gorseli tam mipmap zinciriyle OpenGL texture olarak yukler.
    // Kucultulerek cizilen gorseller (ikon atlasi gibi) icin kullanilir.
    // Gorsel dikey cevrilmez: satir 0 texture'in ust kenaridir (ImGui UV duzeni).
    // outWidth ve outHeight temel seviyenin boyutudur.
    static unsigned int loadMipmappedTextureFromFile(
        const char* filename,
        int& outWidth,
        int& outHeight
    );

    // Dosyadaki gorseli istenen boyuta getirip OpenGL texture olarak yukler.
    // outOriginalWidth ve outOriginalHeight kaynak gorselin gercek boyutudur.
    static unsigned int loadThumbnailFromFile(
        const std::string& path,
        int targetWidth,
        int targetHeight,
        int& outOriginalWidth,
        int& outOriginalHeight
    );

    // Gorseli CPU tarafinda okuyup yeniden boyutlandirir.
    // Donen bellek std::free ile serbest birakilmalidir.
    static unsigned char* loadResizedPixels(
        const std::string& path,
        int targetWidth,
        int targetHeight,
        int& outOriginalWidth,
        int& outOriginalHeight
    );

    // Gorseli CPU tarafinda okur; uzun kenari maxSide'i asiyorsa oranini koruyarak
    // kucultur. channels 3 (RGB) veya 4 (RGBA) olabilir. Gorsel dikey cevrilir
    // (satir 0 alt kenardir, OpenGL duzeni). outWidth / outHeight donen verinin,
    // outOriginalWidth / outOriginalHeight kaynak gorselin boyutudur.
    // Donen bellek std::free ile serbest birakilmalidir.
    static unsigned char* loadFittedPixels(
        const std::string& path,
        int maxSide,
        int channels,
        int& outWidth,
        int& outHeight,
        int& outOriginalWidth,
        int& outOriginalHeight
    );

    // Piksel verisini PNG olarak yazar. Veri OpenGL satir duzenindedir (satir 0 alt
    // kenar); dosyaya dogru yonde (ust kenar once) yazilir. loadFittedPixels ile
    // okununca ayni satir duzeni geri gelir.
    static bool savePixelsPng(
        const std::string& path,
        const unsigned char* pixels,
        int width,
        int height,
        int channels
    );

    // Hazir RGBA piksel verisini OpenGL texture'a yukler.
    // OpenGL context'inin aktif oldugu render thread'inde cagrilmalidir.
    static unsigned int createTextureFromPixels(
        const unsigned char* pixels,
        int width,
        int height
    );

    // Bu sinifin olusturdugu bir texture'i serbest birakir. 0 verilirse bir sey yapmaz.
    static void deleteTexture(unsigned int textureId);

    // Tek piksellik, duz renkli bir OpenGL texture olusturur.
    static unsigned int createSolidColor(
        float red,
        float green,
        float blue
    );
};