//
// Created by Can on 13.02.2026.
//

#include "../include/stb_impl.h"

// Windows'ta stbi_load / stbi_write_* dosya adını UTF-8 kabul eder (Kcore::Resources, arayüz yolları UTF-8).
#define STBI_WINDOWS_UTF8
#define STBIW_WINDOWS_UTF8
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"         // <--- "lib/" ibaresini sildik

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"   // <--- "lib/" ibaresini sildik

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"