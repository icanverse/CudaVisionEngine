# third_party/

Depoya dahil edilen dis kaynak kodlar.

| Yol | Kaynak | Surum | Lisans |
| --- | --- | --- | --- |
| `stb/stb_image.h` | https://github.com/nothings/stb | v2.30 | Public domain ya da MIT (dosyanin sonunda) |
| `stb/stb_image_write.h` | https://github.com/nothings/stb | v1.16 | Public domain ya da MIT (dosyanin sonunda) |
| `stb/stb_image_resize.h` | https://github.com/nothings/stb | v0.97 | Public domain ya da MIT (dosyanin sonunda) |
| `miniaudio/miniaudio.h` | https://github.com/mackron/miniaudio (etiket 0.11.26, SHA256 6b376c7f...3c9c3e0e) | v0.11.26 | Public domain ya da MIT-0 (dosyanin sonunda) |

## Derleme sirasinda indirilenler (depoda degil)

Kok `CMakeLists.txt` FetchContent ile sabit surumle indirir (LibRaw ve FFmpeg SHA256 dogrulamali).

| Kutuphane | Secenek | Surum | Lisans |
| --- | --- | --- | --- |
| GLFW | `KIVILCIM_ARAYUZ` (acik) | 3.3.8 (git etiketi, SHA256 yok) | zlib |
| LibRaw | `KIVILCIM_RAW` (acik) | 0.22.3 | LGPL-2.1 ya da CDDL-1.0; statik baglama icin CDDL-1.0 secildi |
| FFmpeg (Windows, paylasimli) | `KIVILCIM_VIDEO` (kapali) | 9.1 LGPL | LGPL-2.1+ |

LibRaw dagitilirken: CDDL-1.0 geregi LibRaw kaynak dosyalari (degistirilmeden kullaniliyor) ve
lisans metni (`LICENSE.CDDL`, `COPYRIGHT`) programla birlikte erisilebilir tutulmali.
