"""Sirca ikon atlasi ureteci.

sirca_icons.py ve sirca_icons_ext.py icindeki tanimlardan su ciktilari uretir:
  svg/<ad>.svg                  Her ikonun beyaz, 24x24 SVG kaynagi (inceleme/duzenleme icin)
  sirca_icons_atlas.png         Tum ikonlarin tek texture'da toplandigi atlas
  kivilcim-ui/include/AssetsManager/IconAtlasLayout.h
                                Icon enum degeri -> atlas hucresi eslesmesi (uretilmis C++ basligi)

Kullanim (proje kokunden):
    pip install svgpathtools cairosvg pillow
    python resources/icons/build_icons.py

Atlas duzeni:
  - Her hucre CELL_SIZE x CELL_SIZE piksel, ikon hucrenin ortasinda ICON_SIZE piksel.
  - Hucre kenarindaki bosluk, mipmap seviyelerinde komsu ikonlarin birbirine
    karismasini onler (CELL_SIZE / 16'ya kadar tam sayi kalir).
  - Tum piksellerin RGB degeri beyazdir, sekil yalnizca alpha kanalindadir. Boylece
    lineer filtreleme ve mipmap kenarlarda koyu hale olusturmaz; renk ImGui tint ile verilir.
"""
import io
import pathlib

import cairosvg
from PIL import Image

from sirca_icons import ENUM_ORDER as BASE_ORDER, ICONS, svg
from sirca_icons_ext import EXT, EXT_ORDER

ICONS.update(EXT)
ENUM_ORDER = BASE_ORDER + EXT_ORDER

ICON_SIZE = 64
CELL_SIZE = 80
COLUMNS = 16

HERE = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
SVG_DIR = HERE / "svg"
ATLAS_PATH = HERE / "sirca_icons_atlas.png"
HEADER_PATH = PROJECT_ROOT / "kivilcim-ui" / "include" / "AssetsManager" / "IconAtlasLayout.h"

HEADER_TEMPLATE = """\
// Bu dosya resources/icons/build_icons.py tarafindan uretilir. Elle duzenlemeyin.
#ifndef KIVILCIM_UI_ASSETSMANAGER_ICONATLASLAYOUT_H
#define KIVILCIM_UI_ASSETSMANAGER_ICONATLASLAYOUT_H

#include "AssetsManager/IconManager.h"

namespace Kui {{

    struct IconAtlasCell {{
        Icon id;
        int column;
        int row;
    }};

    inline constexpr const char* ICON_ATLAS_PATH = "icons/sirca_icons_atlas.png";   // resources/ altinda

    inline constexpr int ICON_ATLAS_COLUMNS = {columns};
    inline constexpr int ICON_ATLAS_ROWS = {rows};
    inline constexpr int ICON_ATLAS_CELL_SIZE = {cell};
    inline constexpr int ICON_ATLAS_ICON_SIZE = {icon};

    inline constexpr IconAtlasCell ICON_ATLAS_CELLS[] = {{
{cells}
    }};

}} // namespace Kui

#endif // KIVILCIM_UI_ASSETSMANAGER_ICONATLASLAYOUT_H
"""


def render(name):
    png = cairosvg.svg2png(bytestring=svg(name, "#ffffff", ICON_SIZE).encode())
    icon = Image.open(io.BytesIO(png)).convert("RGBA")
    alpha = icon.getchannel("A")
    white = Image.new("RGBA", icon.size, (255, 255, 255, 0))
    white.putalpha(alpha)
    return white


def main():
    names = [n for _, n in ENUM_ORDER]
    enums = [e for e, _ in ENUM_ORDER]
    assert len(set(names)) == len(names), "Ayni dosya adi iki kez kullanilmis"
    assert len(set(enums)) == len(enums), "Ayni enum adi iki kez kullanilmis"

    SVG_DIR.mkdir(exist_ok=True)
    rows = (len(ENUM_ORDER) + COLUMNS - 1) // COLUMNS
    atlas = Image.new("RGBA", (COLUMNS * CELL_SIZE, rows * CELL_SIZE), (255, 255, 255, 0))
    offset = (CELL_SIZE - ICON_SIZE) // 2

    cell_lines = []
    for index, (enum_name, file_name) in enumerate(ENUM_ORDER):
        column, row = index % COLUMNS, index // COLUMNS
        (SVG_DIR / f"{file_name}.svg").write_text(svg(file_name), encoding="utf-8")
        atlas.alpha_composite(render(file_name), (column * CELL_SIZE + offset, row * CELL_SIZE + offset))
        cell_lines.append(f"        {{ Icon::{enum_name}, {column}, {row} }},")

    atlas.save(ATLAS_PATH)
    HEADER_PATH.write_text(
        HEADER_TEMPLATE.format(
            columns=COLUMNS, rows=rows, cell=CELL_SIZE, icon=ICON_SIZE,
            cells="\n".join(cell_lines),
        ),
        encoding="utf-8",
        newline="\r\n",
    )
    print(f"[build_icons] {len(ENUM_ORDER)} ikon -> {ATLAS_PATH.name} "
          f"({atlas.width}x{atlas.height}), {HEADER_PATH.name}")


if __name__ == "__main__":
    main()
