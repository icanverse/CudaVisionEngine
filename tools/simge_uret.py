"""Sırça program simgesi: kuş görselinin başından kare kesim (resources/simge/). Çalıştırma: python tools/simge_uret.py

48 piksel ve altında kesim başa yaklaşır; gözle gaga küçükken de seçilsin.
"""
import io
import struct
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "resources/sirca_kus/referans/sirca_kus_gemini_169_kivilcim.jpg"
TARGET = ROOT / "resources/simge"
WIDE = (700, 180, 330)    # x, y, kenar
CLOSE = (718, 192, 236)
SIZE = 1024
CORNER = 0.22


def cut(box, rounded=True):
    x, y, side = box
    image = Image.open(SOURCE).convert("RGB").crop((x, y, x + side, y + side)).resize((SIZE, SIZE), Image.LANCZOS)
    image = image.filter(ImageFilter.UnsharpMask(radius=3, percent=35, threshold=0)).convert("RGBA")
    if rounded:
        mask = Image.new("L", (SIZE * 2, SIZE * 2), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, SIZE * 2 - 1, SIZE * 2 - 1), radius=int(SIZE * 2 * CORNER), fill=255)
        image.putalpha(mask.resize((SIZE, SIZE), Image.LANCZOS))
    return image


def write_ico(path, images):
    blobs = []
    for image in images:
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        blobs.append(buffer.getvalue())
    offset = 6 + 16 * len(images)
    header = struct.pack("<HHH", 0, 1, len(images))
    for image, blob in zip(images, blobs):
        side = image.width % 256   # 256 → 0
        header += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
    path.write_bytes(header + b"".join(blobs))


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    wide, close = cut(WIDE), cut(CLOSE)
    wide.save(TARGET / "sirca_1024.png")
    wide.resize((256, 256), Image.LANCZOS).save(TARGET / "sirca_256.png")   # Ayarlar › Hakkında
    cut(WIDE, rounded=False).resize((300, 300), Image.LANCZOS).convert("RGB").save(TARGET / "magaza_300.png")
    write_ico(TARGET / "sirca.ico", [(close if s <= 48 else wide).resize((s, s), Image.LANCZOS) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)])


if __name__ == "__main__":
    main()
