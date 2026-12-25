"""kivilcim.lutlar paketindeki LUT'ları ve manifesti üretir.

Görünümlerin hepsi aşağıdaki matematikle tanımlıdır; başka bir programın ya da film üreticisinin
tablosundan türetilmemiştir. Çalıştırma: python kaynak/lut_uret.py (numpy gerekir).
"""
import pathlib
import numpy as np

SIZE = 17
ROOT = pathlib.Path(__file__).resolve().parent.parent
LUMA = np.array([0.2126, 0.7152, 0.0722])


def luma(c):
    return (c @ LUMA)[..., None]


def mix(a, b, t):
    return a + (b - a) * t


def smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def contrast(c, amount, pivot=0.45):
    """S eğrisi; 0 etkisiz, artı değer sertleştirir."""
    c = np.clip(c, 0, 1)
    power = 2.0 ** amount
    low = pivot * (c / pivot) ** power
    high = 1 - (1 - pivot) * ((1 - c) / (1 - pivot)) ** power
    return np.where(c < pivot, low, high)


def curve(c, *points):
    xs, ys = zip(*points)
    # Monoton kübik (uç eğimleri kesen): noktaların arasında taşma olmaz.
    xs, ys = np.array(xs, float), np.array(ys, float)
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.concatenate([[d[0]], np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-9), 0), [d[-1]]])
    x = np.clip(c, xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(h) - 1)
    t = (x - xs[i]) / h[i]
    return ((2 * t**3 - 3 * t**2 + 1) * ys[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i]
            + (-2 * t**3 + 3 * t**2) * ys[i + 1] + (t**3 - t**2) * h[i] * m[i + 1])


def channels(c, r=None, g=None, b=None):
    out = c.copy()
    for index, points in enumerate((r, g, b)):
        if points:
            out[..., index] = curve(c[..., index], *points)
    return out


def saturate(c, amount):
    return mix(luma(c), c, amount)


def vibrance(c, amount):
    spread = c.max(-1, keepdims=True) - c.min(-1, keepdims=True)
    return mix(luma(c), c, 1 + amount * (1 - spread))


def tone(c, shadows=(0, 0, 0), mids=(0, 0, 0), highlights=(0, 0, 0)):
    """Gölge, orta ton ve ışıklara renk ekler."""
    y = np.clip(luma(c), 0, 1)
    return (c + np.array(shadows) * (1 - smooth(0.0, 0.55, y)) + np.array(mids) * 4 * y * (1 - y)
            + np.array(highlights) * smooth(0.45, 1.0, y))


def hue(c):
    high, low = c.max(-1), c.min(-1)
    chroma = high - low
    safe = np.where(chroma < 1e-6, 1, chroma)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    h = np.where(high == r, (g - b) / safe, np.where(high == g, 2 + (b - r) / safe, 4 + (r - g) / safe)) * 60
    return np.where(chroma < 1e-6, 0, h % 360)


def select(c, center, width):
    """Tonu center'a yakın renklerin ağırlığı (derece); griler seçilmez."""
    distance = np.abs((hue(c) - center + 180) % 360 - 180)
    chroma = c.max(-1) - c.min(-1)
    return ((1 - smooth(0, width, distance)) * smooth(0.02, 0.2, chroma))[..., None]


def shift(c, center, width, saturation=1.0, light=0.0, tint=(0, 0, 0)):
    w = select(c, center, width)
    return c + ((saturate(c, saturation) + light + np.array(tint)) - c) * w


def balance(c, warm=0.0, green=0.0):
    return c * np.array([1 + warm, 1 + green, 1 - warm])


def mono(c, r, g, b):
    return np.repeat((c @ np.array([r, g, b]))[..., None], 3, -1)


def fade(c, black, white=1.0):
    return black + c * (white - black)


def duotone(y, *stops):
    xs = [s[0] for s in stops]
    return np.concatenate([np.interp(y, xs, [s[1][k] / 255 for s in stops]) for k in range(3)], -1)


LOOKS = [
    # kimlik, ad, İngilizce ad, görünüm
    ("turkuaz_turuncu", "Turkuaz ve turuncu", "Teal and orange", lambda c: contrast(shift(tone(vibrance(c, 0.15),
        (-0.045, 0.01, 0.05), (0.012, 0, -0.012), (0.045, 0.012, -0.05)), 125, 55, 0.6, 0, (-0.03, 0, 0.04)), 0.22)),
    ("sicak_sinema", "Sıcak sinema", "Warm cinema", lambda c: contrast(tone(saturate(balance(c, 0.05), 0.92),
        (0.012, 0.0, -0.012), (0.02, 0.005, -0.02), (0.03, 0.01, -0.045)), 0.28)),
    ("soguk_sinema", "Soğuk sinema", "Cool cinema", lambda c: contrast(tone(saturate(c, 0.78),
        (-0.03, 0.0, 0.045), (-0.015, 0.004, 0.02), (-0.01, 0.01, 0.0)), 0.3)),
    ("gece", "Gece", "Night", lambda c: tone(saturate(curve(c, (0, 0), (0.35, 0.17), (0.75, 0.5), (1, 0.82)), 0.6),
        (-0.01, 0.005, 0.05), (-0.04, -0.005, 0.06), (-0.03, 0.0, 0.03))),
    ("gumus", "Gümüş", "Silver", lambda c: contrast(mix(c, luma(c), 0.6), 0.55)),
    ("kasvet", "Kasvetli", "Gloomy", lambda c: fade(tone(saturate(c, 0.55), (0.0, 0.012, 0.012), (-0.012, 0.012, -0.004)), 0.03, 0.93)),
    ("sicak_film", "Sıcak film", "Warm film", lambda c: fade(channels(tone(vibrance(c, 0.12), (0, 0.004, 0.012), (0.012, 0, -0.01), (0.02, 0.008, -0.04)),
        ((0, 0.01), (0.25, 0.23), (0.7, 0.755), (1, 1)), ((0, 0), (0.25, 0.225), (0.7, 0.73), (1, 0.985)), ((0, 0.025), (0.3, 0.27), (0.7, 0.68), (1, 0.94))), 0.012)),
    ("soguk_film", "Soğuk film", "Cool film", lambda c: channels(vibrance(c, 0.08), ((0, 0), (0.3, 0.27), (0.7, 0.71), (1, 0.97)),
        ((0, 0.01), (0.3, 0.295), (0.7, 0.73), (1, 0.99)), ((0, 0.045), (0.3, 0.33), (0.7, 0.735), (1, 1)))),
    ("soluk_film", "Soluk film", "Faded film", lambda c: tone(curve(saturate(c, 0.8), (0, 0.09), (0.25, 0.265), (0.7, 0.71), (1, 0.93)),
        (0.0, 0.008, 0.02), (0, 0, 0), (0.015, 0.006, -0.02))),
    ("dia", "Canlı dia", "Vivid slide", lambda c: contrast(shift(shift(saturate(c, 1.22), 225, 50, 1.12, -0.03), 120, 50, 1.08, -0.02), 0.38)),
    ("yetmisler", "Yetmişler", "Seventies", lambda c: fade(channels(saturate(c, 0.85), ((0, 0.06), (0.5, 0.56), (1, 1)),
        ((0, 0.035), (0.5, 0.5), (1, 0.95)), ((0, 0.05), (0.5, 0.41), (1, 0.78))), 0.01)),
    ("anlik", "Anlık film", "Instant film", lambda c: channels(contrast(saturate(c, 0.88), 0.15), ((0, 0.07), (0.4, 0.4), (0.8, 0.86), (1, 0.97)),
        ((0, 0.08), (0.4, 0.42), (0.8, 0.84), (1, 0.96)), ((0, 0.13), (0.4, 0.44), (0.8, 0.77), (1, 0.87)))),
    ("capraz", "Çapraz banyo", "Cross process", lambda c: channels(saturate(c, 1.1), ((0, 0), (0.25, 0.15), (0.75, 0.87), (1, 1)),
        ((0, 0), (0.25, 0.22), (0.75, 0.85), (1, 1)), ((0, 0.14), (0.5, 0.48), (1, 0.8)))),
    ("portre", "Yumuşak portre", "Soft portrait", lambda c: shift(tone(curve(c, (0, 0.015), (0.3, 0.32), (0.7, 0.735), (1, 0.99)),
        (0.008, 0, 0.004), (0.012, 0.002, -0.004), (0.01, 0.003, -0.008)), 22, 32, 0.92, 0.018)),
    ("altin_saat", "Altın saat", "Golden hour", lambda c: tone(vibrance(balance(c, 0.07), 0.12), (0.015, 0, 0.0), (0.035, 0.012, -0.03), (0.04, 0.018, -0.07))),
    ("orman", "Orman", "Forest", lambda c: contrast(shift(shift(tone(c, (-0.012, 0.012, 0.004), (0, 0.004, -0.008)), 95, 60, 0.82, -0.03, (-0.02, 0, 0.0)), 25, 30, 1.08), 0.18)),
    ("deniz", "Deniz", "Sea", lambda c: shift(shift(tone(vibrance(c, 0.15), (-0.015, 0.008, 0.025), (-0.008, 0.008, 0.01)), 205, 55, 1.18, 0.0, (-0.03, 0.03, 0.0)), 25, 30, 0.95)),
    ("sonbahar", "Sonbahar", "Autumn", lambda c: contrast(shift(shift(balance(c, 0.03), 95, 60, 0.9, 0.0, (0.13, 0.0, -0.05)), 30, 35, 1.15), 0.15)),
    ("pastel", "Pastel", "Pastel", lambda c: tone(curve(saturate(c, 0.72), (0, 0.08), (0.3, 0.4), (0.7, 0.8), (1, 1)), (0.01, 0.0, 0.015), (0.008, 0, 0.008))),
    ("canli", "Canlı", "Vivid", lambda c: contrast(vibrance(saturate(c, 1.08), 0.35), 0.2)),
    ("sb_notr", "Siyah beyaz", "Black and white", lambda c: contrast(mono(c, 0.3, 0.59, 0.11), 0.12)),
    ("sb_sert", "Sert siyah beyaz", "Hard black and white", lambda c: contrast(mono(c, 0.62, 0.34, 0.04), 0.7)),
    ("sepya", "Sepya", "Sepia", lambda c: duotone(contrast(luma(c), 0.1), (0, (24, 16, 10)), (0.5, (142, 112, 80)), (1, (255, 244, 222)))),
    ("mavi_baski", "Mavi baskı", "Blueprint", lambda c: duotone(contrast(luma(c), 0.15), (0, (8, 22, 48)), (0.5, (62, 116, 156)), (1, (240, 248, 250)))),
]


def main():
    axis = np.linspace(0, 1, SIZE)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], -1).reshape(-1, 3)
    folder = ROOT / "lutlar"
    folder.mkdir(exist_ok=True)
    items = []
    for key, name, english, look in LOOKS:
        table = np.clip(look(grid), 0, 1)
        lines = [f'TITLE "{english}"', f"LUT_3D_SIZE {SIZE}", ""]
        lines += [" ".join(f"{v:.4f}" for v in row) for row in table]
        (folder / f"{key}.cube").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
        items.append(f'ICERIK lut {key} lutlar/{key}.cube "{name}" "{english}"')
    manifest = ["KVLCM_EKLENTI 1", "KIMLIK kivilcim.lutlar", 'AD "Hazır LUT\'lar" "Built-in LUTs"',
                f'ACIKLAMA "{len(LOOKS)} hazır renk görünümü" "{len(LOOKS)} ready-made color looks"', "SURUM 1.0.0", "MOTOR_API 1",
                "KADEME icerik", 'YAYINCI "Kıvılcım"', "LISANS MPL-2.0", "", *items, ""]
    (ROOT / "eklenti.kvlcm-eklenti").write_bytes("\r\n".join(manifest).encode("utf-8"))
    print(f"{len(LOOKS)} LUT yazıldı")


main()
