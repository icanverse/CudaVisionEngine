# Gemini kare gorselini 1920x1080 imzaya genisletir: yanlar odak disi bahce,
# renkli cam dallar ve isik lekeleri (bokeh). Arka plan bilerek bulanik: derinlik araci
# (Fiziksel Katman) icin on/arka ayrimi net olsun.
# Kullanim: python genislet.py <girdi.webp> <cikti.png>
import math
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1920, 1080
SEED = 1907


def main(src, dst):
    rnd = random.Random(SEED)
    im = Image.open(src).convert("RGB")
    # Sag alt kosedeki filigran: cevresindeki bulanik arka planla ort.
    a = np.asarray(im).astype(np.float32)
    patch = Image.fromarray(a[650:753, 600:752].astype(np.uint8)).filter(ImageFilter.GaussianBlur(40))
    pa = np.asarray(patch).astype(np.float32)
    yy, xx = np.mgrid[650:753, 600:752]
    m = np.clip(1.0 - np.hypot(xx - 711, yy - 718) / 52.0, 0, 1)[..., None] ** 0.35
    a[650:753, 600:752] = a[650:753, 600:752] * (1 - m) + pa * m
    im = Image.fromarray(a.astype(np.uint8))

    s = H / im.height
    bw = round(im.width * s)
    bird = im.resize((bw, H), Image.LANCZOS)
    x0 = (W - bw) // 2 + 60

    # Yan dolgu: kenarlari aynala, cok bulandir.
    canvas = Image.new("RGB", (W, H))
    lcol = bird.crop((0, 0, 90, H)).filter(ImageFilter.GaussianBlur(30)).resize((1, H), Image.BOX)
    rcol = bird.crop((bw - 90, 0, bw, H)).filter(ImageFilter.GaussianBlur(30)).resize((1, H), Image.BOX)
    canvas.paste(lcol.resize((x0 + 200, H)), (0, 0))
    canvas.paste(rcol.resize((W - (x0 + bw) + 200, H)), (x0 + bw - 200, 0))
    bg = canvas.filter(ImageFilter.GaussianBlur(60))
    bg = np.asarray(bg).astype(np.float32) / 255.0

    # Renkli cam dallar: odak disi, yanlarda; on ve arka katman.
    def branches(count, blur, alpha, width_range):
        """Kenardan giren, kivrilarak incelen cam dallar; yan surgunleriyle."""
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        palette = [(196, 84, 26), (226, 140, 36), (140, 36, 30), (60, 110, 84), (108, 52, 96)]

        def limb(x, y, ang, wd, steps, col, depth):
            curl = rnd.uniform(-0.035, 0.035)
            pts = [(x, y)]
            for k in range(steps):
                ang += curl + rnd.uniform(-0.015, 0.015)
                x += math.cos(ang) * 12
                y += math.sin(ang) * 12
                pts.append((x, y))
            for i in range(len(pts) - 1):
                t = i / (len(pts) - 1)
                w_ = max(3.0, wd * (1 - 0.8 * t))
                d.line([pts[i], pts[i + 1]], fill=(*col, 255), width=int(w_))
                r = w_ / 2
                d.ellipse((pts[i][0] - r, pts[i][1] - r, pts[i][0] + r, pts[i][1] + r), fill=(*col, 255))
                o = w_ * 0.22                                   # camin parlak kenari
                d.line([(pts[i][0] - o, pts[i][1] - o), (pts[i + 1][0] - o, pts[i + 1][1] - o)],
                       fill=(255, 224, 170, 255), width=max(1, int(w_ * 0.16)))
            if depth > 0:
                for _ in range(2):
                    j = rnd.randint(steps // 4, steps * 3 // 4)
                    t = j / steps
                    limb(pts[j][0], pts[j][1], ang + rnd.choice((-1, 1)) * rnd.uniform(0.6, 1.0),
                         wd * (1 - 0.8 * t) * 0.7, steps // 2, col, depth - 1)

        for i in range(count):
            side = i % 2
            col = rnd.choice(palette)
            if side == 0:
                x, y, ang = -20, rnd.uniform(80, H - 80), rnd.uniform(-0.5, 0.5)
            else:
                x, y, ang = W + 20, rnd.uniform(80, H - 80), math.pi + rnd.uniform(-0.5, 0.5)
            limb(x, y, ang, rnd.uniform(*width_range), rnd.randint(28, 42), col, 1)
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
        arr = np.asarray(layer).astype(np.float32) / 255.0
        return arr[..., :3], arr[..., 3:] * alpha

    def over(base, rgb, al):
        return base * (1 - al) + rgb * al

    rgb, al = branches(6, 16, 0.85, (44, 70))
    bg = over(bg, rgb, al)

    # Bokeh: sicak, yumusak kenarli diskler (eklemeli).
    bok = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(55):
        side = rnd.choice((0, 1))
        cx = rnd.uniform(0, x0 + 40) if side == 0 else rnd.uniform(x0 + bw - 40, W)
        cy = rnd.uniform(0, H)
        r = rnd.uniform(14, 46)
        col = np.array(rnd.choice([(1.0, 0.78, 0.45), (1.0, 0.62, 0.30), (0.85, 0.95, 0.70)]))
        x1, x2 = int(max(cx - r - 3, 0)), int(min(cx + r + 3, W))
        y1, y2 = int(max(cy - r - 3, 0)), int(min(cy + r + 3, H))
        dd = np.hypot(xx[y1:y2, x1:x2] - cx, yy[y1:y2, x1:x2] - cy)
        disc = np.clip((r - dd) / 3.0, 0, 1) * (0.55 + 0.45 * np.clip(dd / r, 0, 1))
        bok[y1:y2, x1:x2] += disc[..., None] * col * rnd.uniform(0.25, 0.55)
    bg = 1 - (1 - bg) * (1 - np.clip(bok, 0, 1))          # ekran karisimi

    # On plan: tek bir cok bulanik dal, sol altta (derinlik katmanlari: on / kus / arka).
    rgb, al = branches(2, 42, 0.6, (90, 130))
    fg_rgb, fg_al = rgb, al

    # Kusu yerlestir, kenarlarini yumusakca kaynastir.
    b = np.asarray(bird).astype(np.float32) / 255.0
    feather = 230
    ramp = np.ones(bw, np.float32)
    ramp[:feather] = np.linspace(0, 1, feather)
    ramp[-feather:] = np.linspace(1, 0, feather)
    ramp = (ramp ** 1.5)[None, :, None]
    region = bg[:, x0:x0 + bw]
    bg[:, x0:x0 + bw] = region * (1 - ramp) + b * ramp

    # On plan dal yalnizca yanlarda kalsin (kusun ustune binmesin).
    keep = np.ones(W, np.float32)
    keep[x0 + 40:x0 + bw - 40] = 0
    keep = np.asarray(Image.fromarray((keep[None, :].repeat(H, 0) * 255).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(60))).astype(np.float32)[..., None] / 255.0
    bg = over(bg, fg_rgb, fg_al * keep)

    # Hafif vinyet ve sicak ton birligi.
    v = 1 - 0.28 * (np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / 1.414) ** 2
    bg = np.clip(bg * v[..., None], 0, 1)
    Image.fromarray((bg * 255 + 0.5).astype(np.uint8)).save(dst, optimize=True)
    print("yazildi:", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
