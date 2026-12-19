# Kivilcim / Sirca imza gorseli ureticisi (1920x1080, 16:9).
#
# Sahne: icinde kor halinde bir kivilcim tasiyan cam kure (Kivilcim + Sirca), etrafinda
# daha kucuk cam kureler, islak tas zemin, alcak ve arkadan gelen gunes, havada
# suzulen kivilcimlar. Uzaklastikca pus ve odak bulanikligi artar, nesneler yukari
# cikar: Fiziksel Katman'in sezgisel derinlik tahmincisinin kullandigi ipuclari
# (odak, pus, dikey konum) bilerek gorselde var, boylece gorsel derinlik ve
# isik araclari icin de test gorseli olur.
#
# Tamamen proseduraldir (dis kaynak yok); ayni tohumla her calistirmada ayni gorsel cikar.
# Kullanim: python imza_uret.py [cikti.png]

import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1920, 1080
RNG = np.random.default_rng(1907)
HERE = Path(__file__).resolve().parent


# ==== Yardimcilar ====

def norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a + (b - a) * t


# ==== Sahne ====

SUN = norm(np.array([-0.38, 0.075, 1.0]))          # alcak, arkadan: uzun gölgeler kameraya dogru
SUN_COL = np.array([1.0, 0.55, 0.22])
ZENITH = np.array([0.012, 0.030, 0.110])            # soguk lacivert: turuncuyla zitlik
HORIZON = np.array([0.95, 0.34, 0.10])
FOG_COL = np.array([0.40, 0.17, 0.08])
EMBER = np.array([1.0, 0.36, 0.04])                 # Sirca turuncusu
EXPOSURE = 0.62

# (merkez, yaricap, renk tonu, kor var mi)
SPHERES = [
    (np.array([0.0, 1.0, 0.0]), 1.0, np.array([1.00, 0.96, 0.92]), True),
    (np.array([-2.35, 0.55, 1.4]), 0.55, np.array([0.90, 0.95, 1.00]), False),
    (np.array([2.05, 0.72, 2.4]), 0.72, np.array([1.00, 0.90, 0.80]), False),
    (np.array([-1.25, 0.30, -1.7]), 0.30, np.array([1.00, 0.93, 0.85]), False),
    (np.array([1.05, 0.24, -2.3]), 0.24, np.array([0.92, 0.96, 1.00]), False),
    (np.array([4.2, 1.25, 7.5]), 1.25, np.array([1.00, 0.92, 0.85]), False),
    (np.array([-4.8, 1.65, 10.5]), 1.65, np.array([0.95, 0.95, 1.00]), False),
]

CAM = np.array([0.0, 1.05, -6.2])
TARGET = np.array([0.0, 0.85, 0.0])
FOV = np.radians(38.0)


def camera_rays():
    fwd = norm(TARGET - CAM)
    right = norm(np.cross(np.array([0.0, 1.0, 0.0]), fwd))
    up = np.cross(fwd, right)
    aspect = W / H
    half = np.tan(FOV / 2.0)
    xs = (np.arange(W) + 0.5) / W * 2.0 - 1.0
    ys = 1.0 - (np.arange(H) + 0.5) / H * 2.0
    gx, gy = np.meshgrid(xs * half * aspect, ys * half)
    d = fwd + gx[..., None] * right + gy[..., None] * up
    return norm(d.reshape(-1, 3)), (fwd, right, up, half)


# ==== Ortam (gok + uzak zemin) ====

def env(d):
    y = d[:, 1]
    t = smoothstep(0.0, 0.32, np.maximum(y, 0.0)) ** 0.55
    sky = mix(HORIZON, ZENITH, t[:, None])
    mu = np.maximum(dot(d, SUN), 0.0)
    sky = sky + SUN_COL * (mu ** 900 * 50.0 + mu ** 40 * 0.55 + mu ** 6 * 0.10)[:, None]
    # Kirilma icinden gorulen zemin: koyu tas, ufka dogru pusa karisir.
    ground = mix(np.array([0.035, 0.030, 0.032]), FOG_COL, np.exp(np.minimum(y, 0.0) * 9.0)[:, None])
    return np.where((y >= 0.0)[:, None], sky, ground)


# ==== Kesisim ====

def hit_spheres(o, d):
    """Her isin icin en yakin kure: (t, indeks). Isabet yoksa t = inf, indeks = -1."""
    n = d.shape[0]
    best_t = np.full(n, np.inf)
    best_i = np.full(n, -1)
    for i, (c, r, _, _) in enumerate(SPHERES):
        oc = o - c
        b = dot(d, oc)
        cc = dot(oc, oc) - r * r
        disc = b * b - cc
        ok = disc > 0.0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t = -b - sq
        ok &= t > 1e-4
        closer = ok & (t < best_t)
        best_t = np.where(closer, t, best_t)
        best_i = np.where(closer, i, best_i)
    return best_t, best_i


def soft_shadow(p):
    """Gunese dogru yumusak gölge: isinin kure merkezine en yakin gectigi mesafeden."""
    s = np.ones(p.shape[0])
    for c, r, _, _ in SPHERES:
        pc = c - p
        along = dot(pc, SUN)
        closest = np.linalg.norm(pc - along[:, None] * SUN, axis=-1)
        pen = r * (0.10 + 0.06 * np.maximum(along, 0.0))   # uzaklastikca yumusar
        occ = smoothstep(r + pen, r - pen, closest) * (along > 0.0)
        s *= 1.0 - 0.88 * occ
    return s


# ==== Cam golgelendirme ====

def shade_glass(p, d, idx):
    out = np.zeros_like(p)
    for i, (c, r, tint, core) in enumerate(SPHERES):
        m = idx == i
        if not np.any(m):
            continue
        P, D = p[m], d[m]
        N = (P - c) / r
        cosi = np.clip(-dot(D, N), 0.0, 1.0)
        F = 0.04 + 0.96 * (1.0 - cosi) ** 5
        R = D + 2.0 * cosi[:, None] * N
        refl = env(R)

        eta = 1.0 / 1.5
        k = 1.0 - eta * eta * (1.0 - cosi * cosi)
        T = norm(eta * D + (eta * cosi - np.sqrt(np.maximum(k, 0.0)))[:, None] * N)
        t_exit = np.maximum(-2.0 * dot(T, P - c), 0.0)
        Q = P + t_exit[:, None] * T
        Nq = (Q - c) / r
        cos2 = dot(T, Nq)
        eta2 = 1.5
        k2 = 1.0 - eta2 * eta2 * (1.0 - cos2 * cos2)
        Tout = eta2 * T + (np.sqrt(np.maximum(k2, 0.0)) - eta2 * cos2)[:, None] * Nq
        tir = k2 < 0.0
        Tout = np.where(tir[:, None], T - 2.0 * cos2[:, None] * Nq, Tout)
        absorb = np.exp(-0.30 * t_exit)[:, None]
        trans = env(norm(Tout)) * tint * absorb

        glow = 0.0
        if core:
            s = np.clip(dot(c - P, T), 0.0, t_exit)
            dist = np.linalg.norm(P + s[:, None] * T - c, axis=-1) / r
            glow = (EMBER * (np.exp(-(dist / 0.15) ** 2) * 8.0 + np.exp(-(dist / 0.45) ** 2) * 1.4)[:, None]
                    + np.array([1.0, 0.78, 0.45]) * (np.exp(-(dist / 0.05) ** 2) * 9.0)[:, None])

        spec = SUN_COL * (np.maximum(dot(R, SUN), 0.0) ** 600 * 45.0)[:, None]
        rim = EMBER * ((1.0 - cosi) ** 3 * 0.25)[:, None]
        out[m] = F[:, None] * refl + (1.0 - F)[:, None] * (trans + glow) + spec + rim
    return out


# ==== Zemin ====

def floor_albedo(p):
    x, z = p[:, 0], p[:, 2]
    tile = 1.6
    gx = np.abs((x / tile) % 1.0 - 0.5)
    gz = np.abs((z / tile) % 1.0 - 0.5)
    grout = smoothstep(0.47, 0.495, np.maximum(gx, gz))
    n = (np.sin(x * 1.7 + np.sin(z * 0.9)) * np.sin(z * 2.3 + x * 0.4) * 0.5 + 0.5)
    base = mix(np.array([0.050, 0.046, 0.050]), np.array([0.085, 0.072, 0.068]), n[:, None])
    return base * (1.0 - 0.55 * grout)[:, None]


def shade_floor(p, d):
    up = np.array([0.0, 1.0, 0.0])
    x, z = p[:, 0], p[:, 2]
    # Islak yuzeyin hafif dalgasi: yansimayi canli kilar.
    nrm = norm(np.stack([np.sin(z * 6.0 + x * 2.0) * 0.0035, np.ones_like(x),
                         np.sin(x * 5.0 - z * 3.0) * 0.0035], axis=-1))
    alb = floor_albedo(p)
    ndl = np.maximum(dot(nrm, SUN), 0.0)
    shadow = soft_shadow(p)
    diffuse = alb * (np.array([0.05, 0.08, 0.16]) + SUN_COL * 3.2 * (ndl * shadow)[:, None])

    # Kordan zemine dusen sicak isik (ana kurenin icinden).
    c0 = SPHERES[0][0]
    dc = np.linalg.norm(p - np.array([c0[0], 0.0, c0[2]]), axis=-1)
    diffuse += alb * EMBER * (6.0 / (1.0 + dc * dc * 1.4))[:, None]

    cosv = np.clip(-dot(d, nrm), 0.0, 1.0)
    F = 0.05 + 0.75 * (1.0 - cosv) ** 5
    R = d - 2.0 * dot(d, nrm)[:, None] * nrm
    tr, ir = hit_spheres(p + nrm * 1e-3, R)
    refl = env(R)
    hit = ir >= 0
    if np.any(hit):
        refl[hit] = shade_glass(p[hit] + tr[hit, None] * R[hit], R[hit], ir[hit])
    return diffuse * (1.0 - F)[:, None] + refl * (F * 0.9 + 0.08)[:, None]


# ==== Kivilcimlar ====

def splat_sparks(img, depth, basis, focus):
    fwd, right, up, half = basis
    aspect = W / H
    n = 340
    # Cogu ana kurenin cevresinden yukari dogru savrulur, bir kismi tum sahneye dagilir.
    burst = RNG.random(n) < 0.65
    ang = RNG.random(n) * 2.0 * np.pi
    rad = RNG.random(n) ** 0.6 * 2.6
    pos = np.where(burst[:, None],
                   np.stack([np.cos(ang) * rad, 1.0 + RNG.random(n) ** 1.6 * 3.2, np.sin(ang) * rad * 0.8], -1),
                   np.stack([RNG.uniform(-7, 7, n), RNG.uniform(0.1, 4.5, n), RNG.uniform(-4, 14, n)], -1))
    vel = np.stack([np.cos(ang) * 0.25 + RNG.normal(0, 0.15, n), RNG.uniform(0.35, 1.0, n),
                    np.sin(ang) * 0.2 + RNG.normal(0, 0.1, n)], -1)
    vel *= RNG.uniform(0.08, 0.30, n)[:, None]
    temp = RNG.random(n)
    heat = RNG.uniform(0.6, 3.5, n) * np.where(burst, 1.0, 0.55)

    def project(q):
        rel = q - CAM
        zc = rel @ fwd
        sx = (rel @ right) / (zc * half * aspect)
        sy = (rel @ up) / (zc * half)
        return (sx * 0.5 + 0.5) * W, (0.5 - sy * 0.5) * H, zc

    yy, xx = np.mgrid[-24:25, -24:25]
    for i in range(n):
        # Iz ekranda kac piksel tutuyorsa o kadar ornek: noktali degil surekli cizgi.
        hx, hy, _ = project(pos[i][None, :])
        tx, ty, _ = project((pos[i] - vel[i])[None, :])
        length = float(np.hypot(hx[0] - tx[0], hy[0] - ty[0]))
        steps = int(np.clip(np.ceil(length / 0.7), 2, 90))
        for s in range(steps):
            q = pos[i] - vel[i] * (s / steps)
            px, py, zc = project(q[None, :])
            px, py, zc = float(px[0]), float(py[0]), float(zc[0])
            if zc < 0.5 or not (-30 < px < W + 30 and -30 < py < H + 30):
                continue
            ix, iy = int(px), int(py)
            if 0 <= ix < W and 0 <= iy < H and depth[iy, ix] < zc - 0.05:
                continue   # nesnenin arkasinda
            coc = 46.0 * abs(1.0 / zc - 1.0 / focus)
            rad_px = min(max(0.65, coc), 9.0) * (1.0 - 0.25 * s / steps)
            fade = (1.0 - s / steps) ** 1.5
            fog = np.exp(-zc * 0.035)
            col = mix(np.array([1.0, 0.42, 0.07]), np.array([1.0, 0.86, 0.55]), temp[i])
            # Odak disindaki kivilcim enerjisini korur, yayilir: bokeh.
            amp = heat[i] * fade * fog * (5.0 + 30.0 / steps) / max(1.0, rad_px * rad_px) ** 0.85
            amp *= 1.0 if s == 0 else 0.45   # basi parlak, iz sonuk
            g = np.exp(-((xx + ix - px) ** 2 + (yy + iy - py) ** 2) / (2.0 * rad_px * rad_px))
            x0, x1 = max(ix - 24, 0), min(ix + 25, W)
            y0, y1 = max(iy - 24, 0), min(iy + 25, H)
            if x0 >= x1 or y0 >= y1:
                continue
            gs = g[y0 - (iy - 24):y1 - (iy - 24), x0 - (ix - 24):x1 - (ix - 24)]
            img[y0:y1, x0:x1] += gs[..., None] * col * amp


# ==== Goruntu sonrasi ====

def box_axis(a, r, axis):
    # Kayan toplamla kutu bulaniklik; kenarlar tekrarlanarak doldurulur.
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def blur(img, sigma):
    # Uc gecisli kutu bulaniklik ~ Gauss (motordaki maske yumusatmasiyla ayni yaklasim).
    if sigma <= 0.01:
        return img
    r = max(1, int(round((np.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0)))
    out = img
    for _ in range(3):
        out = box_axis(box_axis(out, r, 0), r, 1)
    return out


def depth_of_field(img, depth, focus):
    coc = np.clip(46.0 * np.abs(1.0 / depth - 1.0 / focus), 0.0, 9.0)
    sigmas = [0.0, 1.2, 2.6, 4.5, 7.0, 9.0]
    levels = [blur(img, s) for s in sigmas]
    out = np.zeros_like(img)
    for a in range(len(sigmas) - 1):
        s0, s1 = sigmas[a], sigmas[a + 1]
        w = np.clip((coc - s0) / (s1 - s0), 0.0, 1.0)
        inside = (coc >= s0) & (coc <= s1 if a == len(sigmas) - 2 else coc < s1)
        out = np.where(inside[..., None], mix(levels[a], levels[a + 1], w[..., None]), out)
    return out


def aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kivilcim_imza_1080p.png"
    dirs, basis = camera_rays()
    n = dirs.shape[0]
    o = np.broadcast_to(CAM, (n, 3))

    color = env(dirs)
    depth = np.full(n, 1e3)

    t_s, i_s = hit_spheres(o, dirs)
    t_f = np.where(dirs[:, 1] < -1e-4, -CAM[1] / np.minimum(dirs[:, 1], -1e-4), np.inf)

    floor = (t_f < t_s) & np.isfinite(t_f)
    sph = (i_s >= 0) & ~floor
    if np.any(floor):
        pf = CAM + t_f[floor, None] * dirs[floor]
        color[floor] = shade_floor(pf, dirs[floor])
        depth[floor] = t_f[floor]
    if np.any(sph):
        ps = CAM + t_s[sph, None] * dirs[sph]
        color[sph] = shade_glass(ps, dirs[sph], i_s[sph])
        depth[sph] = t_s[sph]

    # Pus: uzaklik arttikca ufuk rengine karisir (derinlik ipucu).
    hit_any = depth < 1e3
    fog = 1.0 - np.exp(-np.where(hit_any, depth, 0.0) * 0.030)
    color = np.where(hit_any[:, None], mix(color, FOG_COL, fog[:, None]), color)

    img = color.reshape(H, W, 3)
    depth = depth.reshape(H, W)
    focus = 5.15
    img = depth_of_field(img, depth, focus) * EXPOSURE
    splat_sparks(img, depth, basis, focus)

    # Parlama (bloom): yalnizca cok parlak alanlar genis yayilir.
    bright = np.maximum(img - 1.2, 0.0)
    img = img + blur(bright, 6.0) * 0.35 + blur(bright, 22.0) * 0.30 + blur(bright, 60.0) * 0.18

    # Vinyet + ton esleme + gama + ince gren.
    yy, xx = np.mgrid[0:H, 0:W]
    v = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    img *= (1.0 - 0.28 * v ** 1.4)[..., None]
    img = aces(img) ** (1.0 / 2.2)
    img += RNG.normal(0.0, 0.006, img.shape)

    out = Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    out.save(out_path, optimize=True)
    print(f"[ImzaUret] Yazildi: {out_path} ({W}x{H})")


if __name__ == "__main__":
    main()
