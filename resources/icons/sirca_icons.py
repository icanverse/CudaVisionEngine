"""Sirca 'Cam Tuy' ikon seti - kaynak tanimlari.

Kurallar:
  - 24x24 izgara, cizim ~2 birim kenar boslugu icinde
  - Tek renk (beyaz); renk/durum kodda ImGui tint ile verilir
  - Likit cizgi: kalinligi degisen konturlar (swell / lin profilleri)
  - Kus dili: gaga oklar, tuy uclari, kanat kavisleri, kirlangic kuyrugu
  - Cam dolgu: kapali sekillerde %14 opaklik, cizgilerin disina tasmaz
"""
import math

from svgpathtools import parse_path

# Ornekleme yogunlugu: her konturda bu kadar noktadan cokgen uretilir
N = 64


def prof(kind, t, a, b):
    if kind == "swell":
        return a * (0.3 + 0.7 * math.sin(math.pi * t) ** 0.8)
    if kind == "flat":
        return a
    if kind == "lin":
        return a + (b - a) * t ** 0.85
    raise ValueError(kind)


def taper(d, kind, a, b=0.0):
    path = parse_path(d)
    pts, nrm = [], []
    for i in range(N + 1):
        t = i / N
        try:
            T = path.ilength(path.length() * t) if 0 < t < 1 else t
        except Exception:
            T = t
        p = path.point(T)
        lo, hi = max(0.0, T - 1e-3), min(1.0, T + 1e-3)
        dv = path.point(hi) - path.point(lo)
        m = abs(dv) or 1.0
        pts.append(p)
        nrm.append(complex(-dv.imag / m, dv.real / m))
    left, right = [], []
    for i in range(N + 1):
        w = prof(kind, i / N, a, b) / 2
        left.append(pts[i] + nrm[i] * w)
        right.append(pts[i] - nrm[i] * w)
    poly = left + right[::-1]
    s = "M" + " L".join(f"{q.real:.2f} {q.imag:.2f}" for q in poly) + "Z"
    w0, w1 = prof(kind, 0, a, b) / 2, prof(kind, 1, a, b) / 2
    out = f'<path d="{s}"/>'
    for p, r in ((pts[0], w0), (pts[-1], w1)):
        if r > 0.05:
            out += f'<circle cx="{p.real:.2f}" cy="{p.imag:.2f}" r="{r:.2f}"/>'
    return out


def beak(x, y, ang, s):
    A = math.radians(ang)
    ca, sa = math.cos(A), math.sin(A)

    def T(u, v):
        return f"{x + u * ca - v * sa:.2f} {y + u * sa + v * ca:.2f}"

    return (f'<path d="M{T(0, 0)} L{T(-s * 1.45, -s)} '
            f'Q{T(-s * 0.8, 0)} {T(-s * 1.45, s)} Z"/>')


def circ(cx, cy, r):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}"/>'


RING = "M10.5 3.5 A7 7 0 1 1 10.49 3.5"
LOCK = ("M6 11 H18 A1.6 1.6 0 0 1 19.6 12.6 V19.4 A1.6 1.6 0 0 1 18 21 "
        "H6 A1.6 1.6 0 0 1 4.4 19.4 V12.6 A1.6 1.6 0 0 1 6 11 Z")
TIP = ("M12.4 11.6 C14.3 13.1 14 16 11.5 17.8 C9.2 19.6 5.6 20.9 2.8 20.8 "
       "C4.4 19.3 4.8 16.9 6.4 14.8 C8 12.6 10.5 10.3 12.4 11.6 Z")

def fork(x, y, ang, ln, spread=24, w=1.6):
    """Kirlangic kuyrugu: (x,y)'den ang yonunde ikiye ayrilan iki sivri tuy."""
    out = ""
    for s in (-spread, spread):
        A = math.radians(ang + s)
        ex, ey = x + ln * math.cos(A), y + ln * math.sin(A)
        out += taper(f"M{x} {y} L{ex:.2f} {ey:.2f}", "lin", w, 0.25)
    return out


GLASS_OPACITY = 0.14


def glass(d):
    return f'<path d="{d}" fill-opacity="{GLASS_OPACITY}"/>'


def solid(d):
    return f'<path d="{d}"/>'


def mirror_x(body):
    return f'<g transform="matrix(-1 0 0 1 24 0)">{body}</g>'


def rotate(body, deg):
    return f'<g transform="rotate({deg} 12 12)">{body}</g>'


def arrow(x1, y1, x2, y2, head=2.4, w=2.2):
    """Govdesi kuyruktan basa kalinlasan, ucu gaga olan ok."""
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
    ln = math.hypot(x2 - x1, y2 - y1)
    k = (ln - head * 1.1) / ln
    sx, sy = x1 + (x2 - x1) * k, y1 + (y2 - y1) * k
    return taper(f"M{x1} {y1} L{sx:.2f} {sy:.2f}", "lin", 0.5, w) + beak(x2, y2, ang, head)


def drop(cx, cy, r, ang=-90):
    """Damla: yuvarlak govde + verilen yone sivrilen kuyruk."""
    A = math.radians(ang)
    tx, ty = cx + math.cos(A) * r * 2.3, cy + math.sin(A) * r * 2.3
    return circ(cx, cy, r) + taper(f"M{cx} {cy} L{tx:.2f} {ty:.2f}", "lin", r * 1.9, 0.15)


def rrect(x, y, w, h, r):
    return (f"M{x + r} {y} H{x + w - r} A{r} {r} 0 0 1 {x + w} {y + r} V{y + h - r} "
            f"A{r} {r} 0 0 1 {x + w - r} {y + h} H{x + r} A{r} {r} 0 0 1 {x} {y + h - r} "
            f"V{y + r} A{r} {r} 0 0 1 {x + r} {y} Z")


def plate(d, w=1.5):
    return glass(d) + taper(d, "flat", w)


def tray():
    return taper("M3.5 14 V18.4 Q3.5 20.5 5.6 20.5 H18.4 Q20.5 20.5 20.5 18.4 V14", "swell", 2.4)


# ---------------------------------------------------------------- temel motifler
def m_undo():
    return (taper("M21 20.4 C21.2 12.4 15.6 8.4 7 9", "lin", 0.4, 2.6)
            + taper("M17.2 20.6 C17.2 14.6 13.6 11.2 7.6 10.8", "lin", 0.4, 1.6)
            + taper("M13.4 19.6 C13 15.6 10.8 13.2 8.2 12.4", "lin", 0.4, 1.2)
            + beak(2.8, 9.4, 180, 3.0))


def m_turn():
    # Tuval dondurme: cam levha + etrafinda gagali kanat kavsi
    return (plate(rrect(9, 9, 10, 10, 1.6))
            + taper("M15.5 4.6 C10.4 2.4 4.6 5.2 3.8 11.6", "lin", 0.5, 2.4)
            + taper("M13.4 6.6 C10 6 6.6 8 6.2 11.6", "lin", 0.4, 1.3)
            + beak(17.8, 6.2, 22, 2.5))


def m_lens(extra):
    return (glass(RING + " Z") + taper(RING, "flat", 1.6)
            + taper("M15.7 15.7 L19.2 19.2", "lin", 2.8, 1.6)
            + fork(19.2, 19.2, 45, 3.4, 24, 1.6) + extra)


def m_mirror():
    left = "M10.6 5 L10.6 19 L3 19 Z"
    right = "M13.4 5 L13.4 19 L21 19 Z"
    return (plate(left) + taper(right, "flat", 1.5)
            + circ(12, 3.4, 1.0) + circ(12, 8.2, 1.0) + circ(12, 13, 1.0) + circ(12, 17.8, 1.0) + circ(12, 21.6, 0.8))


def m_layer_plate(y=0.0):
    d = f"M12 {3 + y} L21 {8 + y} L12 {13 + y} L3 {8 + y} Z"
    return glass(d) + taper(d, "flat", 1.5)


def m_floppy():
    body = "M5 3.5 H16.2 L20.5 7.8 V18.5 Q20.5 20.5 18.5 20.5 H5.5 Q3.5 20.5 3.5 18.5 V5 Q3.5 3.5 5 3.5 Z"
    return (plate(body)
            + taper("M7.5 3.8 V8 H15 V3.8", "swell", 1.7)
            + taper("M7 20.2 V14 H17 V20.2", "swell", 1.7))


def m_text_t(s=1.0, dx=0.0, dy=0.0):
    def P(x, y):
        return f"{dx + 12 + (x - 12) * s:.2f} {dy + 12 + (y - 12) * s:.2f}"
    return (taper(f"M{P(3.4, 3.6)} Q{P(6, 6.4)} {P(12, 5.6)} Q{P(18, 6.4)} {P(20.6, 3.6)}", "swell", 2.7 * max(s, .7))
            + taper(f"M{P(12, 5.6)} L{P(12, 18.4)}", "lin", 2.8 * max(s, .7), 1.4 * max(s, .7))
            + fork(float(P(12, 18.4).split()[0]), float(P(12, 18.4).split()[1]), 90, 3.2 * s, 22, 1.4 * max(s, .7)))


ICONS = {
    # ------------------------------------------------ base
    "copy": lambda: (taper("M8 6.5 V5 Q8 3.5 9.5 3.5 H19 Q20.5 3.5 20.5 5 V14.5 Q20.5 16 19 16 H17.5", "swell", 1.9)
                     + plate(rrect(3.5, 8, 12.5, 12.5, 1.8))),
    "delete": lambda: (taper("M3 6.2 Q12 4.4 21 6.2", "swell", 2.4)
                       + taper("M9 5 Q9 2.8 12 2.8 Q15 2.8 15 5", "swell", 1.5)
                       + plate("M5.4 8 H18.6 L17.4 19.4 Q17.2 21 15.6 21 H8.4 Q6.8 21 6.6 19.4 Z")
                       + taper("M10 11 L10.3 17.6", "lin", 1.5, 0.4) + taper("M14 11 L13.7 17.6", "lin", 1.5, 0.4)),
    "folder": lambda: (plate("M3 6 Q3 4 5 4 H9.2 L11.4 6.4 H19 Q21 6.4 21 8.4 V18 Q21 20 19 20 H5 Q3 20 3 18 Z")
                       + taper("M3.4 10 Q12 8.6 20.6 10", "swell", 1.8)),
    "download": lambda: tray() + arrow(12, 2.6, 12, 16.4, 2.6),
    "export": lambda: (taper("M10.5 4.5 H6 Q3.5 4.5 3.5 7 V18 Q3.5 20.5 6 20.5 H17 Q19.5 20.5 19.5 18 V13.5", "swell", 2.2)
                       + arrow(9.6, 14.4, 20.8, 3.2, 2.6)),
    "file": lambda: (plate("M6 2.8 H14 L19.5 8.3 V19 Q19.5 21.2 17.3 21.2 H6.7 Q4.5 21.2 4.5 19 V4.3 Q4.5 2.8 6 2.8 Z")
                     + taper("M13.8 3 V8.5 H19.3", "swell", 1.6)
                     + taper("M8 13 Q12 12.2 16 13", "swell", 1.5) + taper("M8 16.6 Q11 15.9 14 16.6", "swell", 1.5)),
    "hori3dot": lambda: drop(4.8, 13, 2.0, -125) + drop(12, 13, 2.0, -125) + drop(19.2, 13, 2.0, -125),
    "import": lambda: (taper("M13.5 4.5 H18 Q20.5 4.5 20.5 7 V18 Q20.5 20.5 18 20.5 H7 Q4.5 20.5 4.5 18 V13.5", "swell", 2.2)
                       + arrow(2.8, 3.2, 13.4, 13.8, 2.6)),
    "recently": lambda: (taper("M4.8 8.2 C7 3.6 13.4 2 17.8 5.2 C22.2 8.4 22.4 15.4 18.2 18.8 C14.4 21.8 8.4 21.4 5.2 17.4", "lin", 0.5, 2.4)
                         + beak(3.6, 5.4, -110, 2.5)
                         + taper("M12.4 7.6 L12.4 12.4", "lin", 0.8, 2.2) + taper("M12.4 12.4 L15.6 14.4", "lin", 2.2, 0.6)
                         + circ(12.4, 12.4, 1.3)),
    "save": m_floppy,
    "oversave": lambda: (m_floppy()
                         + f'<g transform="translate(5.5 -5.5)">{taper("M17.8 3.6 C15 6 12.6 9.2 10.8 12.6", "swell", 2.6)}'
                         f'{taper("M11.4 11.4 L9.2 14.8", "lin", 1.6, 0.3)}</g>'),
    "share": lambda: (taper("M7.4 11 L15.8 6.4", "lin", 1.8, 0.6) + taper("M7.4 13 L15.8 17.6", "lin", 1.8, 0.6)
                      + glass("M17.6 2.8 A2.8 2.8 0 1 1 17.59 2.8 Z") + circ(17.6, 5.6, 1.9)
                      + glass("M17.6 15.6 A2.8 2.8 0 1 1 17.59 15.6 Z") + circ(17.6, 18.4, 1.9)
                      + circ(5.4, 12, 2.6)),
    "star": lambda: plate("M12 2.4 Q13.3 8 15.4 8.6 Q19.4 8.8 21.6 9.4 Q17.4 12.2 16.8 14.4 Q17.8 18.6 18 21.4 "
                          "Q14 18.4 12 18.4 Q10 18.4 6 21.4 Q6.2 18.6 7.2 14.4 Q6.6 12.2 2.4 9.4 Q4.6 8.8 8.6 8.6 "
                          "Q10.7 8 12 2.4 Z", 1.6),
    "upload": lambda: tray() + arrow(12, 16, 12, 2.4, 2.6),
    "ver3dot": lambda: drop(11, 5.2, 2.0, -35) + drop(11, 12.2, 2.0, -35) + drop(11, 19.2, 2.0, -35),
    # ------------------------------------------------ top toolbox
    "undo": m_undo,
    "redo": lambda: mirror_x(m_undo()),
    "turn_left": m_turn,
    "turn_right": lambda: mirror_x(m_turn()),
    "zoom_in": lambda: m_lens(taper("M10.5 7.4 L10.5 13.6", "swell", 1.9) + taper("M7.4 10.5 L13.6 10.5", "swell", 1.9)),
    "zoom_out": lambda: m_lens(taper("M7.4 10.5 L13.6 10.5", "swell", 1.9)),
    "mirror_horizontal": m_mirror,
    "mirror_vertical": lambda: rotate(m_mirror(), 90),
    # ------------------------------------------------ shapes
    "circle": lambda: (glass("M12 3.6 A8.4 8.4 0 1 1 11.99 3.6 Z")
                       + taper("M5 7.4 A8.4 8.4 0 1 1 3.8 13.6", "swell", 2.6)),
    "line": lambda: taper("M4 20 Q10 13 20 4", "swell", 2.8),
    "square": lambda: (glass(rrect(4, 4, 16, 16, 2.4))
                       + taper("M4.4 9 V6.4 Q4.4 4 6.8 4 H17.6 Q20 4 20 6.4 V17.6 Q20 20 17.6 20 H6.4 Q4 20 4 17.6 V12.4",
                               "swell", 2.4)),
    "vector": lambda: (taper("M3.6 19.4 C6 9 14 13 20.4 4.6", "swell", 2.0)
                       + plate(rrect(2, 17.8, 3.4, 3.4, 0.8), 1.2) + plate(rrect(18.8, 3, 3.4, 3.4, 0.8), 1.2)
                       + taper("M11.4 12.6 L16.6 9.6", "lin", 0.5, 1.2) + circ(16.8, 9.5, 1.2)),
    # ------------------------------------------------ brush & text bars
    "erase": lambda: (plate("M13.2 3.6 L20.4 10.8 L11.6 19.6 L7.2 19.6 L3.6 16 Z")
                      + taper("M8.6 8.2 L15.8 15.4", "swell", 1.7)
                      + taper("M11.6 20.6 Q16 19.8 21 20.6", "lin", 2.2, 0.3)),
    "text_size": lambda: (_t_small() + arrow(19.4, 13.2, 19.4, 3, 2.0, 1.6) + arrow(19.4, 10.8, 19.4, 21, 2.0, 1.6)),
    "text_color": lambda: (m_text_t(0.74, -1.6, -2.6) + drop(18.4, 18.6, 2.4, -90)),
    # ------------------------------------------------ left toolbox
    "brush": lambda: (taper("M19.6 4.4 C16.8 6.8 14.4 9.4 12.4 11.8", "lin", 0.7, 2.4)
                      + fork(19.6, 4.4, -40, 3.4, 26, 1.3)
                      + glass(TIP) + taper(TIP, "swell", 1.8) + circ(10.2, 14.4, 1.05)),
    "color": lambda: (taper("M16.6 7.4 L6.4 17.6", "swell", 2.4)
                      + beak(4.2, 19.8, 135, 2.0)
                      + plate("M14.4 5.2 L18.8 9.6 L21 7.4 Q22.4 6 21 4.6 L19.4 3 Q18 1.6 16.6 3 Z", 1.5)
                      + taper("M13 4.4 L19.6 11", "lin", 1.8, 1.8)),
    "crop": lambda: (taper("M6.5 2.5 V17.5 H21.5", "swell", 2.7) + taper("M2.5 6.5 H17.5 V21.5", "swell", 2.7)),
    "move": lambda: (taper("M12 10 L12 5.4", "lin", 0.7, 2.1) + taper("M12 14 L12 18.6", "lin", 0.7, 2.1)
                     + taper("M10 12 L5.4 12", "lin", 0.7, 2.1) + taper("M14 12 L18.6 12", "lin", 0.7, 2.1)
                     + beak(12, 2.2, -90, 2.3) + beak(12, 21.8, 90, 2.3)
                     + beak(2.2, 12, 180, 2.3) + beak(21.8, 12, 0, 2.3) + circ(12, 12, 1.8)),
    "select_region_free": lambda: (glass("M12 3.4 C17.6 3.4 21 6.4 21 9.8 C21 13.4 16.8 15.6 11.6 15.6 C6.6 15.6 3 13.4 3 9.8 C3 6.2 6.8 3.4 12 3.4 Z")
                                   + taper("M8 15 C4.6 14 3 12.2 3 9.8 C3 6.2 6.8 3.4 12 3.4 C17.6 3.4 21 6.4 21 9.8 C21 13.4 16.8 15.6 11.6 15.6",
                                           "swell", 2.2)
                                   + taper("M8 15 C6.2 16.6 7.6 18.6 6 21", "lin", 1.8, 0.3) + circ(8, 15, 1.5)),
    "select_region_rectangle": lambda: (glass(rrect(3.5, 3.5, 17, 17, 1.6))
                                        + taper("M3.5 8.4 V5 Q3.5 3.5 5 3.5 H8.4", "swell", 2.2) + taper("M15.6 3.5 H19 Q20.5 3.5 20.5 5 V8.4", "swell", 2.2)
                                        + taper("M20.5 15.6 V19 Q20.5 20.5 19 20.5 H15.6", "swell", 2.2) + taper("M8.4 20.5 H5 Q3.5 20.5 3.5 19 V15.6", "swell", 2.2)
                                        + taper("M10.4 3.5 H13.6", "swell", 1.8) + taper("M10.4 20.5 H13.6", "swell", 1.8)
                                        + taper("M3.5 10.4 V13.6", "swell", 1.8) + taper("M20.5 10.4 V13.6", "swell", 1.8)),
    "text": lambda: m_text_t(),
    # ------------------------------------------------ right toolbox
    "contrast": lambda: (taper("M12 2.8 A9.2 9.2 0 1 1 11.99 2.8", "flat", 1.6)
                         + solid("M12 2.8 C8.6 6 15.4 9.4 12 12 C8.6 14.6 15.4 18 12 21.2 A9.2 9.2 0 0 1 12 2.8 Z")
                         + glass("M12 2.8 A9.2 9.2 0 0 1 12 21.2 C15.4 18 8.6 14.6 12 12 C15.4 9.4 8.6 6 12 2.8 Z")),
    "temperature": lambda: (plate("M9.6 14.4 V5.2 Q9.6 2.6 12 2.6 Q14.4 2.6 14.4 5.2 V14.4 A4.4 4.4 0 1 1 9.6 14.4 Z", 1.5)
                            + circ(12, 17.8, 2.2) + taper("M12 16 L12 8.2", "lin", 2.0, 0.6)
                            + taper("M16.6 6 L19.4 6", "lin", 1.5, 0.3) + taper("M16.6 9.4 L19 9.4", "lin", 1.4, 0.3)),
    # ------------------------------------------------ layers panel
    "layer_todown": lambda: (m_layer_plate(-0.6) + taper("M2.8 12.4 Q8 16 12 15.6", "lin", 2.4, 0.5)
                             + arrow(18.2, 11.8, 18.2, 21.6, 2.4, 2.0)),
    "layers": lambda: (m_layer_plate()
                       + taper("M2.8 12.4 Q12 19.4 21.6 11.6", "lin", 2.6, 0.4)
                       + taper("M2.8 16.6 Q12 23.6 21.6 15.8", "lin", 2.6, 0.4)),
    "layers_add": lambda: (m_layer_plate(-0.6) + taper("M2.8 12.4 Q7 15.6 11 16", "lin", 2.4, 0.5)
                           + taper("M18 13.4 L18 21.4", "swell", 2.2) + taper("M14 17.4 L22 17.4", "swell", 2.2)),
    "lock": lambda: (glass(LOCK) + taper(LOCK, "flat", 1.5)
                     + taper("M8 11 V8 A4 4 0 0 1 16 8 V11", "swell", 2.4)
                     + circ(12, 15, 1.35) + taper("M12 15.4 L12 18.4", "lin", 1.6, 0.3)),
    "union": lambda: (glass("M9 5 A6.6 6.6 0 1 1 8.99 5 Z") + glass("M15 5.4 A6.6 6.6 0 1 1 14.99 5.4 Z")
                      + taper("M9 5 A6.6 6.6 0 1 0 9.01 5", "flat", 1.5)
                      + taper("M15 5.4 A6.6 6.6 0 1 1 14.99 5.4", "flat", 1.5)),
    "visible": lambda: (taper("M2.4 13 C6 6.8 14 5.6 18.6 9.2", "swell", 2.2)
                        + taper("M2.4 13 C7 17.6 14.4 18 18.6 13.6", "swell", 1.6)
                        + solid("M17.6 8.6 C20.4 8.8 22.6 10.4 23 12.8 C21.6 12 20.2 12 18.6 13.8 Z")
                        + glass("M11.4 8 A4 4 0 1 1 11.39 8 Z") + circ(11.4, 12, 2.3)),
}


def _t_small():
    return m_text_t(0.78, -3.2, 0)


# Kod tarafindaki Icon enum'u ile dosya adlari esleşmesi
ENUM_ORDER = [
    ("Copy", "copy"), ("Delete", "delete"), ("Folder", "folder"), ("Download", "download"),
    ("Export", "export"), ("File", "file"), ("Horizontal_3_Dot", "hori3dot"), ("Import", "import"),
    ("Recently", "recently"), ("Save", "save"), ("Oversave", "oversave"), ("Share", "share"),
    ("Star", "star"), ("Upload", "upload"), ("Vertical_3_Dot", "ver3dot"),
    ("Undo", "undo"), ("Redo", "redo"), ("Turn_Left", "turn_left"), ("Turn_Right", "turn_right"),
    ("Zoom_In", "zoom_in"), ("Zoom_Out", "zoom_out"), ("Mirror_Horizontal", "mirror_horizontal"),
    ("Mirror_Vertical", "mirror_vertical"),
    ("Circle", "circle"), ("Line", "line"), ("Square", "square"), ("Vector", "vector"),
    ("Erase", "erase"), ("Text_Size", "text_size"), ("Text_Color", "text_color"),
    ("Brush", "brush"), ("Color", "color"), ("Crop", "crop"), ("Move", "move"),
    ("Select_Region_Free", "select_region_free"), ("Select_Region_Rectangle", "select_region_rectangle"),
    ("Text", "text"),
    ("Contrast", "contrast"), ("Temperature", "temperature"),
    ("Layers_toDown", "layer_todown"), ("Layers", "layers"), ("Layers_Add", "layers_add"),
    ("Lock", "lock"), ("Union", "union"), ("Visible", "visible"),
]


# ================================================================ ek ikonlar
def _sliders(k1, k2, k3):
    out = ""
    for y, k in ((6, k1), (12, k2), (18, k3)):
        out += taper(f"M3 {y} H21", "swell", 1.7) + circ(k, y, 2.3)
    return out


def _align(lines, side):
    """side: 'l' sola dayali (sag uc incelir), 'r' saga dayali, 'c' ortali."""
    out = ""
    for y, a, b in lines:
        if side == "l":
            out += taper(f"M{a} {y} H{b}", "lin", 2.4, 0.6)
        elif side == "r":
            out += taper(f"M{b} {y} H{a}", "lin", 2.4, 0.6)
        else:
            out += taper(f"M{a} {y} H{b}", "swell", 2.4)
    return out


def _two_rects(a_glass, b_glass):
    A, B = rrect(3, 3, 12.5, 12.5, 2), rrect(8.5, 8.5, 12.5, 12.5, 2)
    out = ""
    out += (glass(A) if a_glass else "") + (glass(B) if b_glass else "")
    return out + taper(A, "flat", 1.5) + taper(B, "flat", 1.5)


def _eye_lid():
    return (taper("M2.4 11 C7 16.4 14.4 16.6 18.6 12.6", "swell", 2.4)
            + solid("M17.6 11.6 C20.4 11.8 22.4 13.2 22.8 15.4 C21.4 14.6 20 14.6 18.4 16.2 Z")
            + taper("M6.4 14.6 L5 17.6", "lin", 1.5, 0.3) + taper("M10.2 15.8 L9.8 19", "lin", 1.5, 0.3)
            + taper("M14.2 15.6 L15 18.6", "lin", 1.5, 0.3))


EXTRA = {
    "accept": lambda: (taper("M3.6 12.8 L9.2 18.4", "lin", 1.0, 2.8) + taper("M9.2 18.4 L20.6 5", "lin", 2.8, 0.4)),
    "cancel": lambda: (taper("M5 5 L19 19", "swell", 2.8) + taper("M19 5 L5 19", "swell", 2.8)),
    "hue_saturation": lambda: (plate("M12 2.6 C15.6 7.4 19 10.6 19 14.6 A7 7 0 1 1 5 14.6 C5 10.6 8.4 7.4 12 2.6 Z", 1.6)
                               + solid("M5.4 15.4 Q12 12.4 18.6 15.4 A6.8 6.8 0 0 1 5.4 15.4 Z")),
    "exposure": lambda: (plate(rrect(3.5, 3.5, 17, 17, 2.4))
                         + taper("M4 20 L20 4", "swell", 1.5)
                         + taper("M6.2 8.6 H11", "swell", 1.9) + taper("M8.6 6.2 V11", "swell", 1.9)
                         + taper("M13 15.4 H17.8", "swell", 1.9)),
    "shadows_highlights": lambda: (taper("M12 4.4 A7.6 7.6 0 1 1 11.99 4.4", "flat", 1.5)
                                   + solid("M12 4.4 A7.6 7.6 0 0 0 12 19.6 Z")
                                   + glass("M12 4.4 A7.6 7.6 0 0 1 12 19.6 Z")
                                   + taper("M21.4 12 H23", "lin", 1.6, 0.3)
                                   + taper("M19.2 5.4 L20.6 4", "lin", 1.6, 0.3) + taper("M19.2 18.6 L20.6 20", "lin", 1.6, 0.3)),
    "blur": lambda: (plate("M12 2.6 C15.6 7.4 19 10.6 19 14.6 A7 7 0 1 1 5 14.6 C5 10.6 8.4 7.4 12 2.6 Z", 1.6)
                     + '<circle cx="12" cy="15" r="3.4" fill-opacity=".55"/>'
                     + '<circle cx="12" cy="15" r="1.7"/>'),
    "sharpen": lambda: (plate("M12 2.4 L19.8 9.6 L12 21.6 L4.2 9.6 Z", 1.6)
                        + taper("M4.6 9.6 H19.4", "swell", 1.4)
                        + taper("M12 2.8 L9 9.6 L12 21.2", "lin", 0.4, 1.4)),
    "adjustment": lambda: _sliders(15.6, 7.6, 13),
    "align_left": lambda: _align([(5, 3.5, 20.5), (9.7, 3.5, 14.5), (14.3, 3.5, 18.5), (19, 3.5, 12)], "l"),
    "align_center": lambda: _align([(5, 3.5, 20.5), (9.7, 7, 17), (14.3, 5, 19), (19, 8.5, 15.5)], "c"),
    "align_right": lambda: _align([(5, 3.5, 20.5), (9.7, 9.5, 20.5), (14.3, 5.5, 20.5), (19, 12, 20.5)], "r"),
    "bold": lambda: (taper("M7.2 3.8 V20.2", "flat", 3.4)
                     + taper("M7.2 3.8 H12.6 C17.6 3.8 17.6 11.6 12.6 11.6 H7.4", "swell", 3.2)
                     + taper("M7.4 11.6 H13.4 C19.4 11.6 19.4 20.2 13.4 20.2 H7.2", "swell", 3.4)),
    "italic": lambda: (taper("M15 4 L9 20", "lin", 2.6, 1.2)
                       + taper("M10.4 4 H19.4", "swell", 2.2) + taper("M4.6 20 H13.6", "swell", 2.2)),
    "select_new": lambda: plate(rrect(4, 4, 16, 16, 2.4), 1.6),
    "select_add": lambda: (_two_rects(True, True)
                           + taper("M18 1.6 V7.2", "swell", 1.9) + taper("M15.2 4.4 H20.8", "swell", 1.9)),
    "select_subtract": lambda: (_two_rects(True, False) + taper("M15.2 4.4 H20.8", "swell", 1.9)),
    "select_intersect": lambda: (_two_rects(False, False) + solid(rrect(8.5, 8.5, 7, 7, 1.2))),
    "shape_stroke": lambda: taper("M4.4 9 V6.4 Q4.4 4 6.8 4 H17.6 Q20 4 20 6.4 V17.6 Q20 20 17.6 20 H6.4 Q4 20 4 17.6 V12.4",
                                  "swell", 2.6),
    "shape_fill": lambda: solid(rrect(4, 4, 16, 16, 2.6)),
    "magic_wand": lambda: (taper("M3.4 20.6 L13.6 10.4", "lin", 0.8, 2.6)
                           + taper("M17.2 2.4 V11.6", "swell", 2.0) + taper("M12.6 7 H21.8", "swell", 2.0)
                           + circ(7.2, 5.2, 1.1) + circ(19.6, 16.4, 1.2)),
    "scale": lambda: (plate(rrect(8.4, 8.4, 7.2, 7.2, 1.2), 1.4)
                      + arrow(9, 9, 2.6, 2.6, 2.2, 1.9) + arrow(15, 15, 21.4, 21.4, 2.2, 1.9)),
    "hidden": _eye_lid,
    "unlock": lambda: (glass(LOCK) + taper(LOCK, "flat", 1.5)
                       + taper("M8 11 V8 A4 4 0 0 1 15.4 5.8", "swell", 2.4)
                       + circ(12, 15, 1.35) + taper("M12 15.4 L12 18.4", "lin", 1.6, 0.3)),
}
ICONS.update(EXTRA)

ENUM_ORDER += [
    ("Accept", "accept"), ("Cancel", "cancel"),
    ("Hue_Saturation", "hue_saturation"), ("Exposure", "exposure"),
    ("Shadows_Highlights", "shadows_highlights"), ("Blur", "blur"), ("Sharpen", "sharpen"),
    ("Adjustment", "adjustment"),
    ("Align_Left", "align_left"), ("Align_Center", "align_center"), ("Align_Right", "align_right"),
    ("Bold", "bold"), ("Italic", "italic"),
    ("Select_New", "select_new"), ("Select_Add", "select_add"),
    ("Select_Subtract", "select_subtract"), ("Select_Intersect", "select_intersect"),
    ("Shape_Stroke", "shape_stroke"), ("Shape_Fill", "shape_fill"),
    ("Magic_Wand", "magic_wand"), ("Scale", "scale"),
    ("Hidden", "hidden"), ("Unlock", "unlock"),
]


def svg(name, color="#ffffff", size=24):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="{color}">{ICONS[name]()}</svg>')
