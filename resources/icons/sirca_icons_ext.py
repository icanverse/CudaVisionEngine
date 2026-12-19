"""Sirca 'Cam Tuy' ikon seti - genisletme (pencere, genel arayuz, araclar, ayarlar, motor)."""
import math

from sirca_icons import (m_text_t, taper, beak, circ, fork, glass, solid, plate, rrect, arrow, drop,
                         mirror_x, rotate, m_lens, m_layer_plate, m_floppy, _two_rects, RING)


def op(d, a):
    return f'<path d="{d}" fill-opacity="{a}"/>'


def ring(cx, cy, r, w=1.6, fill=True):
    d = f"M{cx} {cy - r} A{r} {r} 0 1 1 {cx - 0.01} {cy - r}"
    return (glass(d + " Z") if fill else "") + taper(d, "flat", w)


def spark(x, y, s, w=1.9):
    return (taper(f"M{x} {y - s} L{x} {y + s}", "swell", w)
            + taper(f"M{x - s} {y} L{x + s} {y}", "swell", w))


def gear_teeth(cx, cy, r0, r1, n=8, w=2.6):
    out = ""
    for i in range(n):
        a = 2 * math.pi * i / n
        out += taper(f"M{cx + r0 * math.cos(a):.2f} {cy + r0 * math.sin(a):.2f} "
                     f"L{cx + r1 * math.cos(a):.2f} {cy + r1 * math.sin(a):.2f}", "lin", w, 1.0)
    return out


def rays(cx, cy, r0, r1, n=8, w=1.9):
    out = ""
    for i in range(n):
        a = 2 * math.pi * i / n
        out += taper(f"M{cx + r0 * math.cos(a):.2f} {cy + r0 * math.sin(a):.2f} "
                     f"L{cx + r1 * math.cos(a):.2f} {cy + r1 * math.sin(a):.2f}", "lin", w, 0.3)
    return out


def chevron(rot):
    body = (taper("M4.5 16 L12 8.5", "lin", 0.6, 2.6) + taper("M19.5 16 L12 8.5", "lin", 0.6, 2.6)
            + circ(12, 8.5, 1.3))
    return rotate(body, rot)


def corners(inward=False, w=2.3):
    if not inward:
        ds = ["M3.5 9 V3.5 H9", "M15 3.5 H20.5 V9", "M20.5 15 V20.5 H15", "M9 20.5 H3.5 V15"]
    else:
        ds = ["M9 3.5 V9 H3.5", "M15 3.5 V9 H20.5", "M20.5 15 H15 V20.5", "M3.5 15 H9 V20.5"]
    return "".join(taper(d, "swell", w) for d in ds)


def frame(w=1.5):
    d = rrect(3, 4, 18, 16, 2.2)
    return glass(d) + taper(d, "flat", w)


FILE = "M6 2.8 H14 L19.5 8.3 V19 Q19.5 21.2 17.3 21.2 H6.7 Q4.5 21.2 4.5 19 V4.3 Q4.5 2.8 6 2.8 Z"
DROP = "M12 2.6 C15.6 7.4 19 10.6 19 14.6 A7 7 0 1 1 5 14.6 C5 10.6 8.4 7.4 12 2.6 Z"
FOLDER = "M3 6 Q3 4 5 4 H9.2 L11.4 6.4 H19 Q21 6.4 21 8.4 V18 Q21 20 19 20 H5 Q3 20 3 18 Z"


def m_file(extra):
    return plate(FILE) + taper("M13.8 3 V8.5 H19.3", "swell", 1.6) + extra


def iso_cube(fill_faces):
    top = "M12 3 L20 7.5 L12 12 L4 7.5 Z"
    left = "M4 7.5 L12 12 V21 L4 16.5 Z"
    right = "M20 7.5 L12 12 V21 L20 16.5 Z"
    out = ""
    if fill_faces:
        out += op(top, .2) + op(left, .55) + op(right, .9)
    out += "".join(taper(d, "flat", 1.4) for d in (top, left, right))
    return out


EXT = {
    # ================================================ pencere / uygulama
    "window_close": lambda: taper("M6 6 L18 18", "swell", 2.5) + taper("M18 6 L6 18", "swell", 2.5),
    "window_minimize": lambda: taper("M5 15.5 H19", "swell", 2.6),
    "window_maximize": lambda: taper("M5.4 9 V7.4 Q5.4 5 7.6 5 H16.6 Q19 5 19 7.4 V16.6 Q19 19 16.6 19 "
                                     "H7.4 Q5 19 5 16.6 V12", "swell", 2.3),
    "window_restore": lambda: (taper("M8.5 6.5 V6 Q8.5 4 10.5 4 H18 Q20 4 20 6 V13.5 Q20 15.5 18 15.5 H17.5",
                                     "swell", 1.7) + plate(rrect(4, 8.5, 11.5, 11.5, 1.8))),
    "settings": lambda: ring(12, 12, 5.8, 1.8) + gear_teeth(12, 12, 6.4, 9.8) + circ(12, 12, 2.2),
    "menu": lambda: (taper("M4 6.5 H20", "lin", 2.4, 0.6) + taper("M4 12 H20", "lin", 2.4, 0.6)
                     + taper("M4 17.5 H15", "lin", 2.4, 0.6)),
    "home": lambda: (glass("M5.6 10.6 L12 5 L18.4 10.6 V19 Q18.4 20.6 16.8 20.6 H7.2 Q5.6 20.6 5.6 19 Z")
                     + taper("M5.6 11 V19 Q5.6 20.6 7.2 20.6 H16.8 Q18.4 20.6 18.4 19 V11", "flat", 1.5)
                     + taper("M2.8 11.6 L12 3.4 L21.2 11.6", "swell", 2.5)
                     + taper("M10 20.4 V16 Q10 14.2 12 14.2 Q14 14.2 14 16 V20.4", "swell", 1.5)),
    "search": lambda: m_lens(""),
    "info": lambda: ring(12, 12, 9) + circ(12, 7.8, 1.35) + taper("M12 10.8 L12 17", "lin", 2.3, 0.8),
    "help": lambda: (ring(12, 12, 9)
                     + taper("M9.2 9.4 Q9.2 6.4 12 6.4 Q14.8 6.4 14.8 9 Q14.8 11.2 12 12.2 V14", "lin", 1.0, 2.3)
                     + circ(12, 17.2, 1.35)),
    "warning": lambda: (plate("M10.4 4.4 Q12 1.8 13.6 4.4 L21.2 18 Q22.4 20.4 19.8 20.4 H4.2 Q1.6 20.4 2.8 18 Z", 1.6)
                        + taper("M12 8.6 L12 14.2", "lin", 2.4, 0.8) + circ(12, 17, 1.3)),
    "error": lambda: ring(12, 12, 9) + taper("M8.6 8.6 L15.4 15.4", "swell", 2.3) + taper("M15.4 8.6 L8.6 15.4", "swell", 2.3),
    "notification": lambda: (plate("M6 16.4 V11 A6 6 0 0 1 18 11 V16.4 L19.8 18.4 H4.2 Z", 1.6)
                             + circ(12, 20.8, 1.6) + circ(12, 3.6, 1.2)),
    "user": lambda: ring(12, 8, 4.2) + taper("M4.2 20.8 Q4.6 14.2 12 14.2 Q19.4 14.2 19.8 20.8", "swell", 2.6),
    "fullscreen": lambda: corners(False),
    "fullscreen_exit": lambda: corners(True),
    "pin": lambda: ring(12, 8.2, 5) + taper("M12 13.4 L12 21.8", "lin", 2.4, 0.3) + circ(10.4, 6.6, 1.2),
    "panel_left": lambda: (frame() + solid("M5.2 4 H9 V20 H5.2 Q3 20 3 17.8 V6.2 Q3 4 5.2 4 Z")),
    "panel_right": lambda: mirror_x(frame() + solid("M5.2 4 H9 V20 H5.2 Q3 20 3 17.8 V6.2 Q3 4 5.2 4 Z")),
    "keyboard": lambda: (plate(rrect(2.5, 6, 19, 12.5, 2.2))
                         + "".join(circ(x, y, 1.05) for y in (9.6, 12.6) for x in (6, 9.3, 12.6, 15.9, 19.2) if not (y == 12.6 and x == 19.2))
                         + taper("M7.4 15.6 H16.6", "swell", 1.9)),
    "globe": lambda: (ring(12, 12, 9) + taper("M12 3.2 Q6.6 12 12 20.8", "swell", 1.5)
                      + taper("M12 3.2 Q17.4 12 12 20.8", "swell", 1.5) + taper("M3.4 12 H20.6", "swell", 1.5)),

    # ================================================ genel arayuz
    "add": lambda: taper("M12 3.6 L12 20.4", "swell", 2.8) + taper("M3.6 12 L20.4 12", "swell", 2.8),
    "remove": lambda: taper("M3.6 12 L20.4 12", "swell", 2.8),
    "chevron_up": lambda: chevron(0),
    "chevron_down": lambda: chevron(180),
    "chevron_left": lambda: chevron(-90),
    "chevron_right": lambda: chevron(90),
    "arrow_up": lambda: arrow(12, 21, 12, 2.8, 3.0, 2.5),
    "arrow_down": lambda: arrow(12, 3, 12, 21.2, 3.0, 2.5),
    "arrow_left": lambda: arrow(21, 12, 2.8, 12, 3.0, 2.5),
    "arrow_right": lambda: arrow(3, 12, 21.2, 12, 3.0, 2.5),
    "refresh": lambda: (taper("M17.6 18.2 A8 8 0 1 1 18.6 7.4", "lin", 0.5, 2.4)
                        + beak(20.6, 4.8, -55, 2.6)),
    "filter": lambda: plate("M3.4 4.4 Q3 3.6 4 3.6 H20 Q21 3.6 20.6 4.4 L14 12.6 V19.4 L10 21 V12.6 Z", 1.6),
    "sort": lambda: arrow(8, 20.4, 8, 3.2, 2.4, 2.0) + arrow(16, 3.6, 16, 20.8, 2.4, 2.0),
    "link": lambda: rotate(taper(rrect(2.4, 9, 11.4, 6, 3), "flat", 1.7)
                           + taper(rrect(10.2, 9, 11.4, 6, 3), "flat", 1.7), -45),
    "unlink": lambda: rotate(taper(rrect(1.6, 9, 9.4, 6, 3), "flat", 1.7)
                             + taper(rrect(13, 9, 9.4, 6, 3), "flat", 1.7)
                             + taper("M12 4.4 V7", "lin", 1.6, 0.3) + taper("M12 19.6 V17", "lin", 1.6, 0.3), -45),

    # ================================================ dosya / pano
    "new_file": lambda: m_file(taper("M12 11.2 V18", "swell", 2.2) + taper("M8.6 14.6 H15.4", "swell", 2.2)),
    "open": lambda: (taper("M3 18 V6 Q3 4 5 4 H9.2 L11.4 6.4 H17 Q19 6.4 19 8.4 V9.6", "swell", 1.8)
                     + plate("M5.6 10 H21.6 Q22.6 10 22.2 11 L19.4 18.8 Q19 20 17.8 20 H3 L5 11 Q5.2 10 5.6 10 Z", 1.5)),

    "print": lambda: (taper("M7 8.4 V3.6 H17 V8.4", "swell", 1.7) + plate(rrect(2.8, 8.4, 18.4, 8.6, 2))
                      + plate(rrect(6.6, 13.4, 10.8, 7.6, 1), 1.4) + circ(17.4, 11.4, 1.0)),
    "duplicate": lambda: (taper("M8 6.5 V5 Q8 3.5 9.5 3.5 H19 Q20.5 3.5 20.5 5 V14.5 Q20.5 16 19 16 H17.5", "swell", 1.9)
                          + plate(rrect(3.5, 8, 12.5, 12.5, 1.8))
                          + taper("M9.75 11 V17.5", "swell", 1.9) + taper("M6.5 14.25 H13", "swell", 1.9)),
    "rename": lambda: (plate(rrect(2.4, 7.4, 15, 9.2, 2))
                       + taper("M19.4 4 V20", "lin", 2.2, 2.2) + taper("M16.8 4 H22", "swell", 1.7)
                       + taper("M16.8 20 H22", "swell", 1.7) + taper("M5.6 12 H12.6", "lin", 2.0, 0.5)),
    "image_file": lambda: m_file(solid("M7 18.6 L10.4 13.6 L12.6 16.4 L14.2 14.6 L17 18.6 Z") + circ(9.2, 10.4, 1.5)),
    "video_file": lambda: m_file(solid("M9.6 11.2 Q9.6 10.2 10.5 10.7 L15.4 13.6 Q16.2 14.1 15.4 14.6 L10.5 17.5 Q9.6 18 9.6 17 Z")),
    "scene_file": lambda: m_file(f'<g transform="translate(6.2 9.4) scale(0.48)">{iso_cube(True)}</g>'),
    "project": lambda: plate(FOLDER) + spark(15.6, 14, 3.6, 2.0) + circ(8.8, 15.6, 1.0),
    "cut": lambda: (ring(6.8, 17.6, 2.9, 1.6) + ring(17.2, 17.6, 2.9, 1.6)
                    + taper("M8.6 15.2 L17.6 3", "lin", 2.4, 0.3) + taper("M15.4 15.2 L6.4 3", "lin", 2.4, 0.3)),
    "paste": lambda: (plate("M7.6 5 H6 Q4 5 4 7 V19.4 Q4 21.4 6 21.4 H18 Q20 21.4 20 19.4 V7 Q20 5 18 5 H16.4")
                      + solid(rrect(8.2, 2.6, 7.6, 4.4, 1.4))
                      + taper("M8 12 Q12 11.2 16 12", "swell", 1.5) + taper("M8 16 Q11 15.3 14 16", "swell", 1.5)),

    # ================================================ secim / duzen
    "select_all": lambda: corners(False, 2.0) + plate(rrect(7.4, 7.4, 9.2, 9.2, 1.4), 1.3)
                          + op(rrect(7.4, 7.4, 9.2, 9.2, 1.4), .3),
    "deselect": lambda: corners(False, 2.0) + taper("M8.6 8.6 L15.4 15.4", "swell", 2.1) + taper("M15.4 8.6 L8.6 15.4", "swell", 2.1),
    "invert_selection": lambda: corners(False, 2.0) + taper(rrect(7, 7, 10, 10, 1.4), "flat", 1.3)
                                + solid("M8.4 7 H17 V15.6 Z"),
    "lasso_polygon": lambda: (glass("M4 9 L10.4 3.6 L20.4 6.4 L18.4 14.2 L9.6 15.2 Z")
                              + taper("M7.2 14.4 L4 9 L10.4 3.6 L20.4 6.4 L18.4 14.2 L9.6 15.2", "flat", 1.7)
                              + taper("M7.2 14.4 C5.6 16.6 7.6 18.6 6 21.2", "lin", 1.8, 0.3) + circ(7.2, 14.4, 1.5)),
    "quick_select": lambda: ring(10, 10, 6.6, 1.5) + taper("M14.8 14.8 L20.8 20.8", "lin", 2.6, 0.6) + spark(18.6, 5.4, 3, 1.7),
    "transform": lambda: (taper(rrect(5, 5, 14, 14, 0.6), "flat", 1.3) + op(rrect(5, 5, 14, 14, 0.6), .14)
                          + "".join(plate(rrect(x - 1.9, y - 1.9, 3.8, 3.8, 0.8), 1.2) for x in (5, 19) for y in (5, 19))),
    "rotate_free": lambda: (rotate(plate(rrect(8.2, 8.2, 9, 9, 1.4)), 18)
                            + taper("M3.4 13.6 A8.8 8.8 0 0 1 15.6 4", "lin", 0.5, 2.3) + beak(18.4, 5.2, 25, 2.4)),
    "group": lambda: (corners(False, 1.9) + plate(rrect(6.4, 6.4, 6.4, 6.4, 1.2), 1.3)
                      + plate(rrect(11.2, 11.2, 6.4, 6.4, 1.2), 1.3)),
    "ungroup": lambda: (plate(rrect(3, 3, 8, 8, 1.4), 1.4) + plate(rrect(13, 13, 8, 8, 1.4), 1.4)
                        + taper("M14 4.6 H19.4 V10", "swell", 1.6) + taper("M10 19.4 H4.6 V14", "swell", 1.6)),
    "bring_front": lambda: (taper(rrect(8.5, 8.5, 12.5, 12.5, 2), "flat", 1.4) + solid(rrect(3, 3, 12.5, 12.5, 2))),
    "send_back": lambda: (solid(rrect(8.5, 8.5, 12.5, 12.5, 2)) + plate(rrect(3, 3, 12.5, 12.5, 2), 1.6)),
    "align_top": lambda: (taper("M2.8 3.6 H21.2", "swell", 2.2) + plate(rrect(5, 6.4, 5.4, 14, 1.4))
                          + plate(rrect(13.6, 6.4, 5.4, 8.6, 1.4))),
    "align_middle": lambda: (plate(rrect(5, 4, 5.4, 16, 1.4)) + plate(rrect(13.6, 7.6, 5.4, 8.8, 1.4))
                             + taper("M2.4 12 H21.6", "swell", 2.0)),
    "align_bottom": lambda: (taper("M2.8 20.4 H21.2", "swell", 2.2) + plate(rrect(5, 3.6, 5.4, 14, 1.4))
                             + plate(rrect(13.6, 9, 5.4, 8.6, 1.4))),

    # ================================================ gorunum
    "grid": lambda: (frame(1.4) + taper("M9 4.4 V19.6", "swell", 1.5) + taper("M15 4.4 V19.6", "swell", 1.5)
                     + taper("M3.4 9.4 H20.6", "swell", 1.5) + taper("M3.4 14.6 H20.6", "swell", 1.5)),
    "ruler": lambda: rotate(plate(rrect(2, 8, 20, 8, 1.6))
                            + "".join(taper(f"M{x} 8.6 V{11.6 if i % 2 else 13}", "lin", 1.5, 0.4)
                                      for i, x in enumerate((5, 8, 11, 14, 17, 20))), -45),
    "guides": lambda: (frame(1.4) + taper("M8.4 1.6 V22.4", "swell", 1.7) + taper("M1.6 15 H22.4", "swell", 1.7)
                       + beak(8.4, 1.4, -90, 1.6) + beak(22.6, 15, 0, 1.6)),
    "snap": lambda: (taper("M6 3.6 V12 A6 6 0 0 0 18 12 V3.6", "swell", 3.0)
                     + solid(rrect(4.2, 2.6, 3.6, 3.4, 0.6)) + solid(rrect(16.2, 2.6, 3.6, 3.4, 0.6))
                     + spark(12, 21, 1.8, 1.4)),
    "zoom_fit": lambda: corners(False, 2.0) + plate(rrect(8, 8, 8, 8, 1.4), 1.4),
    "zoom_actual": lambda: (taper("M6.4 6.4 L8.4 5.2 V19", "lin", 1.6, 2.4) + taper("M15.6 6.4 L17.6 5.2 V19", "lin", 1.6, 2.4)
                            + circ(12, 9.4, 1.3) + circ(12, 15.6, 1.3)),
    "hand": lambda: (glass("M6.4 12.4 L6.6 7.6 H17.8 V15 Q17.8 21 12.4 21 H11.4 Q8.4 21 6.6 18 L3.6 13.2 Q3 11.6 4.6 11.4 Z")
                     + taper("M7.4 12.6 V6.6", "lin", 1.0, 2.0) + taper("M10.6 11.6 V4", "lin", 1.0, 2.1)
                     + taper("M13.8 11.6 V4.4", "lin", 1.0, 2.1) + taper("M17 12 V6.6", "lin", 1.0, 2.0)
                     + taper("M17 12 V15 Q17 21 12.2 21 H11.4 Q8.4 21 6.6 18 L3.6 13.2", "swell", 1.9)),
    "compare": lambda: frame(1.4) + solid("M5.2 4 H12 V20 H5.2 Q3 20 3 17.8 V6.2 Q3 4 5.2 4 Z") + taper("M12 1.8 V22.2", "swell", 1.8),
    "histogram": lambda: (taper("M2.8 20.6 H21.2", "swell", 1.8)
                          + "".join(taper(f"M{x} 19.6 V{h}", "lin", 2.1, 0.5)
                                    for x, h in ((4.6, 15), (7.4, 10), (10.2, 5.4), (13, 8.4), (15.8, 12.6), (18.6, 16)))),
    "navigator": lambda: frame(1.4) + plate(rrect(10.6, 7.6, 7.4, 6.4, 1), 1.4) + op(rrect(10.6, 7.6, 7.4, 6.4, 1), .3),
    "crosshair": lambda: (ring(12, 12, 6.6, 1.6) + circ(12, 12, 1.5)
                          + taper("M12 1.8 V6.4", "lin", 0.4, 2.0) + taper("M12 22.2 V17.6", "lin", 0.4, 2.0)
                          + taper("M1.8 12 H6.4", "lin", 0.4, 2.0) + taper("M22.2 12 H17.6", "lin", 0.4, 2.0)),

    # ================================================ araclar
    "pencil": lambda: (plate("M15.6 4.4 Q17 3 18.4 4.4 L19.6 5.6 Q21 7 19.6 8.4 L8.6 19.4 L4.6 15.4 Z", 1.5)
                       + taper("M13.6 6.4 L17.6 10.4", "swell", 1.6) + beak(2.6, 21.4, 135, 2.0)),
    "pen": lambda: (plate("M12 2.4 L17.8 10.8 Q16.4 16.6 12 21.6 Q7.6 16.6 6.2 10.8 Z", 1.6)
                    + taper("M12 21 L12 13", "lin", 0.4, 1.6) + circ(12, 11.6, 1.5)),
    "swatches": lambda: (f'<g transform="rotate(-32 12 19)">{plate(rrect(9.4, 3, 5.2, 17.4, 2), 1.3)}</g>'
                         + f'<g transform="rotate(0 12 19)">{plate(rrect(9.4, 3, 5.2, 17.4, 2), 1.3)}</g>'
                         + f'<g transform="rotate(32 12 19)">{solid(rrect(9.4, 3, 5.2, 17.4, 2))}</g>'
                         + circ(12, 17.6, 1.0)),
    "paint_bucket": lambda: (rotate(plate("M4.4 9 H16.4 L15 19 Q14.8 20.6 13.2 20.6 H7.6 Q6 20.6 5.8 19 Z")
                                    + taper("M6.4 9 V6.6 Q6.4 3.4 10.4 3.4 Q14.4 3.4 14.4 6.6 V9", "swell", 1.6), -22)
                             + drop(19.4, 18, 2.1, -90)),
    "gradient": lambda: (taper(rrect(3, 4, 18, 16, 2.2), "flat", 1.5)
                         + "".join(op(rrect(3.8 + i * 3.4, 4.8, 3.4, 14.4, 0.4), round(0.12 + i * 0.2, 2)) for i in range(5))),
    "clone_stamp": lambda: (ring(12, 5.8, 3.2) + taper("M12 9 V13.2", "lin", 1.6, 2.6)
                            + plate(rrect(4.4, 13.4, 15.2, 4.6, 1.6)) + taper("M3.6 21 H20.4", "swell", 2.0)),
    "healing": lambda: rotate(plate(rrect(2, 8.4, 20, 7.2, 3.6), 1.5) + op(rrect(8.6, 8.4, 6.8, 7.2, 0.4), .35)
                              + circ(10.6, 10.6, 0.8) + circ(13.4, 10.6, 0.8) + circ(10.6, 13.4, 0.8) + circ(13.4, 13.4, 0.8), -45),
    "smudge": lambda: (taper("M3 18 C7 11 10.6 19.6 14.6 13.4 S19.4 7.4 21.4 5.4", "lin", 3.0, 0.3)
                       + drop(5.4, 7, 1.7, -60)),
    "dodge": lambda: ring(14.6, 9.4, 5.8) + taper("M10.4 13.6 L3.4 20.6", "lin", 2.6, 0.9),
    "burn": lambda: (plate("M12 2.4 C13.6 6.6 18.6 9 18.6 14.4 A6.6 6.6 0 1 1 5.4 14.4 C5.4 11.4 7.4 9.4 8.6 8 "
                           "C9 10 9.8 11 11 11.4 C10.6 8.4 11 5.2 12 2.4 Z", 1.6)
                     + solid("M12 12.2 C13.6 14 15 15.4 15 17 A3 3 0 1 1 9 17 C9 15.2 10.6 14 12 12.2 Z")),
    "sponge": lambda: (plate(rrect(3.6, 6, 16.8, 12.4, 4.2), 1.6)
                       + "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill-opacity=".7"/>'
                                 for x, y, r in ((8, 10, 1.3), (12.6, 9.4, 0.9), (16, 11.6, 1.4), (9.6, 14.6, 1.0), (14, 15, 0.9)))),
    "liquify": lambda: taper("M12 12 C13.6 12 14 10 12.6 9.4 C10.4 8.4 8.4 10.6 9 12.8 C9.8 15.8 14 16.4 16.2 14.2 "
                             "C19 11.4 17.6 6 13.4 5 C8.6 3.8 4.2 7.8 4.4 12.8", "lin", 0.5, 2.6),
    "perspective": lambda: (plate("M7.4 4 H16.6 L21 20 H3 Z", 1.6)
                            + taper("M12 4.4 V19.6", "swell", 1.2) + taper("M5.2 12 H18.8", "swell", 1.2)),
    "measure": lambda: (taper("M5.4 18.6 L18.6 5.4", "swell", 2.0) + beak(3.4, 20.6, 135, 2.4) + beak(20.6, 3.4, -45, 2.4)
                        + taper("M9.4 14.6 L7.6 12.8", "lin", 1.5, 0.4) + taper("M12 12 L10.2 10.2", "lin", 1.5, 0.4)
                        + taper("M14.6 9.4 L12.8 7.6", "lin", 1.5, 0.4)),
    "straighten": lambda: (rotate(plate(rrect(4, 6, 16, 12, 1.8)), -12) + taper("M1.6 12 H22.4", "swell", 2.0)
                           + circ(12, 12, 1.4)),
    "red_eye": lambda: (taper("M2.4 12 C6 6 18 6 21.6 12", "swell", 2.2) + taper("M2.4 12 C6 18 18 18 21.6 12", "swell", 1.8)
                        + ring(12, 12, 3.6, 1.4) + solid("M12 9.4 A2.6 2.6 0 1 1 11.99 9.4 Z") + spark(19, 4.6, 2.4, 1.6)),

    # ================================================ ayarlar / filtreler
    "brightness": lambda: ring(12, 12, 4.4) + rays(12, 12, 6.6, 10.2),
    "saturation": lambda: (ring(12, 8.6, 5, 1.4) + ring(8.4, 14.6, 5, 1.4) + ring(15.6, 14.6, 5, 1.4)),
    "vibrance": lambda: plate(DROP, 1.6) + spark(17.6, 5.4, 3.2, 1.8) + solid("M8.4 15.4 A3.6 3.6 0 0 0 12 19 V17.6 A2.2 2.2 0 0 1 9.8 15.4 Z"),
    "levels": lambda: (taper("M2.8 15 H21.2", "swell", 1.7)
                       + "".join(taper(f"M{x} 14 V{h}", "lin", 1.9, 0.5)
                                 for x, h in ((5, 11), (8, 6), (11, 3.6), (14, 7), (17, 10), (19.8, 12)))
                       + beak(4, 18, -90, 1.9) + op("M12 18 L14.2 21.2 H9.8 Z", .5) + beak(20, 18, -90, 1.9)
                       + taper("M3.4 21.4 H20.6", "swell", 1.2)),
    "curves": lambda: (frame(1.3) + taper("M4 19 C10.6 19 13.4 5 20 5", "swell", 2.2) + circ(8.6, 16.8, 1.4)
                       + circ(15.4, 7.2, 1.4)),
    "color_balance": lambda: (taper("M3.6 7 H20.4", "swell", 2.0) + taper("M12 3.4 V20", "lin", 1.0, 2.2)
                              + taper("M8 20.8 H16", "swell", 2.0) + circ(12, 3.6, 1.3)
                              + taper("M2 13.4 Q5 17.4 8 13.4", "swell", 2.0) + taper("M16 13.4 Q19 17.4 22 13.4", "swell", 2.0)
                              + taper("M5 7.4 L2.4 13.2", "lin", 1.0, 0.4) + taper("M5 7.4 L7.6 13.2", "lin", 1.0, 0.4)
                              + taper("M19 7.4 L16.4 13.2", "lin", 1.0, 0.4) + taper("M19 7.4 L21.6 13.2", "lin", 1.0, 0.4)),
    "gamma": lambda: (taper("M4.6 5.4 C8 5.4 10.8 11.6 12 15.4 C13.2 11.6 16 5.4 19.4 5.4", "swell", 2.6)
                      + taper("M12 15.4 C10.6 18.8 11.2 21.2 12.4 21.2 C13.6 21.2 13.6 18.8 12 15.4", "swell", 1.8)),
    "invert": lambda: plate(rrect(3.5, 3.5, 17, 17, 2.4)) + solid("M5.9 3.5 H20.5 V18.1 Z"),
    "grayscale": lambda: (taper(rrect(3.5, 3.5, 17, 17, 2.4), "flat", 1.5)
                          + "".join(op(rrect(4.3, 4.3 + i * 3.85, 15.4, 3.85, 0.3), a)
                                    for i, a in enumerate((.1, .35, .6, .9)))),
    "threshold": lambda: (taper(rrect(3.5, 3.5, 17, 17, 2.4), "flat", 1.5)
                          + solid("M4.3 4.3 H12 V9 H9 V14.4 H13.4 V19.7 H4.3 Z")),
    "posterize": lambda: (op(rrect(3.5, 3.5, 8, 8, 1.6), .25) + op(rrect(12.5, 3.5, 8, 8, 1.6), .55)
                          + op(rrect(3.5, 12.5, 8, 8, 1.6), .8) + solid(rrect(12.5, 12.5, 8, 8, 1.6))),
    "vignette": lambda: (f'<path fill-rule="evenodd" fill-opacity=".9" d="{rrect(3, 4, 18, 16, 2.2)} '
                         f'M18.4 12 A6.4 5 0 1 0 5.6 12 A6.4 5 0 1 0 18.4 12 Z"/>'
                         + glass("M18.4 12 A6.4 5 0 1 0 5.6 12 A6.4 5 0 1 0 18.4 12 Z")),
    "noise": lambda: (taper(rrect(3.5, 3.5, 17, 17, 2.4), "flat", 1.5)
                      + "".join(circ(x, y, r) for x, y, r in ((7, 7.6, 1.0), (11.4, 6.6, 0.7), (16.4, 8, 1.1), (8.4, 12, 0.8),
                                                              (13, 11.4, 1.2), (17, 13.4, 0.7), (6.8, 16.6, 1.1), (11.6, 16.4, 0.8),
                                                              (16, 17.2, 1.0)))),
    "denoise": lambda: (taper(rrect(3.5, 3.5, 17, 17, 2.4), "flat", 1.5) + circ(7, 7.6, 1.0) + circ(8.4, 12, 0.8)
                        + taper("M10 16.8 Q14 15.4 17.4 9", "lin", 0.4, 1.8) + spark(15.4, 15.4, 2.8, 1.6)),
    "edge_detect": lambda: (taper(rrect(3.5, 3.5, 17, 17, 2.4), "flat", 1.3)
                            + taper("M3.8 17 L9 9.6 L12.6 14 L15.4 10.8 L20.2 17", "swell", 2.2)),
    "emboss": lambda: solid(rrect(6, 6, 15, 15, 2.4)) + plate(rrect(3, 3, 15, 15, 2.4), 1.4),
    "retinex": lambda: (ring(12, 12, 8.4, 1.5) + ring(12, 12, 4.4, 1.3) + circ(12, 12, 1.8)
                        + taper("M2 2 L6 6", "lin", 0.4, 1.6) + taper("M6.6 1.2 L8.4 4.6", "lin", 0.4, 1.4)
                        + taper("M1.2 6.6 L4.6 8.4", "lin", 0.4, 1.4)),
    "lut": lambda: iso_cube(True),
    "color_space": lambda: (arrow(6, 17, 6, 2.8, 2.4, 2.0) + arrow(6, 17, 21.2, 17, 2.4, 2.0) + arrow(6, 17, 2.4, 21.4, 2.0, 1.8)
                            + circ(6, 17, 1.6) + circ(14.4, 9.6, 1.6)),
    "color_isolate": lambda: (plate("M12 6.4 C14 9 16 10.8 16 13.2 A4 4 0 1 1 8 13.2 C8 10.8 10 9 12 6.4 Z", 1.4)
                              + taper("M12 1.8 A10.6 10.6 0 1 1 11.99 1.8", "swell", 1.6)),
    "color_replace": lambda: (solid("M6.4 4 C8 6.2 9.6 7.6 9.6 9.6 A3.2 3.2 0 1 1 3.2 9.6 C3.2 7.6 4.8 6.2 6.4 4 Z")
                              + plate("M17.6 10.6 C19.2 12.8 20.8 14.2 20.8 16.2 A3.2 3.2 0 1 1 14.4 16.2 C14.4 14.2 16 12.8 17.6 10.6 Z", 1.4)
                              + taper("M8 17.6 Q8 20.6 11.4 20.6", "lin", 0.5, 1.8) + beak(13.6, 20.6, 0, 1.8)),
    "lens_flare": lambda: (spark(7.6, 7.6, 5.6, 2.0) + circ(7.6, 7.6, 1.7) + ring(14.2, 14.2, 2.2, 1.2)
                           + circ(18.4, 18.4, 1.3) + '<circle cx="11.2" cy="11.2" r="0.9" fill-opacity=".6"/>'),

    # ================================================ katmanlar
    "layer_up": lambda: (m_layer_plate(5.6) + arrow(18.2, 11.4, 18.2, 1.8, 2.4, 2.0)),
    "layer_delete": lambda: (m_layer_plate(-0.6) + taper("M2.8 12.4 Q7 15.6 11 16", "lin", 2.4, 0.5)
                             + taper("M14 17.4 L22 17.4", "swell", 2.2)),
    "layer_duplicate": lambda: (m_layer_plate(3.2) + taper("M5.4 6.6 L12 2.6 L18.6 6.6", "lin", 1.8, 0.4)),
    "layer_merge": lambda: (m_layer_plate(5.6) + arrow(4.6, 2.2, 10.2, 7.4, 1.8, 1.6) + arrow(19.4, 2.2, 13.8, 7.4, 1.8, 1.6)),
    "mask": lambda: frame(1.5) + solid("M12 7 A5 5 0 1 1 11.99 7 Z"),
    "blend_mode": lambda: solid("M9 6.6 A5.6 5.6 0 1 1 8.99 6.6 Z") + ring(15, 12.8, 5.6, 1.6),
    "opacity": lambda: (taper(rrect(3.5, 3.5, 17, 17, 2.4), "flat", 1.5) + solid(rrect(4.3, 4.3, 7.7, 7.7, 0.4))
                        + solid(rrect(12, 12, 7.7, 7.7, 0.4)) + op(rrect(12, 4.3, 7.7, 7.7, 0.4), .25)
                        + op(rrect(4.3, 12, 7.7, 7.7, 0.4), .25)),
    "adjustment_layer": lambda: (m_layer_plate(5.6) + taper("M12 1.4 A4.2 4.2 0 1 1 11.99 1.4", "flat", 1.3)
                                 + solid("M12 1.4 A4.2 4.2 0 0 0 12 9.8 Z")),

    # ================================================ motor / 3B / medya
    "optical_flow": lambda: "".join(taper(f"M2.6 {y} C7 {y - 3.4} 11 {y + 3.4} 17 {y}", "lin", 0.5, 2.0) + beak(21.4, y - 1, -15, 2.0)
                                    for y in (6, 12.4, 18.8)),
    "depth_map": lambda: (taper("M12 2.6 C18.4 2.6 21.6 7 21.4 12.4 C21.2 18.2 16.6 21.4 11.4 21.4 C5.6 21.4 2.6 17 2.6 12 C2.6 6.6 6.4 2.6 12 2.6", "swell", 1.5)
                          + taper("M12 6.4 C16 6.4 17.8 9 17.6 12.4 C17.4 15.8 14.8 17.6 11.6 17.6 C8.2 17.6 6.4 15 6.4 12 C6.4 8.8 8.6 6.4 12 6.4", "swell", 1.5)
                          + glass("M12 9.6 A2.6 2.6 0 1 1 11.99 9.6 Z") + circ(12, 12.2, 1.6)),
    "scene_3d": lambda: iso_cube(False) + glass("M12 3 L20 7.5 L12 12 L4 7.5 Z"),
    "material": lambda: (ring(12, 12, 9) + solid("M18.6 7.2 A9 9 0 0 1 7.2 18.6 A8 8 0 0 0 18.6 7.2 Z")
                         + taper("M6.6 10.4 Q7.6 7 11 6.2", "swell", 1.6)),
    "light": lambda: (plate("M12 2.6 A7 7 0 0 1 16.4 15 Q15.4 16 15.4 17.4 H8.6 Q8.6 16 7.6 15 A7 7 0 0 1 12 2.6 Z", 1.6)
                      + taper("M9 19.6 H15", "swell", 1.7) + taper("M10.2 21.8 H13.8", "swell", 1.5)
                      + taper("M8.6 9 Q9 6.8 11.4 6.2", "swell", 1.3)),
    "camera": lambda: (plate("M3 8.6 Q3 6.6 5 6.6 H7.4 L9 4.2 H15 L16.6 6.6 H19 Q21 6.6 21 8.6 V18 Q21 20 19 20 H5 Q3 20 3 18 Z")
                       + ring(12, 13.2, 3.8, 1.5) + circ(12, 13.2, 1.4) + circ(17.8, 9.6, 0.9)),
    "particles": lambda: (spark(8.4, 8.4, 4.6, 2.0) + spark(17, 15.6, 3, 1.7) + circ(16.6, 5.6, 1.2)
                          + circ(6, 17.6, 1.4) + '<circle cx="11.6" cy="19.4" r="0.9" fill-opacity=".6"/>'
                          + '<circle cx="20.4" cy="9.4" r="0.8" fill-opacity=".6"/>'),
    "node_graph": lambda: (plate(rrect(2.4, 3.6, 6.4, 5.4, 1.4), 1.3) + plate(rrect(2.4, 15, 6.4, 5.4, 1.4), 1.3)
                           + solid(rrect(15.2, 9.3, 6.4, 5.4, 1.4))
                           + taper("M8.8 6.3 C12.4 6.3 11.6 12 15.2 12", "swell", 1.6)
                           + taper("M8.8 17.7 C12.4 17.7 11.6 12 15.2 12", "swell", 1.6)),
    "shader": lambda: (ring(12, 12, 9) + '<circle cx="13.4" cy="13.4" r="6" fill-opacity=".35"/>'
                       + circ(14.6, 14.6, 3.2) + taper("M6.4 10.6 Q7.2 7.2 10.6 6.4", "swell", 1.5)),
    "play": lambda: plate("M7 5.2 Q7 3.4 8.6 4.3 L19 10.6 Q20.6 11.6 19 12.6 L8.6 18.9 Q7 19.8 7 18 Z", 1.7),
    "pause": lambda: solid(rrect(6, 4, 4.2, 16, 1.8)) + solid(rrect(13.8, 4, 4.2, 16, 1.8)),
    "stop": lambda: solid(rrect(5, 5, 14, 14, 2.6)),
    "record": lambda: ring(12, 12, 9, 1.6) + solid("M12 6 A6 6 0 1 1 11.99 6 Z"),
    "gpu": lambda: (plate(rrect(5, 5, 14, 14, 2)) + solid(rrect(8.6, 8.6, 6.8, 6.8, 1))
                    + "".join(taper(f"M{p} 4.6 V1.8", "lin", 1.6, 0.6) + taper(f"M{p} 19.4 V22.2", "lin", 1.6, 0.6)
                              + taper(f"M4.6 {p} H1.8", "lin", 1.6, 0.6) + taper(f"M19.4 {p} H22.2", "lin", 1.6, 0.6)
                              for p in (9, 12, 15))),
    # Metin bicimi (genisletme)
    "text_font": lambda: (m_text_t(0.62, -4.2, -2.2) + ring(16.8, 16.6, 3.3, 1.6)
                          + taper("M20.2 12.8 V20.6", "lin", 2.2, 1.4)),
    "text_underline": lambda: (taper("M7 3.6 V10.6 C7 17.2 17 17.2 17 10.6 V3.6", "swell", 2.5)
                               + taper("M4.2 20.6 H19.8", "swell", 2.0)),
    "text_strike": lambda: (m_text_t(0.8, 0, -0.4) + taper("M2.8 12.8 H21.2", "swell", 2.0)),
    "text_outline": lambda: plate("M4 3.6 H20 V7.8 H14.3 V20.4 H9.7 V7.8 H4 Z", 1.5),
    "text_shadow": lambda: ('<g fill-opacity=".38">' + m_text_t(0.8, 1.8, 1.8) + '</g>'
                            + m_text_t(0.8, -1.4, -1.4)),
    "text_spacing": lambda: (m_text_t(0.56, 0, -4.4) + arrow(9.4, 18, 2.8, 18, 2.2, 1.8)
                             + arrow(14.6, 18, 21.2, 18, 2.2, 1.8)),
}


def enum_name(file_name):
    special = {"lut": "Lut_3D", "gpu": "Gpu", "scene_3d": "Scene_3D", "ui": "Ui"}
    if file_name in special:
        return special[file_name]
    return "_".join(part.capitalize() for part in file_name.split("_"))


EXT_ORDER = [(enum_name(name), name) for name in EXT]
