# Sirca kusu (puruzsuz cam): imza modeli, gorseli ve videosu. Blender 4.2 betigi.
#
# Sirca hem cam hem bir kus adi. Bu betik logodaki otucu kusu ufleme cam bir heykel
# olarak kurar: puruzsuz kehribar govde (gogus sari, sirt ve kanat turuncu-kirmizi),
# govdede ince tuy oyuklari, kat kat tuylerden kanatlar. Iki poz vardir:
#   tunek : kanatlar kapali, kivrimli koyu cam bir dala tunemis (imza gorseli)
#   ucus  : kanat cirpan kus (video ve baslangic ekrani dongusu)
# Model, malzeme, animasyon ve sahne (gun batimi bahcesi, bokeh) tamamen proseduraldir;
# dis varlik kullanilmaz, ayni tohumla ayni sonuc cikar. Yuzeyli "Cam Tuy" surumu: cam_tuy/.
#
# Kullanim (proje kokunden):
#   blender -b -P resources/sirca_kus/sirca_kus_uret.py -- <cikti_klasoru> <adimlar> [onizleme]
#   adimlar (virgulle): model, imza, video, dongu, ucus_kare   (varsayilan: model,ucus_kare,video,dongu)
#     model     : sirca_kus.glb (ucus, animasyonlu), sirca_kus_tunek.glb (kus + dal),
#                 sirca_kus.obj (sadelestirilmis, ucgen; Kivilcim'in OBJ okuyucusu icin), .blend dosyalari
#     imza      : sirca_kus_imza_1080p.png (tunek)
#     video     : sirca_kus_dongu_1080p.mp4 (ucus, kesintisiz donen 2 sn)
#     dongu     : dongu_512/kus_####.png (ucus, seffaf zemin; baslangic ekrani icin)
#     ucus_kare : sirca_kus_ucus_1080p.png (ucus pozundan tek kare)
#   onizleme: dusuk cozunurluk ve ornek sayisi (yalnizca imza / ucus_kare icin)

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(ARGS[0]) if ARGS else os.path.dirname(os.path.abspath(__file__))
STEPS = set((ARGS[1] if len(ARGS) > 1 else "model,ucus_kare,video,dongu").split(","))
PREVIEW = len(ARGS) > 2 and ARGS[2] == "onizleme"

FPS = 30
LOOP = 60            # 2 sn; son kare ilk kareye esit, video kesintisiz doner
FLAP = 15            # kanat cirpma periyodu (kare)
FLIGHT_STILL = 3
SEED = 1907

PERCH_PITCH = math.radians(18.0)       # tunekte bas yukarida, kuyruk asagida
FOOT_LOCAL = [(0.02, 0.10, -0.40), (0.02, -0.10, -0.40)]
BRANCH_R = 0.062


# ==== Yardimcilar ====

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    random.seed(SEED)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = LOOP
    return scene


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def mesh_object(name, bm, mat=None, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    if mat:
        me.materials.append(mat)
    return link(bpy.data.objects.new(name, me))


def add_subsurf(ob, levels=2, render=2):
    m = ob.modifiers.new("Puruzsuz", "SUBSURF")
    m.levels = levels
    m.render_levels = render
    return m


def add_solidify(ob, thickness):
    m = ob.modifiers.new("Kalinlik", "SOLIDIFY")
    m.thickness = thickness
    m.offset = 0.0
    return m


def catmull_rom(points, samples_per_seg=14):
    """Kontrol noktalarindan yumusak orta cizgi (dal, sap)."""
    pts = [Vector(p) for p in points]
    pts = [pts[0] * 2 - pts[1]] + pts + [pts[-1] * 2 - pts[-2]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-2])
    return out


def tube(name, pts, radius, radii=None, mat=None, nurbs=False):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 5
    cu.use_fill_caps = True
    cu.resolution_u = 6
    sp = cu.splines.new("NURBS" if nurbs else "POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (p[0], p[1], p[2], 1.0)
        sp.points[i].radius = radii[i] if radii else 1.0
    if nurbs:
        sp.order_u = 4
        sp.use_endpoint_u = True
    if mat:
        cu.materials.append(mat)
    return link(bpy.data.objects.new(name, cu))


def look_at(ob, target):
    c = ob.constraints.new("TRACK_TO")
    c.target = target
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"


def basis(x_axis, y_axis, z_axis, origin=(0, 0, 0)):
    m = Matrix.Identity(4)
    for r in range(3):
        m[r][0], m[r][1], m[r][2], m[r][3] = x_axis[r], y_axis[r], z_axis[r], origin[r]
    return m


# ==== Malzemeler ====

def nodes_of(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    return nt, nt.nodes.new("ShaderNodeOutputMaterial")


def glass(name, color, absorb=None, density=0.0, roughness=0.02, ramp=None, ramp_axis="Z",
          ramp_range=(-0.4, 0.5), bump=None, coat=0.3, glow=0.0, glow_color=None):
    """Ufleme cam: yuzey rengi (istege bagli eksen boyunca gecis) + kalin yerde koyulasan
    hacim sogurmasi + istege bagli tuy / damar oyuklari (bump)."""
    mat = bpy.data.materials.new(name)
    nt, out = nodes_of(mat)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = 1.5
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    if ramp:
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        rng = nt.nodes.new("ShaderNodeMapRange")
        rng.inputs["From Min"].default_value, rng.inputs["From Max"].default_value = ramp_range
        cr = nt.nodes.new("ShaderNodeValToRGB")
        els = cr.color_ramp.elements
        els[0].position, els[0].color = ramp[0][0], (*ramp[0][1], 1.0)
        els[1].position, els[1].color = ramp[-1][0], (*ramp[-1][1], 1.0)
        for pos, col in ramp[1:-1]:
            els.new(pos).color = (*col, 1.0)
        nt.links.new(coord.outputs["Object"], sep.inputs["Vector"])
        nt.links.new(sep.outputs[ramp_axis], rng.inputs["Value"])
        nt.links.new(rng.outputs["Result"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
        if glow > 0.0:
            # Yuzeyde hafif isima: yesil ortami geciren cam yine de kendi renginde parlar.
            nt.links.new(cr.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = glow * 0.15
    if bump:
        scale, strength, distortion, profile = bump
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.wave_type = "BANDS"
        wave.bands_direction = "Z" if profile == "z" else "X"
        wave.inputs["Scale"].default_value = scale
        wave.inputs["Distortion"].default_value = distortion
        wave.inputs["Detail"].default_value = 2.0
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = strength
        bn.inputs["Distance"].default_value = 0.01
        nt.links.new(coord.outputs["Object"], wave.inputs["Vector"])
        nt.links.new(wave.outputs["Fac"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bn.outputs["Normal"], bsdf.inputs["Coat Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if absorb:
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = (*absorb, 1.0)
        vol.inputs["Density"].default_value = density
        if glow > 0.0:
            # Gunesle dolmus cam taklidi: hafif hacim isimasi, renk sogurmayla ayni tonda.
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (*(glow_color or absorb), 1.0)
            em.inputs["Strength"].default_value = glow
            if ramp and glow_color is None:     # isima da renk gecisini izler (gogus sari, tepe kirmizi)
                nt.links.new(cr.outputs["Color"], em.inputs["Color"])
            add = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(vol.outputs["Volume"], add.inputs[0])
            nt.links.new(em.outputs["Emission"], add.inputs[1])
            nt.links.new(add.outputs["Shader"], out.inputs["Volume"])
        else:
            nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def emissive(name, color, strength):
    mat = bpy.data.materials.new(name)
    nt, out = nodes_of(mat)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def diffuse(name, color, roughness=0.7):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = roughness
    return mat


class Mats:
    def __init__(self):
        # Imza gorseline gore: alt gogus sari-altin, bas tepesi ve sirt kirmizi-turuncu,
        # kanat koyu kirmizi, kuyruk acik kehribar.
        self.body = glass("CamGovde", (1.0, 0.85, 0.30), absorb=(1.0, 0.42, 0.04), density=0.9,
                          ramp=[(0.0, (1.0, 0.66, 0.07)), (0.45, (1.0, 0.44, 0.035)), (0.75, (1.0, 0.22, 0.025)),
                                (1.0, (0.80, 0.07, 0.02))],
                          ramp_range=(-0.32, 0.50), bump=(16.0, 0.035, 0.8, "z"), glow=1.1)
        self.wing = glass("CamKanat", (1.0, 0.32, 0.12), absorb=(0.90, 0.10, 0.03), density=2.6,
                          roughness=0.03, glow=0.8, glow_color=(1.0, 0.22, 0.04))
        self.tail = glass("CamKuyruk", (1.0, 0.90, 0.72), absorb=(1.0, 0.52, 0.18), density=1.6, glow=1.6,
                          glow_color=(1.0, 0.70, 0.35))
        self.beak = glass("CamGaga", (0.85, 0.35, 0.20), absorb=(0.55, 0.12, 0.05), density=6.0, roughness=0.05)
        self.eye = glass("CamGoz", (0.25, 0.12, 0.05), absorb=(0.15, 0.05, 0.02), density=40.0, roughness=0.02,
                         coat=1.0)
        self.leg = glass("CamAyak", (1.0, 0.55, 0.35), absorb=(0.6, 0.16, 0.05), density=9.0)
        self.branch = glass("CamDal", (0.70, 0.62, 0.72), absorb=(0.30, 0.20, 0.32), density=7.0,
                            roughness=0.04, bump=(6.0, 0.25, 6.0, "x"))
        self.leaf = glass("CamYaprak", (0.78, 1.0, 0.62), absorb=(0.40, 0.78, 0.22), density=9.0,
                          roughness=0.04, bump=(30.0, 0.15, 1.5, "x"))
        self.petal = glass("CamTacYaprak", (1.0, 0.96, 0.93), absorb=(1.0, 0.82, 0.78), density=1.5)
        self.flower_core = glass("CamCicekGobek", (1.0, 0.80, 0.40), absorb=(1.0, 0.55, 0.1), density=6.0)
        self.bud = glass("CamTomurcuk", (1.0, 0.55, 0.50), absorb=(0.75, 0.10, 0.06), density=10.0)
        self.stem = glass("CamSap", (0.75, 0.95, 0.60), absorb=(0.35, 0.65, 0.18), density=8.0)
        self.foliage = diffuse("Yesillik", (0.035, 0.07, 0.022), 0.6)


# ==== Kus ====
# Kus -X yonune (sola, logodaki gibi) bakar; Z yukari; govde boyu ~1 birim.

def build_body(mats):
    """Govde + bas metaball'la tek parca: ufleme camin yumusak gecisleri."""
    mb = bpy.data.metaballs.new("GovdeMB")
    mb.resolution = 0.03
    mb.render_resolution = 0.03
    mb.threshold = 0.6
    for kind, co, r, size in (
            ("ELLIPSOID", (0.00, 0.0, 0.00), 0.50, (1.00, 0.64, 0.70)),
            ("BALL", (-0.20, 0.0, -0.05), 0.42, None),        # dolgun gogus
            ("BALL", (0.08, 0.0, -0.11), 0.36, None),         # karin
            ("BALL", (-0.36, 0.0, 0.17), 0.27, None),         # boyun
            ("BALL", (-0.52, 0.0, 0.31), 0.30, None),         # bas
            ("ELLIPSOID", (0.44, 0.0, 0.05), 0.30, (1.45, 0.52, 0.42))):   # kuyruk kokune incelen sirt
        el = mb.elements.new()
        el.type = kind
        el.co = co
        el.radius = r
        el.stiffness = 2.0
        if size:
            el.size_x, el.size_y, el.size_z = size
    mob = link(bpy.data.objects.new("GovdeMB", mb))
    deps = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(mob.evaluated_get(deps))
    bpy.data.objects.remove(mob)
    bpy.data.metaballs.remove(mb)
    me.name = "Govde"
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mats.body)
    body = link(bpy.data.objects.new("Govde", me))
    sm = body.modifiers.new("Yumusat", "SMOOTH")
    sm.factor = 0.6
    sm.iterations = 6
    add_subsurf(body, 1, 2)
    return body


def body_tree(body):
    deps = bpy.context.evaluated_depsgraph_get()
    return BVHTree.FromObject(body, deps)


def surface_point(tree, origin, direction):
    hit, normal, _, _ = tree.ray_cast(Vector(origin), Vector(direction).normalized())
    return hit, normal


def build_face(mats, tree):
    head = Vector((-0.52, 0.0, 0.31))
    parts = []
    # Gaga: bastan one, hafif asagi; ucu kivrik koni.
    p, n = surface_point(tree, head, (-1.0, 0.0, -0.18))
    axis = Vector((-1.0, 0.0, -0.22)).normalized()
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=0.085, radius2=0.004,
                          depth=0.22)
    for v in bm.verts:                     # koni Z boyunca; ucu (z>0) asagi kivrilir, ust cene kalin
        t = (v.co.z + 0.11) / 0.22
        v.co.x -= 0.03 * t * t
        if v.co.x > 0:
            v.co.x *= 0.85
    rot = axis.to_track_quat("Z", "X").to_matrix().to_4x4()
    bm.transform(Matrix.Translation(p - axis * 0.035) @ rot)
    beak = mesh_object("Gaga", bm, mats.beak)
    add_subsurf(beak, 1, 2)
    parts.append(beak)
    # Gozler: bas yuzeyine yarim gomulu koyu cam.
    for side in (1.0, -1.0):
        p, n = surface_point(tree, head, (-0.42, 0.78 * side, 0.34))
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=14, radius=0.046)
        bm.transform(Matrix.Translation(p - n * 0.016))
        parts.append(mesh_object("Goz_" + ("R" if side > 0 else "L"), bm, mats.eye))
    return parts


def add_feather(bm, mat4, length, width, ridge=0.016, camber=0.02, segments=12):
    """Tek tuy: kok ince (kalem), ortasi genis, ucu yuvarlak; ortadan gecen sirt.
    Yerel: +X boyunca uzanir, Y genislik, Z sirt. Puruzsuzluk alt bolumlemeden gelir."""
    rows = []
    for i in range(segments + 1):
        t = i / segments
        w = width * 0.5 * (math.sin(math.pi * min(t * 1.08, 1.0)) ** 0.55) * (1.0 - 0.25 * t) + 0.004
        z = camber * math.sin(math.pi * t)
        rows.append([bm.verts.new(mat4 @ Vector((length * t, side * w, z + (ridge if side == 0 else 0.0))))
                     for side in (1, 0, -1)])
    for i in range(segments):
        a, b = rows[i], rows[i + 1]
        bm.faces.new((a[0], b[0], b[1], a[1]))
        bm.faces.new((a[1], b[1], b[2], a[2]))


def wing_layout(spread):
    """Kanat tuyleri (yerel: Y = aciklik, X = kirisi/geriye). spread 0 = kapali, 1 = acik.
    Her oge: (kok_x, kok_y, z_katmani, aci_derece (+Y'den +X'e), boy, en)."""
    lerp = lambda a, b: a + (b - a) * spread
    items = []
    ys = lerp(0.55, 1.0)
    for k in range(8):           # birincil tuyler: acikken disa yelpaze, kapaliyken geriye
        u = k / 7
        items.append((0.06, (0.44 - 0.12 * u) * ys, 0.000 + 0.002 * k,
                      lerp(2 + 9 * u, 10 + 52 * u), 0.62 - 0.22 * u, 0.17))
    for k in range(7):           # ikincil tuyler
        u = k / 6
        items.append((0.08, (0.30 - 0.27 * u) * ys, 0.006 + 0.002 * k,
                      lerp(14 + 10 * u, 74 + 18 * u), 0.40, 0.16))
    for k in range(8):           # buyuk ortu tuyleri (pul pul)
        u = k / 7
        items.append((0.00, (0.42 - 0.40 * u) * ys, 0.024, lerp(22 + 10 * u, 84 + 8 * u), 0.22, 0.15))
    for k in range(6):           # kucuk ortu tuyleri
        u = k / 5
        items.append((-0.06, (0.36 - 0.33 * u) * ys, 0.040, lerp(28 + 8 * u, 88), 0.14, 0.10))
    return items


def build_wing(name, mats, spread):
    bm = bmesh.new()
    for x, y, z, ang, length, width in wing_layout(spread):
        theta = math.radians(ang)
        direction = Vector((math.sin(theta), math.cos(theta), 0.0))
        rot = Matrix.Rotation(math.atan2(direction.y, direction.x), 4, "Z")
        add_feather(bm, Matrix.Translation((x, y, z)) @ rot, length, width)
    ob = mesh_object(name, bm, mats.wing)
    add_solidify(ob, 0.011)
    add_subsurf(ob, 1, 2)
    return ob


def build_tail(mats):
    bm = bmesh.new()
    for i, ang in enumerate((-15, 15, -7, 7, 0)):          # ayri ayri secilen acik yelpaze
        lift = 0.010 * i
        add_feather(bm, Matrix.Translation((0, 0, lift)) @ Matrix.Rotation(math.radians(ang), 4, "Z"),
                    0.86 - 0.06 * abs(ang) / 15, 0.16, camber=0.03)
    ob = mesh_object("Kuyruk", bm, mats.tail)
    add_solidify(ob, 0.012)
    add_subsurf(ob, 1, 2)
    return ob


class Bird:
    def __init__(self, mats, pose):
        self.root = link(bpy.data.objects.new("SircaKusu", None))
        self.body = build_body(mats)
        tree = body_tree(self.body)
        self.face = build_face(mats, tree)
        self.tail = build_tail(mats)
        self.tail.location = (0.42, 0.0, 0.06)
        self.tail.rotation_euler = (0.0, math.radians(-30.0 if pose == "tunek" else -14.0), 0.0)
        spread = 0.0 if pose == "tunek" else 1.0
        self.pivots, self.wings = [], []
        for side in (1.0, -1.0):
            pivot = link(bpy.data.objects.new("Omuz_" + ("R" if side > 0 else "L"), None))
            pivot.location = (-0.10, 0.25 * side, 0.13)
            wing = build_wing("Kanat_" + ("R" if side > 0 else "L"), mats, spread)
            if pose == "tunek":
                # Kapali kanat govdenin yaninda: aciklik geriye-asagi, ust yuz disa, kiris asagi.
                a = math.radians(22.0)
                span = Vector((math.cos(a), 0.0, -math.sin(a)))
                normal = Vector((0.0, side, 0.25)).normalized()
                chord = normal.cross(span).normalized() * (1.0 if side > 0 else -1.0)
                if chord.z > 0:
                    chord = -chord
                span = normal.cross(chord).normalized() if side < 0 else chord.cross(normal).normalized()
                wing.matrix_world = basis(chord, span, normal)
                wing.location = (0.0, 0.035 * side, 0.0)
            else:
                wing.matrix_world = basis((1, 0, 0), (0, side, 0), (0, 0, 1))
            wing.parent = pivot
            pivot.parent = self.root
            self.pivots.append(pivot)
            self.wings.append(wing)
        self.legs = []
        for ob in (self.body, *self.face, self.tail):
            ob.parent = self.root

    def parts(self):
        return [self.body, *self.face, self.tail, *self.wings, *self.legs]


def animate_flight(bird):
    frames = range(1, LOOP + 2)
    w = 2.0 * math.pi / FLAP
    s = 2.0 * math.pi / LOOP

    def keys(ob, path, fn):
        for f in frames:
            setattr(ob, path, fn(f))
            ob.keyframe_insert(data_path=path, frame=f)

    for pivot, side in zip(bird.pivots, (1.0, -1.0)):
        keys(pivot, "rotation_euler",
             lambda f, sd=side: (sd * math.radians(12.0 + 58.0 * math.sin(w * (f - 1))), 0.0,
                                 sd * math.radians(10.0 * math.cos(w * (f - 1)))))
    keys(bird.root, "location",
         lambda f: (0.0, 0.0, 0.05 * math.sin(w * (f - 1) - math.pi / 2) + 0.03 * math.sin(s * (f - 1))))
    keys(bird.root, "rotation_euler",
         lambda f: (0.0, math.radians(2.0 * math.sin(w * (f - 1))), math.radians(5.0 * math.sin(s * (f - 1)))))
    keys(bird.tail, "rotation_euler",
         lambda f: (0.0, math.radians(-14.0 + 4.0 * math.sin(w * (f - 1) + 1.2)), 0.0))


# ==== Dal, ayaklar, yapraklar (tunek) ====

def perch_frame():
    return Matrix.Rotation(PERCH_PITCH, 4, "Y")


def build_perch(mats, bird):
    m = perch_frame()
    feet = [m @ Vector(f) for f in FOOT_LOCAL]
    fx, fz = feet[0].x, feet[0].z
    top = fz - 0.11                                  # bacak boyu
    cz = top - BRANCH_R
    ctrl = [(-1.05, -1.55, -1.55), (-0.55, -1.05, -1.00), (fx - 0.02, -0.42, cz - 0.01), (fx, 0.0, cz),
            (fx + 0.02, 0.42, cz + 0.01), (0.45, 0.95, cz + 0.08), (1.10, 1.25, cz + 0.35),
            (1.45, 0.95, cz + 0.75), (1.20, 0.65, cz + 0.95)]
    center = catmull_rom(ctrl, 18)
    n = len(center)
    radii = [1.25 - 0.75 * (i / (n - 1)) ** 1.3 for i in range(n)]
    branch = tube("Dal", center, BRANCH_R, radii, mats.branch)
    objs = [branch]

    # Bacaklar ve parmaklar: dali kavrar (dal ayak altinda Y boyunca uzanir).
    for k, foot in enumerate(feet):
        y = foot.y
        knee = foot + Vector((-0.01, 0.0, -0.05))
        objs.append(tube(f"Bacak_{k}", [foot + Vector((0, 0, 0.06)), knee, Vector((fx, y, top + 0.005))],
                         0.017, [1.0, 0.9, 0.8], mats.leg, nurbs=True))
        c = Vector((fx, y, cz))
        rad = BRANCH_R + 0.013
        for j, (dy, sweep) in enumerate(((-0.03, 135), (0.0, 145), (0.03, 135), (0.0, -125))):
            pts = []
            for i in range(9):
                phi = math.radians(sweep * i / 8)
                pts.append(c + Vector((-math.sin(phi) * rad, dy * (i / 8), math.cos(phi) * rad)))
            objs.append(tube(f"Parmak_{k}_{j}", pts, 0.013, [1.0 - 0.55 * i / 8 for i in range(9)],
                             mats.leg, nurbs=True))

    # Yapraklar: daldan cikan kisa saplarda, cam.
    rnd = random.Random(SEED + 7)
    for idx in (int(n * 0.12), int(n * 0.22), int(n * 0.30), int(n * 0.62), int(n * 0.70), int(n * 0.82),
                int(n * 0.90)):
        p = center[idx]
        t = (center[min(idx + 1, n - 1)] - center[max(idx - 1, 0)]).normalized()
        out = t.cross(Vector((0, 0, 1)))
        if out.length < 1e-3:
            out = Vector((1, 0, 0))
        out = (out.normalized() * rnd.choice((-1, 1)) + Vector((0, 0, rnd.uniform(0.2, 0.9)))).normalized()
        base = p + out * BRANCH_R * radii[idx] * 0.8
        tip = base + out * 0.07
        objs.append(tube(f"YaprakSap_{idx}", [base, base.lerp(tip, 0.5) + Vector((0, 0, 0.01)), tip], 0.006,
                         None, mats.stem, nurbs=True))
        objs.append(build_leaf(mats, tip, out, rnd))
    for ob in objs:
        ob.parent = None
    return objs


def build_leaf(mats, base, direction, rnd):
    """Sivri uclu cam yaprak: orta damar, hafif kivrik."""
    length = rnd.uniform(0.30, 0.40)
    width = length * 0.42
    bm = bmesh.new()
    rows = []
    seg = 10
    for i in range(seg + 1):
        t = i / seg
        w = width * 0.5 * math.sin(math.pi * t) ** 0.8 * (1.0 - 0.15 * t)
        z = 0.035 * math.sin(math.pi * t) - 0.03 * t * t
        rows.append([bm.verts.new((length * t, s * w, z - abs(s) * 0.012 + (0.006 if s == 0 else 0)))
                     for s in (1, 0, -1)])
    for i in range(seg):
        a, b = rows[i], rows[i + 1]
        bm.faces.new((a[0], b[0], b[1], a[1]))
        bm.faces.new((a[1], b[1], b[2], a[2]))
    side = direction.cross(Vector((0, 0, 1)))
    if side.length < 1e-3:
        side = Vector((0, 1, 0))
    side.normalize()
    normal = side.cross(direction).normalized()
    roll = Matrix.Rotation(rnd.uniform(-0.6, 0.6), 4, direction)
    bm.transform(Matrix.Translation(base) @ roll @ basis(direction, side, normal))
    ob = mesh_object("Yaprak", bm, mats.leaf)
    add_solidify(ob, 0.006)
    add_subsurf(ob, 1, 2)
    return ob


# ==== Sahne: gun batimi bahcesi ====

def build_world(sun_dir):
    world = bpy.data.worlds.new("Gok")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = sun_dir
    clamp = nt.nodes.new("ShaderNodeMath")
    clamp.operation = "MAXIMUM"
    clamp.inputs[1].default_value = 0.0
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 3.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].color = (0.055, 0.060, 0.025, 1.0)          # bahcenin yesil karanligi
    els[1].color = (2.2, 1.30, 0.55, 1.0)              # gunes tarafinda sicak pus
    mid = els.new(0.30)
    mid.color = (0.40, 0.27, 0.10, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(coord.outputs["Generated"], dot.inputs[0])
    nt.links.new(dot.outputs["Value"], clamp.inputs[0])
    nt.links.new(clamp.outputs["Value"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def sphere(name, loc, r, mat, subdiv=2):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    bm.transform(Matrix.Translation(loc))
    return mesh_object(name, bm, mat)


def build_garden(mats, sun_dir):
    """Odak disinda kalacak bahce: yesillik, sicak isik lekeleri (bokeh), cam cicekler, tomurcuklar."""
    rnd = random.Random(SEED + 11)
    objs = []
    for i in range(46):                         # karanlik yesil zemin kitlesi
        loc = Vector((rnd.uniform(-9, 9), rnd.uniform(7.0, 15.0), rnd.uniform(-4.0, 1.5)))
        ob = sphere(f"Yesillik_{i}", loc, rnd.uniform(0.8, 1.8), mats.foliage, 3)
        ob.scale = (1.0, rnd.uniform(0.6, 1.0), rnd.uniform(0.7, 1.4))
        objs.append(ob)
    warm = emissive("Bokeh", (1.0, 0.70, 0.35), 6.0)
    green = emissive("BokehYesil", (0.70, 0.95, 0.45), 3.0)
    for i in range(150):                        # isik lekeleri: gunes tarafinda yogun
        y = rnd.uniform(2.2, 9.0)
        loc = Vector((rnd.uniform(-5.5, 4.5), y, rnd.uniform(-2.2, 2.6)))
        toward = max(0.0, Vector(loc).normalized().dot(Vector(sun_dir)))
        mat = warm if rnd.random() < 0.65 + 0.35 * toward else green
        objs.append(sphere(f"Bokeh_{i}", loc, rnd.uniform(0.018, 0.05) * (1 + y * 0.08), mat, 2))
    # Cam cicekler ve tomurcuklar (orta uzaklikta, bulanik ama secilebilir).
    for i, (x, y, z, s) in enumerate(((-2.6, 2.6, -0.4, 1.0), (2.4, 2.2, -0.9, 0.9), (3.2, 3.4, 0.3, 1.1),
                                      (-3.4, 3.8, 0.6, 1.0))):
        stem_top = Vector((x, y, z))
        objs.append(tube(f"CicekSap_{i}", [stem_top + Vector((0.1, 0, -2.5)), stem_top + Vector((-0.05, 0, -1.2)),
                                           stem_top], 0.022 * s, None, mats.stem, nurbs=True))
        for k in range(6):
            ang = k * math.pi / 3 + rnd.uniform(-0.15, 0.15)
            d = Vector((math.cos(ang), math.sin(ang) * 0.6, 0.35)).normalized()
            bm = bmesh.new()
            add_feather(bm, Matrix.Identity(4), 0.42 * s, 0.22 * s, ridge=0.01, camber=0.05, segments=8)
            side = d.cross(Vector((0, 0, 1)))
            side = side.normalized() if side.length > 1e-3 else Vector((0, 1, 0))
            bm.transform(Matrix.Translation(stem_top) @ basis(d, side, side.cross(d).normalized()))
            petal = mesh_object(f"TacYaprak_{i}_{k}", bm, mats.petal)
            add_solidify(petal, 0.008)
            add_subsurf(petal, 1, 1)
            objs.append(petal)
        objs.append(sphere(f"CicekGobek_{i}", stem_top + Vector((0, 0, 0.05)), 0.09 * s, mats.flower_core))
    for i, (x, y, z) in enumerate(((1.7, 3.0, 0.9), (2.3, 3.6, 1.4), (2.9, 4.4, 1.0), (1.2, 4.8, 1.8),
                                   (3.6, 5.0, 1.6))):
        top = Vector((x, y, z))
        objs.append(tube(f"TomurcukSap_{i}", [top + Vector((0, 0, -3.0)), top], 0.02, None, mats.stem))
        bud = sphere(f"Tomurcuk_{i}", top + Vector((0, 0, 0.28)), 0.12, mats.bud, 3)
        bud.scale = (0.75, 0.75, 2.6)
        objs.append(bud)
    return objs


def area_light(name, loc, size, power, color, target):
    data = bpy.data.lights.new(name, "AREA")
    data.size = size
    data.energy = power
    data.color = color
    ob = link(bpy.data.objects.new(name, data))
    ob.location = loc
    look_at(ob, target)
    return ob


def build_stage(pose, focus_target):
    sun_dir = Vector((-0.30, 0.90, 0.30)).normalized()       # kusun arkasi, sol ust: arka isik
    build_world(tuple(sun_dir))
    sun = bpy.data.lights.new("Gunes", "SUN")
    sun.energy = 5.0
    sun.angle = math.radians(1.5)
    sun.color = (1.0, 0.70, 0.42)
    sun_ob = link(bpy.data.objects.new("Gunes", sun))
    sun_ob.rotation_euler = (-sun_dir).to_track_quat("-Z", "Y").to_euler()
    # Gunes pusu: kusun arkasinda, sol ustte parlak sicak leke; cam icinden gecip arka isik verir.
    haze_mat = emissive("GunesPusu", (1.0, 0.72, 0.42), 5.0)
    hn = haze_mat.node_tree
    lw = hn.nodes.new("ShaderNodeLayerWeight")         # kenara dogru sonen yumusak leke
    lw.inputs["Blend"].default_value = 0.5
    inv = hn.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    pw = hn.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 4.0
    mul = hn.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 6.0
    hn.links.new(lw.outputs["Facing"], inv.inputs[1])
    hn.links.new(inv.outputs["Value"], pw.inputs[0])
    hn.links.new(pw.outputs["Value"], mul.inputs[0])
    hn.links.new(mul.outputs["Value"], hn.nodes["Emission"].inputs["Strength"])
    haze_mat.blend_method = "BLEND"
    haze = sphere("GunesPusu", sun_dir * 6.5, 2.4, haze_mat, 3)
    haze.visible_shadow = False
    haze.visible_camera = False             # gorunur leke dikkat dagitiyor; yalnizca camda yansir
    target = link(bpy.data.objects.new("Odak", None))
    target.location = (0.05, 0.0, -0.02) if pose == "tunek" else (0.0, 0.0, 0.15)
    area_light("OnIsik", (-2.4, -2.6, 1.2), 2.5, 260.0, (1.0, 0.86, 0.70), target)
    area_light("DolguIsik", (2.6, -2.0, -0.4), 3.0, 60.0, (0.55, 0.70, 1.0), target)

    cam_data = bpy.data.cameras.new("Kamera")
    cam_data.lens = 78.0 if pose == "tunek" else 60.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus_target
    cam_data.dof.aperture_fstop = 0.22      # kus ~1.4 birim: makro olcegi taklidi, guclu bokeh
    cam = link(bpy.data.objects.new("Kamera", cam_data))
    cam.location = (-2.55, -6.10, 0.25) if pose == "tunek" else (-2.55, -6.50, 0.55)
    look_at(cam, target)
    bpy.context.scene.camera = cam
    return sun_dir



# ==== Kivilcim akislari (ucus) ====
# Kusun cevresinde dolanan ates seritleri: her serit boyunca akan parlak kuyruklu yildizlar.
# Akis bir zaman degeriyle surulur (kare 1 -> 0, kare LOOP+1 -> 1, dogrusal); desen fract()
# ile tekrarlandigi icin video kesintisiz doner. Kivilcim parcaciklari kapali yorungelerde
# dongu basina tam bir tur atar.

FIRE_CENTER = Vector((0.05, 0.0, -0.12))


def orbit(theta, rx, ry, tilt, phase, wobble):
    r = 1.0 + wobble * math.sin(3.0 * theta + phase)
    p = Vector((rx * r * math.cos(theta), ry * r * math.sin(theta), 0.16 * math.sin(2.0 * theta + phase)))
    return FIRE_CENTER + tilt @ p


def fire_material(name, comets, phase, strength):
    mat = bpy.data.materials.new(name)
    nt, out = nodes_of(mat)
    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    clock = nt.nodes.new("ShaderNodeValue")
    clock.name = "Saat"
    clock.outputs[0].default_value = 0.0
    m_k = nt.nodes.new("ShaderNodeMath"); m_k.operation = "MULTIPLY"; m_k.inputs[1].default_value = comets
    m_t = nt.nodes.new("ShaderNodeMath"); m_t.operation = "MULTIPLY"; m_t.inputs[1].default_value = 2.0
    sub = nt.nodes.new("ShaderNodeMath"); sub.operation = "SUBTRACT"
    add = nt.nodes.new("ShaderNodeMath"); add.operation = "ADD"; add.inputs[1].default_value = phase
    fr = nt.nodes.new("ShaderNodeMath"); fr.operation = "FRACT"
    pw = nt.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 5.0
    # Uclarda sonme: 4u(1-u)
    inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    prod = nt.nodes.new("ShaderNodeMath"); prod.operation = "MULTIPLY"
    fade = nt.nodes.new("ShaderNodeMath"); fade.operation = "MULTIPLY"; fade.inputs[1].default_value = 4.0
    base = nt.nodes.new("ShaderNodeMath"); base.operation = "ADD"; base.inputs[1].default_value = 0.06
    inten = nt.nodes.new("ShaderNodeMath"); inten.operation = "MULTIPLY"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].color = (1.0, 0.25, 0.02, 1.0)
    els[1].color = (1.0, 0.92, 0.60, 1.0)
    els.new(0.5).color = (1.0, 0.55, 0.08, 1.0)
    em = nt.nodes.new("ShaderNodeEmission")
    st = nt.nodes.new("ShaderNodeMath"); st.operation = "MULTIPLY"; st.inputs[1].default_value = strength
    alpha = nt.nodes.new("ShaderNodeMath"); alpha.operation = "MULTIPLY"; alpha.inputs[1].default_value = 3.0
    alpha.use_clamp = True
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    L = nt.links.new
    L(uv.outputs["UV"], sep.inputs["Vector"])
    L(sep.outputs["X"], m_k.inputs[0])
    L(clock.outputs[0], m_t.inputs[0])
    L(m_k.outputs[0], sub.inputs[0]); L(m_t.outputs[0], sub.inputs[1])
    L(sub.outputs[0], add.inputs[0]); L(add.outputs[0], fr.inputs[0]); L(fr.outputs[0], pw.inputs[0])
    L(sep.outputs["X"], inv.inputs[1]); L(sep.outputs["X"], prod.inputs[0]); L(inv.outputs[0], prod.inputs[1])
    L(prod.outputs[0], fade.inputs[0])
    L(pw.outputs[0], base.inputs[0]); L(base.outputs[0], inten.inputs[0]); L(fade.outputs[0], inten.inputs[1])
    L(inten.outputs[0], ramp.inputs["Fac"]); L(ramp.outputs["Color"], em.inputs["Color"])
    L(inten.outputs[0], st.inputs[0]); L(st.outputs[0], em.inputs["Strength"])
    L(inten.outputs[0], alpha.inputs[0])
    L(alpha.outputs[0], mix.inputs["Fac"]); L(tr.outputs["BSDF"], mix.inputs[1]); L(em.outputs["Emission"], mix.inputs[2])
    L(mix.outputs["Shader"], out.inputs["Surface"])
    # Saat: dogrusal 0 -> 1 (desende 2 tam tur: m_t = 2t)
    clock.outputs[0].keyframe_insert("default_value", frame=1)
    clock.outputs[0].default_value = 1.0
    clock.outputs[0].keyframe_insert("default_value", frame=LOOP + 1)
    for fc in nt.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.extrapolation = "LINEAR"
    return mat


def ribbon(name, pts, radius, mat, sides=6):
    """Orta cizgi boyunca ince tup; UV.x serit boyunca 0 -> 1, kalinlik uclara dogru incelir."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n = len(pts)
    rings = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        a = t.orthogonal().normalized()
        b = t.cross(a)
        u = i / (n - 1)
        rr = radius * (0.35 + 0.65 * math.sin(math.pi * u))
        rings.append([bm.verts.new(p + rr * (math.cos(2 * math.pi * j / sides) * a +
                                             math.sin(2 * math.pi * j / sides) * b)) for j in range(sides)])
    for i in range(n - 1):
        for j in range(sides):
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][(j + 1) % sides], rings[i][(j + 1) % sides]))
            for loop, (ui, vj) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                loop[uv_layer].uv = (ui / (n - 1), vj / sides)
    ob = mesh_object(name, bm, mat)
    ob.visible_shadow = False
    return ob


def build_fire():
    rnd = random.Random(SEED + 23)
    objs = []
    orbits = []
    for k in range(5):
        tilt = (Matrix.Rotation(rnd.uniform(-0.35, 0.35), 3, "X") @ Matrix.Rotation(rnd.uniform(-0.30, 0.30), 3, "Y")
                @ Matrix.Rotation(rnd.uniform(0, 2 * math.pi), 3, "Z"))
        params = dict(rx=rnd.uniform(1.35, 1.75), ry=rnd.uniform(0.85, 1.15), tilt=tilt,
                      phase=rnd.uniform(0, 6.28), wobble=rnd.uniform(0.05, 0.14))
        orbits.append(params)
        for strand in range(2):
            th0 = rnd.uniform(0, 2 * math.pi)
            span = rnd.uniform(0.8, 1.3) * math.pi
            pts = [orbit(th0 + span * i / 120, **params) + Vector((0, 0, 0.03 * strand)) for i in range(121)]
            mat = fire_material(f"Ates_{k}_{strand}", comets=rnd.choice((2, 3)), phase=rnd.random(),
                                strength=rnd.uniform(14.0, 24.0))
            objs.append(ribbon(f"AtesSerit_{k}_{strand}", pts, rnd.uniform(0.006, 0.013), mat))
    # Kivilcim parcaciklari: yorunge uzerinde, dongu basina tam bir tur.
    spark_mat = emissive("Kivilcim", (1.0, 0.70, 0.30), 40.0)
    for i in range(110):
        params = orbits[i % len(orbits)]
        th0 = rnd.uniform(0, 2 * math.pi)
        jitter = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))) * 0.07
        bob = rnd.uniform(0, 6.28)
        sp = sphere(f"Kivilcim_{i}", (0, 0, 0), rnd.uniform(0.005, 0.012), spark_mat, 1)
        sp.visible_shadow = False
        direction = rnd.choice((1, 1, -1))
        for f in range(1, LOOP + 2):
            th = th0 + direction * 2 * math.pi * (f - 1) / LOOP
            sp.location = orbit(th, **params) + jitter * (1.0 + 0.4 * math.sin(th * 2 + bob))
            sp.keyframe_insert("location", frame=f)
        for fc in sp.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
        objs.append(sp)
    # Kordaki isik: seritler kusu turuncuya boyar.
    for k, loc in enumerate(((0.9, -0.5, 0.3), (-0.8, 0.5, -0.3), (0.2, -0.8, -0.5))):
        data = bpy.data.lights.new(f"AtesIsik_{k}", "POINT")
        data.energy = 18.0
        data.color = (1.0, 0.5, 0.12)
        data.shadow_soft_size = 0.3
        lo = link(bpy.data.objects.new(f"AtesIsik_{k}", data))
        lo.location = FIRE_CENTER + Vector(loc)
        objs.append(lo)
    return objs

# ==== Render ====

def setup_render(scene, width, height, samples, transparent=False, motion_blur=True):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    device = "CPU"
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                device = kind
                break
        except TypeError:
            continue
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU" if device != "CPU" else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 24
    scene.cycles.transmission_bounces = 24
    scene.cycles.volume_bounces = 2
    scene.cycles.glossy_bounces = 8
    scene.cycles.transparent_max_bounces = 24
    scene.cycles.blur_glossy = 0.5
    scene.cycles.sample_clamp_indirect = 10.0
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = motion_blur
    scene.render.motion_blur_shutter = 0.3
    scene.render.film_transparent = transparent
    scene.cycles.film_transparent_glass = transparent
    # Filmic: AgX parlak doygun kehribari beyaza cekiyordu.
    scene.view_settings.view_transform = "Filmic"
    for look in ("Filmic - High Contrast", "High Contrast"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            continue
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 1.4
    glare.size = 7
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    if transparent:
        nt.links.new(rl.outputs["Alpha"], comp.inputs["Alpha"])
    print(f"[SircaKus] Render aygiti: {device}, {width}x{height}, {samples} ornek")


def save_png(scene, path, rgba=False):
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if rgba else "RGB"
    scene.render.image_settings.compression = 90
    scene.render.use_file_extension = True
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


# ==== Sahne kurulumlari ====

def scene_perch():
    scene = reset_scene()
    mats = Mats()
    bird = Bird(mats, "tunek")
    bird.root.matrix_world = perch_frame()
    perch = build_perch(mats, bird)
    eye = next(o for o in bird.face if o.name.startswith("Goz_L"))
    sun_dir = build_stage("tunek", eye)
    garden = build_garden(mats, sun_dir)
    return scene, bird, perch, garden


def scene_flight():
    scene = reset_scene()
    mats = Mats()
    bird = Bird(mats, "ucus")
    animate_flight(bird)
    eye = next(o for o in bird.face if o.name.startswith("Goz_L"))
    sun_dir = build_stage("ucus", eye)
    garden = build_garden(mats, sun_dir)
    build_fire()
    return scene, bird, garden


def select_only(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def curves_to_meshes(objs):
    """glTF egrileri disa aktarmaz: degerlendirilmis egrileri ag kopyasina cevirir."""
    deps = bpy.context.evaluated_depsgraph_get()
    out = []
    for ob in objs:
        if ob.type == "CURVE":
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(deps))
            for mat in ob.data.materials:
                me.materials.append(mat)
            copy = link(bpy.data.objects.new(ob.name + "_ag", me))
            copy.matrix_world = ob.matrix_world.copy()
            out.append(copy)
        else:
            out.append(ob)
    return out


def export_obj_lod(bird, path, target_tris=26000):
    """Kivilcim'in OBJ okuyucusu icin: alt bolumleme uygulanmis, birlestirilmis ve
    ucgen sayisi ~target_tris'e indirilmis tek ag (motorda BVH olmadigi icin)."""
    deps = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    for ob in [p for p in bird.parts() if p.type == "MESH"]:
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(deps))
        me.transform(ob.matrix_world)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    tris = len(bm.faces)
    lod = mesh_object("SircaKusu_LOD", bm)
    if tris > target_tris:
        dec = lod.modifiers.new("Sadelestir", "DECIMATE")
        dec.ratio = target_tris / tris
    select_only([lod])
    bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, apply_modifiers=True,
                          export_triangulated_mesh=True, export_materials=False, export_uv=False,
                          export_normals=False, export_animation=False)
    bpy.data.objects.remove(lod)
    print(f"[SircaKus] OBJ: {tris} ucgen -> ~{min(tris, target_tris)}")


def step_model():
    os.makedirs(OUT, exist_ok=True)
    scene, bird, garden = scene_flight()
    scene.frame_set(1)
    select_only([bird.root, *bird.pivots, *bird.parts()])
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "sirca_kus.glb"), export_format="GLB",
                              use_selection=True, export_animations=True, export_apply=True)
    export_obj_lod(bird, os.path.join(OUT, "sirca_kus.obj"))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "sirca_kus_ucus.blend"), compress=True,
                                check_existing=False)

    scene, bird, perch, garden = scene_perch()
    meshes = curves_to_meshes([*bird.parts(), *perch])
    select_only([bird.root, *bird.pivots, *meshes])
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "sirca_kus_tunek.glb"), export_format="GLB",
                              use_selection=True, export_animations=False, export_apply=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "sirca_kus_tunek.blend"), compress=True,
                                check_existing=False)
    print("[SircaKus] Model yazildi")


def step_still():
    scene, bird, perch, garden = scene_perch()
    w, h, spp = (960, 540, 64) if PREVIEW else (1920, 1080, 512)
    setup_render(scene, w, h, spp, motion_blur=False)
    name = "onizleme_tunek.png" if PREVIEW else "sirca_kus_imza_1080p.png"
    save_png(scene, os.path.join(OUT, name))
    print("[SircaKus] Imza yazildi")


def step_flight_still():
    scene, bird, garden = scene_flight()
    w, h, spp = (960, 540, 64) if PREVIEW else (1920, 1080, 384)
    setup_render(scene, w, h, spp)
    scene.render.motion_blur_shutter = 0.12
    scene.frame_set(FLIGHT_STILL)
    name = "onizleme_ucus.png" if PREVIEW else "sirca_kus_ucus_1080p.png"
    save_png(scene, os.path.join(OUT, name))
    print("[SircaKus] Ucus karesi yazildi")


def step_video():
    scene, bird, garden = scene_flight()
    setup_render(scene, 1920, 1080, 96)
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.use_file_extension = False
    scene.render.filepath = os.path.join(OUT, "sirca_kus_dongu_1080p.mp4")
    bpy.ops.render.render(animation=True)
    print("[SircaKus] Video yazildi")


def step_loop():
    scene, bird, garden = scene_flight()
    for ob in garden:
        ob.hide_render = True
    setup_render(scene, 512, 512, 128, transparent=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.use_file_extension = True
    scene.render.filepath = os.path.join(OUT, "dongu_512", "kus_####")
    bpy.ops.render.render(animation=True)
    print("[SircaKus] Dongu kareleri yazildi")


if "model" in STEPS:
    step_model()
if "imza" in STEPS:
    step_still()
if "ucus_kare" in STEPS:
    step_flight_still()
if "video" in STEPS:
    step_video()
if "dongu" in STEPS:
    step_loop()
