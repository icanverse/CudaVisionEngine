# Sirca kusu: imza modeli, gorseli ve videosu (Blender 4.2 betigi).
#
# Sirca hem cam hem bir kus adi. Bu betik logodaki otucu kusu "Cam Tuy" diliyle
# yeniden kurar: dusuk poligonlu, keskin yuzeyli turuncu cam; gogsunde kor
# halinde bir kivilcim (Kivilcim). Model, malzeme, kanat cirpma animasyonu ve
# sahne tamamen proseduraldir; dis varlik kullanilmaz, ayni tohumla ayni sonuc cikar.
#
# Kullanim (proje kokunden):
#   blender -b -P resources/sirca_kus/sirca_kus_uret.py -- <cikti_klasoru> <adimlar>
#   adimlar: model,imza,video,dongu (virgulle; varsayilan hepsi)
#     model : sirca_kus.blend, sirca_kus.glb (animasyonlu), sirca_kus.obj (ucgen, motor okur)
#     imza  : sirca_kus_imza_1080p.png
#     video : sirca_kus_dongu_1080p.mp4 (kesintisiz donen 2 sn)
#     dongu : dongu_512/kus_####.png (seffaf zemin; baslangic ekrani icin)

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(ARGS[0]) if ARGS else os.path.dirname(os.path.abspath(__file__))
STEPS = set((ARGS[1] if len(ARGS) > 1 else "model,imza,video,dongu").split(","))

FPS = 30
LOOP = 60            # 2 sn; son kare ilk kareye esit oldugu icin video kesintisiz doner
FLAP = 15            # kanat cirpma periyodu (kare): donguye 4 cirpma
STILL_FRAME = 2      # imza karesi: kanatlar acik ve yukarida

random.seed(1907)


# ==== Yardimcilar ====

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = LOOP
    return scene


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def object_from_bmesh(name, bm, material=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = False          # Cam Tuy: keskin yuzeyler
    if material:
        me.materials.append(material)
    return link(bpy.data.objects.new(name, me))


def bake_modifiers(ob):
    """Degistiricileri uygular (operatorsuz; arka planda guvenli)."""
    deps = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(deps))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)
    for poly in me.polygons:
        poly.use_smooth = False


def jitter(ob, amount):
    """Kristal yuzeyler: kose noktalarini normal boyunca hafifce oynatir."""
    me = ob.data
    me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
    for v in me.vertices:
        v.co += v.normal * random.uniform(-amount, amount)


def look_at(ob, target):
    c = ob.constraints.new("TRACK_TO")
    c.target = target
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"


# ==== Malzemeler ====

def glass_material(name, ramp_colors, ramp_axis="Z", ramp_range=(-0.35, 0.45), roughness=0.03, glow=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = 1.47
    bsdf.inputs["Coat Weight"].default_value = 0.25
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value = ramp_range[0]
    rng.inputs["From Max"].default_value = ramp_range[1]
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = ramp_colors[0][0], (*ramp_colors[0][1], 1.0)
    els[1].position, els[1].color = ramp_colors[-1][0], (*ramp_colors[-1][1], 1.0)
    for pos, col in ramp_colors[1:-1]:
        e = els.new(pos)
        e.color = (*col, 1.0)
    nt.links.new(coord.outputs["Object"], sep.inputs["Vector"])
    nt.links.new(sep.outputs[ramp_axis], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if glow:
        # Icteki kor camin icindeki hafif sisi aydinlatir: govde icten turuncu yanar.
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (*glow[0], 1.0)
        vol.inputs["Density"].default_value = glow[1]
        vol.inputs["Anisotropy"].default_value = 0.35
        vol.inputs["Emission Color"].default_value = (*glow[0], 1.0)
        vol.inputs["Emission Strength"].default_value = glow[2]
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def simple_material(name, color, roughness=0.3, emission=None, strength=0.0, metallic=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    return mat


# ==== Kus geometrisi ====
# Kus -X yonune (sola, logodaki gibi) bakar; Z yukari; boy ~1.4 birim (kuyruk dahil).

def build_body(mat):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        nx, ny, nz = x * 0.55, y * 0.31, z * 0.34
        if x > 0.0:                                   # kuyruga dogru incelir ve hafif kalkar
            k = 1.0 - 0.62 * x ** 1.6
            ny *= k
            nz = nz * k + 0.07 * x * x
        if x < 0.2 and z < 0.0:                       # dolgun gogus
            nz *= 1.0 + 0.18 * (0.2 - x)
        v.co = Vector((nx, ny, nz))
    body = object_from_bmesh("Govde", bm, mat)

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.24)
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((-0.42, 0.0, 0.22)))
    head = object_from_bmesh("Bas", bm, mat)

    boolean = body.modifiers.new("BasBirlesim", "BOOLEAN")
    boolean.operation = "UNION"
    boolean.solver = "EXACT"
    boolean.object = head
    bake_modifiers(body)
    bpy.data.objects.remove(head)
    jitter(body, 0.010)
    return body


def build_beak(mat):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=4, radius1=0.065,
                          radius2=0.0, depth=0.18,
                          matrix=Matrix.Translation((-0.70, 0.0, 0.205)) @ Matrix.Rotation(math.radians(-90), 4, "Y")
                          @ Matrix.Rotation(math.radians(45), 4, "Z"))
    return object_from_bmesh("Gaga", bm, mat)


def build_eyes(mat):
    eyes = []
    for side in (1.0, -1.0):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.032)
        bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((-0.541, 0.187 * side, 0.297)))
        eyes.append(object_from_bmesh("Goz_" + ("R" if side > 0 else "L"), bm, mat))
    return eyes


def add_feather(bm, base, angle, length, width, lift=0.0, ridge=0.022):
    """Tek tuy: uzun baklava, ortasinda yukselen sirt; Cam Tuy'un yuzeyli tuy dili.
    angle: tuyun yerel +X ekseninin Z etrafinda donusu (radyan)."""
    rot = Matrix.Rotation(angle, 4, "Z")
    pts = [(0.0, 0.0, 0.0), (length * 0.22, width * 0.5, 0.0), (length * 0.62, width * 0.42, 0.0),
           (length, 0.0, 0.0), (length * 0.62, -width * 0.42, 0.0), (length * 0.22, -width * 0.5, 0.0)]
    rim = [bm.verts.new(Vector(base) + rot @ Vector(q) + Vector((0, 0, lift))) for q in pts]
    spine = bm.verts.new(Vector(base) + rot @ Vector((length * 0.42, 0.0, ridge)) + Vector((0, 0, lift)))
    for i in range(len(rim)):
        bm.faces.new((rim[i], rim[(i + 1) % len(rim)], spine))


# Kanat (yerel: X = kirisi, geriye; Y = acikligi, disa): ortu tuyleri + bilekten
# yelpaze gibi acilan birincil tuyler.
PRIMARIES = [  # (bilek uzerindeki y, aci: +Y'den +X'e derece, boy)
    (0.46, 12.0, 0.50), (0.43, 24.0, 0.52), (0.39, 37.0, 0.50), (0.34, 50.0, 0.46),
    (0.28, 62.0, 0.42), (0.21, 73.0, 0.37), (0.13, 82.0, 0.33), (0.05, 88.0, 0.30),
]


def build_wing(name, side, mat):
    bm = bmesh.new()
    # Ortu: omuzdan bilege genis, yuzeyli taban.
    for i, (y0, y1) in enumerate(((0.0, 0.18), (0.16, 0.34), (0.32, 0.48))):
        add_feather(bm, (0.02 + 0.01 * i, y0, 0.012), math.pi / 2 - 0.08, (y1 - y0) + 0.12, 0.30 - 0.05 * i,
                    ridge=0.03)
    for k, (y, ang, length) in enumerate(PRIMARIES):
        theta = math.radians(ang)
        add_feather(bm, (0.05, y, -0.004 * k), math.atan2(math.cos(theta), math.sin(theta)), length, 0.085)
    for v in bm.verts:
        span = max(v.co.y, 0.0)
        v.co.z += -0.08 * math.sin(math.pi * min(span / 0.95, 1.0)) - 0.03 * v.co.x
        if side < 0:
            v.co.y = -v.co.y
    if side < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    ob = object_from_bmesh(name, bm, mat)
    solid = ob.modifiers.new("Kalinlik", "SOLIDIFY")
    solid.thickness = 0.014
    solid.offset = 0.0
    bake_modifiers(ob)
    return ob


def build_tail(mat):
    bm = bmesh.new()
    for i, ang in enumerate((-28, -14, 0, 14, 28)):
        lift = 0.012 * (2 - abs(i - 2))                 # ortadaki tuy ustte: ust uste binen yelpaze
        add_feather(bm, (0.0, 0.0, lift), math.radians(ang), 0.56, 0.11)
    for v in bm.verts:                                   # yelpaze hafif asagi egik
        v.co = Matrix.Rotation(math.radians(14), 3, "Y") @ v.co
    ob = object_from_bmesh("Kuyruk", bm, mat)
    ob.location = (0.40, 0.0, 0.10)
    solid = ob.modifiers.new("Kalinlik", "SOLIDIFY")
    solid.thickness = 0.014
    solid.offset = 0.0
    bake_modifiers(ob)
    return ob


def build_bird():
    # Acik tonlar: isik camin icinden birkac kez gecip koyulastigi icin sonuc doygun turuncu olur.
    body_glass = glass_material("CamGovde", [(0.0, (1.0, 0.82, 0.42)), (0.45, (1.0, 0.60, 0.20)),
                                             (1.0, (1.0, 0.44, 0.10))], glow=((1.0, 0.42, 0.08), 0.35, 1.1))
    wing_glass = glass_material("CamKanat", [(0.0, (1.0, 0.74, 0.36)), (1.0, (1.0, 0.48, 0.14))],
                                ramp_axis="X", ramp_range=(0.0, 0.5))
    beak_glass = glass_material("CamGaga", [(0.0, (1.0, 0.62, 0.20)), (1.0, (0.70, 0.22, 0.05))],
                                ramp_axis="X", ramp_range=(-0.8, -0.6), roughness=0.08)
    eye_mat = simple_material("Goz", (0.005, 0.004, 0.006), roughness=0.05, coat=1.0)
    ember_mat = simple_material("Kor", (1.0, 0.4, 0.05), emission=(1.0, 0.36, 0.04), strength=22.0)

    root = link(bpy.data.objects.new("SircaKusu", None))
    parts = [build_body(body_glass), build_beak(beak_glass), *build_eyes(eye_mat), build_tail(body_glass)]

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.055)
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((-0.14, 0.0, 0.0)))
    ember = object_from_bmesh("Kivilcim", bm, ember_mat)
    parts.append(ember)

    light_data = bpy.data.lights.new("KorIsigi", "POINT")
    light_data.energy = 16.0
    light_data.color = (1.0, 0.45, 0.1)
    light_data.shadow_soft_size = 0.05
    ember_light = link(bpy.data.objects.new("KorIsigi", light_data))
    ember_light.location = (-0.14, 0.0, 0.0)
    parts.append(ember_light)

    wing_r = build_wing("Kanat_R", 1.0, wing_glass)
    wing_l = build_wing("Kanat_L", -1.0, wing_glass)
    wing_r.location = (-0.10, 0.19, 0.15)
    wing_l.location = (-0.10, -0.19, 0.15)
    parts += [wing_r, wing_l]
    for p in parts:
        p.parent = root
    return root, wing_r, wing_l, parts


# ==== Animasyon ====

def key_every_frame(ob, path, values):
    for f, val in values:
        setattr(ob, path, val)
        ob.keyframe_insert(data_path=path, frame=f)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"


def animate_bird(root, wing_r, wing_l, tail):
    frames = range(1, LOOP + 2)
    w = 2.0 * math.pi / FLAP

    def flap(f):
        return math.radians(18.0 + 58.0 * math.sin(w * (f - 1)))

    key_every_frame(wing_r, "rotation_euler",
                    [(f, (flap(f), 0.0, math.radians(8.0 * math.cos(w * (f - 1))))) for f in frames])
    key_every_frame(wing_l, "rotation_euler",
                    [(f, (-flap(f), 0.0, math.radians(-8.0 * math.cos(w * (f - 1))))) for f in frames])
    # Govde asagi vurusta yukselir; donguye bir de yavas salinim.
    s = 2.0 * math.pi / LOOP
    key_every_frame(root, "location",
                    [(f, (0.0, 0.0, 0.045 * math.sin(w * (f - 1) - math.pi / 2) + 0.03 * math.sin(s * (f - 1))))
                     for f in frames])
    key_every_frame(root, "rotation_euler",
                    [(f, (0.0, math.radians(-4.0 + 2.5 * math.sin(w * (f - 1))), math.radians(6.0 * math.sin(s * (f - 1)))))
                     for f in frames])
    key_every_frame(tail, "rotation_euler",
                    [(f, (0.0, math.radians(4.0 * math.sin(w * (f - 1) + 1.2)), 0.0)) for f in frames])


def build_sparks(count=170):
    mat = simple_material("Kivilcimlar", (1.0, 0.6, 0.2), emission=(1.0, 0.55, 0.15), strength=30.0)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    me = bpy.data.meshes.new("Kivilcim")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    sparks = []
    for i in range(count):
        ob = link(bpy.data.objects.new(f"Kivilcim_{i:03d}", me))
        size = random.uniform(0.0035, 0.011)
        start = Vector((random.uniform(-1.8, 1.8), random.uniform(-0.6, 2.4), random.uniform(-1.1, -0.2)))
        end = start + Vector((random.uniform(-0.35, 0.35), random.uniform(-0.2, 0.2), random.uniform(1.6, 2.6)))
        phase = random.uniform(0, LOOP)
        f0 = 1 - phase
        for f, pos, sc in ((f0, start, 0.0), (f0 + 0.12 * LOOP, start.lerp(end, 0.12), size),
                           (f0 + 0.80 * LOOP, start.lerp(end, 0.80), size), (f0 + LOOP, end, 0.0)):
            ob.location = pos
            ob.scale = (sc, sc, sc)
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("scale", frame=f)
        for fc in ob.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.modifiers.new("CYCLES")          # dongu: kesintisiz tekrar
        sparks.append(ob)
    return sparks


# ==== Sahne ====

def build_world():
    world = bpy.data.worlds.new("Gok")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value = -0.15
    rng.inputs["From Max"].default_value = 0.7
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].color = (0.11, 0.035, 0.010, 1.0)       # ufukta sicak kor
    els[1].color = (0.004, 0.006, 0.022, 1.0)      # tepede gece laciverti
    mid = els.new(0.35)
    mid.color = (0.030, 0.016, 0.028, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def area_light(name, loc, size, power, color, target):
    data = bpy.data.lights.new(name, "AREA")
    data.size = size
    data.energy = power
    data.color = color
    ob = link(bpy.data.objects.new(name, data))
    ob.location = loc
    look_at(ob, target)
    return ob


def build_stage():
    build_world()
    target = link(bpy.data.objects.new("Odak", None))
    target.location = (-0.05, 0.0, 0.12)

    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=30.0)
    ground = object_from_bmesh("Zemin", bm, simple_material("Zemin", (0.018, 0.016, 0.018), roughness=0.22,
                                                            coat=0.4))
    ground.location = (0.0, 0.0, -1.15)
    ground.hide_render = True               # kus havada; fonla kesisen ufuk cizgisi olmasin

    # Sicak fon: cam ancak arkasindan isik gecince turuncu parlar. Merkezi kor rengi,
    # kenarlari gece laciverti; kameraya donuk dikey bir duzlem.
    fon_mat = bpy.data.materials.new("Fon")
    fon_mat.use_nodes = True
    fnt = fon_mat.node_tree
    fnt.nodes.clear()
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    emis = fnt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.3
    fco = fnt.nodes.new("ShaderNodeTexCoord")
    fmap = fnt.nodes.new("ShaderNodeMapping")
    fmap.inputs["Scale"].default_value = (0.20, 0.33, 1.0)
    grad = fnt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "SPHERICAL"
    framp = fnt.nodes.new("ShaderNodeValToRGB")
    fe = framp.color_ramp.elements
    fe[0].color = (0.003, 0.004, 0.015, 1.0)
    fe[1].position = 1.0
    fe[1].color = (0.60, 0.17, 0.035, 1.0)
    fm = fe.new(0.40)
    fm.color = (0.030, 0.011, 0.012, 1.0)
    framp.color_ramp.interpolation = "EASE"
    fnt.links.new(fco.outputs["Object"], fmap.inputs["Vector"])
    fnt.links.new(fmap.outputs["Vector"], grad.inputs["Vector"])
    fnt.links.new(grad.outputs["Fac"], framp.inputs["Fac"])
    fnt.links.new(framp.outputs["Color"], emis.inputs["Color"])
    fnt.links.new(emis.outputs["Emission"], fout.inputs["Surface"])
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=7.0)
    fon = object_from_bmesh("Fon", bm, fon_mat)
    fon.location = (1.9, 4.6, 0.15)
    track = fon.constraints.new("TRACK_TO")
    track.track_axis = "TRACK_Z"
    track.up_axis = "UP_Y"
    fon.visible_shadow = False

    area_light("AnaIsik", (-2.6, -2.4, 2.6), 2.5, 650.0, (1.0, 0.84, 0.68), target)
    area_light("ArkaIsik", (2.1, 2.9, 1.5), 1.4, 950.0, (1.0, 0.52, 0.18), target)
    area_light("DolguIsik", (2.9, -2.1, 0.2), 3.0, 110.0, (0.42, 0.58, 1.0), target)

    cam_data = bpy.data.cameras.new("Kamera")
    cam_data.lens = 40.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = target
    cam_data.dof.aperture_fstop = 4.0
    cam = link(bpy.data.objects.new("Kamera", cam_data))
    cam.location = (-1.75, -4.15, 0.80)
    look_at(cam, target)
    bpy.context.scene.camera = cam
    track.target = cam                      # fon kameraya doner
    return ground


def setup_render(scene, width, height, samples, transparent=False):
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
    scene.cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 16
    scene.cycles.glossy_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.blur_glossy = 0.6
    scene.cycles.sample_clamp_indirect = 8.0   # kor isiginin camdaki benekleri
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.30
    scene.render.film_transparent = transparent
    scene.cycles.film_transparent_glass = transparent
    scene.view_settings.view_transform = "AgX"
    for look in ("AgX - Punchy", "Punchy"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            continue

    # Parlama: yalnizca kor ve kivilcimlar yayilir.
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 1.2
    glare.size = 8
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    if transparent:
        nt.links.new(rl.outputs["Alpha"], comp.inputs["Alpha"])
    print(f"[SircaKus] Render aygiti: {device}")


# ==== Adimlar ====

def export_model(root, parts):
    os.makedirs(OUT, exist_ok=True)
    bpy.context.scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [root, *parts]:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "sirca_kus.glb"), export_format="GLB",
                              use_selection=True, export_animations=True, export_apply=True,
                              export_lights=False)
    meshes = [p for p in parts if p.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for ob in meshes:
        ob.select_set(True)
    bpy.ops.wm.obj_export(filepath=os.path.join(OUT, "sirca_kus.obj"), export_selected_objects=True,
                          apply_modifiers=True, export_triangulated_mesh=True, export_materials=False,
                          export_uv=False, export_normals=False, export_animation=False)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "sirca_kus.blend"), compress=True)
    print("[SircaKus] Model yazildi")


def render_still(scene):
    setup_render(scene, 1920, 1080, 384)
    scene.render.motion_blur_shutter = 0.12     # durgun karede kanat sekli okunsun
    scene.cycles.denoiser = "OPENIMAGEDENOISE"  # ince cam tuylerde daha temiz
    scene.frame_set(STILL_FRAME)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 90
    scene.render.filepath = os.path.join(OUT, "sirca_kus_imza_1080p.png")
    bpy.ops.render.render(write_still=True)
    print("[SircaKus] Imza yazildi")


def render_video(scene):
    setup_render(scene, 1920, 1080, 64)
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.use_file_extension = False
    scene.render.filepath = os.path.join(OUT, "sirca_kus_dongu_1080p.mp4")
    bpy.ops.render.render(animation=True)
    print("[SircaKus] Video yazildi")


def render_loop(scene, ground, sparks):
    setup_render(scene, 512, 512, 96, transparent=True)
    ground.hide_render = True
    bpy.data.objects["Fon"].hide_render = True
    for s in sparks:
        s.hide_render = True           # baslangic ekraninin kendi kivilcimlari var
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.use_file_extension = True
    scene.render.filepath = os.path.join(OUT, "dongu_512", "kus_####")
    bpy.ops.render.render(animation=True)
    print("[SircaKus] Dongu kareleri yazildi")


def main():
    scene = reset_scene()
    root, wing_r, wing_l, parts = build_bird()
    tail = next(p for p in parts if p.name == "Kuyruk")
    animate_bird(root, wing_r, wing_l, tail)
    ground = build_stage()
    sparks = build_sparks()
    if "model" in STEPS:
        export_model(root, parts)
    if "imza" in STEPS:
        render_still(scene)
    if "video" in STEPS:
        render_video(scene)
    if "dongu" in STEPS:
        render_loop(scene, ground, sparks)


main()
