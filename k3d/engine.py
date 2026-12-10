# Blender 5.x procedural diorama renderer for contadordehistorias11.
# usage: blender -b --python engine.py -- KEY OUTDIR [--fast] [--cycles] [--from N --to M]
import bpy, json, math, os, sys, random
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
KEY, OUT = argv[0], argv[1]
FAST = '--fast' in argv
CYCLES = '--cycles' in argv
HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 15
SPACING = 60.0
DSCALE = 0.62

def rarg(name, d):
    return int(argv[argv.index(name) + 1]) if name in argv else d

spec = json.load(open(os.path.join(HERE, 'stories', KEY + '.json'), encoding='utf-8'))
tim = json.load(open(os.path.join(HERE, 'timing', KEY + '.json'), encoding='utf-8'))
TOTAL = tim['total'] + 0.6
NF = int(TOTAL * FPS) + 1
starts = [s['start'] for s in tim['sent']]
TW = tim.get('tw', -1)
random.seed(KEY)

# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.frame_start = 1
sc.frame_end = NF
sc.render.resolution_x, sc.render.resolution_y = (540, 960) if FAST else (1080, 1920)
sc.render.resolution_percentage = 100
try:
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
except Exception:
    pass
bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'

if CYCLES:
    sc.render.engine = 'CYCLES'
    try:
        p = bpy.context.preferences.addons['cycles'].preferences
        for t in ('OPTIX', 'CUDA'):
            try:
                p.compute_device_type = t
                p.get_devices()
                if any(d.type == t for d in p.devices):
                    break
            except Exception:
                pass
        for d in p.devices:
            d.use = d.type != 'CPU'
        sc.cycles.device = 'GPU'
    except Exception as e:
        print('GPU setup failed', e)
    sc.cycles.samples = 8 if FAST else 28
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = 'OPTIX'
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.cycles.use_adaptive_sampling = True
    sc.render.use_persistent_data = True
else:
    sc.render.engine = 'BLENDER_EEVEE'
    ee = sc.eevee
    for a, v in (('taa_render_samples', 8 if FAST else 24), ('use_shadows', True),
                 ('use_raytracing', not FAST), ('use_gtao', True)):
        try:
            setattr(ee, a, v)
        except Exception:
            pass

world = bpy.data.worlds.new('W')
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes['Background']

def hexc(h, a=1.0):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return (c[0], c[1], c[2], a)

MATS = {}
def mat(col, rough=0.75, emit=0.0, metal=0.0):
    k = (col, rough, emit, metal)
    if k in MATS:
        return MATS[k]
    m = bpy.data.materials.new('m%d' % len(MATS))
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = hexc(col)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if emit:
        b.inputs['Emission Color'].default_value = hexc(col)
        b.inputs['Emission Strength'].default_value = emit
    MATS[k] = m
    return m

def put(o, col=None, parent=None, **kw):
    if col:
        if o.type == 'MESH' and o.get('shared'):
            o.material_slots[0].link = 'OBJECT'
            o.material_slots[0].material = mat(col, **kw)
        else:
            o.data.materials.append(mat(col, **kw))
    if parent:
        o.parent = parent
    return o

MESH = {}
def _mk(kind, seg):
    if kind == 'cube':
        bpy.ops.mesh.primitive_cube_add(size=1)
    elif kind == 'sphere':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=max(6, seg // 2), radius=0.5)
    elif kind == 'ico':
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.5)
    elif kind == 'cyl':
        bpy.ops.mesh.primitive_cylinder_add(vertices=seg, radius=0.5, depth=1)
    elif kind == 'cone':
        bpy.ops.mesh.primitive_cone_add(vertices=seg, radius1=0.5, depth=1)
    elif kind == 'torus':
        bpy.ops.mesh.primitive_torus_add(major_radius=0.5, minor_radius=0.12)
    o = bpy.context.active_object
    if kind in ('sphere', 'cyl', 'cone', 'torus'):
        bpy.ops.object.shade_smooth()
    m = o.data
    m.materials.append(None)
    bpy.data.objects.remove(o)
    return m

def prim(kind, loc=(0, 0, 0), scale=(1, 1, 1), rot=(0, 0, 0), col=None, parent=None, seg=12, **kw):
    k = (kind, seg)
    if k not in MESH:
        MESH[k] = _mk(kind, seg)
    o = bpy.data.objects.new(kind, MESH[k])
    bpy.context.collection.objects.link(o)
    o['shared'] = 1
    o.location = loc
    o.rotation_euler = rot
    o.scale = scale
    return put(o, col, parent, **kw)

def empty(loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new('e', None)
    bpy.context.collection.objects.link(e)
    e.location = loc
    if parent:
        e.parent = parent
    return e

def key(o, path, f, val=None, idx=-1):
    if val is not None:
        if idx >= 0:
            getattr(o, path)[idx] = val
        else:
            setattr(o, path, val)
    o.keyframe_insert(path, index=idx, frame=f)

def F(t):
    return max(1, int(round(t * FPS)) + 1)

# ---------------------------------------------------------------- actors
EYE = '#1A1410'

def eyes(parent, x, z, sep, r=0.07, y=0.0):
    for s in (-1, 1):
        prim('sphere', (x, y + s * sep, z), (r, r, r), col=EYE, parent=parent, seg=8)

def person(o):
    root = empty()
    c = o.get('col', '#3E6A8A'); skin = o.get('skin', '#E8B894'); s = o.get('scale', 1.0)
    body = empty((0, 0, 0), root)
    prim('cyl', (0, 0, 0.75), (0.5, 0.5, 0.75), col=c, parent=body)
    prim('sphere', (0, 0, 1.4), (0.5, 0.5, 0.45), col=c, parent=body)
    head = prim('sphere', (0, 0, 1.85), (0.5, 0.5, 0.5), col=skin, parent=body)
    eyes(body, 0.24, 1.9, 0.11)
    hat = o.get('hat')
    hc = o.get('hatcol', '#4A5A3A')
    if hat == 'helmet':
        prim('sphere', (0, 0, 2.02), (0.58, 0.58, 0.4), col=hc, parent=body)
    elif hat == 'cap':
        prim('cyl', (0, 0, 2.08), (0.5, 0.5, 0.14), col=hc, parent=body)
        prim('cube', (0.28, 0, 2.03), (0.3, 0.42, 0.04), col=hc, parent=body)
    elif hat == 'top':
        prim('cyl', (0, 0, 2.3), (0.42, 0.42, 0.5), col=hc, parent=body)
        prim('cyl', (0, 0, 2.07), (0.7, 0.7, 0.04), col=hc, parent=body)
    elif hat == 'hair':
        prim('sphere', (-0.06, 0, 2.0), (0.54, 0.54, 0.36), col=hc, parent=body)
    elif hat == 'bun':
        prim('sphere', (-0.06, 0, 2.0), (0.54, 0.54, 0.36), col=hc, parent=body)
        prim('sphere', (-0.3, 0, 2.2), (0.26, 0.26, 0.26), col=hc, parent=body)
    arms = []
    for sgn in (-1, 1):
        a = empty((0, sgn * 0.33, 1.5), body)
        prim('cyl', (0, 0, -0.35), (0.16, 0.16, 0.7), col=c, parent=a)
        prim('sphere', (0, 0, -0.72), (0.18, 0.18, 0.18), col=skin, parent=a)
        arms.append(a)
    legs = []
    for sgn in (-1, 1):
        l = empty((0, sgn * 0.14, 0.42), body)
        prim('cyl', (0, 0, -0.21), (0.2, 0.2, 0.42), col=o.get('pants', '#3A3530'), parent=l)
        legs.append(l)
    root.scale = (s, s, s)
    return root, {'body': body, 'legs': legs, 'arms': arms, 'kind': 'person'}

def quad(o, kind):
    """dog, cat, bear, horse, fox... built from boxes/spheres"""
    root = empty()
    P = {'dog': (1.0, 0.45, 0.45, 0.5), 'cat': (0.7, 0.32, 0.32, 0.38), 'bear': (1.4, 0.75, 0.55, 0.7),
         'horse': (1.7, 0.55, 1.0, 0.55), 'elephant': (2.0, 1.0, 0.9, 1.0), 'pig': (1.1, 0.55, 0.35, 0.45)}[kind]
    L, W, legh, hs = P
    c = o.get('col', {'dog': '#C98B4A', 'cat': '#7A7A80', 'bear': '#6B4A2E', 'horse': '#8C5A35',
                      'elephant': '#8E8C88', 'pig': '#E8A6A0'}[kind])
    c2 = o.get('col2', c)
    s = o.get('scale', 1.0)
    body = empty((0, 0, 0), root)
    prim('sphere', (0, 0, legh + W * 0.5), (L, W, W * 0.95), col=c, parent=body)
    neck = empty((L * 0.42, 0, legh + W * 0.75), body)
    head = empty((0.1 * L, 0, hs * 0.35), neck)
    prim('sphere', (0, 0, 0), (hs, hs * 0.9, hs * 0.9), col=c, parent=head)
    if kind != 'elephant':
        prim('sphere', (hs * 0.5, 0, -hs * 0.12), (hs * 0.6, hs * 0.5, hs * 0.42), col=c2, parent=head)
        prim('sphere', (hs * 0.78, 0, -hs * 0.05), (hs * 0.16, hs * 0.16, hs * 0.13), col=EYE, parent=head, seg=8)
    eyes(head, hs * 0.32, hs * 0.18, hs * 0.22, r=hs * 0.12)
    if kind in ('dog', 'cat', 'pig'):
        for sgn in (-1, 1):
            if kind == 'cat':
                prim('cone', (-0.05, sgn * hs * 0.28, hs * 0.48), (hs * 0.3, hs * 0.3, hs * 0.4), col=c, parent=head, seg=4)
            else:
                prim('sphere', (-0.05, sgn * hs * 0.38, hs * 0.3), (hs * 0.25, hs * 0.12, hs * 0.5),
                     rot=(sgn * 0.5, 0, 0), col=o.get('ear', c2), parent=head)
    elif kind in ('bear',):
        for sgn in (-1, 1):
            prim('sphere', (-0.05, sgn * hs * 0.36, hs * 0.4), (hs * 0.3, hs * 0.18, hs * 0.3), col=c, parent=head)
    elif kind == 'horse':
        head.location = (0.15 * L, 0, hs * 0.9)
        prim('cube', (-0.1, 0, hs * 0.5), (hs * 0.2, 0.06, hs * 1.0), col=o.get('mane', '#2E1E14'), parent=head)
        for sgn in (-1, 1):
            prim('cone', (-0.1, sgn * hs * 0.2, hs * 0.5), (hs * 0.18, hs * 0.18, hs * 0.35), col=c, parent=head, seg=4)
        prim('cyl', (0.05, 0, -hs * 0.2), (hs * 0.5, hs * 0.5, hs * 1.0), rot=(0, 0.6, 0), col=c, parent=neck)
    elif kind == 'elephant':
        prim('cyl', (hs * 0.55, 0, -hs * 0.6), (hs * 0.26, hs * 0.26, hs * 1.2), rot=(0, 0.25, 0), col=c, parent=head)
        for sgn in (-1, 1):
            prim('sphere', (-0.1, sgn * hs * 0.55, 0), (hs * 0.15, hs * 0.6, hs * 0.7), col=c, parent=head)
    if o.get('injured'):
        prim('cube', (hs * 0.6, 0, -hs * 0.05), (hs * 0.5, hs * 0.75, hs * 0.5), col='#F4F1EA', parent=head)
    tail = empty((-L * 0.5, 0, legh + W * 0.7), body)
    tl = {'horse': 0.7, 'cat': 0.6, 'elephant': 0.4}.get(kind, 0.35)
    prim('cyl', (-tl * 0.4, 0, tl * 0.2), (0.1, 0.1, tl), rot=(0, -1.0, 0), col=o.get('tailcol', c), parent=tail)
    legs = []
    for fx in (0.32, -0.32):
        for sgn in (-1, 1):
            l = empty((fx * L, sgn * W * 0.28, legh), body)
            prim('cyl', (0, 0, -legh / 2), (W * 0.32, W * 0.32, legh), col=c, parent=l)
            legs.append(l)
    if o.get('saddle'):
        prim('cube', (0, 0, legh + W), (L * 0.5, W * 1.1, 0.1), col=o['saddle'], parent=body)
        for sgn in (-1, 1):
            prim('cube', (0, sgn * W * 0.55, legh + W * 0.5), (0.4, 0.3, 0.4), col='#6B5A3A', parent=body)
    root.scale = (s, s, s)
    return root, {'body': body, 'legs': legs, 'arms': [], 'tail': tail, 'head': neck, 'kind': kind}

def bird(o):
    root = empty()
    c = o.get('col', '#9AA3AD'); s = o.get('scale', 1.0) * 2.0
    body = empty((0, 0, 0), root)
    prim('sphere', (0, 0, 0.3), (0.6, 0.36, 0.36), col=c, parent=body)
    prim('sphere', (0.3, 0, 0.52), (0.3, 0.28, 0.28), col=o.get('head', '#6F7F8F'), parent=body)
    prim('cone', (0.48, 0, 0.5), (0.1, 0.1, 0.16), rot=(0, 1.57, 0), col='#E0B040', parent=body, seg=6)
    eyes(body, 0.4, 0.58, 0.1, r=0.04)
    wings = []
    for sgn in (-1, 1):
        w = empty((0, sgn * 0.15, 0.4), body)
        prim('sphere', (0, sgn * 0.3, 0), (0.4, 0.5, 0.06), col=c, parent=w)
        wings.append(w)
    if o.get('injured'):
        prim('cube', (0.05, 0, 0.32), (0.3, 0.38, 0.2), col='#F4F1EA', parent=body)
    root.scale = (s, s, s)
    return root, {'body': body, 'legs': [], 'arms': wings, 'kind': 'bird'}

ACTORS = {'person': person, 'bird': bird}
for k in ('dog', 'cat', 'bear', 'horse', 'elephant', 'pig'):
    ACTORS[k] = (lambda kk: (lambda o: quad(o, kk)))(k)

# ---------------------------------------------------------------- props
def prop(kind, o, parent):
    c = o.get('col')
    if kind == 'tree':
        prim('cyl', (0, 0, 0.6), (0.3, 0.3, 1.2), col='#6B4A2E', parent=parent)
        prim('ico', (0, 0, 1.7), (1.4, 1.4, 1.4), col=c or '#5E8C4A', parent=parent)
    elif kind == 'pine':
        prim('cyl', (0, 0, 0.3), (0.25, 0.25, 0.6), col='#5A3E28', parent=parent)
        for i, (r, z) in enumerate(((1.4, 1.0), (1.1, 1.7), (0.75, 2.3))):
            prim('cone', (0, 0, z), (r, r, 1.1), col=c or '#3F6E4E', parent=parent, seg=8)
        if o.get('snow'):
            prim('cone', (0, 0, 2.75), (0.45, 0.45, 0.4), col='#F4F7FA', parent=parent, seg=8)
    elif kind == 'house':
        w = o.get('w', 2.4)
        prim('cube', (0, 0, 0.8), (w, 2.0, 1.6), col=c or '#E7D9C0', parent=parent)
        prim('cube', (0, 0, 1.95), (w + 0.2, 1.6, 1.6), rot=(0.785, 0, 0), col=o.get('roof', '#A0463A'), parent=parent)
        prim('cube', (0, -1.01, 0.5), (0.5, 0.05, 1.0), col='#5A3A28', parent=parent)
        for x in (-0.7, 0.7):
            prim('cube', (x, -1.01, 1.0), (0.4, 0.05, 0.4), col='#FFE6A0', parent=parent, emit=o.get('lit', 0.0))
    elif kind == 'station':
        prim('cube', (0, 0, 1.0), (6, 2.2, 2.0), col=c or '#C9B79A', parent=parent)
        prim('cube', (0, 0, 2.15), (6.4, 2.6, 0.3), col='#5A4A3A', parent=parent)
        prim('cube', (0, -2.2, 0.2), (7, 2.2, 0.4), col='#9A9088', parent=parent)
        prim('cyl', (0, -1.12, 1.6), (0.7, 0.7, 0.1), rot=(1.57, 0, 0), col='#F4F1EA', parent=parent)
        for x in (-2, -0.6, 0.8, 2.2):
            prim('cube', (x, -1.12, 0.9), (0.6, 0.05, 1.0), col='#FFE6A0', parent=parent, emit=o.get('lit', 0.0))
    elif kind == 'train':
        for i in range(o.get('cars', 3)):
            prim('cube', (i * 3.2, 0, 0.9), (3.0, 1.4, 1.5), col=c or '#2E4A5A', parent=parent)
            for x in (-0.8, 0.0, 0.8):
                prim('cube', (i * 3.2 + x, -0.71, 1.1), (0.5, 0.04, 0.5), col='#FFE6A0', parent=parent, emit=0.5)
    elif kind == 'plane':
        prim('cyl', (0, 0, 0), (0.6, 0.6, 4.0), rot=(0, 1.57, 0), col=c or '#C8CCD0', parent=parent)
        prim('cube', (0.2, 0, 0), (1.0, 5.0, 0.1), col=c or '#C8CCD0', parent=parent)
        prim('cube', (-1.8, 0, 0.5), (0.6, 0.1, 1.0), col=c or '#C8CCD0', parent=parent)
    elif kind == 'boat':
        prim('cube', (0, 0, 0.3), (3.0, 1.2, 0.6), col=c or '#8C5A35', parent=parent)
        prim('cube', (-0.4, 0, 0.9), (1.2, 0.9, 0.7), col='#E7D9C0', parent=parent)
    elif kind == 'ship':
        prim('cube', (0, 0, 0.6), (8, 2.2, 1.2), col=c or '#5A5E66', parent=parent)
        prim('cube', (-1, 0, 1.7), (3, 1.6, 1.2), col='#D9D6CF', parent=parent)
        prim('cyl', (-0.5, 0, 2.9), (0.5, 0.5, 1.4), col='#A0463A', parent=parent)
    elif kind == 'tent':
        prim('cone', (0, 0, 0.8), (2.4, 2.4, 1.6), col=c or '#6B7A4A', parent=parent, seg=4)
    elif kind == 'crate':
        prim('cube', (0, 0, 0.3), (0.6, 0.6, 0.6), col=c or '#8C6A3A', parent=parent)
    elif kind == 'shells':
        for i in range(o.get('n', 4)):
            prim('cube', (0, 0, 0.2 + i * 0.36), (0.7, 0.45, 0.34), col='#5E6B3A', parent=parent)
    elif kind == 'statue':
        prim('cube', (0, 0, 0.6), (1.6, 1.6, 1.2), col='#8E8A82', parent=parent)
        a, _ = ACTORS[o.get('of', 'dog')]({'col': o.get('bronze', '#7A6A4A'), 'scale': o.get('scale', 1.0)})
        for ch in a.children_recursive:
            if ch.type == 'MESH':
                ch.data.materials.clear()
                ch.data.materials.append(mat(o.get('bronze', '#7A6A4A'), 0.35, metal=0.8))
        a.parent = parent
        a.location = (0, 0, 1.2)
    elif kind == 'grave':
        prim('cube', (0, 0, 0.6), (0.9, 0.3, 1.2), col='#9A968E', parent=parent)
        prim('cube', (0, -0.9, 0.06), (1.0, 1.6, 0.12), col='#7A8A5A', parent=parent)
    elif kind == 'flag':
        prim('cyl', (0, 0, 1.5), (0.08, 0.08, 3.0), col='#D9D6CF', parent=parent)
        prim('cube', (0.55, 0, 2.6), (1.1, 0.04, 0.7), col=c or '#C0392B', parent=parent)
    elif kind == 'lamp':
        prim('cyl', (0, 0, 1.4), (0.1, 0.1, 2.8), col='#2E2A26', parent=parent)
        prim('sphere', (0, 0, 2.9), (0.4, 0.4, 0.4), col='#FFE0A0', parent=parent, emit=4.0)
    elif kind == 'rock':
        prim('ico', (0, 0, 0.3), (1.0, 0.8, 0.7), col=c or '#8A8680', parent=parent)
    elif kind == 'hill':
        prim('sphere', (0, 0, -0.4), (o.get('r', 5), o.get('r', 5), o.get('h', 3)), col=c or '#6F7F4A', parent=parent, seg=16)
    elif kind == 'sled':
        prim('cube', (0, 0, 0.35), (1.6, 0.7, 0.12), col='#8C5A35', parent=parent)
        for sgn in (-1, 1):
            prim('cube', (0, sgn * 0.32, 0.12), (1.9, 0.06, 0.06), col='#3A2E24', parent=parent)
        prim('cube', (0.5, 0, 0.55), (0.5, 0.5, 0.35), col='#A0463A', parent=parent)
    elif kind == 'moto':
        for x in (-0.6, 0.6):
            prim('torus', (x, 0, 0.35), (0.7, 0.7, 0.9), rot=(1.57, 0, 0), col='#1E1E1E', parent=parent)
        prim('cube', (0, 0, 0.7), (1.2, 0.3, 0.35), col=c or '#C0392B', parent=parent)
        prim('sphere', (0.75, 0, 0.75), (0.2, 0.2, 0.2), col='#FFF2C0', parent=parent, emit=3.0)
    elif kind == 'car':
        prim('cube', (0, 0, 0.55), (2.6, 1.2, 0.6), col=c or '#2E5A8A', parent=parent)
        prim('cube', (-0.2, 0, 1.05), (1.4, 1.1, 0.5), col=c or '#2E5A8A', parent=parent)
        for x in (-0.85, 0.85):
            for sgn in (-1, 1):
                prim('cyl', (x, sgn * 0.6, 0.3), (0.5, 0.5, 0.2), rot=(1.57, 0, 0), col='#1E1E1E', parent=parent)
    elif kind == 'hospital':
        prim('cube', (0, 0, 1.2), (4, 2.4, 2.4), col='#F2F0EA', parent=parent)
        prim('cube', (0, -1.22, 1.8), (0.25, 0.05, 0.8), col='#C0392B', parent=parent)
        prim('cube', (0, -1.22, 1.8), (0.8, 0.05, 0.25), col='#C0392B', parent=parent)
    elif kind == 'building':
        h = o.get('h', 4)
        prim('cube', (0, 0, h / 2), (2.4, 2.4, h), col=c or '#B9A58C', parent=parent)
        for z in range(1, int(h)):
            for x in (-0.6, 0.6):
                prim('cube', (x, -1.21, z), (0.4, 0.04, 0.5), col='#FFE6A0', parent=parent, emit=o.get('lit', 0.0))
    elif kind == 'fence':
        for i in range(o.get('n', 6)):
            prim('cube', (i * 0.6, 0, 0.4), (0.1, 0.1, 0.8), col='#8C6A3A', parent=parent)
        prim('cube', ((o.get('n', 6) - 1) * 0.3, 0, 0.6), ((o.get('n', 6)) * 0.6, 0.06, 0.1), col='#8C6A3A', parent=parent)
    elif kind == 'cannon':
        prim('cyl', (0.4, 0, 0.6), (0.35, 0.35, 1.8), rot=(0, 1.2, 0), col='#3A3A36', parent=parent)
        for sgn in (-1, 1):
            prim('cyl', (0, sgn * 0.35, 0.4), (0.8, 0.8, 0.1), rot=(1.57, 0, 0), col='#5A3E28', parent=parent)
    elif kind == 'newspaper':
        prim('cube', (0, 0, 1.0), (1.6, 0.05, 2.0), rot=(0, 0, 0), col='#EDE6D6', parent=parent)
        for i in range(6):
            prim('cube', (0, -0.03, 1.6 - i * 0.24), (1.3 if i else 1.4, 0.02, 0.1 if i else 0.22), col='#2A2622', parent=parent)
    elif kind == 'medal':
        prim('cyl', (0, 0, 1.2), (0.9, 0.9, 0.12), rot=(1.57, 0, 0), col='#D4A93A', parent=parent, metal=1.0, rough=0.3)
        prim('cube', (0, 0, 2.0), (0.6, 0.06, 0.9), col='#2E5A8A', parent=parent)
    elif kind == 'camera':
        prim('cyl', (0, 0, 0.75), (0.06, 0.06, 1.5), col='#2E2A26', parent=parent)
        prim('cube', (0, 0, 1.6), (0.5, 0.4, 0.4), col='#1E1E1E', parent=parent)
        prim('cyl', (0.3, 0, 1.6), (0.25, 0.25, 0.3), rot=(0, 1.57, 0), col='#3A3A3A', parent=parent)
    elif kind == 'cage':
        for i in range(10):
            a = i / 10 * 6.283
            prim('cyl', (math.cos(a) * 1.2, math.sin(a) * 1.2, 1.2), (0.06, 0.06, 2.4), col='#5A5A5A', parent=parent)
        prim('cyl', (0, 0, 2.45), (2.5, 2.5, 0.1), col='#5A5A5A', parent=parent)
    elif kind == 'crack':
        for i in range(5):
            prim('cube', (i * 0.7, math.sin(i * 1.7) * 0.3, 0.02), (0.8, 0.12, 0.05), rot=(0, 0, math.sin(i) * 0.6), col='#1E3A52', parent=parent)
    elif kind == 'heart':
        for sgn in (-1, 1):
            prim('sphere', (0, sgn * 0.25, 0.25), (0.5, 0.5, 0.5), col='#D2453A', parent=parent, emit=1.0)
        prim('cone', (0, 0, -0.2), (0.85, 0.85, 0.7), rot=(3.14, 0, 0), col='#D2453A', parent=parent, seg=16, emit=1.0)
    elif kind == 'text':
        bpy.ops.object.text_add(location=(0, 0, 0))
        t = bpy.context.active_object
        t.data.body = o.get('body', '')
        t.data.align_x = 'CENTER'
        t.data.extrude = 0.12
        t.data.size = o.get('size', 0.9)
        t.rotation_euler = (1.57, 0, 0)
        put(t, c or '#F4D35E', parent, emit=0.6)
    elif kind == 'bomb':
        prim('ico', (0, 0, 1.0), (1.8, 1.8, 1.8), col='#FF9A3A', parent=parent, emit=8.0)
    elif kind == 'smoke':
        for i in range(5):
            prim('ico', (random.uniform(-1, 1), random.uniform(-1, 1), 0.8 + i * 0.6), (1.4 - i * 0.15,) * 3, col='#6A6660', parent=parent)
    elif kind == 'table':
        prim('cube', (0, 0, 0.9), (2.4, 1.2, 0.12), col='#8C6A4A', parent=parent)
        for x in (-1, 1):
            for y in (-0.5, 0.5):
                prim('cube', (x, y, 0.45), (0.1, 0.1, 0.9), col='#6B4A2E', parent=parent)
    elif kind == 'bed':
        prim('cube', (0, 0, 0.4), (2.2, 1.2, 0.5), col='#F2F0EA', parent=parent)
        prim('cube', (-0.9, 0, 0.75), (0.4, 1.0, 0.3), col='#DCE6EE', parent=parent)
    elif kind == 'calendar':
        prim('cube', (0, 0, 1.2), (1.4, 0.1, 1.6), col='#F4F1EA', parent=parent)
        prim('cube', (0, -0.06, 1.85), (1.4, 0.02, 0.3), col='#C0392B', parent=parent)
    elif kind == 'clock':
        prim('cyl', (0, 0, 2.2), (1.2, 1.2, 0.15), rot=(1.57, 0, 0), col='#F4F1EA', parent=parent)
        prim('cyl', (0, 0, 1.1), (0.15, 0.15, 2.2), col='#2E2A26', parent=parent)
    else:
        print('unknown prop', kind)

# ---------------------------------------------------------------- sets
SETS = {
    'snow': ('#EEF3F7', '#BFD3E0'), 'ice': ('#CFE4EF', '#9FC2D6'), 'grass': ('#7FA35A', '#A8C88A'),
    'forest': ('#5E7F45', '#8FAF75'), 'sand': ('#E3C98F', '#F2DDB0'), 'city': ('#9A968E', '#C9C2B4'),
    'street': ('#7A766E', '#B9B2A4'), 'station': ('#A89E90', '#D9CFC0'), 'camp': ('#9C8A5E', '#C8B88A'),
    'battle': ('#6E5E46', '#8A7A5A'), 'room': ('#B89A74', '#E8DCC8'), 'hospital': ('#DCE3E6', '#F2F5F6'),
    'museum': ('#B8AFA2', '#E6E0D6'), 'sea': ('#3E7FA6', '#8EC3DA'), 'jungle': ('#4E7A3A', '#7FA860'),
    'mountain': ('#7A7468', '#A8A094'), 'night_city': ('#5A5650', '#2E2A3A'),
}
MOODS = {  # world color, sun energy, sun color, sun elevation
    'day': ('#BFD7EA', 3.2, '#FFF4E0', 50), 'warm': ('#F2D7B0', 3.0, '#FFD9A0', 30),
    'dusk': ('#E59A72', 2.0, '#FFB070', 12), 'night': ('#1C2440', 0.35, '#8FA8FF', 40),
    'storm': ('#8C97A3', 1.2, '#DDE6EE', 60), 'red': ('#5A1A16', 1.4, '#FF6A4A', 25),
    'gold': ('#F4D9A0', 3.4, '#FFE2A0', 35), 'grey': ('#A8A49C', 1.6, '#E8E4DC', 45),
}

sun = bpy.data.lights.new('sun', 'SUN')
sun_o = bpy.data.objects.new('sun', sun)
sc.collection.objects.link(sun_o)
sun.angle = 0.18

cam_d = bpy.data.cameras.new('cam')
cam = bpy.data.objects.new('cam', cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
cam_d.lens = 50
cam_d.dof.use_dof = True
cam_d.dof.aperture_fstop = 1.8
cam_d.sensor_width = 36
cam_d.sensor_fit = 'VERTICAL'
cam_d.sensor_height = 36

def look(frm, to):
    d = Vector(to) - Vector(frm)
    return d.to_track_quat('-Z', 'Y').to_euler()

SNOW = []
def snowfall(cx, f0, f1, n=60, col='#FFFFFF', dense=False):
    for i in range(n):
        x, y = cx + random.uniform(-9, 9), random.uniform(-9, 9)
        z0 = random.uniform(2, 12)
        o = prim('ico', (x, y, z0), (0.08, 0.08, 0.08), col=col)
        sp = random.uniform(1.2, 2.6) * (2 if dense else 1)
        dur = (f1 - f0) / FPS
        key(o, 'location', f0)
        o.location = (x + dur * (1.6 if dense else 0.3), y, z0 - sp * dur)
        key(o, 'location', f1)

def animate_actor(root, parts, o, f0, f1, cx):
    act = o.get('act', 'idle')
    x, y = o['xy']
    to = o.get('to')
    root.location = (cx + x, y, o.get('z', 0))
    yaw = o.get('face', 0) * math.pi / 180
    if to:
        yaw = math.atan2(to[1] - y, to[0] - x)
    root.rotation_euler = (0, 0, yaw)
    if to:
        key(root, 'location', f0)
        root.location = (cx + to[0], to[1], o.get('z2', o.get('z', 0)))
        key(root, 'location', f1)
    # entrance pop
    s0 = root.scale.copy()
    if o.get('pop'):
        ft = f0 + int(o['pop'] * FPS)
        root.scale = (0.001,) * 3
        key(root, 'scale', ft)
        root.scale = s0 * 1.15
        key(root, 'scale', ft + 3)
        root.scale = s0
        key(root, 'scale', ft + 5)
    body, legs, arms = parts['body'], parts['legs'], parts['arms']
    step = 3 if act == 'run' else 4
    amp = 0.7 if act == 'run' else 0.4
    for f in range(f0, f1 + 1, step if act in ('run', 'walk', 'fly', 'carry') else 6):
        ph = (f - f0) / step
        sgn = 1 if int(ph) % 2 == 0 else -1
        if act in ('run', 'walk', 'carry'):
            for i, l in enumerate(legs):
                l.rotation_euler = (0, sgn * amp * (1 if i % 2 == 0 else -1) * (1 if i < 2 or parts['kind'] == 'person' else -1), 0)
                key(l, 'rotation_euler', f)
            for i, a in enumerate(arms):
                a.rotation_euler = (0, -sgn * amp * (1 if i % 2 == 0 else -1), 0)
                key(a, 'rotation_euler', f)
            body.location = (0, 0, 0.08 if sgn > 0 else 0.0)
            key(body, 'location', f)
        elif act == 'fly':
            for i, w in enumerate(arms):
                w.rotation_euler = ((0.7 if sgn > 0 else -0.5) * (1 if i else -1), 0, 0)
                key(w, 'rotation_euler', f)
            body.location = (0, 0, 0.15 * sgn)
            key(body, 'location', f)
        elif act in ('idle', 'wag', 'wait', 'cheer', 'sit', 'sleep', 'fall', 'shake'):
            if act == 'cheer':
                for i, a in enumerate(arms):
                    a.rotation_euler = ((2.6 if sgn > 0 else 2.2) * (1 if i else -1), 0, 0)
                    key(a, 'rotation_euler', f)
            if act == 'wag' and 'tail' in parts:
                parts['tail'].rotation_euler = (0, 0, 0.6 * sgn)
                key(parts['tail'], 'rotation_euler', f)
            if act == 'shake':
                body.rotation_euler = (0.08 * sgn, 0, 0)
                key(body, 'rotation_euler', f)
            body.location = (0, 0, 0.03 * sgn if act != 'sleep' else 0)
            key(body, 'location', f)
    if act == 'sit' or act == 'sleep':
        body.rotation_euler = (0, -0.35 if act == 'sit' else 0, 1.57 if act == 'sleep' and parts['kind'] == 'person' else 0)
        if act == 'sleep' and parts['kind'] != 'person':
            body.location = (0, 0, -0.25)
    if act == 'fall':
        root.rotation_euler = (0, 0, yaw)
        key(root, 'rotation_euler', f0)
        root.rotation_euler = (1.4, 0, yaw)
        key(root, 'rotation_euler', min(f1, f0 + 8))
    if o.get('hold'):
        h = empty((0.5, 0, 1.0 if parts['kind'] == 'person' else 1.4), body)
        prop(o['hold'], {}, h)
        h.scale = (0.5, 0.5, 0.5)

# ---------------------------------------------------------------- build shots
shots = spec['shots']
n = len(tim['sent'])
bounds = [F(starts[i]) for i in range(n)] + [NF]
bounds[0] = 1
cuts = []
SFX = []
for i in range(n):
    sh = shots[min(i, len(shots) - 1)] if isinstance(shots, list) else shots[str(i)]
    f0, f1 = bounds[i], max(bounds[i] + 2, bounds[i + 1] - 1)
    cx = i * SPACING
    setn = sh.get('set', 'grass')
    top, far = SETS.get(setn, SETS['grass'])
    mood = sh.get('mood', 'day')
    if i == TW and 'mood' not in sh:
        mood = 'red'
    # diorama
    base = prim('cyl', (cx, 0, -0.6), (16, 16, 1.2), col='#5A3E28', seg=48)
    if setn in ('sea',):
        g = prim('cyl', (cx, 0, -0.05), (15.6, 15.6, 0.2), col=top, seg=48, rough=0.15)
    else:
        g = prim('cyl', (cx, 0, -0.05), (15.6, 15.6, 0.2), col=top, seg=48)
    if setn in ('room', 'hospital', 'museum', 'station'):
        prim('cube', (cx, 5.5, 3), (15, 0.4, 7), col=far)
    for it in sh.get('props', []):
        kind, x, y = it[0], it[1], it[2]
        o = it[3] if len(it) > 3 else {}
        e = empty((cx + x, y, o.get('z', 0)))
        e.rotation_euler = (0, 0, o.get('rot', 0) * math.pi / 180)
        s = o.get('s', 1.0)
        e.scale = (s, s, s)
        prop(kind, o, e)
        if o.get('move'):
            mx, my = o['move']
            key(e, 'location', f0)
            e.location = (cx + mx, my, o.get('z2', o.get('z', 0)))
            key(e, 'location', f1)
        if o.get('pop') is not None:
            ft = f0 + int(o['pop'] * FPS)
            e.scale = (0.001,) * 3
            key(e, 'scale', ft)
            e.scale = (s * 1.15,) * 3
            key(e, 'scale', ft + 3)
            e.scale = (s,) * 3
            key(e, 'scale', ft + 5)
            SFX.append([round((ft - 1) / FPS, 2), 'pop'])
        if kind == 'bomb':
            e.scale = (0.01,) * 3
            key(e, 'scale', f0 + 2)
            e.scale = (s,) * 3
            key(e, 'scale', f0 + 6)
            e.scale = (0.01,) * 3
            key(e, 'scale', f0 + 14)
            SFX.append([round((f0 + 1) / FPS, 2), 'boom'])
    for it in sh.get('actors', []):
        kind, x, y = it[0], it[1], it[2]
        o = dict(it[3]) if len(it) > 3 else {}
        o['xy'] = (x, y)
        root, parts = ACTORS[kind](o)
        animate_actor(root, parts, o, f0, f1, cx)
        if o.get('pop') is not None:
            SFX.append([round((f0 - 1) / FPS + o['pop'], 2), 'pop'])
    fx = sh.get('fx', [])
    if 'snow' in fx or 'blizzard' in fx:
        snowfall(cx, f0, f1, 90 if 'blizzard' in fx else 45, dense='blizzard' in fx)
    # local light
    ld = bpy.data.lights.new('a%d' % i, 'POINT')
    ld.energy = 2500 if mood != 'night' else 900
    ld.color = hexc('#FFE6C0' if mood != 'night' else '#9FB4FF')[:3]
    ld.shadow_soft_size = 3
    lo = bpy.data.objects.new('a%d' % i, ld)
    sc.collection.objects.link(lo)
    lo.location = (cx - 6, -8, 12)
    for l in sh.get('lights', []):
        pd = bpy.data.lights.new('p', 'POINT')
        pd.energy = l[3] if len(l) > 3 else 400
        pd.color = hexc(l[2] if len(l) > 2 else '#FFC070')[:3]
        po = bpy.data.objects.new('p', pd)
        sc.collection.objects.link(po)
        po.location = (cx + l[0], l[1], 2.5)
    # world + sun per shot (constant)
    wc, se, scol, elev = MOODS.get(mood, MOODS['day'])
    for f in (f0, f1):
        bg.inputs[0].default_value = hexc(wc)
        bg.inputs[0].keyframe_insert('default_value', frame=f)
        bg.inputs[1].default_value = 0.9 if mood != 'night' else 0.5
        bg.inputs[1].keyframe_insert('default_value', frame=f)
        sun.energy = se
        sun.keyframe_insert('energy', frame=f)
        sun.color = hexc(scol)[:3]
        sun.keyframe_insert('color', frame=f)
        sun_o.rotation_euler = (math.radians(90 - elev), 0, math.radians(sh.get('sunaz', 35)))
        sun_o.keyframe_insert('rotation_euler', frame=f)
    # camera
    cm = sh.get('cam', ['orbit', 14])
    mode, dist = cm[0], cm[1] * DSCALE
    if 'target' in sh:
        tx, ty, tz = sh['target']
    else:
        pts = []
        for it in sh.get('actors', []):
            o = it[3] if len(it) > 3 else {}
            pts.append((it[1], it[2], o.get('z', 0)))
            if o.get('to'):
                pts.append((o['to'][0], o['to'][1], o.get('z2', o.get('z', 0))))
        if not pts:
            pts = [(it[1], it[2], 0) for it in sh.get('props', [])] or [(0, 0, 0)]
        tx = sum(p[0] for p in pts) / len(pts); ty = sum(p[1] for p in pts) / len(pts); tz = 1.0 + sum(p[2] for p in pts) / len(pts)
    T = Vector((cx + tx, ty, tz))
    el = math.radians(cm[2] if len(cm) > 2 else 28)
    az0 = math.radians(sh.get('az', -90 + random.uniform(-15, 15)))
    if mode == 'orbit':
        a0, a1, d0, d1 = az0 - 0.25, az0 + 0.25, dist, dist
    elif mode == 'push':
        a0, a1, d0, d1 = az0, az0 + 0.05, dist * 1.35, dist * 0.8
    elif mode == 'pull':
        a0, a1, d0, d1 = az0, az0 - 0.05, dist * 0.75, dist * 1.3
    elif mode == 'pan':
        a0, a1, d0, d1 = az0 - 0.5, az0 + 0.5, dist, dist
    elif mode == 'top':
        a0, a1, d0, d1 = az0, az0 + 0.3, dist, dist * 0.9
        el = math.radians(75)
    elif mode == 'low':
        a0, a1, d0, d1 = az0 - 0.15, az0 + 0.15, dist, dist * 0.9
        el = math.radians(8)
    else:
        a0, a1, d0, d1 = az0, az0, dist, dist
    for f, a, d in ((f0, a0, d0), (f1, a1, d1)):
        p = T + Vector((math.cos(a) * math.cos(el) * d, math.sin(a) * math.cos(el) * d, math.sin(el) * d))
        cam.location = p
        cam.rotation_euler = look(p, T)
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_euler', frame=f)
        cam_d.dof.focus_distance = d
        cam_d.dof.keyframe_insert('focus_distance', frame=f)
    cam_d.lens = sh.get('lens', 40)
    cam_d.keyframe_insert('lens', frame=f0)
    if i > 0:
        SFX.append([round(starts[i] - 0.05, 2), 'whoosh'])
    if i == TW:
        SFX.append([round(starts[i], 2), 'hit'])

# lens keys constant
if cam_d.animation_data and cam_d.animation_data.action:
    pass

sc.frame_start = rarg('--from', 1)
sc.frame_end = rarg('--to', NF)
os.makedirs(OUT, exist_ok=True)
json.dump({'fps': FPS, 'frames': NF, 'sfx': sorted(SFX)}, open(os.path.join(OUT, 'meta.json'), 'w'))
sc.render.filepath = os.path.join(OUT, 'f_')
sc.render.image_settings.file_format = 'JPEG'
sc.render.image_settings.quality = 92
if '--still' in argv:
    for fr in [int(x) for x in argv[argv.index('--still') + 1].split(',')]:
        sc.frame_set(fr)
        sc.render.filepath = os.path.join(OUT, 's_%04d.jpg' % fr)
        bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
print('DONE', KEY, NF)
