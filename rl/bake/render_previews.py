"""EEVEE previews of the baked actions: 1280x720, 24 fps, every frame, motion blur, sun with soft shadows on a plain
outdoor test pad, and 1.75 m mannequins standing beside the path for scale. Run inside Blender (one job at a time):

    blender -b bake/ringcrab_rl.blend --python bake/render_previews.py -- <jobs json> <frames dir> [job ...]
            [--still N[,N...]] [--info out.json] [--no-blur] [--samples 16]

Jobs json: {job: {action: "A_RL_Forward", frames: 240, shot: "track"|"fixed"|"low", dir: [x, y, z], dist: 11, target_z: 1.3,
                  lens: 40, res: [1280, 720], people: [[x, y, yaw_deg], ...] (optional; default: beside the path),
                  window: [first, last] (optional), cam_pos/cam_target (fixed and low shots)}}
Frames go to <frames dir>/<job>/0001.jpg; nothing is saved back into the .blend. --info writes the machine's size.
The ground sits 4 mm under the pads' soles so no two faces share a plane.
"""
import bpy, bmesh, sys, os, json, math
from mathutils import Vector, Matrix

ARGS = sys.argv[sys.argv.index('--') + 1:]
JOBS_ALL = json.load(open(ARGS[0])); FDIR = os.path.abspath(ARGS[1])
opt = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d
STILLS = [int(x) for x in opt('--still', '').split(',') if x]
SAMPLES = int(opt('--samples', 24)); BLUR = '--no-blur' not in ARGS; INFO = opt('--info')
_skip = set()
for k in ('--still', '--info', '--samples'):
    if k in ARGS:
        _skip.add(ARGS.index(k) + 1)
JOBS = [a for i, a in enumerate(ARGS[2:], 2) if not a.startswith('--') and i not in _skip] or list(JOBS_ALL)
SCN = bpy.context.scene
ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
FPS = 24
GROUND_Z = -0.004

# ------------------------------------------------------------------------------ scene: ground, sky, sun, camera
me = bpy.data.meshes.new('Ground')
S = 400.0
me.from_pydata([(-S, -S, GROUND_Z), (S, -S, GROUND_Z), (S, S, GROUND_Z), (-S, S, GROUND_Z)], [], [(0, 1, 2, 3)])
gr = bpy.data.objects.new('Ground', me); SCN.collection.objects.link(gr)
m = bpy.data.materials.new('M_Ground'); m.use_nodes = True
nt = m.node_tree; b = nt.nodes.get('Principled BSDF'); N = nt.nodes.new; L = nt.links.new
tc = N('ShaderNodeTexCoord')
n1 = N('ShaderNodeTexNoise'); n1.inputs['Scale'].default_value = 0.35; n1.inputs['Detail'].default_value = 6.0      # broad stains
n2 = N('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value = 9.0; n2.inputs['Detail'].default_value = 8.0       # grain
n3 = N('ShaderNodeTexNoise'); n3.inputs['Scale'].default_value = 60.0; n3.inputs['Detail'].default_value = 2.0      # fine speckle
br = N('ShaderNodeTexBrick')                                                                                        # cast slabs, 4 m x 4 m, thin joints
br.inputs['Scale'].default_value = 1.0; br.inputs['Mortar Size'].default_value = 0.012; br.inputs['Brick Width'].default_value = 4.0
br.inputs['Row Height'].default_value = 4.0; br.offset = 0.0
br.inputs['Color1'].default_value = (1, 1, 1, 1); br.inputs['Color2'].default_value = (0.93, 0.93, 0.93, 1); br.inputs['Mortar'].default_value = (0.35, 0.35, 0.35, 1)
for n_ in (n1, n2, n3, br):
    L(tc.outputs['Object'], n_.inputs['Vector'])
ramp = N('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].position = 0.30; ramp.color_ramp.elements[0].color = (0.135, 0.125, 0.108, 1)
ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (0.250, 0.232, 0.205, 1)
mx = N('ShaderNodeMixRGB'); mx.blend_type = 'MIX'; mx.inputs['Fac'].default_value = 0.45
L(n1.outputs['Fac'], mx.inputs['Color1']); L(n2.outputs['Fac'], mx.inputs['Color2']); L(mx.outputs['Color'], ramp.inputs['Fac'])
sp = N('ShaderNodeMixRGB'); sp.blend_type = 'OVERLAY'; sp.inputs['Fac'].default_value = 0.35
L(ramp.outputs['Color'], sp.inputs['Color1']); L(n3.outputs['Fac'], sp.inputs['Color2'])
mj = N('ShaderNodeMixRGB'); mj.blend_type = 'MULTIPLY'; mj.inputs['Fac'].default_value = 1.0
L(sp.outputs['Color'], mj.inputs['Color1']); L(br.outputs['Color'], mj.inputs['Color2']); L(mj.outputs['Color'], b.inputs['Base Color'])
b.inputs['Roughness'].default_value = 0.88
bump = N('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.25; bump.inputs['Distance'].default_value = 0.01
L(n2.outputs['Fac'], bump.inputs['Height']); L(bump.outputs['Normal'], b.inputs['Normal'])
me.materials.append(m)

w = bpy.data.worlds.new('Sky'); w.use_nodes = True; SCN.world = w
bg = w.node_tree.nodes.get('Background')
SUN_EL, SUN_AZ = math.radians(36), math.radians(-52)            # sun elevation; azimuth of the direction the light travels toward
try:
    sky = w.node_tree.nodes.new('ShaderNodeTexSky')
    for k, v in (('sun_elevation', SUN_EL), ('sun_rotation', math.radians(140)), ('sun_disc', False)):
        try:
            setattr(sky, k, v)
        except Exception as e:
            print('sky param', k, e)
    mixw = w.node_tree.nodes.new('ShaderNodeMixRGB'); mixw.inputs['Fac'].default_value = 0.55      # a hazy day: the sky's fill light is mostly neutral
    mixw.inputs['Color2'].default_value = (0.78, 0.78, 0.76, 1)
    w.node_tree.links.new(sky.outputs['Color'], mixw.inputs['Color1'])
    w.node_tree.links.new(mixw.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 0.16
except Exception as e:
    print('sky texture not available, plain sky:', e)
    bg.inputs['Color'].default_value = (0.45, 0.62, 0.85, 1); bg.inputs['Strength'].default_value = 1.0
sd = bpy.data.lights.new('Sun', 'SUN'); sd.energy = 4.2; sd.angle = math.radians(3.0); sd.color = (1.0, 0.95, 0.88)
sun = bpy.data.objects.new('Sun', sd); SCN.collection.objects.link(sun)
sun.rotation_euler = (math.radians(90) - SUN_EL, 0, SUN_AZ)
cd = bpy.data.cameras.new('Cam'); cd.lens = 40; cd.clip_start = 0.3; cd.clip_end = 1500
cam = bpy.data.objects.new('Cam', cd); SCN.collection.objects.link(cam); SCN.camera = cam
R_ = SCN.render
R_.engine = 'BLENDER_EEVEE'
R_.resolution_percentage = 100; R_.fps = FPS
R_.image_settings.file_format = 'JPEG'; R_.image_settings.quality = 93
R_.use_motion_blur = BLUR
for obj, k, v in ((SCN.eevee, 'taa_render_samples', SAMPLES), (SCN.eevee, 'motion_blur_steps', 1), (R_, 'motion_blur_shutter', 0.5),
                  (SCN.eevee, 'use_shadows', True), (SCN.eevee, 'use_raytracing', True), (SCN.eevee, 'shadow_ray_count', 2), (SCN.eevee, 'shadow_step_count', 6),
                  (SCN.eevee, 'use_gtao', True), (SCN.eevee, 'fast_gi_distance', 2.0), (sd, 'use_contact_shadow', True), (sd, 'shadow_soft_size', 0.0),
                  (SCN.view_settings, 'look', 'AgX - Medium High Contrast')):
    try:
        setattr(obj, k, v)
    except Exception as e:
        print('setting not available:', k, e)


# ------------------------------------------------------------------------------ mannequin, 1.75 m
def mannequin(name='Person', height=1.75):
    """A plain standing figure from spheres and tapered tubes, feet on the ground at the origin, facing +X."""
    bm = bmesh.new()

    def ball(c, r, sx=1.0, sy=1.0, sz=1.0):
        g = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=r)
        for v in g['verts']:
            v.co = Vector((v.co.x * sx + c[0], v.co.y * sy + c[1], v.co.z * sz + c[2]))

    def tube(a, b_, ra, rb):
        a, b_ = Vector(a), Vector(b_); d = b_ - a
        g = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=ra, radius2=rb, depth=d.length)
        M = Matrix.Translation((a + b_) / 2) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        for v in g['verts']:
            v.co = M @ v.co
        ball(a, ra); ball(b_, rb)
    k = height / 1.75
    P = lambda x, y, z: (x * k, y * k, z * k)
    ball(P(0.01, 0, 1.635), 0.105 * k, 1.0, 0.86, 1.10)                                   # head: top at 1.75
    tube(P(0, 0, 1.50), P(0.005, 0, 1.56), 0.052 * k, 0.050 * k)                          # neck
    tube(P(0, 0, 1.03), P(0, 0, 1.40), 0.135 * k, 0.150 * k)                              # torso core
    ball(P(0, 0, 1.33), 0.16 * k, 0.78, 1.22, 1.05)                                       # chest
    ball(P(0, 0, 1.00), 0.15 * k, 0.80, 1.12, 0.90)                                       # hips
    for s in (1, -1):
        tube(P(0, s * 0.205, 1.43), P(0.01, s * 0.245, 1.14), 0.050 * k, 0.042 * k)      # upper arm
        tube(P(0.01, s * 0.245, 1.14), P(0.05, s * 0.255, 0.88), 0.040 * k, 0.032 * k)   # forearm
        ball(P(0.06, s * 0.255, 0.80), 0.045 * k, 0.8, 0.5, 1.3)                          # hand
        tube(P(0, s * 0.095, 0.95), P(0.01, s * 0.105, 0.52), 0.080 * k, 0.055 * k)      # thigh
        tube(P(0.01, s * 0.105, 0.52), P(0, s * 0.11, 0.09), 0.052 * k, 0.038 * k)       # shin
        ball(P(0.055, s * 0.11, 0.042), 0.042 * k, 2.6, 1.05, 1.0)                        # foot
    for f in bm.faces:
        f.smooth = True
    zmin = min(v.co.z for v in bm.verts); zmax = max(v.co.z for v in bm.verts)
    sc = height / (zmax - zmin)
    for v in bm.verts:
        v.co = Vector((v.co.x * sc, v.co.y * sc, (v.co.z - zmin) * sc + GROUND_Z))
    pm = bpy.data.meshes.new(name); bm.to_mesh(pm); bm.free()
    mat = bpy.data.materials.new('M_Person'); mat.use_nodes = True
    pb = mat.node_tree.nodes.get('Principled BSDF')
    pb.inputs['Base Color'].default_value = (0.85, 0.20, 0.035, 1); pb.inputs['Roughness'].default_value = 0.55
    pm.materials.append(mat)
    return pm


PERSON = mannequin()
_people = []


def place_people(spots):
    for o in _people:
        bpy.data.objects.remove(o)
    _people.clear()
    for x, y, yaw in spots:
        o = bpy.data.objects.new('Person', PERSON); SCN.collection.objects.link(o)
        o.location = (x, y, 0); o.rotation_euler = (0, 0, math.radians(yaw)); _people.append(o)


def use(action_name):
    act = bpy.data.actions[action_name]
    ARM.animation_data.action = act
    try:
        ARM.animation_data.action_slot = act.slots[0]
    except Exception as e:
        print('slot', e)
    return act


def hull_path(n):
    """World position of the pelvis on frames 1..n of the current action."""
    out = []
    for f in range(1, n + 1):
        SCN.frame_set(f)
        out.append((ARM.matrix_world @ ARM.pose.bones['pelvis'].matrix).to_translation().copy())
    return out


def smooth_path(pts, sigma):
    n = len(pts); out = []
    for i in range(n):
        acc = Vector((0, 0, 0)); ws = 0.0
        for j in range(max(0, i - int(3 * sigma)), min(n, i + int(3 * sigma) + 1)):
            w_ = math.exp(-0.5 * ((j - i) / sigma) ** 2); acc += pts[j] * w_; ws += w_
        out.append(acc / ws)
    return out


def default_people(path, side=3.3, every=9.0):
    """One figure beside the start and then every `every` metres of path, alternating sides, facing the path."""
    spots = []; d_next = 2.0; d = 0.0; k = 0
    for i in range(1, len(path)):
        seg = (path[i] - path[i - 1]); seg.z = 0; d += seg.length
        if d >= d_next and seg.length > 1e-6:
            t = seg.normalized(); nrm = Vector((-t.y, t.x, 0)) * (1 if k % 2 == 0 else -1)
            p = path[i] + nrm * side
            spots.append((p.x, p.y, math.degrees(math.atan2(-nrm.y, -nrm.x)))); d_next += every; k += 1
    if not spots:                                                # hardly moving: one figure beside the machine
        p0 = path[0]
        spots.append((p0.x + 1.2, p0.y - 3.4, 90.0))
    return spots


_CAMFN = [None]


def _pre(scene, *a):
    if _CAMFN[0]:
        loc, tgt = _CAMFN[0](scene.frame_current)
        cam.location = loc
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


bpy.app.handlers.frame_change_pre.append(_pre)


def run(job, J):
    n = int(J['frames'])
    use(J['action'])
    path = hull_path(n)
    sm = smooth_path(path, 0.6 * FPS)
    place_people([tuple(p) for p in J['people']] if 'people' in J else default_people(path, J.get('people_side', 3.3), J.get('people_every', 9.0)))
    cd.lens = J.get('lens', 40)
    res = J.get('res', [1280, 720]); R_.resolution_x, R_.resolution_y = res
    tz = J.get('target_z', 1.35)
    if J.get('shot', 'track') == 'track':                        # camera rides along beside the (smoothed) hull path
        d = Vector(J.get('dir', (0.35, -1.0, 0.2))).normalized(); dist = J.get('dist', 11.0)
        lead = Vector(J.get('lead', (0, 0, 0)))
        _CAMFN[0] = lambda f: ((lambda c: (c + d * dist, c))(Vector((sm[min(n, max(1, f)) - 1].x, sm[min(n, max(1, f)) - 1].y, tz)) + lead))
    else:                                                        # fixed camera; "aim: follow" pans with the machine
        pos = Vector(J['cam_pos'])
        if J.get('aim') == 'follow':
            _CAMFN[0] = lambda f: (pos, Vector((sm[min(n, max(1, f)) - 1].x, sm[min(n, max(1, f)) - 1].y, tz)))
        else:
            tg = Vector(J['cam_target']); _CAMFN[0] = lambda f: (pos, tg)
    out = os.path.join(FDIR, job); os.makedirs(out, exist_ok=True)
    f0, f1 = J.get('window', [1, n])
    if STILLS:
        for sfr in STILLS:
            if sfr > n:
                continue
            SCN.frame_set(sfr); R_.filepath = os.path.join(out, 'still_%04d.jpg' % sfr)
            bpy.ops.render.render(write_still=True)
    else:
        SCN.frame_start, SCN.frame_end = f0, f1
        R_.filepath = os.path.join(out, 'f_')
        bpy.ops.render.render(animation=True)
        for i in range(f0, f1 + 1):
            os.replace(os.path.join(out, 'f_%04d.jpg' % i), os.path.join(out, '%04d.jpg' % (i - f0 + 1)))
    _CAMFN[0] = None
    print('RENDERED', job, n, flush=True)


if INFO:                                                         # the machine's real size, standing (frame 1 of the first job's action)
    use(JOBS_ALL[JOBS[0]]['action']); SCN.frame_set(1)
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e9, 1e9, 1e9)); hi = Vector((-1e9, -1e9, -1e9)); pad_lo = 1e9
    for o in SCN.objects:
        if o.type != 'MESH' or o.name.startswith(('Ground', 'Person')):
            continue
        oe = o.evaluated_get(dg); mesh = oe.to_mesh()
        for v in mesh.vertices:
            p = oe.matrix_world @ v.co
            lo = Vector((min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))); hi = Vector((max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z)))
        oe.to_mesh_clear()
    pads = [(ARM.matrix_world @ ARM.pose.bones['pad.' + Q].matrix).to_translation() for Q in ('FL', 'FR', 'RL', 'RR')]
    json.dump(dict(bbox_min=[round(v, 3) for v in lo], bbox_max=[round(v, 3) for v in hi], size_xyz_m=[round(hi[i] - lo[i], 3) for i in range(3)],
                   height_m=round(hi.z, 3), lowest_point_m=round(lo.z, 4), ground_z_m=GROUND_Z,
                   foot_centres=[[round(v, 3) for v in p] for p in pads],
                   footprint_between_foot_centres_m=[round(max(p.x for p in pads) - min(p.x for p in pads), 3), round(max(p.y for p in pads) - min(p.y for p in pads), 3)],
                   person_height_m=round(max(v.co.z for v in PERSON.vertices) - min(v.co.z for v in PERSON.vertices), 3)), open(INFO, 'w'), indent=1)
    print('INFO written', INFO, flush=True)
for job in JOBS:
    run(job, JOBS_ALL[job])
