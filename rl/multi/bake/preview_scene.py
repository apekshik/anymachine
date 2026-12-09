"""Shared preview scene (the look of rl-pilot/bake/render_previews.py, previews/v2): EEVEE, motion blur, sun with soft
shadows, plain concrete pad 4 mm under the soles, a 1.75 m mannequin built here. Imported by render_walker.py and
render_lineup.py; no scene is saved."""
import bpy, bmesh, math
from mathutils import Vector, Matrix

FPS = 24
GROUND_Z = -0.004


def setup(SCN, samples=24, blur=True):
    me = bpy.data.meshes.new('Ground')
    S = 400.0
    me.from_pydata([(-S, -S, GROUND_Z), (S, -S, GROUND_Z), (S, S, GROUND_Z), (-S, S, GROUND_Z)], [], [(0, 1, 2, 3)])
    gr = bpy.data.objects.new('Ground', me); SCN.collection.objects.link(gr)
    m = bpy.data.materials.new('M_Ground'); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes.get('Principled BSDF'); N = nt.nodes.new; L = nt.links.new
    tc = N('ShaderNodeTexCoord')
    n1 = N('ShaderNodeTexNoise'); n1.inputs['Scale'].default_value = 0.35; n1.inputs['Detail'].default_value = 6.0
    n2 = N('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value = 9.0; n2.inputs['Detail'].default_value = 8.0
    n3 = N('ShaderNodeTexNoise'); n3.inputs['Scale'].default_value = 60.0; n3.inputs['Detail'].default_value = 2.0
    br = N('ShaderNodeTexBrick')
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
    SUN_EL, SUN_AZ = math.radians(36), math.radians(-52)
    try:
        sky = w.node_tree.nodes.new('ShaderNodeTexSky')
        for k, v in (('sun_elevation', SUN_EL), ('sun_rotation', math.radians(140)), ('sun_disc', False)):
            try:
                setattr(sky, k, v)
            except Exception as e:
                print('sky param', k, e)
        mixw = w.node_tree.nodes.new('ShaderNodeMixRGB'); mixw.inputs['Fac'].default_value = 0.55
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
    R_.use_motion_blur = blur
    for obj, k, v in ((SCN.eevee, 'taa_render_samples', samples), (SCN.eevee, 'motion_blur_steps', 1), (R_, 'motion_blur_shutter', 0.5),
                      (SCN.eevee, 'use_shadows', True), (SCN.eevee, 'use_raytracing', True), (SCN.eevee, 'shadow_ray_count', 2), (SCN.eevee, 'shadow_step_count', 6),
                      (SCN.eevee, 'use_gtao', True), (SCN.eevee, 'fast_gi_distance', 2.0), (sd, 'use_contact_shadow', True), (sd, 'shadow_soft_size', 0.0),
                      (SCN.view_settings, 'look', 'AgX - Medium High Contrast')):
        try:
            setattr(obj, k, v)
        except Exception as e:
            print('setting not available:', k, e)
    return cam, cd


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
    ball(P(0.01, 0, 1.635), 0.105 * k, 1.0, 0.86, 1.10)
    tube(P(0, 0, 1.50), P(0.005, 0, 1.56), 0.052 * k, 0.050 * k)
    tube(P(0, 0, 1.03), P(0, 0, 1.40), 0.135 * k, 0.150 * k)
    ball(P(0, 0, 1.33), 0.16 * k, 0.78, 1.22, 1.05)
    ball(P(0, 0, 1.00), 0.15 * k, 0.80, 1.12, 0.90)
    for s in (1, -1):
        tube(P(0, s * 0.205, 1.43), P(0.01, s * 0.245, 1.14), 0.050 * k, 0.042 * k)
        tube(P(0.01, s * 0.245, 1.14), P(0.05, s * 0.255, 0.88), 0.040 * k, 0.032 * k)
        ball(P(0.06, s * 0.255, 0.80), 0.045 * k, 0.8, 0.5, 1.3)
        tube(P(0, s * 0.095, 0.95), P(0.01, s * 0.105, 0.52), 0.080 * k, 0.055 * k)
        tube(P(0.01, s * 0.105, 0.52), P(0, s * 0.11, 0.09), 0.052 * k, 0.038 * k)
        ball(P(0.055, s * 0.11, 0.042), 0.042 * k, 2.6, 1.05, 1.0)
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


def add_person(SCN, mesh, x, y, yaw_deg):
    o = bpy.data.objects.new('Person', mesh); SCN.collection.objects.link(o)
    o.location = (x, y, 0); o.rotation_euler = (0, 0, math.radians(yaw_deg))
    return o


def smooth_path(pts, sigma):
    n = len(pts); out = []
    for i in range(n):
        acc = Vector((0, 0, 0)); ws = 0.0
        for j in range(max(0, i - int(3 * sigma)), min(n, i + int(3 * sigma) + 1)):
            w_ = math.exp(-0.5 * ((j - i) / sigma) ** 2); acc += pts[j] * w_; ws += w_
        out.append(acc / ws)
    return out


def use_action(ARM, name):
    act = bpy.data.actions[name]
    if ARM.animation_data is None:
        ARM.animation_data_create()
    ARM.animation_data.action = act
    try:
        ARM.animation_data.action_slot = act.slots[0]
    except Exception as e:
        print('slot', e)
    return act


def bbox(SCN, objs):
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e9, 1e9, 1e9)); hi = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        if o.type != 'MESH':
            continue
        oe = o.evaluated_get(dg)
        for c in oe.bound_box:
            p = oe.matrix_world @ Vector(c)
            lo = Vector((min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))); hi = Vector((max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z)))
    return lo, hi
