"""Low-resolution EEVEE previews of the baked actions on a plain ground plane under a sky. Run inside Blender:

    blender -b bake/ringcrab_rl.blend --python bake/render_previews.py -- <metrics json> <frames dir> [job ...]

Jobs (default all): sideways hand_walk forward turn shove. Frames go to <frames dir>/<job>/0001.jpg; nothing is saved
back into the .blend. `sideways` and `hand_walk` use the same fixed camera (for the side-by-side).
"""
import bpy, sys, os, json, math
from mathutils import Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
MET = json.load(open(ARGS[0])); FDIR = os.path.abspath(ARGS[1])
STILL = int(ARGS[ARGS.index('--still') + 1]) if '--still' in ARGS else 0          # framing check: one frame per job
JOBS = [a for a in ARGS[2:] if not a.startswith('--') and not a.isdigit()] or ['sideways', 'hand_walk', 'forward', 'turn', 'shove']
SCN = bpy.context.scene
ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
FPS = 24
WALK_N, WALK_SPEED = 120, 0.40 / (120 / 24)          # the hand-made walk: keyed in place, moved at its own speed

# ------------------------------------------------------------------------------ scene: ground, sky, sun, camera
me = bpy.data.meshes.new('Ground')
me.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
gr = bpy.data.objects.new('Ground', me); SCN.collection.objects.link(gr)
m = bpy.data.materials.new('M_Ground'); m.use_nodes = True
nt = m.node_tree; b = nt.nodes.get('Principled BSDF')
ck = nt.nodes.new('ShaderNodeTexChecker'); tc = nt.nodes.new('ShaderNodeTexCoord')
ck.inputs['Scale'].default_value = 1.0
ck.inputs['Color1'].default_value = (0.20, 0.20, 0.19, 1); ck.inputs['Color2'].default_value = (0.15, 0.15, 0.145, 1)
nt.links.new(tc.outputs['Object'], ck.inputs['Vector']); nt.links.new(ck.outputs['Color'], b.inputs['Base Color'])
b.inputs['Roughness'].default_value = 0.9
me.materials.append(m)
w = bpy.data.worlds.new('Sky'); w.use_nodes = True; SCN.world = w
bg = w.node_tree.nodes.get('Background')
try:
    sky = w.node_tree.nodes.new('ShaderNodeTexSky')
    try:
        sky.sun_elevation = math.radians(38); sky.sun_rotation = math.radians(140)
    except Exception as e:
        print('sky params', e)
    w.node_tree.links.new(sky.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 0.12
except Exception as e:
    print('sky texture not available, plain sky:', e)
    bg.inputs['Color'].default_value = (0.45, 0.62, 0.85, 1); bg.inputs['Strength'].default_value = 1.0
sd = bpy.data.lights.new('Sun', 'SUN'); sd.energy = 3.5; sd.angle = math.radians(2)
sun = bpy.data.objects.new('Sun', sd); SCN.collection.objects.link(sun)
sun.rotation_euler = (math.radians(52), 0, math.radians(-40))
cd = bpy.data.cameras.new('Cam'); cd.lens = 40
cam = bpy.data.objects.new('Cam', cd); SCN.collection.objects.link(cam); SCN.camera = cam
SCN.render.engine = 'BLENDER_EEVEE'
SCN.render.resolution_x, SCN.render.resolution_y, SCN.render.resolution_percentage = 640, 360, 100
SCN.render.fps = FPS
SCN.render.image_settings.file_format = 'JPEG'; SCN.render.image_settings.quality = 92
try:
    SCN.eevee.taa_render_samples = 12
except Exception as e:
    print('samples', e)


def aim(target, direction, dist):
    d = Vector(direction).normalized()
    cam.location = Vector(target) + d * dist
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat('-Z', 'Y').to_euler()


def use(action_name):
    act = bpy.data.actions[action_name]
    ARM.animation_data.action = act
    try:
        ARM.animation_data.action_slot = act.slots[0]
    except Exception as e:
        print('slot', e)
    return act


_ROOT = [None]


def _pre(scene, *a):
    ARM.location = _ROOT[0](scene.frame_current - 1) if _ROOT[0] else (0, 0, 0)


bpy.app.handlers.frame_change_pre.append(_pre)


def run(job, action_name, n, start=0, root=None):
    """Render action frames 1..n as files start+1..start+n (one animation render: the engine keeps its data)."""
    use(action_name)
    out = os.path.join(FDIR, job); os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, 'part%d_' % start)
    _ROOT[0] = root
    SCN.frame_start, SCN.frame_end = (STILL, STILL) if STILL else (1, n)
    SCN.render.filepath = tmp
    bpy.ops.render.render(animation=True)
    for i in ([STILL] if STILL else range(1, n + 1)):
        os.replace(tmp + '%04d.jpg' % i, os.path.join(out, '%04d.jpg' % (start + i)))
    _ROOT[0] = None; ARM.location = (0, 0, 0)
    print('RENDERED', job, n, flush=True)


rl = MET['rl']
side_travel = rl.get('sideways', {}).get('travel_xy_m', [0, 2.0])
FRONT = (1.0, -0.28, 0.22)
for job in JOBS:
    if job in ('sideways', 'hand_walk'):
        mid = (side_travel[0] / 2, side_travel[1] / 2, 1.45)
        aim(mid, FRONT, 9.5 + abs(side_travel[1]) * 0.9)
        if job == 'sideways':
            run(job, 'A_RL_Sideways', rl['sideways']['frames'])
        else:
            done = 0
            while done < rl['sideways']['frames']:          # the walk is a 120-frame loop keyed in place
                k = min(WALK_N, rl['sideways']['frames'] - done)
                run(job, 'A_RC_Walk', k, start=done, root=lambda i, d=done: (0, WALK_SPEED * (i + d) / FPS, 0))
                done += k
    elif job == 'forward':
        tr = rl['forward']['travel_xy_m']
        aim((tr[0] / 2, tr[1] / 2, 1.45), (0.35, -1.0, 0.22), 9.5 + abs(tr[0]) * 0.9)
        run(job, 'A_RL_Forward', rl['forward']['frames'])
    elif job == 'turn':
        aim((0, 0, 1.4), (0.8, -0.6, 0.5), 10.0)
        run(job, 'A_RL_Turn', rl['turn']['frames'])
    elif job == 'shove':
        tr = rl['shove']['travel_xy_m']
        aim((tr[0] / 2, tr[1] / 2, 1.45), FRONT, 10.5)
        run(job, 'A_RL_Shove', rl['shove']['frames'])
