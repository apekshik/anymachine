"""Cheap EEVEE preview of a baked action: tracking camera beside the path, sun, tiled ground at z = 0. Run in Blender:

    blender -b multi/bake/redstar_rl.blend --python multi/bake/render_preview_redstar.py -- <action> <frames dir>
            [--frames 120] [--start 1] [--res 640x360] [--samples 8] [--still N]

Frames go to <frames dir>/0001.jpg ...; nothing is saved back into the .blend. Make the clip with
    ffmpeg -y -framerate 24 -i <frames dir>/%04d.jpg -c:v libx264 -pix_fmt yuv420p -crf 20 preview.mp4
"""
import bpy, sys, os, math
from mathutils import Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
opt = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d
ACTION, FDIR = ARGS[0], os.path.abspath(ARGS[1])
N = int(opt('--frames', 120)); START = int(opt('--start', 1)); SAMPLES = int(opt('--samples', 8))
RES = [int(v) for v in opt('--res', '640x360').split('x')]
STILL = opt('--still')
SCN = bpy.context.scene
ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
FPS = 24

act = bpy.data.actions[ACTION]
if ARM.animation_data is None:
    ARM.animation_data_create()
ARM.animation_data.action = act
try:
    ARM.animation_data.action_slot = act.slots[0]
except Exception as e:
    print('slot', e)
END = min(START + N - 1, int(act.frame_range[1]))

# ground: 2 m slabs with dark joints, so a sole that creeps shows against them
me = bpy.data.meshes.new('Ground'); S = 300.0
me.from_pydata([(-S, -S, -0.004), (S, -S, -0.004), (S, S, -0.004), (-S, S, -0.004)], [], [(0, 1, 2, 3)])
gr = bpy.data.objects.new('Ground', me); SCN.collection.objects.link(gr)
m = bpy.data.materials.new('M_Ground'); m.use_nodes = True
nt = m.node_tree; b = nt.nodes.get('Principled BSDF')
tc = nt.nodes.new('ShaderNodeTexCoord'); br = nt.nodes.new('ShaderNodeTexBrick')
br.inputs['Scale'].default_value = 1.0; br.inputs['Mortar Size'].default_value = 0.02; br.inputs['Brick Width'].default_value = 2.0
br.inputs['Row Height'].default_value = 2.0; br.offset = 0.0
br.inputs['Color1'].default_value = (0.23, 0.22, 0.20, 1); br.inputs['Color2'].default_value = (0.19, 0.18, 0.165, 1); br.inputs['Mortar'].default_value = (0.05, 0.05, 0.05, 1)
nt.links.new(tc.outputs['Object'], br.inputs['Vector']); nt.links.new(br.outputs['Color'], b.inputs['Base Color'])
b.inputs['Roughness'].default_value = 0.9
me.materials.append(m)

w = bpy.data.worlds.new('Sky'); w.use_nodes = True; SCN.world = w
bg = w.node_tree.nodes.get('Background'); bg.inputs['Color'].default_value = (0.60, 0.68, 0.80, 1); bg.inputs['Strength'].default_value = 0.6
sd = bpy.data.lights.new('Sun', 'SUN'); sd.energy = 4.0; sd.angle = math.radians(3.0)
sun = bpy.data.objects.new('Sun', sd); SCN.collection.objects.link(sun)
sun.rotation_euler = (math.radians(54), 0, math.radians(-52))
cd = bpy.data.cameras.new('Cam'); cd.lens = 40; cd.clip_start = 0.3; cd.clip_end = 1500
cam = bpy.data.objects.new('Cam', cd); SCN.collection.objects.link(cam); SCN.camera = cam
R_ = SCN.render
R_.engine = 'BLENDER_EEVEE'
R_.resolution_x, R_.resolution_y = RES; R_.resolution_percentage = 100; R_.fps = FPS
R_.image_settings.file_format = 'JPEG'; R_.image_settings.quality = 90
R_.use_motion_blur = False
for obj, k, v in ((SCN.eevee, 'taa_render_samples', SAMPLES), (SCN.eevee, 'use_shadows', True), (SCN.eevee, 'use_raytracing', False), (SCN.eevee, 'use_gtao', True)):
    try:
        setattr(obj, k, v)
    except Exception as e:
        print('setting not available:', k, e)

# camera rides beside the smoothed hull path
path = []
for f in range(START, END + 1):
    SCN.frame_set(f)
    path.append((ARM.matrix_world @ ARM.pose.bones['pelvis'].matrix).to_translation().copy())
sig = 0.6 * FPS; sm = []
for i in range(len(path)):
    acc = Vector((0, 0, 0)); ws = 0.0
    for j in range(max(0, i - int(3 * sig)), min(len(path), i + int(3 * sig) + 1)):
        w_ = math.exp(-0.5 * ((j - i) / sig) ** 2); acc += path[j] * w_; ws += w_
    sm.append(acc / ws)
DIR = Vector((0.55, -1.0, 0.16)).normalized(); DIST = 13.5; TZ = 2.05


def _pre(scene, *a):
    c = sm[min(len(sm) - 1, max(0, scene.frame_current - START))]
    tgt = Vector((c.x, c.y, TZ)); loc = tgt + DIR * DIST
    cam.location = loc
    cam.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler()


bpy.app.handlers.frame_change_pre.append(_pre)
os.makedirs(FDIR, exist_ok=True)
if STILL:
    SCN.frame_set(int(STILL)); R_.filepath = os.path.join(FDIR, 'still_%04d.jpg' % int(STILL))
    bpy.ops.render.render(write_still=True)
else:
    SCN.frame_start, SCN.frame_end = START, END
    R_.filepath = os.path.join(FDIR, 'f_')
    bpy.ops.render.render(animation=True)
    for i in range(START, END + 1):
        os.replace(os.path.join(FDIR, 'f_%04d.jpg' % i), os.path.join(FDIR, '%04d.jpg' % (i - START + 1)))
print('RENDERED', ACTION, START, END, flush=True)
