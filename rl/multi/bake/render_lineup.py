"""Line-up: every baked walker walking forward (A_RL_Forward) side by side in one scene at true scale, with 1.75 m
mannequins, 1920x1080, preview look (preview_scene.py). Run in Blender from an empty file:

    blender -b --factory-startup --python multi/bake/render_lineup.py -- <frames dir> <name=blend> [<name=blend> ...]
            [--still N[,N]] [--samples 16] [--gap 2.5] [--info out.json]

The robots are appended (nothing is linked or saved), placed in the order given along +Y with `gap` metres between
their bounding boxes, noses on one line at frame 1; each plays its own A_RL_Forward from frame 1.
"""
import bpy, sys, os, json, math
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preview_scene as PS

ARGS = sys.argv[sys.argv.index('--') + 1:]
opt = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d
_val = [ARGS.index(k) + 1 for k in ('--still', '--samples', '--gap', '--info') if k in ARGS]
_pos = [a for i, a in enumerate(ARGS) if not a.startswith('--') and i not in _val]
FDIR = os.path.abspath(_pos[0])
ROBOTS = [a.split('=', 1) for a in _pos[1:]]
STILLS = [int(x) for x in opt('--still', '').split(',') if x]
GAP = float(opt('--gap', 2.5))
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
SCN = bpy.context.scene
placed = []
for name, path in ROBOTS:
    path = os.path.abspath(path)
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        if 'A_RL_Forward' not in src.actions:
            print('SKIP', name, 'no A_RL_Forward in', path, flush=True)
            continue
        dst.objects = list(src.objects)
        dst.actions = ['A_RL_Forward']
    objs = [o for o in dst.objects if o is not None]
    act = dst.actions[0]
    for o in objs:
        SCN.collection.objects.link(o)
    arm = next(o for o in objs if o.type == 'ARMATURE')
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    try:
        arm.animation_data.action_slot = act.slots[0]
    except Exception as e:
        print('slot', e)
    for im in bpy.data.images:                                    # textures sit beside the source .blend
        if im.source == 'FILE' and im.filepath.startswith('//') and not os.path.exists(bpy.path.abspath(im.filepath)):
            cand = os.path.join(os.path.dirname(path), im.filepath[2:].replace('\\', os.sep))
            if os.path.exists(cand):
                im.filepath = cand
    placed.append(dict(name=name, arm=arm, objs=[o for o in objs if o.type == 'MESH'], frames=int(act.frame_range[1])))
    print('APPENDED', name, len(objs), 'objects,', placed[-1]['frames'], 'frames', flush=True)

SCN.frame_set(1); bpy.context.view_layer.update()
y = 0.0
info = []
for P in placed:
    lo, hi = PS.bbox(SCN, P['objs'])
    P['arm'].location.x += -hi.x                                   # noses on x = 0
    P['arm'].location.y += y - lo.y
    P['y'] = (y, y + hi.y - lo.y); P['h'] = hi.z; P['len'] = hi.x - lo.x
    info.append(dict(name=P['name'], height_m=round(hi.z, 3), width_m=round(hi.y - lo.y, 3), length_m=round(hi.x - lo.x, 3), y_range=[round(v, 2) for v in P['y']]))
    y += hi.y - lo.y + GAP
bpy.context.view_layer.update()
YTOT = y - GAP
HMAX = max(P['h'] for P in placed)
NF = min(P['frames'] for P in placed)
print('LINEUP', json.dumps(info), 'row width %.1f m, tallest %.2f m, frames %d' % (YTOT, HMAX, NF), flush=True)
if opt('--info'):
    json.dump(dict(robots=info, row_width_m=round(YTOT, 2), frames=NF), open(opt('--info'), 'w'), indent=1)

cam, cd = PS.setup(SCN, int(opt('--samples', 16)))
PERSON = PS.mannequin()
# a mannequin in each gap, two metres in front of the starting line, facing the camera side
for a, b in zip(placed[:-1], placed[1:]):
    PS.add_person(SCN, PERSON, 3.0, (a['y'][1] + b['y'][0]) / 2, 0.0)
PS.add_person(SCN, PERSON, 3.0, -1.6, 0.0)
R_ = SCN.render
R_.resolution_x, R_.resolution_y = 1920, 1080
cd.lens = 50
hfov = 2 * math.atan(18.0 / cd.lens)
tgt = Vector((1.5, YTOT / 2, 0.36 * HMAX))
az = math.radians(24)                                              # the camera stands in front of the row, off to the -y side
d = Vector((math.cos(az), -math.sin(az), 0.085)).normalized()
span = YTOT * math.cos(az) + 3.0
dist = span / 2 / math.tan(hfov / 2) * 1.0
cam.location = tgt + d * dist
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
# fit: every robot's box (plus 3 m of forward travel) inside the frame with a margin
from bpy_extras.object_utils import world_to_camera_view as _w2c
PTS = [Vector((x, yy, z)) for P in placed for x in (-P['len'], 3.0) for yy in P['y'] for z in (0.0, P['h'])]
PTS += [Vector((3.0, -2.2, 0.0)), Vector((3.0, -2.2, 1.75))]
for _ in range(60):
    cam.location = tgt + d * dist
    cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    uv = [_w2c(SCN, cam, p) for p in PTS]
    u0, u1 = min(v.x for v in uv), max(v.x for v in uv)
    v0, v1 = min(v.y for v in uv), max(v.y for v in uv)
    cu, cv = (u0 + u1) / 2 - 0.5, (v0 + v1) / 2 - 0.5
    wdt = max((u1 - u0) / 0.92, (v1 - v0) / 0.80)
    if abs(cu) < 0.004 and abs(cv) < 0.004 and abs(wdt - 1) < 0.01:
        break
    M = cam.matrix_world; fw = dist * 2 * math.tan(hfov / 2)
    tgt = tgt + M.col[0].xyz * (cu * fw * 0.8) + M.col[1].xyz * (cv * fw * 9 / 16 * 0.8)
    dist *= min(1.3, max(0.75, 1 + (wdt - 1) * 0.7))
print('CAMERA fit u %.3f..%.3f v %.3f..%.3f dist %.1f' % (u0, u1, v0, v1, dist), flush=True)
os.makedirs(FDIR, exist_ok=True)
if STILLS:
    for f in STILLS:
        SCN.frame_set(f); R_.filepath = os.path.join(FDIR, 'still_%04d.jpg' % f)
        bpy.ops.render.render(write_still=True)
else:
    SCN.frame_start, SCN.frame_end = 1, NF
    R_.filepath = os.path.join(FDIR, 'f_')
    bpy.ops.render.render(animation=True)
    for i in range(1, NF + 1):
        os.replace(os.path.join(FDIR, 'f_%04d.jpg' % i), os.path.join(FDIR, '%04d.jpg' % i))
print('RENDERED lineup', NF, flush=True)
