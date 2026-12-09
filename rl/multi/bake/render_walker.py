"""Previews of a baked walker (look of previews/v2: EEVEE, 24 fps, every frame, motion blur, soft sun shadows, plain
concrete pad 4 mm under the soles, a 1.75 m mannequin beside the path). Run in Blender, one at a time:

    blender -b multi/bake/<robot>_rl.blend --python multi/bake/render_walker.py -- <robot> <frames root> [job ...]
            [--still N[,N...]] [--samples 24] [--cam <camera json>] [--info out.json]

Jobs (default: the first four):
    forward        three-quarter tracking shot of A_RL_Forward, 1280x720
    start_stop     the same shot of A_RL_Start_Stop
    forward_low    low fixed camera beside the end of the path, panning with the machine
    forward_feet   feet close-up, tracking; the mannequin stands beyond the feet, never in front of them
    forward_match  A_RL_Forward from the camera in --cam (written by sim_view.py: the simulator view's own camera),
                   960x1000, for the side-by-side
Frames go to <frames root>/<robot>_<job>/0001.jpg; nothing is saved back into the .blend.
"""
import bpy, sys, os, json, math
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preview_scene as PS

ARGS = sys.argv[sys.argv.index('--') + 1:]
opt = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d
_val = [ARGS.index(k) + 1 for k in ('--still', '--samples', '--cam', '--info') if k in ARGS]
_pos = [a for i, a in enumerate(ARGS) if not a.startswith('--') and i not in _val]
ROBOT, FROOT = _pos[0], os.path.abspath(_pos[1])
JOBS = _pos[2:] or ['forward', 'start_stop', 'forward_low', 'forward_feet']
STILLS = [int(x) for x in opt('--still', '').split(',') if x]
SCN = bpy.context.scene
ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
HULL = 'body' if 'body' in ARM.pose.bones and 'pelvis' not in ARM.pose.bones else 'pelvis'
ROBOT_OBJS = [o for o in SCN.objects if o.type == 'MESH']
cam, cd = PS.setup(SCN, int(opt('--samples', 24)))
PERSON = PS.mannequin()
R_ = SCN.render
FPS = PS.FPS
_CAMFN = [None]


def _pre(scene, *a):
    if _CAMFN[0]:
        loc, tgt = _CAMFN[0](scene.frame_current)
        cam.location = loc
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


bpy.app.handlers.frame_change_pre.append(_pre)

# size of the machine, standing (frame 1 of the forward walk)
PS.use_action(ARM, 'A_RL_Forward'); SCN.frame_set(1); bpy.context.view_layer.update()
LO, HI = PS.bbox(SCN, ROBOT_OBJS)
H = HI.z; LX = HI.x - LO.x; LY = HI.y - LO.y
D = max(H, 0.7 * max(LX, LY))
print('SIZE', ROBOT, 'height %.2f length %.2f width %.2f' % (H, LX, LY), flush=True)
if opt('--info'):
    json.dump(dict(robot=ROBOT, height_m=round(H, 3), length_m=round(LX, 3), width_m=round(LY, 3), lowest_point_m=round(LO.z, 4), ground_z_m=PS.GROUND_Z,
                   person_height_m=round(max(v.co.z for v in PERSON.vertices) - min(v.co.z for v in PERSON.vertices), 3)), open(opt('--info'), 'w'), indent=1)
_INFO = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model', ROBOT, ROBOT + '_model_info.json')))
SOLE_X = (min(v['x'][0] for v in _INFO['soles'].values()), max(v['x'][1] for v in _INFO['soles'].values()))
LEG = float(_INFO['leg_length'])
HULL_X0 = (ARM.matrix_world @ ARM.data.bones[HULL].matrix_local).to_translation().x
_people = []


def run(job):
    action = 'A_RL_Start_Stop' if job.startswith('start_stop') else 'A_RL_Forward'
    act = PS.use_action(ARM, action)
    n = int(act.frame_range[1])
    path = []
    for f in range(1, n + 1):
        SCN.frame_set(f)
        path.append((ARM.matrix_world @ ARM.pose.bones[HULL].matrix).to_translation().copy())
    sm = PS.smooth_path(path, 0.6 * FPS)
    at = lambda f: sm[min(n, max(1, f)) - 1]
    for o in _people:
        bpy.data.objects.remove(o)
    _people.clear()
    # the mannequin stands on the far side of the path from every camera (cameras are on the -y side)
    p0, p1 = path[0], path[-1]
    side = LY / 2 + 1.1
    _people.append(PS.add_person(SCN, PERSON, p0.x + 0.5 * (p1.x - p0.x) + 0.55 * LX, p0.y + 0.5 * (p1.y - p0.y) + side, -90.0))
    R_.resolution_x, R_.resolution_y = 1280, 720
    cd.sensor_fit = 'AUTO'; cd.lens = 40
    if job in ('forward', 'start_stop'):
        d = Vector((0.55, -1.0, 0.20)).normalized(); dist = 2.7 * D; tz = 0.5 * H
        _CAMFN[0] = lambda f: ((lambda c: (c + d * dist, c))(Vector((at(f).x, at(f).y, tz))))
    elif job == 'forward_low':
        cd.lens = 24
        pos = Vector((p1.x + 0.85 * D, p1.y - 1.15 * D, 0.40))
        _CAMFN[0] = lambda f: (pos, Vector((at(f).x, at(f).y, 0.50 * H)))
    elif job == 'forward_feet':
        cd.lens = 50
        width = 1.25 * (SOLE_X[1] - SOLE_X[0] + 0.4 * LEG)                   # what the frame spans at the feet
        d = Vector((0.30, -1.0, 0.11)).normalized(); dist = width / (2 * math.tan(math.radians(39.6 / 2))); tz = 0.12 * width
        ox = (SOLE_X[0] + SOLE_X[1]) / 2 - HULL_X0                           # the soles' middle, ahead of or behind the hull bone
        _CAMFN[0] = lambda f: ((lambda c: (c + d * dist, c))(Vector((at(f).x + ox, at(f).y, tz))))
    elif job == 'forward_match':
        C = json.load(open(opt('--cam')))
        R_.resolution_x, R_.resolution_y = C['size']
        cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 24.0; cd.lens = 12.0 / math.tan(math.radians(C['fovy_deg']) / 2)
        _CAMFN[0] = lambda f: (Vector(C['pos'][min(n, max(1, f)) - 1]), Vector(C['lookat'][min(n, max(1, f)) - 1]))
    else:
        raise SystemExit('unknown job ' + job)
    out = os.path.join(FROOT, '%s_%s' % (ROBOT, job)); os.makedirs(out, exist_ok=True)
    if STILLS:
        for sfr in STILLS:
            if sfr > n:
                continue
            SCN.frame_set(sfr); R_.filepath = os.path.join(out, 'still_%04d.jpg' % sfr)
            bpy.ops.render.render(write_still=True)
    else:
        SCN.frame_start, SCN.frame_end = 1, n
        R_.filepath = os.path.join(out, 'f_')
        bpy.ops.render.render(animation=True)
        for i in range(1, n + 1):
            os.replace(os.path.join(out, 'f_%04d.jpg' % i), os.path.join(out, '%04d.jpg' % i))
    _CAMFN[0] = None
    print('RENDERED', ROBOT, job, n, flush=True)


for job in JOBS:
    run(job)
