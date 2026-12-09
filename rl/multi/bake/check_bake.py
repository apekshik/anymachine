"""Mesh-level check of the baked actions in a <robot>_rl.blend: which parts go under the ground, and by how much.

    blender -b multi/bake/<robot>_rl.blend --python multi/bake/check_bake.py -- <out json> [--step 4]

Every `step`-th frame of each A_RL_* action: lowest vertex of every mesh object (evaluated, world). Reports the parts
whose lowest vertex is more than 1 mm under z = 0, with the depth and the frames, and the lowest point at frame 1.
Also lists image files that are missing and meshes that are hidden from render. Nothing is saved.
"""
import bpy, sys, os, json
import numpy as np

ARGS = sys.argv[sys.argv.index('--') + 1:]
OUT = ARGS[0]; STEP = int(ARGS[ARGS.index('--step') + 1]) if '--step' in ARGS else 4
SCN = bpy.context.scene
ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
MESH = [o for o in SCN.objects if o.type == 'MESH']
res = dict(blend=bpy.data.filepath, meshes=len(MESH), hidden_from_render=[o.name for o in MESH if o.hide_render],
           empty_meshes=[o.name for o in MESH if len(o.data.vertices) == 0],
           images_missing=[im.filepath for im in bpy.data.images if im.source == 'FILE' and not im.packed_file and not os.path.exists(bpy.path.abspath(im.filepath))],
           actions={})
for act in sorted((a for a in bpy.data.actions if a.name.startswith('A_RL_')), key=lambda a: a.name):
    ARM.animation_data.action = act
    try:
        ARM.animation_data.action_slot = act.slots[0]
    except Exception as e:
        print('slot', e)
    n = int(act.frame_range[1])
    under = {}
    lowest = []
    for f in range(1, n + 1, STEP):
        SCN.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        lo_f = 1e9
        for o in MESH:
            oe = o.evaluated_get(dg); me = oe.data
            nv = len(me.vertices)
            if not nv:
                continue
            co = np.empty(nv * 3, dtype=np.float32); me.vertices.foreach_get('co', co)
            M = np.array(oe.matrix_world, dtype=np.float64)
            z = co.reshape(-1, 3) @ M[2, :3] + M[2, 3]
            zm = float(z.min()); lo_f = min(lo_f, zm)
            if zm < -0.001:
                u = under.setdefault(o.name, dict(deepest_mm=0.0, frames=0, first_frame=f, deepest_frame=f))
                u['frames'] += 1
                if -zm * 1000 > u['deepest_mm']:
                    u['deepest_mm'] = round(-zm * 1000, 1); u['deepest_frame'] = f
        lowest.append(lo_f)
    res['actions'][act.name] = dict(frames=n, sampled=len(lowest), lowest_point_mm=round(min(lowest) * 1000, 1),
                                    lowest_point_frame1_mm=round(lowest[0] * 1000, 1),
                                    parts_under_ground=dict(sorted(under.items(), key=lambda kv: -kv[1]['deepest_mm'])))
    print('CHECK', act.name, 'lowest', res['actions'][act.name]['lowest_point_mm'], 'mm; parts under ground:', {k: v['deepest_mm'] for k, v in list(res['actions'][act.name]['parts_under_ground'].items())[:8]}, flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
