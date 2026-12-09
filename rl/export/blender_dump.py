"""General Blender-side dump for export_robot.py. Run on a COPY of the robot's .blend, never in the robot's own folder:

    blender -b export/src/<robot>/<robot>.blend --python export/blender_dump.py -- export/robots/<robot>.json out_dump.json

Reads the robot description (robots/<robot>.json), imports the robot's rig module (pure maths: REST, PARENT, JOINT,
LIMITS, _fk) from the copied source folder, and writes one JSON with everything the exporter needs. Nothing here is
robot-specific and nothing is written except the output file.

  rig      rest frame (world), parent and joint (axis, state key, kind) of every bone; the LIMITS table; SIGNED
  pieces   per (mesh object, material slot, bone): signed volume with first and second moments, surface area with
           first and second moments (world, rest pose), so any of the builds' mass rules can be applied afterwards
  objects  per mesh object: closed or not, total volume and area, material names (slots and stored originals)
  aabb     per bone: bounding box of the vertices it carries; under the foot bodies also the outline of the lowest
           vertices (the sole)
  arm_rest largest distance between the armature's rest bones in the .blend and the rig module's REST (a stale .blend
           shows up here)
  fk       world frames of the simulated bones from the rig module's own _fk for the description's test poses
           (joints driven directly, no foot solver)
  frames   world frames of the same bones read off the armature at frames of an action in the .blend
"""
import bpy, sys, os, json, importlib
import numpy as np
from mathutils import Matrix

args = sys.argv[sys.argv.index('--') + 1:]
DESC_PATH, OUT = os.path.abspath(args[0]), os.path.abspath(args[1])
desc = json.load(open(DESC_PATH))
SRC = os.path.abspath(os.path.join(os.path.dirname(DESC_PATH), '..', desc['src']))
sys.path[:0] = [SRC, os.path.join(SRC, 'fidelity')]
os.chdir(SRC)
R = importlib.import_module(desc['rig_module'])
if desc.get('rig_init'):                      # a rig whose build finishes its rest tables after import
    getattr(R, desc['rig_init'])()
arm = bpy.data.objects[desc.get('armature', 'Armature')]
AW = arm.matrix_world.copy()
A = np.array(AW)
ml = lambda M: [[float(M[i][j]) for j in range(4)] for i in range(4)]

sides = desc['sides']
chain = [b + '.' + S for S in sides for b in desc['leg_chain']]
hull = desc['hull_bone']
sim = [hull] + chain
foot_bodies = [desc['foot']['body'] + '.' + S for S in sides]


def under(b, roots):
    while b is not None:
        if b in roots:
            return True
        b = R.PARENT.get(b)
    return False


# ------------------------------------------------------------------------------------------------ rig tables
rig = dict(bones={n: dict(parent=R.PARENT[n], rest=ml(AW @ R.REST[n]),
                          joint=list(R.JOINT[n]) if R.JOINT[n] else None) for n in R.ORDER},
           limits={k: list(v) for k, v in R.LIMITS.items()}, signed=list(getattr(R, 'SIGNED', ())), arm_world=ml(AW))
dev = {}
for b in arm.data.bones:
    if b.name in R.REST:
        dev[b.name] = (b.matrix_local.translation - R.REST[b.name].translation).length
missing = [n for n in sim if n not in arm.data.bones]
arm_rest = dict(max_mm=1000 * max(dev.values()), worst=max(dev, key=dev.get), sim_max_mm=1000 * max(dev[n] for n in sim if n in dev),
                bones_in_blend=len(arm.data.bones), bones_in_rig=len(R.ORDER), sim_missing=missing,
                not_in_rig=[b.name for b in arm.data.bones if b.name not in R.REST][:20])

# ------------------------------------------------------------------------------------------------ meshes
bone_ix = {}
pieces, objects = [], {}
vacc = {}                                     # bone -> list of vertex arrays (world)
for ob in bpy.data.objects:
    if ob.type != 'MESH' or ob.parent != arm:
        continue
    me = ob.data
    nv = len(me.vertices)
    if nv == 0:
        continue
    M = np.array(ob.matrix_world)
    co = np.empty(nv * 3); me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    gn = [g.name for g in ob.vertex_groups]
    vb = np.full(nv, -1, dtype=np.int64)
    for v in me.vertices:
        best, bw = -1, 0.0
        for g in v.groups:
            if g.weight > bw:
                best, bw = g.group, g.weight
        if best >= 0:
            vb[v.index] = bone_ix.setdefault(gn[best], len(bone_ix))
    if (vb < 0).any():
        fb = ob.parent_bone or hull
        vb[vb < 0] = bone_ix.setdefault(fb, len(bone_ix))
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, dtype=np.int32); me.loop_triangles.foreach_get('vertices', tri); tri = tri.reshape(-1, 3)
    mi = np.empty(nt, dtype=np.int32); me.loop_triangles.foreach_get('material_index', mi)
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    v6 = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
    s = a + b + c
    P = np.einsum('ni,nj->nij', a, a) + np.einsum('ni,nj->nij', b, b) + np.einsum('ni,nj->nij', c, c) + np.einsum('ni,nj->nij', s, s)
    ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # dominant bone of a triangle: the bone of two of its corners if they agree, else the first corner's
    tb = vb[tri]
    fbone = np.where(tb[:, 1] == tb[:, 2], tb[:, 1], tb[:, 0])
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    slots = [sl.material.name if sl.material else '' for sl in ob.material_slots]
    props = {k: list(ob[k]) for k in ob.keys() if k not in ('_RNA_UI',) and hasattr(ob[k], '__len__') and not isinstance(ob[k], str)
             and len(ob[k]) and all(isinstance(x, str) for x in ob[k])}
    objects[ob.name] = dict(closed=bool((cnt == 2).all()), vol=float(v6.sum()), area=float(ar.sum()), slots=slots, props=props,
                            tris=int(nt), parent_bone=ob.parent_bone or '')
    key = mi.astype(np.int64) * 100000 + fbone
    for k in np.unique(key):
        sel = key == k
        vv, aa = v6[sel], ar[sel]
        pieces.append(dict(ob=ob.name, mi=int(k // 100000), bone=int(k % 100000),
                           V=float(vv.sum()), mV=(s[sel] / 4.0 * vv[:, None]).sum(0).tolist(), SV=(P[sel] / 20.0 * vv[:, None, None]).sum(0).tolist(),
                           A=float(aa.sum()), mA=(s[sel] / 3.0 * aa[:, None]).sum(0).tolist(), SA=(P[sel] / 12.0 * aa[:, None, None]).sum(0).tolist()))
    for bi in np.unique(vb):
        vacc.setdefault(int(bi), []).append(co[vb == bi])
names = [None] * len(bone_ix)
for n, i in bone_ix.items():
    names[i] = n
for p in pieces:
    p['bone'] = names[p['bone']]


def hull2d(pts):
    pts = sorted(set((round(float(x), 3), round(float(y), 3)) for x, y in pts))
    if len(pts) < 3:
        return pts
    def half(ps):
        h = []
        for q in ps:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(pts), half(pts[::-1])
    return lo[:-1] + up[:-1]


aabb = {}
tol = float(desc['foot'].get('sole_tol', 0.03))
for bi, arrs in vacc.items():
    n = names[bi]
    v = np.concatenate(arrs)
    d = dict(lo=v.min(0).tolist(), hi=v.max(0).tolist(), n=int(len(v)))
    if n in R.PARENT and under(n, foot_bodies):
        low = v[v[:, 2] < v[:, 2].min() + tol]
        d['low'] = hull2d(low[:, :2]); d['low_z'] = float(v[:, 2].min())
    aabb[n] = d

# ------------------------------------------------------------------------------------------------ rig FK (direct drive)
from math import radians


def rig_fk(pose):
    st = R.base_state()
    for k, vdeg in pose.items():
        st[k] = radians(vdeg)
    for b, (drv, ratio) in desc.get('coupled', {}).items():          # a linkage: this joint follows another
        for S in sides:
            st[b + '.' + S] = ratio * st.get(drv + '.' + S, 0.0)
    W = {'root': Matrix.Identity(4)}
    W[hull] = R.REST[hull].copy()
    par = R.PARENT[hull]
    while par and par != 'root':                         # a hull bone below other fixed bones: they stay at rest
        W[par] = R.REST[par].copy(); par = R.PARENT[par]
    path = set()
    for n in chain:                                      # every bone between the hull and a simulated bone (slides included)
        b = n
        while b is not None and b != hull:
            path.add(b); b = R.PARENT[b]
    need = [n for n in R.ORDER if n in path]
    try:
        R._fk(st, W, need)
    except TypeError:
        R._fk(st, W)
    return {n: ml(AW @ W[n]) for n in sim}




def rig_solve_direct(pose, hull_pose):
    """The rig's whole solve() with the foot solver switched off: the hook a bake needs (joint values and hull pose in,
    every bone out). hull_pose: px, py, pz in metres, yaw, pitch, roll in degrees, as the rig's state has them."""
    st = R.base_state()
    for n in chain:
        st[R.JOINT[n][1]] = 0.0
    for k, vdeg in pose.items():
        st[k] = radians(vdeg)
    for b, (drv, ratio) in desc.get('coupled', {}).items():
        for S in sides:
            st[b + '.' + S] = ratio * st.get(drv + '.' + S, 0.0)
    for k, v in hull_pose.items():
        st[k] = v if k in ('px', 'py', 'pz') else radians(v)
    ik = R._leg_ik
    R._leg_ik = lambda *a, **k: None
    try:
        W = R.solve(st)
        return dict(W={n: ml(AW @ W[n]) for n in sim}, error=None)
    except Exception as e:
        return dict(W=None, error=repr(e))
    finally:
        R._leg_ik = ik


HULL_TEST = dict(px=0.30, py=-0.20, pz=-0.10, yaw=20.0, pitch=5.0, roll=-4.0)
fk = []
for p in desc.get('fk_poses', []):
    hp = HULL_TEST if p['name'] != 'rest' else {}
    fk.append(dict(name=p['name'], pose=p['joints'], W=rig_fk(p['joints']), hull_pose=hp, solve_direct=rig_solve_direct(p['joints'], hp)))

# ------------------------------------------------------------------------------------------------ frames of an action in the .blend
frames = []
an = desc.get('action')
if an and an in bpy.data.actions and not missing:
    act = bpy.data.actions[an]
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    try:
        arm.animation_data.action_slot = act.slots[0]
    except Exception:
        pass
    extra = [n for n in desc.get('slide_bones', []) for n in [n + '.' + S for S in sides]]
    for f in desc.get('action_frames', []):
        bpy.context.scene.frame_set(int(f))
        bpy.context.view_layer.update()
        W = {}
        for n in sim + extra:
            pb = arm.pose.bones[n]
            D = pb.matrix @ arm.data.bones[n].matrix_local.inverted()
            W[n] = ml(AW @ D @ R.REST[n])
        frames.append(dict(action=an, frame=int(f), W=W))

json.dump(dict(robot=desc['name'], blend=bpy.data.filepath, blender=bpy.app.version_string, rig=rig, arm_rest=arm_rest, objects=objects,
               pieces=pieces, aabb=aabb, fk=fk, frames=frames, actions=sorted(a.name for a in bpy.data.actions)), open(OUT, 'w'))
print('DUMP %s: %d objects, %d pieces, %d bones with mesh; armature rest vs rig: %.2f mm (%s), simulated bones %.2f mm; missing %s' % (
    desc['name'], len(objects), len(pieces), len(aabb), arm_rest['max_mm'], arm_rest['worst'], arm_rest['sim_max_mm'], missing))
