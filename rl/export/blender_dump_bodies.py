"""Run inside Blender on a COPY of the robot's .blend:
    blender -b robot.blend --python blender_dump_bodies.py -- out.json
Writes, per bone, the mass, centre of mass and inertia tensor (about the centre of mass, world axes, rest pose) of the
parts rigidly riding on it, from mesh volume x material density (same table as rc_anim.DENSITY), plus the bone tree.
Skinned parts (hoses, whips) are assigned per vertex-group weight of each triangle's dominant bone."""
import bpy, sys, json
import numpy as np

out = sys.argv[sys.argv.index('--') + 1]
DENSITY = {'M_Ivory': 7850 * 0.16, 'M_Frame': 7850 * 0.30, 'M_Dark': 7850 * 0.30, 'M_Black': 7850 * 0.25, 'M_Chrome': 7850 * 0.90,
           'M_Brass': 8500 * 0.80, 'M_Rubber': 1200 * 0.60, 'M_Glass': 2500, 'M_Eye': 2500}
DEFAULT = 7850 * 0.3
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
acc = {}          # bone -> [m, m*c (3), second moment about origin (3x3)]


def add(bone, rho, a, b, c):
    # signed tetra (origin, a, b, c): volume, first and second moments
    v = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
    s = a + b + c
    cen = s / 4.0
    # integral of x x^T over tetra with one vertex at the origin
    P = (np.einsum('ni,nj->nij', a, a) + np.einsum('ni,nj->nij', b, b) + np.einsum('ni,nj->nij', c, c) + np.einsum('ni,nj->nij', s, s)) / 20.0
    V = v.sum()
    if abs(V) < 1e-12:
        return
    sg = 1.0 if V > 0 else -1.0
    d = acc.setdefault(bone, [0.0, np.zeros(3), np.zeros((3, 3))])
    d[0] += sg * rho * V
    d[1] += sg * rho * (cen * v[:, None]).sum(0)
    d[2] += sg * rho * (P * v[:, None, None]).sum(0)


for ob in bpy.data.objects:
    if ob.type != 'MESH' or ob.parent != arm:
        continue
    me = ob.data
    if not ob.vertex_groups:
        continue
    M = np.array(ob.matrix_world)
    co = np.array([v.co[:] for v in me.vertices])
    co = co @ M[:3, :3].T + M[:3, 3]
    gn = [g.name for g in ob.vertex_groups]
    vb = []
    for v in me.vertices:
        gs = sorted(v.groups, key=lambda g: -g.weight)
        vb.append(gn[gs[0].group] if gs else None)
    tris = {}
    for p in me.polygons:
        vs = list(p.vertices)
        for k in range(1, len(vs) - 1):
            tris.setdefault(p.material_index, []).append((vs[0], vs[k], vs[k + 1]))
    single = len(set(vb)) == 1
    for mi, ts in tris.items():
        mname = me.materials[mi].name if mi < len(me.materials) and me.materials[mi] else ''
        rho = DENSITY.get(mname.split('.')[0], DEFAULT)
        ts = np.array(ts)
        if single:
            add(vb[0], rho, co[ts[:, 0]], co[ts[:, 1]], co[ts[:, 2]])
        else:   # skinned: the whole part's signed volume, shared out by the first vertex's bone of each triangle
            V = (np.einsum('ij,ij->i', co[ts[:, 0]], np.cross(co[ts[:, 1]], co[ts[:, 2]])) / 6.0).sum()
            sg = 1.0 if V > 0 else -1.0
            for bn in set(vb[i] for i in ts[:, 0]):
                sel = np.array([vb[i] == bn for i in ts[:, 0]])
                t = ts[sel]
                a, b, c = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]
                v = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
                s = a + b + c
                P = (np.einsum('ni,nj->nij', a, a) + np.einsum('ni,nj->nij', b, b) + np.einsum('ni,nj->nij', c, c) + np.einsum('ni,nj->nij', s, s)) / 20.0
                d = acc.setdefault(bn, [0.0, np.zeros(3), np.zeros((3, 3))])
                d[0] += sg * rho * v.sum(); d[1] += sg * rho * (s / 4.0 * v[:, None]).sum(0); d[2] += sg * rho * (P * v[:, None, None]).sum(0)

bones = {}
for b in arm.data.bones:
    bones[b.name] = dict(parent=b.parent.name if b.parent else None, head=[round(x, 5) for x in (arm.matrix_world @ b.head_local)])
res = {}
for bn, (m, mc, S) in acc.items():
    if m <= 1e-6:
        continue
    c = mc / m
    # inertia about the origin from second moments, then shift to the centre of mass
    I0 = np.trace(S) * np.eye(3) - S
    I = I0 - m * (c.dot(c) * np.eye(3) - np.outer(c, c))
    res[bn] = dict(m=float(m), c=c.tolist(), I=I.tolist())
tot = sum(d['m'] for d in res.values())
com = sum(np.array(d['c']) * d['m'] for d in res.values()) / tot
json.dump(dict(total_kg=tot, com_rest=com.tolist(), bones=bones, mass=res), open(out, 'w'), indent=1)
print('DUMP total %.1f kg, com %s, %d bones with mass' % (tot, np.round(com, 3), len(res)))
