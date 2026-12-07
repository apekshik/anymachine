"""hs_ops: AnyMachine's hard-surface and controlled-density toolkit.

Pure headless bpy/bmesh library (Blender 5.2+). It ships its own bevel profile
presets (`bevel_profiles.json` next to this file) and builds its own Geometry
Nodes boolean group (`AM_Boolean`) in script, so it needs no add-ons and no
external .blend files. Designed to make mixed-scale hard-surface assemblies
cleanly dentable and deformation-ready without triggering uniform subdivision
blowups.

Core workflow:
    mark_structural_seams(bm) -> dice_bmesh(bm) / dice_local(bm) -> deform_*()
    -> SOLIDIFY (with rim tagging) -> add_weight_bevel(ob) -> add_weighted_normal(ob)
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Callable, Optional, Sequence, Union

import bmesh
import bpy
from mathutils import Matrix, Vector, noise as mnoise


BEVEL_WEIGHT_ATTR = "bevel_weight_edge"
SEAM_TAG_LAYER = "hs_seam"

BEVEL_PROFILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bevel_profiles.json")
BOOLEAN_NODEGROUP_NAME = "AM_Boolean"
_BOOLEAN_NODEGROUP_VERSION = 1
BOOLEAN_OPERATIONS = ("DIFFERENCE", "UNION", "INTERSECT")
BOOLEAN_SOLVERS = ("EXACT", "FLOAT", "MANIFOLD")


class BudgetExceededError(RuntimeError):
    """Raised when a dicing/subdivision operation exceeds PolyBudget limits."""


class PolyBudget:
    """Tracks per-part and scene-wide triangle counts against a hard ceiling."""

    def __init__(self, max_total_tris: int = 320_000):
        self.max_total_tris = int(max_total_tris)
        self.used_tris = 0
        self.per_part_log: dict[str, dict] = {}

    def remaining(self) -> int:
        return max(0, self.max_total_tris - self.used_tris)

    def reserve(self, name: str, est_tris: int, strict: bool = False) -> int:
        """Check whether `est_tris` fits within the remaining budget."""
        rem = self.remaining()
        if est_tris > rem:
            if strict:
                raise BudgetExceededError(
                    f"PolyBudget exceeded for '{name}': requested ~{est_tris} tris, "
                    f"only {rem} remaining of {self.max_total_tris}"
                )
            return rem
        return est_tris

    def record(self, name: str, actual_tris: int, meta: Optional[dict] = None) -> None:
        prev = self.per_part_log.get(name, {}).get("tris", 0)
        self.used_tris += max(0, int(actual_tris) - prev)
        entry = {"tris": int(actual_tris)}
        if meta:
            entry.update(meta)
        self.per_part_log[name] = entry

    def summary(self) -> dict:
        return {
            "max_total_tris": self.max_total_tris,
            "used_tris": self.used_tris,
            "remaining_tris": self.remaining(),
            "parts_tracked": len(self.per_part_log),
        }


def fast_boolean_solver() -> str:
    """Name of the Boolean modifier's fast solver for this Blender ('FLOAT' from 5.0, 'FAST' before)."""
    if bpy.app.version < (5, 0, 0):
        return "FAST"
    return "FLOAT"


def get_bevel_weight_layer(bm: bmesh.types.BMesh):
    """Return (creating if needed) the Blender 4+/5.2 edge bevel weight float layer."""
    layer = bm.edges.layers.float.get(BEVEL_WEIGHT_ATTR)
    if layer is None:
        layer = bm.edges.layers.float.new(BEVEL_WEIGHT_ATTR)
    return layer


def get_seam_tag_layer(bm: bmesh.types.BMesh):
    """Return (creating if needed) an int edge layer marking pre-deformation structural seams."""
    layer = bm.edges.layers.int.get(SEAM_TAG_LAYER)
    if layer is None:
        layer = bm.edges.layers.int.new(SEAM_TAG_LAYER)
    return layer


def _ensure_frame(normal: Vector) -> Matrix:
    """Build an orthonormal 3x3 frame whose local +Z is `normal`."""
    n = Vector(normal).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = ref.cross(n).normalized()
    v = n.cross(u).normalized()
    return Matrix((u, v, n)).transposed()


def estimate_dice_tris(bounds_size: Sequence[float], cell: float, axes: str = "XYZ") -> int:
    """Conservative triangle estimate for dicing a box of `bounds_size` at spacing `cell`."""
    c = max(1e-4, float(cell))
    sx, sy, sz = (max(0.0, float(v)) for v in bounds_size)
    nx = max(1, int(sx / c)) if "X" in axes else 1
    ny = max(1, int(sy / c)) if "Y" in axes else 1
    nz = max(1, int(sz / c)) if "Z" in axes else 1
    # Surface grid quads on 6 faces (or 2 main faces when thin along one axis)
    quads = 2 * (nx * ny + ny * nz + nx * nz)
    return int(quads * 2)


def mark_structural_seams(
    bm: bmesh.types.BMesh,
    angle_deg: float = 35.0,
    bevel_weight: float = 1.0,
    min_edge_len: float = 0.002,
    mark_sharp: bool = True,
    clear_existing: bool = False,
) -> int:
    """Mark structural boundaries and sharp corners BEFORE dicing or denting.

    Writes `bevel_weight_edge` and `hs_seam` layers so subsequent dicing and
    deformation never confuse dent curvature with structural plate seams.
    """
    bm.normal_update()
    bw_layer = get_bevel_weight_layer(bm)
    seam_layer = get_seam_tag_layer(bm)
    angle_rad = math.radians(angle_deg)
    marked = 0
    for e in bm.edges:
        is_struct = False
        if len(e.link_faces) == 1:
            is_struct = e.calc_length() >= min_edge_len
        elif len(e.link_faces) == 2:
            if e.calc_length() >= min_edge_len and e.calc_face_angle(0.0) >= angle_rad:
                is_struct = True
        if is_struct:
            e[bw_layer] = float(bevel_weight)
            e[seam_layer] = 1
            if mark_sharp:
                e.smooth = False
            marked += 1
        elif clear_existing:
            e[bw_layer] = 0.0
            e[seam_layer] = 0
            if mark_sharp:
                e.smooth = True
    return marked


def _axis_vecs(local_frame: Optional[Matrix]) -> list[tuple[str, Vector]]:
    if local_frame is None:
        return [("X", Vector((1, 0, 0))), ("Y", Vector((0, 1, 0))), ("Z", Vector((0, 0, 1)))]
    m = local_frame.to_3x3()
    return [("X", m.col[0].normalized()), ("Y", m.col[1].normalized()), ("Z", m.col[2].normalized())]


def _slice_axis_planes(
    bm: bmesh.types.BMesh,
    target_faces: set[bmesh.types.BMFace],
    axis_vec: Vector,
    positions: list[float],
    bw_layer,
    seam_layer,
    min_face_edge: float = 0.0,
    max_total_faces: int = 0,
) -> set[bmesh.types.BMFace]:
    """Slice `target_faces` along parallel planes `p . axis_vec == pos`, keeping attributes clean.

    Skips faces whose max edge is already <= `min_face_edge` (idempotent across overlapping calls).
    """
    if not positions or not target_faces:
        return target_faces

    all_faces = set(target_faces)
    min_area = (min_face_edge ** 2) * 0.25 if min_face_edge > 0 else 0.0
    for pos in positions:
        if max_total_faces > 0 and len(bm.faces) >= max_total_faces:
            break
        # Restrict bisect to faces whose projection interval straddles `pos` and exceed min_face_edge
        straddle_faces = []
        for f in list(all_faces):
            if not f.is_valid:
                all_faces.discard(f)
                continue
            if min_face_edge > 0:
                if f.calc_area() < min_area or max(e.calc_length() for e in f.edges) <= min_face_edge:
                    continue
            dots = [v.co.dot(axis_vec) for v in f.verts]
            if min(dots) < pos - 1e-5 and max(dots) > pos + 1e-5:
                straddle_faces.append(f)
        if not straddle_faces:
            continue

        verts = set()
        edges = set()
        for f in straddle_faces:
            verts.update(f.verts)
            edges.update(f.edges)
        geom = list(straddle_faces) + list(edges) + list(verts)
        plane_co = axis_vec * pos

        ret = bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-5,
            plane_co=plane_co,
            plane_no=axis_vec,
            clear_outer=False,
            clear_inner=False,
        )
        # Newly created interior cut edges must stay smooth and weight-free
        for g in ret.get("geom_cut", ()):
            if isinstance(g, bmesh.types.BMEdge) and g.is_valid:
                g[bw_layer] = 0.0
                g[seam_layer] = 0
                g.smooth = True
                for lf in g.link_faces:
                    if lf.is_valid:
                        all_faces.add(lf)
        # Collect any newly split faces linked to cut verts
        for g in ret.get("geom_cut", ()):
            if isinstance(g, bmesh.types.BMVert) and g.is_valid:
                for lf in g.link_faces:
                    if lf.is_valid:
                        all_faces.add(lf)

    return {f for f in all_faces if f.is_valid}


def dice_bmesh(
    bm: bmesh.types.BMesh,
    cell: float = 0.015,
    axes: str = "XYZ",
    boxelize: bool = True,
    local_frame: Optional[Matrix] = None,
    face_filter: Optional[Callable[[bmesh.types.BMFace], bool]] = None,
    max_cuts_per_axis: int = 64,
    max_result_tris: int = 30_000,
    budget: Optional[PolyBudget] = None,
    part_name: str = "mesh",
    strict_budget: bool = False,
    triangulate_ngons: bool = False,
) -> dict:
    """Grid dicing: slice evenly spaced planes along each axis through target faces.

    With `boxelize=True` the spacing is matched across the active axes so the
    resulting grid cells stay close to square. Only faces passing `face_filter`
    (and larger than `cell`) are sliced; small
    existing bevels/fasteners are untouched, and interior cut edges get zero
    bevel weight. Enforces `max_result_tris` and optional `PolyBudget`.
    """
    if cell <= 0 or not bm.faces:
        return {"cuts": {}, "cell_used": cell, "tris_before": 0, "tris_after": 0}

    bw_layer = get_bevel_weight_layer(bm)
    seam_layer = get_seam_tag_layer(bm)
    tris_before = sum(max(1, len(f.verts) - 2) for f in bm.faces)

    target_faces = {f for f in bm.faces if f.is_valid and (face_filter is None or face_filter(f))}
    if not target_faces:
        return {"cuts": {}, "cell_used": cell, "tris_before": tris_before, "tris_after": tris_before}

    total_area = sum(f.calc_area() for f in target_faces)
    max_allowed_tris = int(max_result_tris)
    if budget is not None:
        rem = budget.remaining()
        if strict_budget and rem < tris_before + 16:
            raise BudgetExceededError(f"PolyBudget exhausted before dicing '{part_name}'")
        max_allowed_tris = min(max_allowed_tris, tris_before + rem)

    # Estimate resulting tris for `cell` on target faces
    eff_cell = float(cell)
    new_budget_tris = max(64, max_allowed_tris - tris_before)
    est_new_tris = int(2.2 * total_area / max(1e-8, eff_cell * eff_cell))
    if est_new_tris > new_budget_tris:
        if strict_budget:
            raise BudgetExceededError(
                f"Dicing '{part_name}' at cell={cell:.4f}m estimates ~{tris_before + est_new_tris} "
                f"tris (> limit {max_allowed_tris})"
            )
        eff_cell = max(eff_cell, math.sqrt(2.3 * total_area / max(16, new_budget_tris)))

    axis_list = [(name, vec) for name, vec in _axis_vecs(local_frame) if name in axes]
    # Compute projection intervals per axis over target vertices
    target_verts = {v for f in target_faces for v in f.verts}
    spans = {}
    for name, vec in axis_list:
        dots = [v.co.dot(vec) for v in target_verts]
        lo, hi = min(dots), max(dots)
        spans[name] = (lo, hi, hi - lo)

    # Boxelize: match cut spacing across active axes using uniform `eff_cell`
    cut_counts = {}
    for name, (_, _, span) in spans.items():
        if span <= eff_cell * 1.15:
            cut_counts[name] = 0
        else:
            cut_counts[name] = min(max_cuts_per_axis, max(1, int(round(span / eff_cell)) - 1))

    if boxelize and sum(cut_counts.values()) > 0:
        # Refine eff_cell slightly to keep aspect near 1:1 on the dominant axes
        active_spans = [(name, spans[name][2]) for name, n in cut_counts.items() if n > 0]
        if active_spans:
            dom_name, dom_span = max(active_spans, key=lambda x: x[1])
            dom_step = dom_span / (cut_counts[dom_name] + 1)
            for name, span in active_spans:
                cut_counts[name] = min(max_cuts_per_axis, max(1, int(round(span / dom_step)) - 1))

    # Secondary safety check on total planar cuts (idempotent: skip faces already <= 1.35 * eff_cell)
    cuts_info = {}
    min_edge_cut = eff_cell * 1.35
    for name, vec in axis_list:
        n_cuts = cut_counts.get(name, 0)
        if n_cuts <= 0:
            cuts_info[name] = 0
            continue
        lo, hi, span = spans[name]
        positions = [lo + span * (i + 1) / (n_cuts + 1) for i in range(n_cuts)]
        target_faces = _slice_axis_planes(
            bm,
            target_faces,
            vec,
            positions,
            bw_layer,
            seam_layer,
            min_face_edge=min_edge_cut,
            max_total_faces=max_allowed_tris,
        )
        cuts_info[name] = n_cuts

    if triangulate_ngons:
        ngons = [f for f in bm.faces if f.is_valid and len(f.verts) > 4]
        if ngons:
            bmesh.ops.triangulate(bm, faces=ngons)

    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=[e for e in bm.edges if e.is_valid])
    bm.normal_update()
    tris_after = sum(max(1, len(f.verts) - 2) for f in bm.faces if f.is_valid)
    if budget is not None:
        budget.record(part_name, tris_after, {"cell_used": round(eff_cell, 5), "cuts": cuts_info})
    return {"cuts": cuts_info, "cell_used": eff_cell, "tris_before": tris_before, "tris_after": tris_after}


def _face_near_sphere(f: bmesh.types.BMFace, center: Vector, radius: float) -> bool:
    """True if face AABB overlaps sphere `(center, radius)` (catches huge spanning plates)."""
    cos = [v.co for v in f.verts]
    cx = min(max(center.x, min(c.x for c in cos)), max(c.x for c in cos))
    cy = min(max(center.y, min(c.y for c in cos)), max(c.y for c in cos))
    cz = min(max(center.z, min(c.z for c in cos)), max(c.z for c in cos))
    return (Vector((cx, cy, cz)) - center).length <= radius


def dice_local(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    radius: float,
    cell: float = 0.008,
    normal: Optional[Sequence[float]] = None,
    max_result_tris: int = 800,
    strict_budget: bool = False,
) -> dict:
    """Dice a fine tangent-plane quad grid strictly on faces overlapping `(center, radius * 1.25)`.

    Idempotent across overlapping dents: skips already-dense faces and only runs
    patch-isolation box cuts when huge spanning faces (> 1.2 * r_test) overlap.
    """
    c = Vector(center)
    r_test = float(radius) * 1.25
    local_faces = [f for f in bm.faces if f.is_valid and _face_near_sphere(f, c, r_test)]
    if not local_faces:
        return {"cuts": {}, "cell_used": cell, "local_faces": 0}

    if normal is not None and Vector(normal).length > 1e-6:
        n = Vector(normal).normalized()
    else:
        n = sum((f.normal for f in local_faces), Vector())
        n = n.normalized() if n.length > 1e-6 else Vector((0.0, 0.0, 1.0))

    # Include faces facing roughly the same side when normal is supplied
    if normal is not None:
        aligned = [f for f in local_faces if f.normal.dot(n) > 0.1]
        if aligned:
            local_faces = aligned

    # Clamp extent around `c` by splitting a tight box ring ONLY when huge spanning faces overlap
    frame = _ensure_frame(n)
    bw_layer = get_bevel_weight_layer(bm)
    seam_layer = get_seam_tag_layer(bm)

    u_vec = frame.col[0].normalized()
    v_vec = frame.col[1].normalized()
    has_huge = any(max(e.calc_length() for e in f.edges) > r_test * 1.2 for f in local_faces)
    if has_huge:
        target_set = set(local_faces)
        for vec in (u_vec, v_vec):
            p_c = c.dot(vec)
            target_set = _slice_axis_planes(
                bm,
                target_set,
                vec,
                [p_c - r_test, p_c + r_test],
                bw_layer,
                seam_layer,
                min_face_edge=r_test * 1.15,
            )

    # Filter strictly to patch faces inside the tangent box that still exceed 1.45 * cell
    min_patch_edge = cell * 1.45

    def _in_patch(f: bmesh.types.BMFace) -> bool:
        if not f.is_valid:
            return False
        if max(e.calc_length() for e in f.edges) <= min_patch_edge:
            return False
        fc = f.calc_center_median() - c
        if abs(fc.dot(u_vec)) > r_test * 1.02 or abs(fc.dot(v_vec)) > r_test * 1.02:
            return False
        if abs(fc.dot(n)) > max(r_test * 1.5, 0.08):
            return False
        return f.normal.dot(n) > 0.1 if normal is not None else True

    tris_now = sum(max(1, len(f.verts) - 2) for f in bm.faces if f.is_valid)
    res = dice_bmesh(
        bm,
        cell=cell,
        axes="XY",
        boxelize=True,
        local_frame=frame,
        face_filter=_in_patch,
        max_cuts_per_axis=32,
        max_result_tris=tris_now + int(max_result_tris),
        strict_budget=strict_budget,
        triangulate_ngons=False,
    )
    # Triangulate only boundary n-gons left outside the isolated patch
    ngons = [f for f in bm.faces if f.is_valid and len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bm.normal_update()
    res["local_faces"] = len(local_faces)
    return res


def clean_mesh(
    bm: bmesh.types.BMesh,
    merge_dist: float = 1e-4,
    degenerate_dist: float = 1e-5,
    dissolve_angle_deg: float = 0.0,
) -> None:
    """Clean doubles, degenerate edges/faces, and optionally coplanar facets."""
    if merge_dist > 0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
    if degenerate_dist > 0:
        bmesh.ops.dissolve_degenerate(bm, dist=degenerate_dist, edges=bm.edges)
    if dissolve_angle_deg > 0:
        bmesh.ops.dissolve_limit(
            bm,
            angle_limit=math.radians(dissolve_angle_deg),
            verts=bm.verts,
            edges=bm.edges,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()


def _local_edge_stats(bm: bmesh.types.BMesh, center: Vector, radius: float) -> tuple[float, int]:
    """Return (median_edge_len_near_sphere, vert_count_in_sphere)."""
    r2 = radius * radius
    verts_in = 0
    edge_lens = []
    seen_edges = set()
    for v in bm.verts:
        if (v.co - center).length_squared <= r2:
            verts_in += 1
    for f in bm.faces:
        if f.is_valid and _face_near_sphere(f, center, radius):
            for e in f.edges:
                if e not in seen_edges:
                    seen_edges.add(e)
                    edge_lens.append(e.calc_length())
    if not edge_lens:
        return 0.0, verts_in
    edge_lens.sort()
    return edge_lens[len(edge_lens) // 2], verts_in


def deform_oilcan(
    bm: bmesh.types.BMesh,
    amp: float = 0.003,
    scale: float = 4.0,
    seed: int = 0,
    wobble: float = 0.3,
    mask: Optional[Callable[[Vector], float]] = None,
) -> None:
    """Apply smooth low-frequency sheet-metal bowing along vertex normals."""
    if amp <= 0:
        return
    rng = random.Random(seed)
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    bm.normal_update()
    for v in bm.verts:
        w = mask(v.co) if mask else 1.0
        if w <= 0:
            continue
        q = v.co * scale + off
        v.co += (v.normal * amp * mnoise.noise(q) + mnoise.noise_vector(q * 1.7) * amp * wobble) * w
    bm.normal_update()


def deform_dent(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    normal: Sequence[float],
    radius: float,
    depth: float,
    ellipticity: float = 1.0,
    angle_rad: float = 0.0,
    rim_lift: float = 0.12,
    auto_dice: bool = True,
    min_segs_per_radius: int = 4,
    normal_thresh: float = 0.35,
    max_depth_offset: Optional[float] = None,
    max_dent_tris: int = 600,
) -> None:
    """Create a smooth elliptical sheet-metal dent with optional raised rim and idempotent auto-dicing."""
    c = Vector(center)
    n = Vector(normal).normalized()
    if auto_dice and radius > 0:
        med_e, v_in = _local_edge_stats(bm, c, radius)
        target_cell = max(0.008, radius / max(3, min_segs_per_radius))
        if med_e > target_cell * 1.4 or v_in < 12:
            dice_local(bm, c, radius, cell=target_cell, normal=n, max_result_tris=max_dent_tris)

    bm.normal_update()
    ex = max(0.25, float(ellipticity))
    ax_u = _ensure_frame(n).col[0].normalized()
    ax_u = (Matrix.Rotation(angle_rad, 3, n) @ ax_u).normalized()
    slab_tol = max_depth_offset if max_depth_offset is not None else max(0.015, radius * 0.45)

    for v in bm.verts:
        d = v.co - c
        if abs(d.dot(n)) > slab_tol:
            continue
        if normal_thresh > -1.0 and v.normal.dot(n) <= normal_thresh:
            continue
        dp = d - n * d.dot(n)
        a1 = dp.dot(ax_u)
        a2 = (dp - ax_u * a1).length
        dd = math.sqrt((a1 / ex) ** 2 + (a2 * ex) ** 2)
        if dd < radius:
            t = dd / radius
            core = (1.0 - t * t) ** 2
            rim = rim_lift * (t * t) * ((1.0 - t * t) ** 2) * 4.0 if rim_lift else 0.0
            v.co -= n * depth * (core - rim)
    bm.normal_update()


def deform_crease(
    bm: bmesh.types.BMesh,
    p0: Sequence[float],
    p1: Sequence[float],
    width: float,
    depth: float,
    normal: Optional[Sequence[float]] = None,
    auto_dice: bool = True,
) -> None:
    """Create a linear impact fold between `p0` and `p1`, auto-dicing along the corridor."""
    a, b = Vector(p0), Vector(p1)
    ab = b - a
    L2 = ab.length_squared
    if L2 < 1e-10:
        return
    if auto_dice:
        steps = max(2, int(math.ceil(ab.length / max(0.03, width * 1.6))))
        cell = max(0.010, width * 0.45)
        for i in range(steps + 1):
            pt = a.lerp(b, i / steps)
            med_e, v_in = _local_edge_stats(bm, pt, width)
            if med_e > cell * 1.45 or v_in < 10:
                dice_local(bm, pt, width * 1.15, cell=cell, normal=normal, max_result_tris=400)

    bm.normal_update()
    n_ref = Vector(normal).normalized() if normal is not None else None
    for v in bm.verts:
        t = max(0.0, min(1.0, (v.co - a).dot(ab) / L2))
        d = (v.co - (a + ab * t)).length
        if d < width:
            if n_ref is not None and v.normal.dot(n_ref) < 0.25:
                continue
            fall = ((1.0 - d / width) ** 1.5) * math.sin(math.pi * min(1.0, t * 1.15 + 0.05))
            dir_v = n_ref if n_ref is not None else v.normal
            v.co -= dir_v * depth * fall
    bm.normal_update()


def deform_edge_chip(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    normal: Sequence[float],
    radius: float,
    depth: float,
    seed: int = 0,
    auto_dice: bool = True,
) -> None:
    """Push an irregular, silhouette-breaking chip/notch into a panel edge or corner."""
    c = Vector(center)
    n = Vector(normal).normalized()
    if auto_dice and radius > 0:
        dice_local(bm, c, radius, cell=max(0.003, radius / 4.5), normal=n, max_result_tris=2_000)
    rng = random.Random(seed)
    off = Vector((rng.uniform(0, 30), rng.uniform(0, 30), rng.uniform(0, 30)))
    bm.normal_update()
    for v in bm.verts:
        d = (v.co - c).length
        if d < radius:
            t = d / radius
            jit = 0.65 + 0.7 * abs(mnoise.noise(v.co * 40.0 + off))
            v.co -= n * depth * ((1.0 - t) ** 1.3) * jit
    bm.normal_update()


_PROFILE_HANDLES = ("AUTO", "VECTOR", "FREE", "ALIGN")
_preset_cache: Optional[dict] = None


def bevel_profile_presets() -> dict:
    """Return AnyMachine's bundled bevel profile presets, keyed by name (from `bevel_profiles.json`)."""
    global _preset_cache
    if _preset_cache is None:
        with open(BEVEL_PROFILES_PATH, "r", encoding="utf-8") as fh:
            _preset_cache = json.load(fh)["profiles"]
    return _preset_cache


def _resolve_profile(profile: Union[str, dict]) -> dict:
    """Turn a preset name, a JSON file path or a profile dict into a checked profile dict.

    Profile format (ours): {"segments": int, "points": [[x, y] or [x, y, handle], ...],
    "sample_straight_edges": bool, "sample_even_lengths": bool}. A JSON file may hold one
    profile in that form, or {"profiles": {name: profile}} with exactly one entry.
    """
    if isinstance(profile, dict):
        data = profile
    elif profile in bevel_profile_presets():
        data = bevel_profile_presets()[profile]
    elif os.path.isfile(profile):
        with open(profile, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "profiles" in data:
            if len(data["profiles"]) != 1:
                raise ValueError(f"{profile}: holds several profiles; pass one of them as a dict")
            data = next(iter(data["profiles"].values()))
    else:
        known = ", ".join(sorted(bevel_profile_presets()))
        raise ValueError(f"Unknown bevel profile '{profile}' (presets: {known}; or give a JSON path)")

    points = []
    for raw in data.get("points", ()):
        x, y = float(raw[0]), float(raw[1])
        handle = str(raw[2]).upper() if len(raw) > 2 else "AUTO"
        if handle not in _PROFILE_HANDLES:
            raise ValueError(f"Bevel profile point {raw}: handle must be one of {_PROFILE_HANDLES}")
        points.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y)), handle))
    if len(points) < 2:
        raise ValueError("A bevel profile needs at least two points")
    return {
        "points": points,
        "segments": int(data.get("segments", max(1, len(points) - 1))),
        "sample_straight_edges": bool(data.get("sample_straight_edges", False)),
        "sample_even_lengths": bool(data.get("sample_even_lengths", False)),
    }


def load_bevel_profile(
    modifier: bpy.types.BevelModifier,
    profile: Union[str, dict],
    segments: Optional[int] = None,
) -> bool:
    """Switch a Bevel modifier to a custom profile and fill it from `profile`.

    `profile` is a bundled preset name (see `bevel_profile_presets()`), a path to a
    JSON file in our profile format, or a profile dict. `segments` overrides the
    profile's own segment count. Returns True once the profile is set.
    """
    spec = _resolve_profile(profile)
    modifier.profile_type = "CUSTOM"
    curve = modifier.custom_profile
    curve.use_sample_straight_edges = spec["sample_straight_edges"]
    curve.use_sample_even_lengths = spec["sample_even_lengths"]

    # The curve always keeps its two end points; drop any interior ones, then grow it
    # to the wanted count and write every point by index so the order is exact.
    pts = curve.points
    while len(pts) > 2:
        pts.remove(pts[len(pts) - 2])
    wanted = spec["points"]
    for x, y, _ in wanted[1:-1]:
        pts.add(x, y)
    # Blender applies a handle type only to selected points and keeps the end points on
    # AUTO, so select each interior point while its handles are set.
    for pt in pts:
        pt.select = False
    for i, (x, y, handle) in enumerate(wanted):
        pt = pts[i]
        pt.location = (x, y)
        if 0 < i < len(wanted) - 1:
            pt.select = True
            pt.handle_type_1 = handle
            pt.handle_type_2 = handle
            pt.select = False
    curve.update()
    modifier.segments = max(1, int(segments if segments is not None else spec["segments"]))
    return True


def _mod_sort_rank(mod: bpy.types.Modifier) -> int:
    name_u = mod.name.upper()
    if mod.type == "MIRROR" and "POST" not in name_u:
        return 10
    if mod.type == "BOOLEAN" or (mod.type == "NODES" and ("BOOL" in name_u or _is_am_boolean(mod))):
        return 20
    if mod.type == "SOLIDIFY":
        return 30
    if mod.type in ("DISPLACE", "LATTICE", "SIMPLE_DEFORM", "SHRINKWRAP"):
        return 40
    if mod.type == "BEVEL":
        return 50
    if mod.type == "MIRROR" and "POST" in name_u:
        return 55
    if mod.type == "TRIANGULATE":
        return 60
    if mod.type == "WEIGHTED_NORMAL":
        return 70
    if mod.type == "NODES" and "SMOOTH" in name_u:
        return 75
    if mod.type == "ARMATURE":
        return 90
    return 45


def sort_modifiers(ob: bpy.types.Object) -> None:
    """Sort a modifier stack into canonical hard-surface order.

    Mirror -> booleans -> solidify -> deforms -> bevel -> post-mirror -> triangulate
    -> weighted normal -> smoothing nodes -> armature; anything else sits between
    the deforms and the bevel. Ties keep their current order.
    """
    if len(ob.modifiers) <= 1:
        return
    desired = sorted([(i, _mod_sort_rank(m), m.name) for i, m in enumerate(ob.modifiers)], key=lambda x: (x[1], x[0]))
    names_ordered = [x[2] for x in desired]
    with bpy.context.temp_override(object=ob, active_object=ob):
        for target_idx, mod_name in enumerate(names_ordered):
            cur_idx = ob.modifiers.find(mod_name)
            if cur_idx != -1 and cur_idx != target_idx:
                bpy.ops.object.modifier_move_to_index(modifier=mod_name, index=target_idx)


def _has_nonzero_bevel_weights(me: bpy.types.Mesh) -> bool:
    attr = me.attributes.get(BEVEL_WEIGHT_ATTR)
    if attr is None or len(attr.data) == 0:
        return False
    return any(d.value > 1e-5 for d in attr.data)


def tag_solidify_rim_seams(
    ob: bpy.types.Object,
    rim_vgroup: str = "_hs_rim",
    angle_deg: float = 35.0,
    bevel_weight: float = 1.0,
    preserve_existing_seams: bool = True,
) -> int:
    """Mark sharp edges on a solidified rim without touching dented interior quads."""
    vg = ob.vertex_groups.get(rim_vgroup)
    rim_verts = set()
    if vg is not None:
        idx = vg.index
        for v in ob.data.vertices:
            for g in v.groups:
                if g.group == idx and g.weight > 0.25:
                    rim_verts.add(v.index)

    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    bw_layer = get_bevel_weight_layer(bm)
    angle_rad = math.radians(angle_deg)
    tagged = 0
    for e in bm.edges:
        in_rim = (not rim_verts) or (e.verts[0].index in rim_verts and e.verts[1].index in rim_verts)
        if in_rim and len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= angle_rad:
            e[bw_layer] = float(bevel_weight)
            e.smooth = False
            tagged += 1
        elif not preserve_existing_seams:
            e[bw_layer] = 0.0
            e.smooth = True
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return tagged


def add_weight_bevel(
    ob: bpy.types.Object,
    width: float = 0.0022,
    segments: int = 2,
    profile: float = 0.5,
    miter_outer: str = "MITER_ARC",
    harden_normals: bool = False,
    bevel_profile: Optional[Union[str, dict]] = None,
    fallback_angle_deg: Optional[float] = 35.0,
    apply_now: bool = False,
    name: str = "hs_bevel",
) -> Optional[bpy.types.BevelModifier]:
    """Add a weight-limited Bevel modifier (falls back to angle only if no weights exist).

    `bevel_profile` optionally gives the bevel a custom shape: a bundled preset name
    ("round", "chamfer", "double_step", "soft_shoulder", "tight_radius"), a JSON path
    or a profile dict (see `load_bevel_profile`). `segments` still wins over the
    profile's own segment count.
    """
    has_weights = _has_nonzero_bevel_weights(ob.data)
    if not has_weights and fallback_angle_deg is None:
        return None
    m = ob.modifiers.new(name, "BEVEL")
    m.width = width
    m.segments = segments
    m.profile = profile
    m.miter_outer = miter_outer
    m.harden_normals = harden_normals
    m.use_clamp_overlap = True
    if has_weights:
        m.limit_method = "WEIGHT"
        if hasattr(m, "edge_weight"):
            m.edge_weight = BEVEL_WEIGHT_ATTR
    else:
        m.limit_method = "ANGLE"
        m.angle_limit = math.radians(fallback_angle_deg)
    if bevel_profile is not None:
        load_bevel_profile(m, bevel_profile, segments=segments)
    for p in ob.data.polygons:
        p.use_smooth = True
    sort_modifiers(ob)
    if apply_now:
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=m.name)
        return None
    return m


def add_weighted_normal(
    ob: bpy.types.Object,
    keep_sharp: bool = True,
    weight: int = 50,
    mode: str = "FACE_AREA",
    apply_now: bool = False,
    name: str = "hs_wn",
) -> Optional[bpy.types.WeightedNormalModifier]:
    """Add a Weighted Normal modifier after smooth shading and sort it to the end."""
    for p in ob.data.polygons:
        p.use_smooth = True
    m = ob.modifiers.new(name, "WEIGHTED_NORMAL")
    m.keep_sharp = keep_sharp
    m.weight = weight
    m.mode = mode
    sort_modifiers(ob)
    if apply_now:
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=m.name)
        return None
    return m


def _get_or_create_collection(name: str) -> bpy.types.Collection:
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def _move_to_collection(ob: bpy.types.Object, coll: bpy.types.Collection) -> None:
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    coll.objects.link(ob)


def smart_apply(
    ob: bpy.types.Object,
    keep_trailing: Sequence[str] = ("BEVEL", "WEIGHTED_NORMAL", "ARMATURE"),
) -> bpy.types.Object:
    """Apply an object's modifiers without operators or a viewport context.

    The trailing run of modifiers whose types are in `keep_trailing` stays live;
    everything before it is baked into a new mesh taken from the evaluated object
    (`bpy.data.meshes.new_from_object`), so it works in `--background` runs.
    """
    if not ob.modifiers:
        return ob
    keep_set = set(keep_trailing)
    kept_mods = []
    # Keep only trailing modifiers whose types are in keep_trailing
    for m in reversed(list(ob.modifiers)):
        if m.type in keep_set:
            kept_mods.append(m)
        else:
            break
    kept_names = {m.name for m in kept_mods}
    to_apply = [m for m in ob.modifiers if m.name not in kept_names]
    if not to_apply:
        return ob

    prev_show = {m.name: m.show_viewport for m in kept_mods}
    for m in kept_mods:
        m.show_viewport = False

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_ob = ob.evaluated_get(depsgraph)
    new_me = bpy.data.meshes.new_from_object(eval_ob, preserve_all_data_layers=True, depsgraph=depsgraph)
    old_me = ob.data
    new_me.name = old_me.name
    ob.data = new_me
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)

    for m in to_apply:
        ob.modifiers.remove(m)
    for m in kept_mods:
        m.show_viewport = prev_show[m.name]
    return ob


def smart_boolean(
    target: bpy.types.Object,
    cutter: bpy.types.Object,
    operation: str = "DIFFERENCE",
    solver: str = "AUTO",
    inset_thickness: Optional[float] = None,
    cutter_collection: str = "Cutters",
    keep_live: bool = True,
) -> list[bpy.types.Object]:
    """Boolean `cutter` into `target` and file the cutter in a cutter collection.

    Operations: DIFFERENCE / UNION / INTERSECT (one Boolean modifier), SLASH (target
    keeps the difference, a new `<target>_slash` copy keeps the intersected piece) and
    INSET (a solidified copy of the target, intersected with the cutter, is subtracted
    so the cut becomes a recessed panel of `inset_thickness`). The cutter is moved to
    `cutter_collection`, shown as wire and hidden from renders. `solver="AUTO"` picks
    the fast solver. With `keep_live=False` the booleans are applied at once.
    """
    coll = _get_or_create_collection(cutter_collection)
    _move_to_collection(cutter, coll)
    cutter.display_type = "WIRE"
    cutter.hide_render = True
    if hasattr(cutter, "visible_camera"):
        cutter.visible_camera = False

    sol = fast_boolean_solver() if solver == "AUTO" else solver
    created = [target]
    op_u = operation.upper()

    if op_u in ("DIFFERENCE", "UNION", "INTERSECT"):
        mod = target.modifiers.new(f"bool_{op_u.lower()}", "BOOLEAN")
        mod.operation = op_u
        mod.object = cutter
        mod.solver = sol
        sort_modifiers(target)
    elif op_u == "SLASH":
        dup = target.copy()
        dup.data = target.data.copy()
        dup.name = f"{target.name}_slash"
        bpy.context.scene.collection.objects.link(dup)
        m1 = target.modifiers.new("bool_diff", "BOOLEAN")
        m1.operation = "DIFFERENCE"
        m1.object = cutter
        m1.solver = sol
        m2 = dup.modifiers.new("bool_isect", "BOOLEAN")
        m2.operation = "INTERSECT"
        m2.object = cutter
        m2.solver = sol
        sort_modifiers(target)
        sort_modifiers(dup)
        created.append(dup)
    elif op_u == "INSET":
        thick = inset_thickness if inset_thickness is not None else 0.005
        icopy = target.copy()
        icopy.data = target.data.copy()
        icopy.name = f"{target.name}_inset"
        _move_to_collection(icopy, coll)
        icopy.display_type = "WIRE"
        icopy.hide_render = True
        for m in list(icopy.modifiers):
            if m.type in ("BEVEL", "WEIGHTED_NORMAL"):
                icopy.modifiers.remove(m)
        ms = icopy.modifiers.new("inset_sol", "SOLIDIFY")
        ms.thickness = thick
        ms.offset = 0.0
        mi = icopy.modifiers.new("inset_isect", "BOOLEAN")
        mi.operation = "INTERSECT"
        mi.object = cutter
        mi.solver = sol
        md = target.modifiers.new("bool_inset", "BOOLEAN")
        md.operation = "DIFFERENCE"
        md.object = icopy
        md.solver = sol
        sort_modifiers(target)
    else:
        raise ValueError(f"Unsupported boolean operation: {operation}")

    if not keep_live:
        for ob in created:
            smart_apply(ob, keep_trailing=())
    return created


def _eval_signature(ob: bpy.types.Object) -> tuple:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    sig = (
        len(me.vertices),
        len(me.edges),
        len(me.polygons),
        tuple(round(sum(v.co[i] for v in me.vertices), 4) for i in range(3)),
    )
    ev.to_mesh_clear()
    return sig


def prune_noop_booleans(ob: bpy.types.Object) -> list[str]:
    """Remove boolean modifiers that change nothing (e.g. a cutter that misses the mesh).

    Each Boolean modifier, and each `AM_Boolean` node modifier, is muted in turn; if
    the evaluated mesh (counts and summed coordinates) is identical with it muted, it
    is removed. Returns the removed modifier names.
    """
    bool_mods = [m for m in ob.modifiers if m.type == "BOOLEAN" or _is_am_boolean(m)]
    if not bool_mods:
        return []
    removed = []
    base_sig = _eval_signature(ob)
    for m in bool_mods:
        prev = m.show_viewport
        m.show_viewport = False
        muted_sig = _eval_signature(ob)
        m.show_viewport = prev
        if muted_sig == base_sig:
            removed.append(m.name)
            ob.modifiers.remove(m)
    return removed


def _is_am_boolean(mod: bpy.types.Modifier) -> bool:
    """True for a Geometry Nodes modifier running the `AM_Boolean` group built by this module."""
    ng = getattr(mod, "node_group", None) if mod.type == "NODES" else None
    return ng is not None and ng.get("am_boolean_version") is not None


def ensure_boolean_nodegroup(name: str = BOOLEAN_NODEGROUP_NAME, rebuild: bool = False) -> bpy.types.NodeTree:
    """Return AnyMachine's Geometry Nodes boolean group, building it in script if needed.

    The group takes the modified mesh plus a cutter object and/or a cutter collection
    (both read in the modified object's space) and runs a Mesh Boolean on them.
    Inputs: Geometry, Cutter (object), Cutters (collection), Operation (0 Difference,
    1 Union, 2 Intersect), Solver (0 Exact, 1 Float, 2 Manifold), Self Intersection and
    Hole Tolerant (Exact solver only). Use it as a modifier via `add_boolean_nodes_modifier`.
    """
    ng = bpy.data.node_groups.get(name)
    if ng is not None and not rebuild and ng.get("am_boolean_version") == _BOOLEAN_NODEGROUP_VERSION:
        return ng
    if ng is None:
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    else:
        ng.nodes.clear()
        ng.interface.clear()
    ng.is_modifier = True

    iface = ng.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    iface.new_socket("Cutter", in_out="INPUT", socket_type="NodeSocketObject")
    iface.new_socket("Cutters", in_out="INPUT", socket_type="NodeSocketCollection")
    s_op = iface.new_socket("Operation", in_out="INPUT", socket_type="NodeSocketInt")
    s_op.description = "0 Difference, 1 Union, 2 Intersect"
    s_op.min_value, s_op.max_value, s_op.default_value = 0, len(BOOLEAN_OPERATIONS) - 1, 0
    s_sol = iface.new_socket("Solver", in_out="INPUT", socket_type="NodeSocketInt")
    s_sol.description = "0 Exact, 1 Float, 2 Manifold"
    s_sol.min_value, s_sol.max_value, s_sol.default_value = 0, len(BOOLEAN_SOLVERS) - 1, 0
    iface.new_socket("Self Intersection", in_out="INPUT", socket_type="NodeSocketBool")
    iface.new_socket("Hole Tolerant", in_out="INPUT", socket_type="NodeSocketBool")
    iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes, links = ng.nodes, ng.links
    g_in = nodes.new("NodeGroupInput")
    g_in.location = (-900, 0)
    g_out = nodes.new("NodeGroupOutput")
    g_out.location = (700, 0)

    # Cutter geometry: the cutter object joined with the realized cutter collection.
    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.transform_space = "RELATIVE"
    obj_info.location = (-650, -200)
    links.new(g_in.outputs["Cutter"], obj_info.inputs["Object"])
    coll_info = nodes.new("GeometryNodeCollectionInfo")
    coll_info.transform_space = "RELATIVE"
    coll_info.location = (-650, -420)
    links.new(g_in.outputs["Cutters"], coll_info.inputs["Collection"])
    realize = nodes.new("GeometryNodeRealizeInstances")
    realize.location = (-450, -420)
    links.new(coll_info.outputs[0], realize.inputs[0])
    cutters = nodes.new("GeometryNodeJoinGeometry")
    cutters.location = (-250, -300)
    links.new(obj_info.outputs["Geometry"], cutters.inputs[0])
    links.new(realize.outputs[0], cutters.inputs[0])

    # Mesh Boolean keeps operation and solver as node settings, so build one node per
    # (operation, solver) pair and pick between them with index switches.
    def _index_switch(count: int, loc: tuple) -> bpy.types.Node:
        sw = nodes.new("GeometryNodeIndexSwitch")
        sw.data_type = "GEOMETRY"
        sw.location = loc
        while len(sw.index_switch_items) < count:
            sw.index_switch_items.new()
        return sw

    op_switch = _index_switch(len(BOOLEAN_OPERATIONS), (450, 0))
    links.new(g_in.outputs["Operation"], op_switch.inputs["Index"])
    for oi, op in enumerate(BOOLEAN_OPERATIONS):
        sol_switch = _index_switch(len(BOOLEAN_SOLVERS), (250, 300 - oi * 300))
        links.new(g_in.outputs["Solver"], sol_switch.inputs["Index"])
        links.new(sol_switch.outputs[0], op_switch.inputs[1 + oi])
        for si, sol in enumerate(BOOLEAN_SOLVERS):
            mb = nodes.new("GeometryNodeMeshBoolean")
            mb.operation = op
            mb.solver = sol
            mb.location = (0, 600 - oi * 600 - si * 180)
            if op == "DIFFERENCE":
                links.new(g_in.outputs["Geometry"], mb.inputs["Mesh 1"])
            else:
                # Union and Intersect take every operand on the multi-input socket.
                links.new(g_in.outputs["Geometry"], mb.inputs["Mesh 2"])
            links.new(cutters.outputs[0], mb.inputs["Mesh 2"])
            for opt in ("Self Intersection", "Hole Tolerant"):  # Exact solver only
                if opt in mb.inputs:
                    links.new(g_in.outputs[opt], mb.inputs[opt])
            links.new(mb.outputs["Mesh"], sol_switch.inputs[1 + si])
    links.new(op_switch.outputs[0], g_out.inputs["Geometry"])

    ng["am_boolean_version"] = _BOOLEAN_NODEGROUP_VERSION
    return ng


def _set_nodes_modifier_input(mod: bpy.types.NodesModifier, identifier: str, value) -> None:
    """Set a Geometry Nodes modifier input (Blender 5.2 `properties.inputs`, else the ID property)."""
    props = getattr(mod, "properties", None)
    inputs = getattr(props, "inputs", None) if props is not None else None
    if inputs is not None and hasattr(inputs, identifier):
        getattr(inputs, identifier).value = value
    else:
        mod[identifier] = value


def add_boolean_nodes_modifier(
    target: bpy.types.Object,
    cutter: Optional[bpy.types.Object] = None,
    cutters: Optional[Union[bpy.types.Collection, str]] = None,
    operation: str = "DIFFERENCE",
    solver: str = "EXACT",
    self_intersection: bool = False,
    hole_tolerant: bool = False,
    name: str = "AM Boolean",
) -> bpy.types.NodesModifier:
    """Add an `AM_Boolean` Geometry Nodes modifier to `target` and sort the stack.

    `cutter` is one object, `cutters` a collection (or its name) whose objects all cut;
    either or both may be given. `operation` is DIFFERENCE / UNION / INTERSECT and
    `solver` EXACT / FLOAT / MANIFOLD.
    """
    op_u, sol_u = operation.upper(), solver.upper()
    if op_u not in BOOLEAN_OPERATIONS:
        raise ValueError(f"Unsupported boolean operation: {operation}")
    if sol_u not in BOOLEAN_SOLVERS:
        raise ValueError(f"Unsupported boolean solver: {solver}")
    if isinstance(cutters, str):
        cutters = bpy.data.collections[cutters]
    ng = ensure_boolean_nodegroup()
    mod = target.modifiers.new(name, "NODES")
    mod.node_group = ng
    ids = {
        it.name: it.identifier
        for it in ng.interface.items_tree
        if it.item_type == "SOCKET" and it.in_out == "INPUT"
    }
    values = {
        "Operation": BOOLEAN_OPERATIONS.index(op_u),
        "Solver": BOOLEAN_SOLVERS.index(sol_u),
        "Self Intersection": bool(self_intersection),
        "Hole Tolerant": bool(hole_tolerant),
    }
    if cutter is not None:
        values["Cutter"] = cutter
    if cutters is not None:
        values["Cutters"] = cutters
    for key, value in values.items():
        _set_nodes_modifier_input(mod, ids[key], value)
    target.update_tag()
    sort_modifiers(target)
    return mod


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    t = idx - lo
    return s[lo] * (1.0 - t) + s[hi] * t


def measure_mesh_health(ob_or_bm) -> dict:
    """Measure triangle count, edge-length distribution (mm), and sliver ratio (`aspect > 10`)."""
    own_bm = False
    if isinstance(ob_or_bm, bmesh.types.BMesh):
        bm = ob_or_bm
    else:
        bm = bmesh.new()
        bm.from_mesh(ob_or_bm.data)
        own_bm = True

    bm.faces.ensure_lookup_table()
    # Evaluate on triangulated copy so n-gon sliver fans are accurately captured
    bm_eval = bm.copy()
    ngons_and_quads = [f for f in bm_eval.faces if len(f.verts) > 3]
    if ngons_and_quads:
        bmesh.ops.triangulate(bm_eval, faces=ngons_and_quads, quad_method="BEAUTY", ngon_method="BEAUTY")

    edge_lens_mm = [e.calc_length() * 1000.0 for e in bm_eval.edges]
    aspects = []
    slivers = 0
    total_area = 0.0
    area_over_30 = 0.0
    tris = len(bm_eval.faces)

    for f in bm_eval.faces:
        el = [e.calc_length() * 1000.0 for e in f.edges]
        if not el:
            continue
        emin = min(el)
        emax = max(el)
        area = f.calc_area()
        total_area += area
        if emax > 30.0:
            area_over_30 += area
        asp = (emax / emin) if emin > 1e-6 else 9999.0
        aspects.append(asp)
        if asp > 10.0:
            slivers += 1

    verts = len(bm_eval.verts)
    bm_eval.free()
    if own_bm:
        bm.free()

    return {
        "tris": tris,
        "verts": verts,
        "area_m2": round(total_area, 4),
        "edge_mm_p50": round(_percentile(edge_lens_mm, 50), 2),
        "edge_mm_p95": round(_percentile(edge_lens_mm, 95), 2),
        "edge_mm_max": round(max(edge_lens_mm) if edge_lens_mm else 0.0, 2),
        "aspect_p95": round(_percentile(aspects, 95), 2),
        "sliver_pct": round((100.0 * slivers / tris) if tris else 0.0, 2),
        "area_pct_over_30mm": round((100.0 * area_over_30 / total_area) if total_area > 1e-9 else 0.0, 2),
    }


def assert_mesh_health(
    ob_or_bm,
    name: str,
    max_tris: Optional[int] = None,
    max_p95_edge_mm: Optional[float] = None,
    max_sliver_pct: Optional[float] = None,
) -> dict:
    """Measure mesh health and fail fast if density or sliver thresholds are violated."""
    stats = measure_mesh_health(ob_or_bm)
    if max_tris is not None and stats["tris"] > max_tris:
        raise AssertionError(f"{name}: tris={stats['tris']} > max_tris={max_tris} ({stats})")
    if max_p95_edge_mm is not None and stats["edge_mm_p95"] > max_p95_edge_mm:
        raise AssertionError(f"{name}: edge_mm_p95={stats['edge_mm_p95']} > {max_p95_edge_mm} ({stats})")
    if max_sliver_pct is not None and stats["sliver_pct"] > max_sliver_pct:
        raise AssertionError(f"{name}: sliver_pct={stats['sliver_pct']} > {max_sliver_pct} ({stats})")
    return stats
