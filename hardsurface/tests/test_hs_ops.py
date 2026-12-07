"""Unit tests for `hardsurface/hs_ops.py` executed inside Blender 5.2+."""
import os
import sys

import bpy
import bmesh
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
HS_DIR = os.path.dirname(HERE)
sys.path.insert(0, HS_DIR)

import hs_ops  # noqa: E402


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def test_dice_bmesh_tapered_ngon():
    _reset_scene()
    bm = bmesh.new()
    # 500 mm x 300 mm tapered n-gon (6 verts)
    pts = [
        (0.0, 0.0, 0.0),
        (0.50, 0.0, 0.0),
        (0.46, 0.30, 0.0),
        (0.25, 0.34, 0.0),
        (0.04, 0.28, 0.0),
        (-0.02, 0.12, 0.0),
    ]
    verts = [bm.verts.new(p) for p in pts]
    bm.faces.new(verts)
    hs_ops.mark_structural_seams(bm, angle_deg=35.0, bevel_weight=1.0)

    res = hs_ops.dice_bmesh(bm, cell=0.015, axes="XYZ", boxelize=True, max_result_tris=3000)
    bw_layer = hs_ops.get_bevel_weight_layer(bm)

    # Interior cut edges must carry zero bevel weight; boundary edges keep 1.0
    zero_w = sum(1 for e in bm.edges if len(e.link_faces) == 2 and e[bw_layer] == 0.0)
    bound_w = sum(1 for e in bm.edges if len(e.link_faces) == 1 and abs(e[bw_layer] - 1.0) < 1e-5)
    assert zero_w > 100, f"Expected many zero-weight interior edges, got {zero_w}"
    assert bound_w >= 6, f"Expected boundary edges to retain bevel weight, got {bound_w}"

    health = hs_ops.assert_mesh_health(bm, "tapered_ngon", max_tris=2500, max_p95_edge_mm=26.0, max_sliver_pct=8.0)
    bm.free()
    print("PASS test_dice_bmesh_tapered_ngon:", res, health)


def test_dice_local_catches_huge_plate():
    _reset_scene()
    bm = bmesh.new()
    # Single 500 mm x 300 mm quad (edge midpoints are 150-250 mm away from center)
    v0 = bm.verts.new((-0.25, -0.15, 0.0))
    v1 = bm.verts.new((0.25, -0.15, 0.0))
    v2 = bm.verts.new((0.25, 0.15, 0.0))
    v3 = bm.verts.new((-0.25, 0.15, 0.0))
    bm.faces.new((v0, v1, v2, v3))

    hs_ops.deform_dent(
        bm,
        center=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        radius=0.05,
        depth=0.012,
        auto_dice=True,
        min_segs_per_radius=6,
    )
    verts_in_dent = sum(1 for v in bm.verts if Vector(v.co.xy).length <= 0.05)
    min_z = min(v.co.z for v in bm.verts)
    tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)
    assert verts_in_dent >= 25, f"Expected >=25 verts in dent zone, got {verts_in_dent}"
    assert min_z < -0.009, f"Expected dent depth ~12 mm, got min_z={min_z}"
    assert tris < 1500, f"Expected localized dicing < 1500 tris, got {tris}"
    bm.free()
    print(f"PASS test_dice_local_catches_huge_plate: verts_in_dent={verts_in_dent}, tris={tris}, min_z={min_z:.4f}")


def test_budget_guard():
    _reset_scene()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    raised = False
    try:
        hs_ops.dice_bmesh(bm, cell=0.0001, max_result_tris=5000, strict_budget=True)
    except hs_ops.BudgetExceededError:
        raised = True
    assert raised, "Expected BudgetExceededError in strict mode"

    res = hs_ops.dice_bmesh(bm, cell=0.0001, max_result_tris=2000, strict_budget=False)
    assert res["tris_after"] <= 2500, f"Clamped dicing still exceeded ceiling: {res}"
    bm.free()
    print("PASS test_budget_guard:", res)


def test_weight_bevel_only_marks_seams():
    _reset_scene()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.4)
    # Remove bottom face so it is an open-bottom tray like tank/bellypan
    kill = [f for f in bm.faces if f.normal.z < -0.5]
    bmesh.ops.delete(bm, geom=kill, context="FACES")

    hs_ops.mark_structural_seams(bm, angle_deg=35.0, bevel_weight=1.0)
    hs_ops.dice_bmesh(bm, cell=0.02, boxelize=True, max_result_tris=4000)
    hs_ops.deform_dent(bm, (0.0, 0.0, 0.2), (0.0, 0.0, 1.0), 0.07, 0.015, auto_dice=True)

    me = bpy.data.meshes.new("tray")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("tray", me)
    bpy.context.scene.collection.objects.link(ob)

    m = ob.modifiers.new("plate", "SOLIDIFY")
    m.thickness = 0.005
    m.offset = -1.0
    m.use_rim = True
    m.rim_vertex_group = "_hs_rim"
    ob.vertex_groups.new(name="_hs_rim")
    hs_ops.smart_apply(ob, keep_trailing=())

    hs_ops.tag_solidify_rim_seams(ob, "_hs_rim", angle_deg=35.0, bevel_weight=1.0)
    tris_before_bevel = sum(max(1, len(p.vertices) - 2) for p in ob.data.polygons)
    attr = ob.data.attributes.get(hs_ops.BEVEL_WEIGHT_ATTR)
    nz_edges = sum(1 for d in attr.data if d.value > 0.0)
    assert nz_edges < len(ob.data.edges) * 0.15, f"Too many weighted edges: {nz_edges}/{len(ob.data.edges)}"
    hs_ops.add_weight_bevel(ob, width=0.0018, segments=2, apply_now=False)
    hs_ops.add_weighted_normal(ob, apply_now=False)

    # Evaluate modifier stack
    deps = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(deps)
    me_ev = ev.to_mesh()
    tris_after_bevel = sum(max(1, len(p.vertices) - 2) for p in me_ev.polygons)
    ev.to_mesh_clear()

    # Check weight bevel didn't explode dented interior faces (should only add rim/corner bevel strips)
    ratio = tris_after_bevel / max(1, tris_before_bevel)
    assert ratio < 1.35, f"Weight bevel added too many tris ({tris_before_bevel} -> {tris_after_bevel}); interior dents likely beveled!"
    print(f"PASS test_weight_bevel_only_marks_seams: {tris_before_bevel} -> {tris_after_bevel} tris (ratio {ratio:.2f}x)")


def test_boolean_prune_sort_apply():
    _reset_scene()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.3)
    hs_ops.mark_structural_seams(bm, angle_deg=35.0, bevel_weight=1.0)
    me = bpy.data.meshes.new("target")
    bm.to_mesh(me)
    bm.free()
    target = bpy.data.objects.new("target", me)
    bpy.context.scene.collection.objects.link(target)

    # Real intersecting cutter
    bm_c1 = bmesh.new()
    bmesh.ops.create_cube(bm_c1, size=0.15)
    for v in bm_c1.verts:
        v.co += Vector((0.12, 0.0, 0.12))
    me_c1 = bpy.data.meshes.new("c1")
    bm_c1.to_mesh(me_c1)
    bm_c1.free()
    c1 = bpy.data.objects.new("c1", me_c1)
    bpy.context.scene.collection.objects.link(c1)

    # Non-intersecting loose cutter
    bm_c2 = bmesh.new()
    bmesh.ops.create_cube(bm_c2, size=0.1)
    for v in bm_c2.verts:
        v.co += Vector((5.0, 5.0, 5.0))
    me_c2 = bpy.data.meshes.new("c2")
    bm_c2.to_mesh(me_c2)
    bm_c2.free()
    c2 = bpy.data.objects.new("c2", me_c2)
    bpy.context.scene.collection.objects.link(c2)

    hs_ops.smart_boolean(target, c1, "DIFFERENCE", keep_live=True)
    hs_ops.smart_boolean(target, c2, "DIFFERENCE", keep_live=True)
    hs_ops.add_weight_bevel(target, width=0.003, segments=2, apply_now=False)
    hs_ops.add_weighted_normal(target, apply_now=False)

    pruned = hs_ops.prune_noop_booleans(target)
    assert len(pruned) == 1, f"Expected 1 noop boolean pruned, got {pruned}"

    # Verify sort order: BOOLEAN before BEVEL before WEIGHTED_NORMAL
    types = [m.type for m in target.modifiers]
    assert types == ["BOOLEAN", "BEVEL", "WEIGHTED_NORMAL"], f"Unexpected stack order: {types}"

    hs_ops.smart_apply(target, keep_trailing=("WEIGHTED_NORMAL",))
    types_after = [m.type for m in target.modifiers]
    assert types_after == ["WEIGHTED_NORMAL"], f"Expected trailing WEIGHTED_NORMAL kept, got {types_after}"
    print("PASS test_boolean_prune_sort_apply:", pruned, types_after)


def test_overlapping_dents_idempotent():
    _reset_scene()
    bm = bmesh.new()
    v0 = bm.verts.new((-0.25, -0.15, 0.0))
    v1 = bm.verts.new((0.25, -0.15, 0.0))
    v2 = bm.verts.new((0.25, 0.15, 0.0))
    v3 = bm.verts.new((-0.25, 0.15, 0.0))
    bm.faces.new((v0, v1, v2, v3))

    hs_ops.dice_bmesh(bm, cell=0.022, boxelize=True, max_result_tris=3000)
    for k in range(15):
        cx = -0.04 + 0.005 * k
        cy = 0.003 * ((k % 3) - 1)
        hs_ops.deform_dent(bm, (cx, cy, 0.0), (0.0, 0.0, 1.0), 0.04, 0.002, auto_dice=True, min_segs_per_radius=4, max_dent_tris=400)
    tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)
    assert tris < 2200, f"Overlapping dents exploded polycount: tris={tris}"
    bm.free()
    print(f"PASS test_overlapping_dents_idempotent: tris={tris}")


def _cube_object(name, size, offset=(0.0, 0.0, 0.0), weight_all_edges=False):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    for v in bm.verts:
        v.co += Vector(offset)
    if weight_all_edges:
        layer = hs_ops.get_bevel_weight_layer(bm)
        for e in bm.edges:
            e[layer] = 1.0
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _evaluated_stats(ob):
    deps = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(deps)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    stats = {"verts": len(bm.verts), "faces": len(bm.faces), "volume": abs(bm.calc_volume())}
    bm.free()
    ev.to_mesh_clear()
    return stats


def test_bevel_presets():
    _reset_scene()
    presets = hs_ops.bevel_profile_presets()
    expected = {"round", "chamfer", "double_step", "soft_shoulder", "tight_radius"}
    assert expected <= set(presets), f"Missing presets: {expected - set(presets)}"

    volumes = {}
    for name, spec in presets.items():
        ob = _cube_object(f"bev_{name}", 1.0, weight_all_edges=True)
        bev = hs_ops.add_weight_bevel(ob, width=0.1, bevel_profile=name, fallback_angle_deg=None)
        assert bev is not None and bev.profile_type == "CUSTOM", f"{name}: bevel not switched to a custom profile"
        pts = bev.custom_profile.points
        assert len(pts) == len(spec["points"]), f"{name}: {len(pts)} profile points, expected {len(spec['points'])}"
        for i, (pt, want) in enumerate(zip(pts, spec["points"])):
            assert (Vector(pt.location) - Vector(want[:2])).length < 1e-4, f"{name}: point {tuple(pt.location)} != {want}"
            if 0 < i < len(pts) - 1:
                assert pt.handle_type_1 == (want[2] if len(want) > 2 else "AUTO"), f"{name}: wrong handle on {want}"
        stats = _evaluated_stats(ob)
        assert stats["faces"] > 6, f"{name}: bevel produced no new faces ({stats})"
        assert 0.9 < stats["volume"] < 1.0, f"{name}: implausible bevelled volume {stats['volume']:.4f}"
        volumes[name] = stats["volume"]

    # Shape sanity: a convex round keeps more material than a flat chamfer, a stepped cut keeps less.
    assert volumes["round"] > volumes["chamfer"], volumes
    assert volumes["tight_radius"] > volumes["round"], volumes
    assert volumes["double_step"] < volumes["chamfer"], volumes

    # A user profile dict in our format also loads, and explicit segments win.
    ob = _cube_object("bev_user", 1.0, weight_all_edges=True)
    bev = hs_ops.add_weight_bevel(ob, width=0.1, segments=3, fallback_angle_deg=None)
    hs_ops.load_bevel_profile(bev, {"points": [[1, 0], [0.6, 0.6, "VECTOR"], [0, 1]]}, segments=3)
    assert len(bev.custom_profile.points) == 3 and bev.segments == 3
    print("PASS test_bevel_presets:", {k: round(v, 4) for k, v in volumes.items()})


def test_boolean_nodegroup():
    _reset_scene()
    ng = hs_ops.ensure_boolean_nodegroup()
    assert ng.name == hs_ops.BOOLEAN_NODEGROUP_NAME and ng.bl_idname == "GeometryNodeTree"
    assert hs_ops.ensure_boolean_nodegroup() is ng, "Second call should reuse the group"

    # 2 m target cube; 1 m cutter centred on its (+1, +1, +1) corner overlaps a 0.5 m cube (0.125 m^3).
    cases = [
        ("DIFFERENCE", "EXACT", 8.0 - 0.125),
        ("DIFFERENCE", "FLOAT", 8.0 - 0.125),
        ("DIFFERENCE", "MANIFOLD", 8.0 - 0.125),
        ("UNION", "EXACT", 8.0 + 1.0 - 0.125),
        ("INTERSECT", "EXACT", 0.125),
    ]
    for op, solver, want in cases:
        target = _cube_object(f"t_{op}_{solver}", 2.0)
        cutter = _cube_object(f"c_{op}_{solver}", 1.0, offset=(1.0, 1.0, 1.0))
        cutter.location = (0.0, 0.0, 0.0)
        before = _evaluated_stats(target)
        mod = hs_ops.add_boolean_nodes_modifier(target, cutter=cutter, operation=op, solver=solver)
        assert mod.type == "NODES" and mod.node_group is ng
        after = _evaluated_stats(target)
        assert abs(after["volume"] - want) < 1e-3, f"{op}/{solver}: volume {after['volume']:.4f}, expected {want}"
        # Intersect of two cubes is again an 8-vertex cube, so only the other cases must add vertices.
        if op != "INTERSECT":
            assert after["verts"] > before["verts"], f"{op}/{solver}: no vertices added ({after})"
        print(f"  AM_Boolean {op}/{solver}: verts {before['verts']} -> {after['verts']}, volume {after['volume']:.4f}")

    # Cutter collection, with the target moved off the origin (cutters are read in its space).
    target = _cube_object("t_coll", 2.0)
    target.location = (3.0, 0.0, 0.0)
    coll = bpy.data.collections.new("AMCutters")
    bpy.context.scene.collection.children.link(coll)
    for i, off in enumerate([(4.0, 1.0, 1.0), (2.0, -1.0, -1.0)]):
        c = _cube_object(f"cc{i}", 1.0, offset=off)
        bpy.context.scene.collection.objects.unlink(c)
        coll.objects.link(c)
    hs_ops.add_boolean_nodes_modifier(target, cutters=coll, operation="DIFFERENCE", solver="EXACT")
    vol = _evaluated_stats(target)["volume"]
    assert abs(vol - (8.0 - 0.25)) < 1e-3, f"collection difference volume {vol:.4f}, expected 7.75"

    # A node boolean that misses is pruned like a Boolean modifier.
    far = _cube_object("far", 0.5, offset=(50.0, 0.0, 0.0))
    hs_ops.add_boolean_nodes_modifier(target, cutter=far, name="AM Boolean miss")
    pruned = hs_ops.prune_noop_booleans(target)
    assert pruned == ["AM Boolean miss"], f"Expected only the missing node boolean pruned, got {pruned}"
    print(f"PASS test_boolean_nodegroup: collection volume {vol:.4f}, pruned {pruned}")


if __name__ == "__main__":
    test_dice_bmesh_tapered_ngon()
    test_dice_local_catches_huge_plate()
    test_budget_guard()
    test_weight_bevel_only_marks_seams()
    test_boolean_prune_sort_apply()
    test_bevel_presets()
    test_boolean_nodegroup()
    test_overlapping_dents_idempotent()
    print("ALL HS_OPS TESTS PASSED")
