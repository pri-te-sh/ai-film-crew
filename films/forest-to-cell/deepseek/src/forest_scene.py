"""Build the opening valley environment into a Blender scene (no rendering).

Public API:
    build(scene, near_floor=True) -> dict[str, bpy.types.Collection]

Coordinates / units (see NOTES-forest.md):
  * world metres, +Z up, target (forest floor / log) at origin (0,0,0).
  * terrain ground along the camera ground track = path.ground_height(x,y);
    valley axis is the opening view direction az=-12 deg from north
    (AX,AY=(-0.208,0.978), lateral right RX,RY=(0.978,0.208)).
  * sun: elevation 10 deg, azimuth -37 deg (25 deg left of the -12 deg view),
    warm; sun direction in forest_valley.SUN_DIR; same sun for the whole film.
  * near_floor=True builds the NEAR tree class (closest approach <=14 m to
    the camera path, max 244) with instanced full boughs; near_floor=False
    omits them (leaves mid/far forest, terrain, stream, far canopy, lights,
    sky) so a close-range forest-floor / log module can add its own near
    geometry without paying for near tree build/render cost.

Material names created here:
  ValleyNeedles, ValleyDeadNeedles, TreeBark, ValleyTerrain, ValleyStream,
  plus shared shader node group `ValleyFog` (analytic height haze + separate
  drifting valley mist banks; emission_sampling='NONE'; camera ray only).
Returns a dict of collections: terrain, stream, far_canopy, far_trees,
mid_trees, near_trees, lights.  Sets scene.camera to the valley camera and
stores camera/fog nodes/build info in module global LAST for render.py.
"""
from __future__ import annotations

import math
import time

import numpy as np


LAST = {}


def build(scene, near_floor=True):
    import bpy
    from mathutils import Vector, Matrix, Euler
    import render as R
    import forest_conifer as fc
    import forest_trees as ft
    import forest_valley as fv
    import forest_plants as fp
    import forest_dive_light as fdl

    t_build0 = time.perf_counter()
    phase_t = {}
    tph = time.perf_counter()
    R._setup_valley_world(scene)
    R._setup_valley_lights(scene)
    cam = R._setup_camera(scene)
    scene.camera = cam
    scene.render.use_persistent_data = True
    phase_t["world_camera"] = time.perf_counter() - tph

    def new_col(name):
        c = bpy.data.collections.new(name)
        scene.collection.children.link(c)
        return c
    tph = time.perf_counter()
    col_terrain = new_col("ValleyTerrain")
    col_stream = new_col("ValleyStream")
    col_canopy = new_col("ValleyFarCanopy")
    col_far = new_col("ValleyFar")
    col_mid = new_col("ValleyMid")
    col_near = new_col("ValleyNear")
    col_plants = new_col("ValleyPlants")
    col_saplings = new_col("ValleySaplings")
    col_lights = new_col("ValleyLights")

    # one near sun (blockers swapped per frame in renderer: old near blockers
    # through frame 143, thinned <=30 m target blockers for the dive), one far
    # sun (receiver far group, blockers default all -> far trees shade each
    # other), and one downward sky-fill sun for the dive (energy set per frame
    # by render.py; no keyframes/animation data on any lamp).
    sun_near = bpy.data.objects.get("ValleySun")
    if sun_near is not None:
        sun_near.name = "ValleySunNearA"
    import forest_valley as _fv
    from mathutils import Vector as _Vec
    # Sun B: same direction/colour, small near-target blocker set; energy
    # crossfades smoothly from A (old blockers) to B between frames 143..250
    near_b_data = bpy.data.lights.new("ValleySunNearB", type='SUN')
    near_b_data.energy = 0.0
    near_b_data.color = (1.0, 0.74, 0.44)
    near_b_data.angle = math.radians(2.5)
    sun_near_b = bpy.data.objects.new("ValleySunNearB", near_b_data)
    scene.collection.objects.link(sun_near_b)
    vbn = _Vec(_fv.SUN_DIR); vbn.normalize()
    sun_near_b.rotation_euler = vbn.to_track_quat('Z', 'Y').to_euler()
    far_data = bpy.data.lights.new("ValleySunFar", type='SUN')
    far_data.energy = 30.0
    far_data.color = (1.0, 0.74, 0.44)
    far_data.angle = math.radians(2.5)
    sun_far = bpy.data.objects.new("ValleySunFar", far_data)
    scene.collection.objects.link(sun_far)
    vv = _Vec(_fv.SUN_DIR); vv.normalize()
    sun_far.rotation_euler = vv.to_track_quat('Z', 'Y').to_euler()

    sky_data = bpy.data.lights.new("ValleySkyFillDive", type='SUN')
    sky_data.energy = 0.0
    sky_data.color = fdl.SKY_COLOR
    sky_data.angle = math.radians(fdl.SKY_ANGLE_DEG)
    skyfill = bpy.data.objects.new("ValleySkyFillDive", sky_data)
    scene.collection.objects.link(skyfill)
    skyfill.rotation_euler = (0.0, 0.0, 0.0)   # points straight down

    ll_near_r = bpy.data.collections.new("LL_SunNearReceivers")
    ll_near_b_open = bpy.data.collections.new("LL_SunNearBlockersOpen")
    ll_near_b_dive = bpy.data.collections.new("LL_SunNearBlockersDive")
    ll_skyfill_b = bpy.data.collections.new("LL_SkyFillBlockers")
    ll_far_r = bpy.data.collections.new("LL_SunFarReceivers")
    ll_all_b = bpy.data.collections.new("LL_UnifiedSunBlockers")

    # Unified dive light (fix window 144..244): same warm low sun + stronger
    # constant cool blue sky fill for ALL trees alike, with shadows from all
    # trees/terrain; energies are 0 outside the fix window.
    uni_sun_data = bpy.data.lights.new("ValleySunUnified", type='SUN')
    uni_sun_data.energy = 0.0
    uni_sun_data.color = (1.0, 0.74, 0.44)
    uni_sun_data.angle = math.radians(2.5)
    sun_unified = bpy.data.objects.new("ValleySunUnified", uni_sun_data)
    scene.collection.objects.link(sun_unified)
    vun = _Vec(_fv.SUN_DIR); vun.normalize()
    sun_unified.rotation_euler = vun.to_track_quat('Z', 'Y').to_euler()
    uni_sky_data = bpy.data.lights.new("ValleySkyFillUnified", type='SUN')
    uni_sky_data.energy = 0.0
    uni_sky_data.color = fdl.SKY_COLOR
    uni_sky_data.angle = math.radians(fdl.SKY_ANGLE_DEG)
    skyfill_unified = bpy.data.objects.new("ValleySkyFillUnified", uni_sky_data)
    scene.collection.objects.link(skyfill_unified)
    skyfill_unified.rotation_euler = (0.0, 0.0, 0.0)
    ll_shaft_r = bpy.data.collections.new("LL_ShaftSunReceivers")
    shaft_data = bpy.data.lights.new("ValleyShaftSun", type='SUN')
    shaft_data.energy = 0.0
    shaft_data.color = (1.0, 0.74, 0.44)
    shaft_data.angle = math.radians(2.5)
    shaft_sun = bpy.data.objects.new("ValleyShaftSun", shaft_data)
    scene.collection.objects.link(shaft_sun)
    vsh = _Vec(_fv.SUN_DIR); vsh.normalize()
    shaft_sun.rotation_euler = vsh.to_track_quat('Z', 'Y').to_euler()

    for o in list(scene.objects):
        if o.type == 'LIGHT' and o.name in ("ValleySunNearA", "ValleySunNearB",
                                           "ValleySunFar", "ValleySkyFillDive",
                                           "ValleySunUnified",
                                           "ValleySkyFillUnified",
                                           "ValleyShaftSun"):
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col_lights.objects.link(o)
    # no animation data / keyframes on any lamp (renderer sets energies per frame)
    for lo in (sun_near, sun_near_b, sun_far, skyfill, sun_unified, skyfill_unified, shaft_sun):
        try:
            lo.animation_data_clear()
            lo.data.animation_data_clear()
        except Exception:
            pass
    sun_near.light_linking.receiver_collection = ll_near_r
    sun_near.light_linking.blocker_collection = ll_near_b_open
    sun_near_b.light_linking.receiver_collection = ll_near_r
    sun_near_b.light_linking.blocker_collection = ll_near_b_dive
    sun_far.light_linking.receiver_collection = ll_far_r
    sun_far.light_linking.blocker_collection = None
    skyfill.light_linking.receiver_collection = None
    skyfill.light_linking.blocker_collection = ll_skyfill_b
    sun_unified.light_linking.receiver_collection = None
    sun_unified.light_linking.blocker_collection = ll_all_b
    skyfill_unified.light_linking.receiver_collection = None
    skyfill_unified.light_linking.blocker_collection = None
    shaft_sun.light_linking.receiver_collection = ll_shaft_r
    shaft_sun.light_linking.blocker_collection = ll_near_b_dive
    phase_t["lights_linking_setup"] = time.perf_counter() - tph

    tph = time.perf_counter()
    fog_group = R._make_fog_group()
    fog_nodes = []
    needle_mat = R._make_valley_needle_material()
    dead_mat = R._make_dead_needle_material()
    dead_bark_mat = R._make_dead_bark_material()
    bark_mat = R._make_bark_material()
    terrain_mat = R._make_terrain_material()
    ground_near_mat = R._make_ground_near_material()
    water_mat = R._make_water_material()
    plants_mat = R._make_plants_material()
    for m in (needle_mat, dead_mat, dead_bark_mat, bark_mat, terrain_mat,
              ground_near_mat, water_mat, plants_mat):
        R._wrap_with_fog(m, fog_group, fog_nodes)
    phase_t["materials_fog"] = time.perf_counter() - tph

    # ---- terrain (split into near <=220 m of path/target, and far hill) ----
    tph = time.perf_counter()
    tV, tT, tC = fv.terrain_mesh()
    tC_face = (tC[tT[:, 0]] + tC[tT[:, 1]] + tC[tT[:, 2]]) / 3.0
    pp_all = fv.path_points()
    tc_xy = tV[tT].mean(axis=1)[:, :2]
    # distance to target or camera path (frames 1..330) <= 220 m
    def _near_tris(xy):
        r = np.hypot(xy[:, 0], xy[:, 1])
        near = r <= 220.0
        for fp in pp_all[::4]:
            near |= np.hypot(xy[:, 0] - fp[0], xy[:, 1] - fp[1]) <= 220.0
        return near
    tnear = _near_tris(tc_xy)
    def submesh(V, T, C, mask, name):
        T2 = T[mask]; C2 = C[mask]
        ids = np.unique(T2)
        remap = -np.ones(len(V), dtype=np.int64)
        remap[ids] = np.arange(len(ids))
        return V[ids], remap[T2], C2
    # further split near terrain: target floor <=80 m gets moss/needle variation
    t_target = tnear & (np.hypot(tc_xy[:, 0], tc_xy[:, 1]) <= 80.0)
    t_near2 = tnear & ~t_target
    ttV, ttT, ttC = submesh(tV, tT, tC_face, t_target, "target")
    nV, nT, nC = submesh(tV, tT, tC_face, t_near2, "near")
    fV, fT, fC = submesh(tV, tT, tC_face, ~tnear, "far")
    terrain_target_obj = bpy.data.objects.new(
        "ValleyTerrainTarget",
        R._mesh_from_arrays("ValleyTerrainTarget", ttV, ttT,
                            np.zeros(len(ttT), dtype=np.int16), ttC,
                            [ground_near_mat]))
    terrain_near_obj = bpy.data.objects.new(
        "ValleyTerrainNear",
        R._mesh_from_arrays("ValleyTerrainNear", nV, nT,
                            np.zeros(len(nT), dtype=np.int16), nC, [terrain_mat]))
    terrain_far_obj = bpy.data.objects.new(
        "ValleyTerrainFar",
        R._mesh_from_arrays("ValleyTerrainFar", fV, fT,
                            np.zeros(len(fT), dtype=np.int16), fC, [terrain_mat]))
    col_terrain.objects.link(terrain_target_obj)
    col_terrain.objects.link(terrain_near_obj)
    col_terrain.objects.link(terrain_far_obj)
    a_s = np.arange(-900.0, 6200.0, 16.0)
    b_s = fv._stream_b(a_s)
    w_s = 1.5 + 0.15 * np.sin(a_s / 150.0 + 0.4)
    xl, yl = fv.ab_to_xy(a_s, b_s - w_s)
    xr, yr = fv.ab_to_xy(a_s, b_s + w_s)
    zl = fv.height(xl, yl) + 0.85
    zr = fv.height(xr, yr) + 0.85
    sV = np.concatenate([np.stack([xl, yl, zl], axis=1),
                         np.stack([xr, yr, zr], axis=1)], axis=0)
    n_s = len(a_s)
    i_l = np.arange(n_s - 1); i_r = i_l + n_s
    sT = np.concatenate([
        np.stack([i_l, i_l + 1, i_r + 1], axis=1),
        np.stack([i_l, i_r + 1, i_r], axis=1)], axis=0).astype(np.int32)
    sC = np.ones((len(sT), 3), dtype=np.float32) * np.array([0.04, 0.08, 0.10], dtype=np.float32)
    sc_xy = sV[sT].mean(axis=1)[:, :2]
    snear = _near_tris(sc_xy)
    snV, snT, snC = submesh(sV, sT, sC, snear, "near")
    sfV, sfT, sfC = submesh(sV, sT, sC, ~snear, "far")
    stream_near_obj = bpy.data.objects.new(
        "ValleyStreamNear",
        R._mesh_from_arrays("ValleyStreamNear", snV, snT,
                            np.zeros(len(snT), dtype=np.int16), snC, [water_mat]))
    stream_far_obj = bpy.data.objects.new(
        "ValleyStreamFar",
        R._mesh_from_arrays("ValleyStreamFar", sfV, sfT,
                            np.zeros(len(sfT), dtype=np.int16), sfC, [water_mat]))
    col_stream.objects.link(stream_near_obj)
    col_stream.objects.link(stream_far_obj)
    cV, cT, cC = fv.far_canopy_mesh()
    cC_face = (cC[cT[:, 0]] + cC[cT[:, 1]] + cC[cT[:, 2]]) / 3.0
    canopy_obj = bpy.data.objects.new(
        "ValleyFarCanopy",
        R._mesh_from_arrays("ValleyFarCanopy", cV, cT,
                            np.zeros(len(cT), dtype=np.int16), cC_face, [terrain_mat]))
    col_canopy.objects.link(canopy_obj)
    for o in (terrain_target_obj, terrain_near_obj, stream_near_obj):
        ll_near_r.objects.link(o); ll_near_b_open.objects.link(o)
    for o in (terrain_target_obj, terrain_near_obj, terrain_far_obj,
              stream_near_obj, stream_far_obj):
        ll_shaft_r.objects.link(o)
    for o in (terrain_far_obj, stream_far_obj, canopy_obj):
        ll_far_r.objects.link(o)

    phase_t["terrain_stream_canopy"] = time.perf_counter() - tph
    print("FAR CANOPY surface: %d triangles, %d vertices" % (len(cT), len(cV)), flush=True)

    # ---- forest data ----
    tph = time.perf_counter()
    F = fv.build_forest(verbose=True)
    clr = fv.check_camera_clearance(F, verbose=True)
    cov = fv.forest_cover(F, verbose=True)
    print("VALLEY CHECKS: clearance %.2f m (OK=%s), canopy cover %.1f%%"
          % (clr["min_clearance_m"], clr["ok"], cov), flush=True)
    sf_frac, sf_n, sf_blockers = fv.sun_free_fraction(F)
    print("SUN FREE LINE: %.1f%% of %d tree tops within 100 m of target have "
          "a free line past %d near blockers (>80%%: %s)"
          % (sf_frac * 100.0, sf_n, sf_blockers,
             "OK" if sf_frac > 0.80 else "FAIL"), flush=True)
    vh = fv.view_crown_hits(F)
    print("VIEW CROWN HITS (32x18 rays, crown before ground): %s"
          % ", ".join("%d:%.1f%%" % (k, v * 100.0) for k, v in vh.items()),
          flush=True)
    pcl = fv.camera_path_geometry_clearance(F)
    print("CAMERA PATH CLEARANCE: twigs %.2f m (frame %d), trunks %.2f m "
          "(frame %d): %s"
          % (pcl["min_twig_clearance"], pcl["min_twig_frame"],
             pcl["min_trunk_clearance"], pcl["min_trunk_frame"],
             "OK" if pcl["ok"] else "FAIL"), flush=True)
    dblk = fv.dive_sun_blockers(F)
    print(f"DIVE SUN BLOCKERS: {dblk['n_blockers']} trees within 30 m of "
          f"target -> floor sunlit {dblk['floor_free']*100.0:.1f}% within 40 m, "
          f"sunlit trunk sides {dblk['trunk_sun_side']*100.0:.1f}% "
          f"({dblk['n_trunks']} trunks)", flush=True)
    ublk_ok, n_ublk_excl = fv.unified_blocker_mask(F)
    print(f"UNIFIED SUN BLOCKERS: ALL {len(F['x'])} trees (no mask/gaps/terrain); "
          f"shaft sun uses old 43-gap blocker set", flush=True)
    phase_t["forest_data_checks"] = time.perf_counter() - tph

    tree_cache = {}
    tph = time.perf_counter()
    for cls in ('near', 'mid', 'far'):
        for ind in range(len(ft.INDIVIDUALS)):
            tree_cache[(cls, ind)] = ft.build_tree(ind, cls)
    phase_t["tree_prototypes"] = time.perf_counter() - tph

    def hue_group(ind):
        u = float(ft.INDIVIDUALS[ind].get('hue_shift', 0.0))
        return -1 if u <= -0.5 else (1 if u >= 0.5 else 0)

    tints = ((1.00, 1.00, 1.00), (0.96, 1.10, 0.80), (0.70, 0.95, 1.18),
             (1.28, 1.06, 0.55), (1.00, 1.00, 1.00))
    tph = time.perf_counter()
    bough_cols = {}
    if near_floor:
        for seed in ft.BOUGH_SEEDS:
            b = ft._get_bough_mesh(seed, 'full')
            for grp in (-1, 0, 1):
                b2 = b if grp == 0 else b._replace(
                    face_color=ft._hue_shift_array(b.face_color, grp))
                base_col = bpy.data.collections.new("valley_bough_base_%d_%d" % (seed, grp))
                base_obj = fc.to_blender_mesh(
                    b2, name="valley_bough_mesh_%d_%d" % (seed, grp),
                    materials=[needle_mat, bark_mat], collection=base_col)
                bmesh = base_obj.data
                for cat in range(5):
                    col = bpy.data.collections.new("valley_bough_%d_%d_%d" % (seed, grp, cat))
                    o = bpy.data.objects.new("valley_bough_obj_%d_%d_%d" % (seed, grp, cat), bmesh)
                    col.objects.link(o)
                    tr = tints[cat]
                    o.color = (tr[0], tr[1], tr[2], 1.0)
                    if cat == 4:
                        try:
                            o.material_slots[0].link = 'OBJECT'
                            o.material_slots[0].material = dead_mat
                            o.material_slots[1].link = 'OBJECT'
                            o.material_slots[1].material = dead_bark_mat
                        except Exception:
                            pass
                    bough_cols[(seed, grp, cat)] = col
    phase_t["bough_collections"] = time.perf_counter() - tph

    mesh_cache = {}
    def get_trunk_mesh(td):
        key = ('trunk', td.individual)
        if key not in mesh_cache:
            mesh_cache[key] = R._mesh_from_arrays(
                "valley_trunk_%d" % td.individual,
                td.trunk_vertices, td.trunk_triangles,
                td.trunk_face_material, td.trunk_face_color, [bark_mat])
        return mesh_cache[key]

    def get_joined_mesh(td):
        key = (td.cls, td.individual)
        if key not in mesh_cache:
            mesh_cache[key] = R._mesh_from_arrays(
                "valley_%s_%d" % (td.cls, td.individual),
                td.far_vertices, td.far_triangles,
                td.far_face_material, td.far_face_color, [needle_mat, bark_mat])
        return mesh_cache[key]

    def apply_cat(obj, cat):
        tr = tints[cat]
        obj.color = (tr[0], tr[1], tr[2], 1.0)
        if cat == 4:
            try:
                obj.material_slots[0].link = 'OBJECT'
                obj.material_slots[0].material = dead_mat
                if len(obj.material_slots) > 1:
                    obj.material_slots[1].link = 'OBJECT'
                    obj.material_slots[1].material = dead_bark_mat
            except Exception:
                pass

    near_protos = {}
    if near_floor:
        for ind in range(len(ft.INDIVIDUALS)):
            td = tree_cache[('near', ind)]
            grp = hue_group(ind)
            tm = get_trunk_mesh(td)
            for cat in range(5):
                col = bpy.data.collections.new("valley_near_proto_%d_%d" % (ind, cat))
                tobj = bpy.data.objects.new("valley_near_trunk_proto_%d_%d" % (ind, cat), tm)
                col.objects.link(tobj)
                if cat == 4:
                    try:
                        tobj.material_slots[0].link = 'OBJECT'
                        tobj.material_slots[0].material = dead_bark_mat
                    except Exception:
                        pass
                for k, inst in enumerate(td.instances):
                    e = bpy.data.objects.new(
                        "valley_near_bough_proto_%d_%d_%d" % (ind, cat, k), None)
                    col.objects.link(e)
                    e.instance_type = 'COLLECTION'
                    e.instance_collection = bough_cols[(inst.seed, grp, cat)]
                    e.matrix_world = Matrix(inst.matrix.tolist())
                near_protos[(ind, cat)] = col

    rng_cat = np.random.default_rng(5555)
    N = len(F["x"])
    cat_arr = rng_cat.random(N)
    # dead trees at most 1 in 60 (1.4%), grey-green
    cats = np.where(cat_arr < 0.014, 4, np.where(cat_arr < 0.094, 3,
                    np.where(cat_arr < 0.334, 2, np.where(cat_arr < 0.634, 1, 0))))
    far_meshes = [get_joined_mesh(tree_cache[('far', i)]) for i in range(len(ft.INDIVIDUALS))]
    mid_meshes = [get_joined_mesh(tree_cache[('mid', i)]) for i in range(len(ft.INDIVIDUALS))]
    cls_arr = F["cls"]; ind_arr = F["individual"]
    yaw_arr = F["yaw"]; sc_arr = F["scale"]
    x_arr, y_arr, z_arr = F["x"], F["y"], F["z"]
    near_sun = (F["mind"] <= 220.0) | (np.hypot(x_arr, y_arr) <= 220.0)
    dive_mask = dblk["mask"]
    counts = [0, 0, 0]
    near_bough_placed = 0
    n_ll_near = 0; n_ll_far = 0; n_ll_dive = 0
    tph = time.perf_counter()
    for k in range(N):
        ci = int(cls_arr[k]); ind = int(ind_arr[k]); cat = int(cats[k])
        if ci == 2 and not near_floor:
            continue
        x, y, z = float(x_arr[k]), float(y_arr[k]), float(z_arr[k]) - 0.02
        yaw = math.radians(float(yaw_arr[k])); sc = float(sc_arr[k])
        M = (Matrix.Translation((x, y, z))
             @ Euler((0.0, 0.0, yaw), 'XYZ').to_matrix().to_4x4()
             @ Matrix.Scale(sc, 4))
        is_near_ll = bool(near_sun[k])
        if ci == 2:
            e = bpy.data.objects.new("vn_%d" % k, None)
            col_near.objects.link(e)
            e.instance_type = 'COLLECTION'
            e.instance_collection = near_protos[(ind, cat)]
            e.matrix_world = M
            counts[2] += 1
            near_bough_placed += len(tree_cache[('near', ind)].instances)
            target_o = e
        elif ci == 1:
            o = bpy.data.objects.new("vm_%d" % k, mid_meshes[ind])
            col_mid.objects.link(o)
            apply_cat(o, cat)
            o.matrix_world = M
            counts[1] += 1
            target_o = o
        else:
            o = bpy.data.objects.new("vf_%d" % k, far_meshes[ind])
            col_far.objects.link(o)
            apply_cat(o, cat)
            o.matrix_world = M
            counts[0] += 1
            target_o = o
        ll_all_b.objects.link(target_o)
        if is_near_ll:
            ll_near_r.objects.link(target_o)
            ll_near_b_open.objects.link(target_o)
            ll_skyfill_b.objects.link(target_o)
            n_ll_near += 1
            if dive_mask[k]:
                ll_near_b_dive.objects.link(target_o)
                n_ll_dive += 1
        else:
            ll_far_r.objects.link(target_o)
            n_ll_far += 1
    phase_t["tree_placement"] = time.perf_counter() - tph

    # ---- low plants, ground cover and young conifers within 80 m of target ----
    tph = time.perf_counter()
    protos = fp.build_protos()
    plant_protos = []
    for ki, kind in enumerate(fp.PLANT_KINDS):
        V, T, C = protos[kind]
        mesh = R._mesh_from_arrays(
            "valley_plant_%s" % kind, V, T,
            np.zeros(len(T), dtype=np.int16), C, [plants_mat])
        col = bpy.data.collections.new("valley_plant_proto_%s" % kind)
        o = bpy.data.objects.new("valley_plant_proto_obj_%s" % kind, mesh)
        col.objects.link(o)
        plant_protos.append(o)
        protos[kind] = col
    plants = fp.plant_instances(path_pts=pp_all, stream_b_fn=fv._stream_b)
    n_plants = 0
    for k, p in enumerate(plants):
        e = bpy.data.objects.new("vp_%d" % k, None)
        col_plants.objects.link(e)
        e.instance_type = 'COLLECTION'
        e.instance_collection = protos[p["kind"]]
        e.matrix_world = (Matrix.Translation((p["x"], p["y"], p["z"]))
                          @ Euler((0.0, 0.0, math.radians(p["yaw"])), 'XYZ').to_matrix().to_4x4()
                          @ Matrix.Scale(p["scale"], 4))
        e.color = (p["tint"][0], p["tint"][1], p["tint"][2], 1.0)
        ll_near_r.objects.link(e)
        ll_shaft_r.objects.link(e)
        n_plants += 1
    # young conifers 1-4 m outside the 5 m track
    sV0, sT0, sC0 = fp.sapling_proto()
    s_mesh = R._mesh_from_arrays(
        "valley_sapling", sV0, sT0,
        np.zeros(len(sT0), dtype=np.int16), sC0, [needle_mat])
    sap_proto = bpy.data.collections.new("valley_sapling_proto")
    sap_obj = bpy.data.objects.new("valley_sapling_proto_obj", s_mesh)
    sap_proto.objects.link(sap_obj)
    saplings = fp.sapling_instances(F, path_pts=pp_all)
    n_saplings = 0
    for k, sp in enumerate(saplings):
        e = bpy.data.objects.new("vs_%d" % k, None)
        col_saplings.objects.link(e)
        e.instance_type = 'COLLECTION'
        e.instance_collection = sap_proto
        e.matrix_world = (Matrix.Translation((sp["x"], sp["y"], sp["z"]))
                          @ Euler((0.0, 0.0, math.radians(sp["yaw"])), 'XYZ').to_matrix().to_4x4()
                          @ Matrix.Scale(sp["scale"], 4))
        e.color = (sp["tint"][0], sp["tint"][1], sp["tint"][2], 1.0)
        ll_near_r.objects.link(e)
        n_saplings += 1
    phase_t["plants_saplings"] = time.perf_counter() - tph

    # ---- clear any lamp animation and update view layer ----
    tph = time.perf_counter()
    for lo in (sun_near, sun_near_b, sun_far, skyfill, sun_unified, skyfill_unified, shaft_sun):
        try:
            lo.animation_data_clear()
            lo.data.animation_data_clear()
        except Exception:
            pass
    bpy.context.view_layer.update()
    phase_t["lights_no_anim_update"] = time.perf_counter() - tph
    t_build = time.perf_counter() - t_build0
    far_tri = [len(tree_cache[('far', i)].far_triangles) for i in range(len(ft.INDIVIDUALS))]
    mid_tri = [len(tree_cache[('mid', i)].far_triangles) for i in range(len(ft.INDIVIDUALS))]
    near_tri = [sum(len(ft._get_bough_mesh(inst.seed, 'full').triangles)
                    for inst in tree_cache[('near', i)].instances)
                + len(tree_cache[('near', i)].trunk_triangles)
                for i in range(len(ft.INDIVIDUALS))]
    uniq_tri = (len(tT) + len(sT) + len(cT) + sum(far_tri) + sum(mid_tri)
                + sum(len(tree_cache[('near', i)].trunk_triangles)
                      for i in range(len(ft.INDIVIDUALS)))
                + sum(len(ft._get_bough_mesh(sd, 'full').triangles)
                      for sd in ft.BOUGH_SEEDS) * 3)
    print("VALLEY BUILD: forest instances=%d (near %d, mid %d, far %d); "
          "near bough instances=%d; plants=%d; saplings=%d; unique triangles=%d; "
          "rendered triangles ~%.2fB; build %.2f s"
          % (counts[2] + counts[1] + counts[0], counts[2], counts[1], counts[0],
             near_bough_placed, n_plants, n_saplings, uniq_tri,
             (sum(far_tri) * counts[0] + sum(mid_tri) * counts[1]
              + sum(near_tri) * counts[2]) / 1e9, t_build), flush=True)
    print("BUILD PHASES: " + ", ".join("%s %.2fs" % (k, v)
                                       for k, v in phase_t.items()), flush=True)
    print("LIGHT LINKING: near receivers=%d trees(+near terrain/stream/plants/"
          "saplings); sun A blockers=%d trees+terrain/stream; sun B blockers="
          "%d trees<=30m; skyfill blockers=%d near trees only; far receivers="
          "%d trees(+far hill/stream/canopy, blockers all)"
          % (n_ll_near, n_ll_near, n_ll_dive, n_ll_near, n_ll_far), flush=True)
    collections = {
        "terrain": col_terrain, "stream": col_stream,
        "far_canopy": col_canopy, "far_trees": col_far,
        "mid_trees": col_mid, "near_trees": col_near,
        "plants": col_plants, "saplings": col_saplings, "lights": col_lights,
    }
    LAST.clear()
    LAST.update({
        "collections": collections, "camera": cam, "fog_nodes": fog_nodes,
        "fog_group": fog_group, "materials": {
            "needles": needle_mat, "dead_needles": dead_mat,
            "dead_bark": dead_bark_mat, "bark": bark_mat,
            "terrain": terrain_mat, "ground_near": ground_near_mat,
            "stream": water_mat, "plants": plants_mat},
        "counts": {"near": counts[2], "mid": counts[1], "far": counts[0],
                   "plants": n_plants, "saplings": n_saplings},
        "build_s": t_build, "phases": phase_t,
        "plant_protos": plant_protos,
        "dive_blockers": dblk,
        "light_linking": {
            "sun_near_a": sun_near, "sun_near_b": sun_near_b,
            "sun_far": sun_far, "skyfill": skyfill,
            "near_receivers": ll_near_r,
            "near_blockers_open": ll_near_b_open,
            "near_blockers_dive": ll_near_b_dive,
            "skyfill_blockers": ll_skyfill_b,
            "far_receivers": ll_far_r,
            "sun_unified": sun_unified,
            "skyfill_unified": skyfill_unified,
            "shaft_sun": shaft_sun,
            "shaft_receivers": ll_shaft_r,
            "all_blockers": ll_all_b},
    })
    return collections
