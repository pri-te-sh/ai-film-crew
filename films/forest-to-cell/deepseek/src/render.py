"""Small command-line renderer for the forest film assets.

Run inside Blender:
  $BLENDER -b --factory-startup --python-exit-code 1 --python src/render.py -- \
      --asset bough --out renders/f2 --res 1280x720 --samples 192 --device OPTIX

--set f2 (default) builds the three full boughs (seeds 11, 29, 47, dense
three-level needles) and their LIGHT versions (<=12,000 triangles each,
merged strips <=6 mm wide), prints triangle counts / top-view foliage
coverage, and renders to --out:
  * bough_top_1p6m.png            - seed 29 whole bough from above at 1.6 m
  * bough_40cm.png                - seed 29 at 40 cm
  * bough_60cm_backlit.png        - seed 29 seen from below against the sun at 60 cm
  * bough_1p6m_full_and_light.png - seed 29 light version beside the full one at 1.6 m

--set f1 renders the earlier asset-test views (three boughs side by side at
1.5 m and three 40 cm close-ups).

Light: bright warm morning sun from behind-left and above
(SUN_DIR=(-0.42, 0.60, 0.68)), soft cool sky fill from a large overhead area
light plus the grey world, background about 45% grey (linear 0.18 -> ~45%
display under AgX).  Needle material is deep green with a light underside,
roughness 0.60, mixed with Translucent BSDF (0.34) so edges glow when
backlit.  Bark is grey-brown rough Principled with procedural bump ridges.

--out may be a directory or a single .png path (first view, or --view).
SHARD=i/n or --shard i/n splits the views into n contiguous shards.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from forest_valley import out

BOUGH_SEEDS = (11, 29, 47)
HERO_SEED = 29
FOCAL_LENGTH_MM = 28.0
SENSOR_WIDTH_MM = 36.0

WIDE_TARGET = (0.0, 0.68, -0.07)
WIDE_DISTANCE = 1.5
WIDE_CAM_DIR = (0.0, -0.94, 0.34)
CLOSE_DISTANCE = 0.40
CLOSE_LENS_MM = 28.0
TOP_DISTANCE = 1.6
TOP_LENS_MM = 22.0
BELOW_DISTANCE = 0.60
BELOW_LENS_MM = 24.0
COMPARE_DISTANCE = 1.6
COMPARE_LENS_MM = 22.0

# Sun: warm morning sun from behind (north/+Y), left (west/-X) and above.
SUN_DIR = (-0.42, 0.60, 0.68)
SUN_ENERGY = 5.5
SUN_COLOR = (1.0, 0.84, 0.62)
SUN_ANGLE_DEG = 8.0
# Soft sky fill from a large area light overhead.
SKY_ENERGY = 120.0
SKY_COLOR = (0.78, 0.88, 1.0)
SKY_SIZE = 3.0
SKY_LOCATION = (0.0, 0.7, 2.2)
# Plain mid-grey background: linear 0.18 -> about 45% display grey under AgX.
BG_GREY_LINEAR = 0.18

# ---------------------------------------------------------------------------
# Tree scene constants (jobs/forest_3.sh)
# ---------------------------------------------------------------------------
TREE_SUN_DIR = (-0.52, 0.70, 0.36)      # warm low sun behind-left/above
TREE_SUN_ENERGY = 6.0
TREE_SUN_COLOR = (1.0, 0.80, 0.56)
TREE_SUN_ANGLE_DEG = 5.0
TREE_SKY_WORLD = (0.34, 0.43, 0.52)     # soft blue-grey sky light/background
TREE_FILL_ENERGY = 1.6                  # soft overhead sky fill sun
TREE_FILL_COLOR = (0.74, 0.86, 1.0)
TREE_FILL_ANGLE_DEG = 60.0
GROUND_COLOR = (0.085, 0.100, 0.062)


def _parse_res(res):
    s = str(res).lower().replace(" ", "")
    if "x" in s:
        a, b = s.split("x", 1)
    elif "," in s:
        a, b = s.split(",", 1)
    else:
        raise ValueError("--res must look like 1280x720")
    return int(a), int(b)


def _parse_shard(text):
    if not text:
        return None
    if "/" not in text:
        raise ValueError("SHARD must look like i/n")
    a, b = text.split("/", 1)
    i, n = int(a), int(b)
    if n < 1 or i < 1 or i > n:
        raise ValueError("SHARD must satisfy 1 <= i <= n")
    return i, n


def _get_input(node, names):
    for nm in names:
        try:
            if nm in node.inputs:
                return node.inputs[nm]
        except Exception:
            pass
    return None


def _set_input(node, names, value):
    sock = _get_input(node, names)
    if sock is not None:
        sock.default_value = value
        return True
    return False


def _make_materials():
    import bpy

    needle = bpy.data.materials.new("BoughNeedles")
    needle.use_nodes = True
    nt = needle.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (560, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (60, 110)
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans.location = (60, -230)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (330, 0)
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.location = (-260, 60)
    vc.layer_name = "Col"
    links = nt.links
    base_sock = _get_input(bsdf, ["Base Color"])
    if base_sock is not None:
        links.new(out(vc.outputs["Color"]), out(base_sock))
    _set_input(bsdf, ["Roughness"], 0.60)
    _set_input(bsdf, ["Metallic"], 0.0)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.32)
    _set_input(bsdf, ["Transmission Weight"], 0.0)
    trans_in = _get_input(trans, ["Color"])
    if trans_in is not None:
        links.new(out(vc.outputs["Color"]), out(trans_in))
    # plenty of light passes through thin needles => glowing edges backlit
    mix.inputs[0].default_value = 0.55
    links.new(out(bsdf.outputs[0]), out(mix.inputs[1]))
    links.new(out(trans.outputs[0]), out(mix.inputs[2]))
    links.new(out(mix.outputs[0]), out(_get_input(out_node, ["Surface"])))

    wood = bpy.data.materials.new("BoughWood")
    wood.use_nodes = True
    nt2 = wood.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    out2.location = (420, 0)
    bsdf2 = nt2.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf2.location = (60, 0)
    vc2 = nt2.nodes.new("ShaderNodeVertexColor")
    vc2.location = (-300, 60)
    vc2.layer_name = "Col"
    base2 = _get_input(bsdf2, ["Base Color"])
    if base2 is not None:
        nt2.links.new(out(vc2.outputs["Color"]), out(base2))
    _set_input(bsdf2, ["Roughness"], 0.90)
    _set_input(bsdf2, ["Metallic"], 0.0)
    _set_input(bsdf2, ["Specular IOR Level", "Specular"], 0.20)
    # fine vertical-ish bark ridges / roughness via procedural bump
    try:
        tc = nt2.nodes.new("ShaderNodeTexCoord")
        tc.location = (-560, -180)
        noise = nt2.nodes.new("ShaderNodeTexNoise")
        noise.location = (-340, -180)
        _set_input(noise, ["Scale"], 150.0)
        _set_input(noise, ["Detail"], 8.0)
        _set_input(noise, ["Roughness"], 0.65)
        bump = nt2.nodes.new("ShaderNodeBump")
        bump.location = (-120, -180)
        _set_input(bump, ["Strength"], 0.35)
        _set_input(bump, ["Distance"], 0.0015)
        vec_out = tc.outputs.get("Object") or tc.outputs[0]
        nt2.links.new(out(vec_out), out(_get_input(noise, ["Vector"])))
        fac_out = noise.outputs.get("Fac") or noise.outputs[0]
        nt2.links.new(out(fac_out), out(_get_input(bump, ["Height"])))
        nrm_in = _get_input(bsdf2, ["Normal"])
        if nrm_in is not None:
            nt2.links.new(out(bump.outputs[0]), out(nrm_in))
    except Exception as e:
        print("warning: bark bump setup skipped:", e)
    nt2.links.new(out(bsdf2.outputs[0]), out(_get_input(out2, ["Surface"])))
    return needle, wood


def _setup_world(scene):
    import bpy

    world = bpy.data.worlds.new("BoughWorld")
    world.use_nodes = True
    scene.world = world
    nt = world.node_tree
    bg = None
    for node in nt.nodes:
        if node.type == 'BACKGROUND':
            bg = node
            break
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        out_node = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(out(bg.outputs[0]), out(out_node.inputs[0]))
    g = BG_GREY_LINEAR
    bg.inputs["Color"].default_value = (g, g, g, 1.0)
    bg.inputs["Strength"].default_value = 1.0


def _setup_sun(scene):
    import bpy
    from mathutils import Vector

    data = bpy.data.lights.new("MorningSun", type='SUN')
    data.energy = SUN_ENERGY
    data.color = SUN_COLOR
    data.angle = math.radians(SUN_ANGLE_DEG)
    obj = bpy.data.objects.new("MorningSun", data)
    scene.collection.objects.link(obj)
    v = Vector(SUN_DIR)
    v.normalize()
    obj.rotation_euler = v.to_track_quat('Z', 'Y').to_euler()
    return obj


def _setup_sky(scene):
    import bpy

    try:
        data = bpy.data.lights.new("SkyFill", type='AREA')
        data.shape = 'DISK'
        data.size = SKY_SIZE
        data.energy = SKY_ENERGY
        data.color = SKY_COLOR
        obj = bpy.data.objects.new("SkyFill", data)
        scene.collection.objects.link(obj)
        obj.location = SKY_LOCATION
        obj.rotation_euler = (0.0, 0.0, 0.0)  # points down
        return obj
    except Exception as e:
        print("warning: sky fill light setup skipped:", e)
        return None


def _setup_camera(scene):
    import bpy

    cam_data = bpy.data.cameras.new("RenderCam")
    cam_data.lens = FOCAL_LENGTH_MM
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.clip_start = 0.005
    cam_data.clip_end = 6000.0
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_blades = 7
    cam = bpy.data.objects.new("RenderCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def _aim_camera(cam, pos, target, focus_distance, fstop, lens_mm,
                look_down=False):
    from mathutils import Vector

    cam.data.lens = float(lens_mm)
    cam.data.clip_end = 6000.0
    cam.data.clip_start = max(0.005, min(5.0, float(focus_distance) * 0.01))
    cam.location = Vector(pos)
    if look_down:
        # straight down: image X = world X, image Y = world Y
        cam.rotation_euler = (0.0, 0.0, 0.0)
    else:
        direction = Vector(target) - Vector(pos)
        cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    cam.data.dof.focus_distance = float(focus_distance)
    cam.data.dof.aperture_fstop = float(fstop)


def _setup_cycles(scene, samples, device):
    import bpy

    scene.render.engine = 'CYCLES'
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    except Exception as e:
        print("warning: could not set denoiser:", e)
    try:
        # Albedo only: including normal leaves grain in blurred areas.
        scene.cycles.denoising_input_passes = 'RGB_ALBEDO'
    except Exception as e:
        print("warning: could not set denoising_input_passes:", e)
    try:
        scene.cycles.denoising_prefilter = 'ACCURATE'
    except Exception:
        pass
    try:
        scene.cycles.use_adaptive_sampling = False
    except Exception:
        pass
    try:
        scene.render.use_motion_blur = False
    except Exception:
        pass
    # speed: low bounce counts, no caustics, no light tree (only sun + sky)
    try:
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 3
        scene.cycles.transparent_max_bounces = 6
        scene.cycles.volume_bounces = 0
        scene.cycles.caustics_reflective = False
        scene.cycles.caustics_refractive = False
        scene.cycles.use_light_tree = False
    except Exception as e:
        print("warning: cycles speed settings:", e, flush=True)

    dev = (device or "OPTIX").upper()
    if dev == 'CPU':
        scene.cycles.device = 'CPU'
    else:
        scene.cycles.device = 'GPU'
        try:
            prefs = bpy.context.preferences.addons['cycles'].preferences
            want = (dev if dev in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI')
                    else 'OPTIX')
            try:
                prefs.compute_device_type = want
            except Exception as e:
                print("warning: compute_device_type", want, "failed:", e)
                prefs.compute_device_type = 'OPTIX'
            prefs.get_devices()
            any_gpu = False
            for d in prefs.devices:
                if d.type != 'CPU':
                    d.use = True
                    any_gpu = True
                else:
                    d.use = False
            if not any_gpu:
                print("warning: no GPU device found, falling back to CPU")
                scene.cycles.device = 'CPU'
        except Exception as e:
            print("warning: GPU device setup failed, falling back to CPU:", e)
            scene.cycles.device = 'CPU'
    print("Cycles device: %s (requested %s), samples %d, "
          "denoise OIDN RGB_ALBEDO" % (scene.cycles.device, device, samples))


def _setup_color(scene):
    try:
        scene.view_settings.view_transform = 'AgX'
    except Exception:
        pass
    try:
        scene.view_settings.look = 'None'
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    try:
        scene.display_settings.display_device = 'sRGB'
    except Exception:
        pass


def _print_bough_stats(bough):
    s = bough.stats
    extra = ""
    if s['version'] == 'light':
        mf = s.get('mean_albedo_top_full', (0, 0, 0))
        ml = s['mean_albedo_top']
        d = s.get('mean_albedo_top_diff_pct', (0, 0, 0))
        extra = (" | mean albedo full(%.4f,%.4f,%.4f) light(%.4f,%.4f,%.4f) "
                 "diff(%.2f%%,%.2f%%,%.2f%%) brightness%+.2f%%"
                 % (mf[0], mf[1], mf[2], ml[0], ml[1], ml[2],
                    d[0], d[1], d[2], s.get('mean_brightness_diff_pct', 0.0)))
    print("bough seed %d [%s]: length %.3f m, triangles %d, needles %d, "
          "ribbons %d, primaries %d, small twigs %d, dead %d (%.1f%%), "
          "needle len %.2f-%.2f mm, width %.2f-%.2f mm, top coverage %.1f%%%s"
          % (s['seed'], s['version'], s['length_m'], s['n_triangles'],
             s['n_needles'], s['n_strips'], s['n_primary_twigs'],
             s['n_secondary_twigs'], s['n_dead_twigs'],
             s['dead_twig_fraction'] * 100.0,
             s['needle_length_min_mm'], s['needle_length_max_mm'],
             s['needle_width_min_mm'], s['needle_width_max_mm'],
             s['coverage_top'] * 100.0, extra))


def _render_asset_bough(args):
    import bpy
    from mathutils import Vector, Euler

    import forest_conifer as fc

    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    W, H = _parse_res(args.res)
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0

    _setup_cycles(scene, args.samples, args.device)
    _setup_color(scene)
    _setup_world(scene)
    _setup_sun(scene)
    _setup_sky(scene)
    cam = _setup_camera(scene)
    needle_mat, wood_mat = _make_materials()

    view_set = args.set
    objects = []          # objects used in the shot(s)
    obj_by_seed_ver = {}

    if view_set == 'f1':
        # original three-bough asset check views
        placements = [
            (-0.50, 0.0, 0.0, -6.0, 1.5),
            (0.00, 0.0, 0.0, 0.0, 0.0),
            (0.50, 0.0, 0.0, 6.0, -1.5),
        ]
        f1_boughs = []
        for i, seed in enumerate(BOUGH_SEEDS):
            t0 = time.perf_counter()
            bough = fc.build_bough(seed)
            f1_boughs.append(bough)
            _print_bough_stats(bough)
            print("  build %.2f s" % (time.perf_counter() - t0))
            obj = fc.to_blender_mesh(bough, name="bough_%d" % seed,
                                     materials=[needle_mat, wood_mat])
            x, y, z, yaw, roty = placements[i]
            obj.location = (x, y, z)
            obj.rotation_euler = Euler((0.0, math.radians(roty),
                                        math.radians(yaw)), 'XYZ')
            obj_by_seed_ver[(seed, 'full')] = obj
            objects.append(obj)
        total_tris = sum(len(o.data.polygons) for o in objects)
        print("total mesh triangles: %d" % total_tris)
        bpy.context.view_layer.update()
        cdir = Vector(WIDE_CAM_DIR)
        cdir.normalize()
        wide_cam = Vector(WIDE_TARGET) + cdir * WIDE_DISTANCE
        views = [{
            "name": "wide", "filename": "bough_1p5m_three.png",
            "visible": list(range(len(objects))),
            "transforms": {j: None for j in range(len(objects))},
            "cam": tuple(wide_cam), "target": WIDE_TARGET,
            "distance": WIDE_DISTANCE, "fstop": 8.0, "lens": 28.0,
            "look_down": False,
        }]
        for i, seed in enumerate(BOUGH_SEEDS):
            obj = objects[i]
            bstat = f1_boughs[i].stats
            hp = Vector(bstat["hero_point"])
            sp = Vector(bstat["hero_stem"])
            hw = obj.matrix_world @ hp
            sw = obj.matrix_world @ sp
            tgt = hw * 0.72 + sw * 0.28
            side = float(bstat["hero_side"])
            off_local = Vector((0.24 * side, -0.86, 0.45))
            off_local.normalize()
            off_world = obj.matrix_world.to_3x3() @ off_local
            off_world.normalize()
            cp = tgt + off_world * CLOSE_DISTANCE
            views.append({
                "name": "close%d" % seed,
                "filename": "bough_40cm_seed%d.png" % seed,
                "visible": [i],
                "transforms": {j: None for j in range(len(objects))},
                "cam": tuple(cp), "target": tuple(tgt),
                "distance": CLOSE_DISTANCE, "fstop": 5.6,
                "lens": 28.0, "look_down": False,
            })
    else:
        # f2: build all full + light geometries for stats/budgets, mesh only
        # the hero seed used by these views.
        geoms = {}
        for seed in BOUGH_SEEDS:
            for light in (False, True):
                t0 = time.perf_counter()
                bg = fc.build_bough(seed, light=light)
                _print_bough_stats(bg)
                print("  build %.2f s" % (time.perf_counter() - t0))
                geoms[(seed, light)] = bg
        for light in (False, True):
            if light:
                n = len(geoms[(HERO_SEED, True)].triangles)
                assert n <= 12000, "light bough over triangle budget"
            obj = fc.to_blender_mesh(
                geoms[(HERO_SEED, light)],
                name="bough_%d_%s" % (HERO_SEED, "light" if light else "full"),
                materials=[needle_mat, wood_mat])
            obj_by_seed_ver[(HERO_SEED, 'light' if light else 'full')] = obj
            objects.append(obj)
        full_obj = obj_by_seed_ver[(HERO_SEED, 'full')]
        light_obj = obj_by_seed_ver[(HERO_SEED, 'light')]
        full_b = geoms[(HERO_SEED, False)]
        L = full_b.stats["length_m"]
        print("hero mesh triangles: full %d, light %d (total %d)"
              % (len(full_obj.data.polygons), len(light_obj.data.polygons),
                 len(full_obj.data.polygons) + len(light_obj.data.polygons)))
        bpy.context.view_layer.update()

        # object index 0 = full seed29, index 1 = light seed29
        id_euler = (0.0, 0.0, 0.0)
        # 1) whole bough from above at 1.6 m: bough length along world X
        top_rot = (0.0, 0.0, math.radians(90.0))
        top_target = Vector((-L * 0.5, 0.0, -0.06))
        top_cam = top_target + Vector((0.0, 0.0, TOP_DISTANCE))
        # 2) 40 cm close-up at hero twig
        hp = Vector(full_b.stats["hero_point"])
        sp = Vector(full_b.stats["hero_stem"])
        side = float(full_b.stats["hero_side"])
        close_target = hp * 0.72 + sp * 0.28
        off = Vector((0.24 * side, -0.86, 0.45))
        off.normalize()
        close_cam = close_target + off * CLOSE_DISTANCE
        # 3) 60 cm from below, backlit
        below_target = Vector((0.0, L * 0.55, -0.10))
        below_dir = Vector((0.18, -0.42, -0.89))
        below_dir.normalize()
        below_cam = below_target + below_dir * BELOW_DISTANCE
        # 4) light beside full at 1.6 m
        comp_target = Vector((0.0, 0.66, -0.07))
        cdir = Vector((0.0, -0.94, 0.34))
        cdir.normalize()
        comp_cam = comp_target + cdir * COMPARE_DISTANCE

        # transforms: list per object index (loc, euler)
        def tf(loc, rot):
            return (tuple(loc), rot)
        views = [
            {
                "name": "top", "filename": "bough_top_1p6m.png",
                "visible": [0],
                "transforms": {0: tf((0, 0, 0), top_rot), 1: tf((0, 0, 0), id_euler)},
                "cam": tuple(top_cam), "target": tuple(top_target),
                "distance": TOP_DISTANCE, "fstop": 8.0, "lens": TOP_LENS_MM,
                "look_down": True,
            },
            {
                "name": "close", "filename": "bough_40cm.png",
                "visible": [0],
                "transforms": {0: tf((0, 0, 0), id_euler), 1: tf((0, 0, 0), id_euler)},
                "cam": tuple(close_cam), "target": tuple(close_target),
                "distance": CLOSE_DISTANCE, "fstop": 5.6,
                "lens": CLOSE_LENS_MM, "look_down": False,
            },
            {
                "name": "below", "filename": "bough_60cm_backlit.png",
                "visible": [0],
                "transforms": {0: tf((0, 0, 0), id_euler), 1: tf((0, 0, 0), id_euler)},
                "cam": tuple(below_cam), "target": tuple(below_target),
                "distance": BELOW_DISTANCE, "fstop": 5.6,
                "lens": BELOW_LENS_MM, "look_down": False,
            },
            {
                "name": "compare",
                "filename": "bough_1p6m_full_and_light.png",
                "visible": [0, 1],
                "transforms": {0: tf((-0.42, 0, 0), id_euler),
                               1: tf((0.42, 0, 0), id_euler)},
                "cam": tuple(comp_cam), "target": tuple(comp_target),
                "distance": COMPARE_DISTANCE, "fstop": 8.0,
                "lens": COMPARE_LENS_MM, "look_down": False,
            },
        ]

    out_dir = args.out
    ext = os.path.splitext(out_dir)[1].lower()
    single_file = ext in (".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff")
    if single_file:
        if args.view:
            views = [v for v in views if v["name"] == args.view]
            if not views:
                raise ValueError("unknown --view %s" % args.view)
        else:
            views = [views[0]]
    else:
        os.makedirs(out_dir, exist_ok=True)

    shard = _parse_shard(args.shard)
    if shard is not None:
        si, sn = shard
        total = len(views)
        a = (si - 1) * total // sn
        b = si * total // sn
        views = views[a:b]
        print("SHARD %d/%d: rendering views %d..%d of %d"
              % (si, sn, a, b - 1, total))

    for view in views:
        # apply per-view object transforms
        for j, obj in enumerate(objects):
            if j in view["transforms"] and view["transforms"][j] is not None:
                loc, rot = view["transforms"][j]
                obj.location = loc
                obj.rotation_euler = Euler(rot, 'XYZ')
            obj.hide_render = (j not in view["visible"])
        bpy.context.view_layer.update()
        _aim_camera(cam, view["cam"], view["target"], view["distance"],
                    view["fstop"], view["lens"], view.get("look_down", False))
        if single_file:
            path = out_dir
        else:
            path = os.path.join(out_dir, view["filename"])
        scene.render.filepath = path
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        secs = time.perf_counter() - t0
        print("RENDERED %s (%dx%d, %d samples, device %s, lens %.0fmm): %.2f s"
              % (path, W, H, int(args.samples), args.device, view["lens"], secs))


# ---------------------------------------------------------------------------
# Tree asset (--asset tree --set f3)
# ---------------------------------------------------------------------------
def _make_ground_material():
    import bpy

    m = bpy.data.materials.new("PlainGround")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (260, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    _set_input(bsdf, ["Base Color"], (GROUND_COLOR[0], GROUND_COLOR[1],
                                     GROUND_COLOR[2], 1.0))
    _set_input(bsdf, ["Roughness"], 0.96)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.15)
    nt.links.new(out(bsdf.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_cone_material():
    """Opaque dark green inner-cone material for far trees (blocks sky)."""
    import bpy

    m = bpy.data.materials.new("FarInnerCone")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.location = (-240, 0)
    vc.layer_name = "Col"
    base = _get_input(bsdf, ["Base Color"])
    if base is not None:
        nt.links.new(out(vc.outputs["Color"]), out(base))
    _set_input(bsdf, ["Roughness"], 0.92)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.12)
    nt.links.new(out(bsdf.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_bark_material():
    """Detailed spruce bark: vertex colours (plates/furrows/lichen/moss) plus
    fine-scale procedural bump on top."""
    import bpy

    m = bpy.data.materials.new("TreeBark")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (440, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.location = (-300, 80)
    vc.layer_name = "Col"
    base = _get_input(bsdf, ["Base Color"])
    if base is not None:
        nt.links.new(out(vc.outputs["Color"]), out(base))
    _set_input(bsdf, ["Roughness"], 0.92)
    _set_input(bsdf, ["Metallic"], 0.0)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.18)
    try:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-620, -220)
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.location = (-360, -220)
        _set_input(noise, ["Scale"], 120.0)
        _set_input(noise, ["Detail"], 10.0)
        _set_input(noise, ["Roughness"], 0.72)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (-100, -220)
        _set_input(bump, ["Strength"], 0.50)
        _set_input(bump, ["Distance"], 0.004)
        vec_out = tc.outputs.get("Object") or tc.outputs[0]
        nt.links.new(out(vec_out), out(_get_input(noise, ["Vector"])))
        fac_out = noise.outputs.get("Fac") or noise.outputs[0]
        nt.links.new(out(fac_out), out(_get_input(bump, ["Height"])))
        nrm_in = _get_input(bsdf, ["Normal"])
        if nrm_in is not None:
            nt.links.new(out(bump.outputs[0]), out(nrm_in))
    except Exception as e:
        print("warning: tree bark bump setup skipped:", e)
    nt.links.new(out(bsdf.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _mesh_from_arrays(name, verts, tris, mats, colors, materials):
    import bpy

    mesh = bpy.data.meshes.new(name + "_mesh")
    faces = [tuple(int(v) for v in t) for t in tris]
    mesh.from_pydata(verts.tolist(), [], faces, shade_flat=False)
    mesh.update()
    if len(faces) > 0:
        col_attr = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'CORNER')
        rgba = np.ones((len(faces) * 3, 4), dtype=np.float32)
        rgba[:, :3] = np.repeat(colors[:, :3].astype(np.float32), 3, axis=0)
        col_attr.data.foreach_set("color", rgba.ravel())
        for m in materials:
            mesh.materials.append(m)
        mesh.polygons.foreach_set("material_index", mats.astype(np.int32).tolist())
        mesh.update()
    return mesh


def _setup_tree_world(scene):
    import bpy

    world = bpy.data.worlds.new("TreeSky")
    world.use_nodes = True
    scene.world = world
    nt = world.node_tree
    bg = None
    for node in nt.nodes:
        if node.type == 'BACKGROUND':
            bg = node
            break
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        out_node = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(out(bg.outputs[0]), out(out_node.inputs[0]))
    bg.inputs["Color"].default_value = (TREE_SKY_WORLD[0], TREE_SKY_WORLD[1],
                                        TREE_SKY_WORLD[2], 1.0)
    bg.inputs["Strength"].default_value = 1.0


def _setup_tree_lights(scene):
    import bpy
    from mathutils import Vector

    sun_data = bpy.data.lights.new("WarmLowSun", type='SUN')
    sun_data.energy = TREE_SUN_ENERGY
    sun_data.color = TREE_SUN_COLOR
    sun_data.angle = math.radians(TREE_SUN_ANGLE_DEG)
    sun = bpy.data.objects.new("WarmLowSun", sun_data)
    scene.collection.objects.link(sun)
    v = Vector(TREE_SUN_DIR)
    v.normalize()
    sun.rotation_euler = v.to_track_quat('Z', 'Y').to_euler()

    fill_data = bpy.data.lights.new("SkyFillSun", type='SUN')
    fill_data.energy = TREE_FILL_ENERGY
    fill_data.color = TREE_FILL_COLOR
    fill_data.angle = math.radians(TREE_FILL_ANGLE_DEG)
    fill = bpy.data.objects.new("SkyFillSun", fill_data)
    scene.collection.objects.link(fill)
    fill.rotation_euler = (0.0, 0.0, 0.0)  # points straight down


def _make_ground(scene, size=2200.0):
    import bpy

    mat = _make_ground_material()
    r = size * 0.5
    verts = [(-r, -r, 0.0), (r, -r, 0.0), (r, r, 0.0), (-r, r, 0.0)]
    mesh = bpy.data.meshes.new("Ground")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new("Ground", mesh)
    scene.collection.objects.link(obj)
    return obj


def _world_matrix(x, y, z, yaw_deg=0.0, scale=1.0):
    from mathutils import Matrix, Euler
    return (Matrix.Translation((x, y, z))
            @ Euler((0.0, 0.0, math.radians(yaw_deg)), 'XYZ').to_matrix().to_4x4()
            @ Matrix.Scale(scale, 4))


def _render_asset_tree(args):
    import bpy
    from mathutils import Vector, Matrix
    import forest_conifer as fc
    import forest_trees as ft

    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    W, H = _parse_res(args.res)
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    _setup_cycles(scene, args.samples, args.device)
    _setup_color(scene)
    _setup_tree_world(scene)
    _setup_tree_lights(scene)
    cam = _setup_camera(scene)
    needle_mat, wood_mat = _make_materials()
    bark_mat = _make_bark_material()
    ground = _make_ground(scene)

    t_build0 = time.perf_counter()
    tree_cache = {}
    for cls in ('near', 'mid', 'far'):
        for ind in range(len(ft.INDIVIDUALS)):
            tree_cache[(cls, ind)] = ft.build_tree(ind, cls)
    t_gen = time.perf_counter() - t_build0

    t_assets0 = time.perf_counter()
    bough_cols = {}
    bough_mesh_tris = {}
    for seed in ft.BOUGH_SEEDS:
        b = ft._get_bough_mesh(seed, 'full')
        bough_mesh_tris[seed] = int(len(b.triangles))
        for grp in (-1, 0, 1):
            b2 = b if grp == 0 else b._replace(
                face_color=ft._hue_shift_array(b.face_color, grp))
            col = bpy.data.collections.new("bough_full_%d_%d" % (seed, grp))
            fc.to_blender_mesh(b2, name="bough_asset_%d_%d" % (seed, grp),
                               materials=[needle_mat, wood_mat], collection=col)
            bough_cols[(seed, grp)] = col
    t_assets = time.perf_counter() - t_assets0

    def hue_group(ind):
        u = float(ft.INDIVIDUALS[ind].get('hue_shift', 0.0))
        return -1 if u <= -0.5 else (1 if u >= 0.5 else 0)

    for cls in ('near', 'mid', 'far'):
        tds = [tree_cache[(cls, ind)] for ind in range(len(ft.INDIVIDUALS))]
        tris = [td.stats.get('n_triangles', td.stats.get('rendered_triangles_total', 0))
                for td in tds]
        insts = [td.stats.get('instances', 0) for td in tds]
        trunk_tris = [td.stats.get('trunk_triangles', 0) for td in tds]
        print("CLASS %s: individuals=%d, triangles/tree=%d..%d, instances/tree=%d..%d, "
              "trunk triangles=%d..%d"
              % (cls.upper(), len(tds), min(tris), max(tris), min(insts), max(insts),
                 min(trunk_tris), max(trunk_tris)), flush=True)
        if cls == 'near':
            print("  near: full bough meshes (3 shared, 3 hue variants): %s tris each; "
                  "boughs/tree=%d..%d; near trunk ids0-3 512 sides/4 mm steps lowest 3 m, 160 above; ids4-5 160 sides/1.5 cm lowest 6 m"
                  % ("/".join(str(bough_mesh_tris[s]) for s in ft.BOUGH_SEEDS),
                     min(td.stats['bough_instances'] for td in tds),
                     max(td.stats['bough_instances'] for td in tds)), flush=True)
        else:
            bt = [ft._get_bough_mesh(sd, cls).stats['n_triangles'] for sd in ft.BOUGH_SEEDS]
            print("  %s: one joined mesh per individual; boughs=%d..%d tris each"
                  % (cls, min(bt), max(bt)), flush=True)
        min_z = min(td.checks['trunk_min_z'] for td in tds)
        print("  %s checks: min trunk z=%+.3f m (ground OK=%s), min trunk hidden "
              "top60=%.1f%%, leader=%.2f-%.2fm, fifth cover class mean=%s"
              % (cls, min_z, all(td.checks['trunk_ground_ok'] for td in tds),
                 min(td.checks['trunk_hidden_top60'] for td in tds) * 100.0,
                 min(td.checks['leader_len_m'] for td in tds),
                 max(td.checks['leader_len_m'] for td in tds),
                 "/".join("%.1f" % (100.0 * sum(td.checks['fifth_coverage'][k]
                                                for td in tds) / len(tds))
                          for k in range(5))), flush=True)
    print("BUILD TIME: tree skeletons+checks %.2f s, near bough meshes/collections "
          "%.2f s, total %.2f s" % (t_gen, t_assets, t_gen + t_assets), flush=True)

    mesh_cache = {}
    def get_trunk_mesh(td):
        key = ('trunk', td.cls, td.individual)
        if key not in mesh_cache:
            mesh_cache[key] = _mesh_from_arrays(
                "trunk_%s_%d" % (td.cls, td.individual),
                td.trunk_vertices, td.trunk_triangles,
                td.trunk_face_material, td.trunk_face_color, [bark_mat])
        return mesh_cache[key]

    def get_joined_mesh(td):
        key = ('joined', td.cls, td.individual)
        if key not in mesh_cache:
            mesh_cache[key] = _mesh_from_arrays(
                "%s_tree_%d" % (td.cls, td.individual),
                td.far_vertices, td.far_triangles,
                td.far_face_material, td.far_face_color,
                [needle_mat, bark_mat])
        return mesh_cache[key]

    temp_objs = []
    def clear_temp():
        for obj in list(temp_objs):
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
        temp_objs.clear()

    def place_tree(cls, ind, world_mat, tag="", include_boughs=True):
        td = tree_cache[(cls, ind)]
        if cls in ('mid', 'far'):
            obj = bpy.data.objects.new("%s_%d_%s" % (cls, ind, tag), get_joined_mesh(td))
            scene.collection.objects.link(obj)
            obj.matrix_world = world_mat
            temp_objs.append(obj)
            return
        tobj = bpy.data.objects.new("trunk_near_%d_%s" % (ind, tag), get_trunk_mesh(td))
        scene.collection.objects.link(tobj)
        tobj.matrix_world = world_mat
        temp_objs.append(tobj)
        if not include_boughs:
            return
        grp = hue_group(ind)
        for k, inst in enumerate(td.instances):
            e = bpy.data.objects.new("bough_near_%d_%s_%d" % (ind, tag, k), None)
            scene.collection.objects.link(e)
            e.instance_type = 'COLLECTION'
            e.instance_collection = bough_cols[(inst.seed, grp)]
            e.matrix_world = world_mat @ Matrix(inst.matrix.tolist())
            temp_objs.append(e)

    views = []
    H0 = tree_cache[('near', 0)].height
    tgt = Vector((0.0, 0.0, H0 * 0.49))
    cdir = Vector((0.28, -0.94, 0.18)); cdir.normalize()
    nw_view = {
        "name": "near_whole", "filename": "near_whole.png",
        "trees": [('near', 0, _world_matrix(0, 0, 0, 0, 1.0))],
        "cam": tuple(tgt + cdir * 40.0), "target": tuple(tgt),
        "distance": 40.0, "fstop": 11.0, "lens": 25.0,
    }
    views.append(dict(nw_view, set="f4"))
    views.append(dict(nw_view, set="f3"))
    crown_view = {
        "name": "near_crown", "filename": "near_crown.png",
        "trees": [('near', 0, _world_matrix(-8.0, 0.5, 0, 12.0, 1.0)),
                  ('near', 1, _world_matrix(0.0, -1.0, 0, 200.0, 1.0)),
                  ('near', 4, _world_matrix(8.0, 0.8, 0, 95.0, 1.0))],
        "cam": (0.0, -6.93, 37.0), "target": (0.0, 0.0, 24.0),
        "distance": 14.7, "fstop": 8.0, "lens": 18.0,
    }
    views.append(dict(crown_view, set="f4"))
    views.append(dict(crown_view, set="f3"))
    tgt_t = Vector((0.0, 0.0, 0.95))
    cdir_t = Vector((0.35, -0.92, 0.19)); cdir_t.normalize()
    trunk_view = {
        "name": "near_trunk", "filename": "near_trunk.png",
        "trees": [('near', 2, _world_matrix(0, 0, 0, 0, 1.0))],
        "cam": tuple(tgt_t + cdir_t * 4.0), "target": tuple(tgt_t),
        "distance": 4.0, "fstop": 5.6, "lens": 24.0, "boughs": False,
    }
    views.append(dict(trunk_view, set="f4"))
    views.append(dict(trunk_view, set="f3"))
    desc2 = ft.INDIVIDUALS[2]
    cx, cy, cz = ft._trunk_center(desc2, 1.1)
    r1 = ft._trunk_base_radius(desc2, 1.1)
    db = Vector((0.35, -0.92, 0.10)); db.normalize()
    dh = Vector((db.x, db.y, 0.0)); dh.normalize()
    bark_tgt = Vector((cx + dh.x * (r1 + 0.004), cy + dh.y * (r1 + 0.004), 1.1))
    bark_cam = bark_tgt + db * 1.2
    views.append({
        "set": "f4", "name": "bark_1m", "filename": "bark_1m.png",
        "trees": [('near', 2, _world_matrix(0, 0, 0, 0, 1.0))],
        "cam": tuple(bark_cam), "target": tuple(bark_tgt),
        "distance": 1.2, "fstop": 8.0, "lens": 85.0, "boughs": False,
    })
    H1 = tree_cache[('near', 0)].height
    tgt_at = (0.0, 0.0, H1 * 0.50)
    views.append({
        "set": "f4", "name": "all_three", "filename": "all_three.png",
        "trees": [('near', 0, _world_matrix(-12.0, 0.0, 0, 0.0, 1.0)),
                  ('mid', 0, _world_matrix(0.0, 0.0, 0, 0.0, 1.0)),
                  ('far', 0, _world_matrix(12.0, 0.0, 0, 0.0, 1.0))],
        "cam": (0.0, -60.0, 12.0), "target": tgt_at,
        "distance": 60.4, "fstop": 11.0, "lens": 35.0,
    })
    rng_g = __import__('random').Random(2024)
    trees_g = []
    grid = [(ix, iy) for ix in range(-4, 5) for iy in range(-4, 5)]
    rng_g.shuffle(grid)
    for count, (ix, iy) in enumerate(grid[:60]):
        px = ix * 5.6 + rng_g.uniform(-1.6, 1.6)
        py = iy * 5.6 + rng_g.uniform(-1.6, 1.6)
        ind = rng_g.randrange(len(ft.INDIVIDUALS))
        yaw = rng_g.uniform(0.0, 360.0)
        sc = rng_g.uniform(0.88, 1.12)
        trees_g.append(('far', ind, _world_matrix(px, py, 0.0, yaw, sc)))
    fg_view = {
        "name": "far_group", "filename": "far_group.png",
        "trees": trees_g,
        "cam": (0.0, -173.2, 100.0), "target": (0.0, 0.0, 12.0),
        "distance": 200.0, "fstop": 11.0, "lens": 60.0,
    }
    views.append(dict(fg_view, set="f4"))
    views.append(dict(fg_view, set="f3"))
    H4 = tree_cache[('near', 4)].height
    tgt4 = Vector((0.0, 0.0, H4 * 0.55))
    cdir4 = Vector((0.0, -0.99, 0.12)); cdir4.normalize()
    views.append({
        "set": "f3", "name": "mid_vs_near", "filename": "mid_vs_near.png",
        "trees": [('near', 4, _world_matrix(-4.0, 0.0, 0, 0.0, 1.0)),
                  ('mid', 4, _world_matrix(4.0, 0.0, 0, 0.0, 1.0))],
        "cam": tuple(tgt4 + cdir4 * 30.0), "target": tuple(tgt4),
        "distance": 30.0, "fstop": 8.0, "lens": 24.0,
    })
    H5 = tree_cache[('mid', 0)].height
    tgt5 = Vector((0.0, 0.0, H5 * 0.50))
    views.append({
        "set": "f3", "name": "far_vs_mid", "filename": "far_vs_mid.png",
        "trees": [('far', 0, _world_matrix(-8.5, 0.0, 0, 0.0, 1.0)),
                  ('mid', 0, _world_matrix(8.5, 0.0, 0, 0.0, 1.0))],
        "cam": (-6.0, -149.8, 11.0), "target": tuple(tgt5),
        "distance": 150.0, "fstop": 8.0, "lens": 90.0,
    })
    rng_w = __import__('random').Random(404)
    cand = []
    for ix in range(-4, 5):
        for iy in range(-1, 10):
            px = ix * 4.8 + rng_w.uniform(-1.7, 1.7)
            py = iy * 4.8 + rng_w.uniform(-1.5, 1.5) - 2.0
            if math.hypot(px, py) < 3.2:
                continue
            cand.append((px, py))
    rng_w.shuffle(cand)
    cand = cand[:85]
    cand.sort(key=lambda q: q[0] * q[0] + q[1] * q[1])
    trees_w = []
    for i, (px, py) in enumerate(cand):
        cls_w = 'near' if i < 25 else 'mid'
        ind = rng_w.randrange(len(ft.INDIVIDUALS))
        yaw = rng_w.uniform(0.0, 360.0)
        sc = rng_w.uniform(0.92, 1.08)
        trees_w.append((cls_w, ind, _world_matrix(px, py, 0.0, yaw, sc)))
    views.append({
        "set": "f4", "name": "wood_inside", "filename": "wood_inside.png",
        "trees": trees_w,
        "cam": (0.0, 0.0, 1.2), "target": (0.0, 12.0, 2.0),
        "distance": 8.0, "fstop": 5.6, "lens": 24.0,
    })

    out_dir = args.out
    ext = os.path.splitext(out_dir)[1].lower()
    single_file = ext in (".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff")
    if args.set == "f5":
        wanted = {"near_whole", "all_three", "bark_1m", "near_trunk"}
        views = [v for v in views if v.get("set") == "f4" and v["name"] in wanted]
    elif args.set == "f6":
        wanted = {"near_trunk", "bark_1m"}
        views = [v for v in views if v.get("set") == "f4" and v["name"] in wanted]
    else:
        views = [v for v in views if v.get("set", "f4") == (args.set or "f4")]
    if single_file:
        if args.view:
            views = [v for v in views if v["name"] == args.view]
            if not views:
                raise ValueError("unknown --view %s" % args.view)
        else:
            views = [views[0]]
    else:
        os.makedirs(out_dir, exist_ok=True)
    shard = _parse_shard(args.shard)
    if shard is not None:
        si, sn = shard
        total = len(views)
        a0 = (si - 1) * total // sn
        b0 = si * total // sn
        views = views[a0:b0]
        print("SHARD %d/%d: rendering views %d..%d of %d"
              % (si, sn, a0, b0 - 1, total), flush=True)
    for view in views:
        clear_temp()
        for ti, (cls, ind, wm) in enumerate(view["trees"]):
            place_tree(cls, ind, wm, tag="%s_%d" % (view["name"], ti),
                       include_boughs=view.get("boughs", True))
        bpy.context.view_layer.update()
        _aim_camera(cam, view["cam"], view["target"], view["distance"],
                    view["fstop"], view["lens"], False)
        path = out_dir if single_file else os.path.join(out_dir, view["filename"])
        scene.render.filepath = path
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        secs = time.perf_counter() - t0
        print("RENDERED %s (%dx%d, %d samples, device %s, lens %.0fmm): %.2f s"
              % (path, W, H, int(args.samples), args.device, view["lens"], secs), flush=True)


# ---------------------------------------------------------------------------
# Opening valley (--asset valley --set f5) node helpers & scene
# ---------------------------------------------------------------------------
def _node_math(nt, op, a=None, b=None, c=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    try:
        n.operation = op
    except Exception:
        for alt in ({"POWER": "EXPONENT"}.get(op, op),):
            try:
                n.operation = alt
                break
            except Exception:
                pass
    n.use_clamp = clamp
    for i, val in enumerate((a, b, c)):
        if val is None:
            continue
        if isinstance(val, (int, float)):
            n.inputs[i].default_value = float(val)
        else:
            nt.links.new(out(val), n.inputs[i])
    return out(n)


def _node_vmath(nt, op, a=None, b=None):
    n = nt.nodes.new("ShaderNodeVectorMath")
    try:
        n.operation = op
    except Exception:
        pass
    for i, val in enumerate((a, b)):
        if val is None:
            continue
        if isinstance(val, (tuple, list)):
            n.inputs[i].default_value = val
        else:
            nt.links.new(out(val), n.inputs[i])
    if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE"):
        res = n.outputs.get("Value")
        if res is None:
            res = n.outputs[1] if len(n.outputs) > 1 else n.outputs[0]
        return out(res)
    res = n.outputs.get("Vector")
    if res is None:
        res = n.outputs[0]
    return out(res)


def _mix_rgba(nt, blend_type='MIX'):
    """5.2 ShaderNodeMix(data_type='RGBA'): inputs 0 factor, 6 A, 7 B;
    result outputs[2].  Float mix: inputs 0 factor, 2 A, 3 B, outputs[0]."""
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = 'RGBA'
    n.blend_type = blend_type
    try:
        n.clamp_factor = True
        n.clamp_result = False
    except Exception:
        pass
    return n, n.inputs[0], n.inputs[6], n.inputs[7], out(n.outputs[2])


def _make_fog_group():
    import bpy
    import forest_valley as fv
    import canopy_mist as cm
    ng = bpy.data.node_groups.new("ValleyFog", "ShaderNodeTree")
    for nm, st in (("CamX", "NodeSocketFloat"), ("CamY", "NodeSocketFloat"),
                   ("CamZ", "NodeSocketFloat"), ("Time", "NodeSocketFloat"),
                   ("ExpComp", "NodeSocketFloat"), ("MistGain", "NodeSocketFloat")):
        ng.interface.new_socket(name=nm, in_out='INPUT', socket_type=st)
    ng.interface.new_socket(name="FogFactor", in_out='OUTPUT', socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="HazeColor", in_out='OUTPUT', socket_type="NodeSocketColor")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    geom = ng.nodes.new("ShaderNodeNewGeometry")
    pos = out(geom.outputs.get("Position") or geom.outputs[0])
    sep = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(out(pos), out(sep.inputs[0]))
    px, py, pz = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    cam = ng.nodes.new("ShaderNodeCombineXYZ")
    ng.links.new(out(gin.outputs["CamX"]), out(cam.inputs[0]))
    ng.links.new(out(gin.outputs["CamY"]), out(cam.inputs[1]))
    ng.links.new(out(gin.outputs["CamZ"]), out(cam.inputs[2]))
    camv = out(cam.outputs[0])
    camz = gin.outputs["CamZ"]
    ray = _node_vmath(ng, "SUBTRACT", pos, camv)
    L = _node_vmath(ng, "LENGTH", ray)
    rdir = _node_vmath(ng, "NORMALIZE", ray)

    def _exp(x):
        return _node_math(ng, "POWER", 2.718281828459045, x)

    def height_integral(base, hs):
        inv_h = -1.0 / hs
        p_arg = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", pz, base), inv_h)
        c_arg = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", camz, base), inv_h)
        diff = _node_math(ng, "ABSOLUTE", _node_math(ng, "SUBTRACT", _exp(p_arg), _exp(c_arg)))
        adz = _node_math(ng, "MAXIMUM",
                         _node_math(ng, "ABSOLUTE", _node_math(ng, "SUBTRACT", pz, camz)), 0.5)
        ih = _node_math(ng, "DIVIDE", _node_math(ng, "MULTIPLY", L, hs), adz)
        return _node_math(ng, "MULTIPLY", ih, diff)

    def noise_drift(scale, detail, rough, drift_x, drift_y):
        nx = _node_math(ng, "ADD", px,
                        _node_math(ng, "MULTIPLY", gin.outputs["Time"], -drift_x))
        ny = _node_math(ng, "ADD", py,
                        _node_math(ng, "MULTIPLY", gin.outputs["Time"], -drift_y))
        nv = ng.nodes.new("ShaderNodeCombineXYZ")
        ng.links.new(out(nx), out(nv.inputs[0]))
        ng.links.new(out(ny), out(nv.inputs[1]))
        nv.inputs[2].default_value = 0.0
        nz = ng.nodes.new("ShaderNodeTexNoise")
        try:
            nz.noise_dimensions = '3D'
        except Exception:
            pass
        _set_input(nz, ["Scale"], scale)
        _set_input(nz, ["Detail"], detail)
        _set_input(nz, ["Roughness"], rough)
        _set_input(nz, ["Distortion"], 0.25)
        ng.links.new(out(nv.outputs[0]), out(_get_input(nz, ["Vector"])))
        return out(nz.outputs.get("Fac") or nz.outputs[0])

    # ---- OLD opening fog (unchanged; used for frames <=143 via dive_f=0) ----
    neg_y = _node_math(ng, "MULTIPLY", py, -1.0)
    floor_base = _node_math(ng, "MULTIPLY",
                            _node_math(ng, "MAXIMUM", neg_y, 0.0), 0.10)
    floor_base = _node_math(ng, "SUBTRACT", floor_base, 0.60)
    n_base = noise_drift(0.0015, 2.0, 0.50, 0.60, 0.80)
    n_bank = noise_drift(0.0031, 2.0, 0.55, 0.60, 0.80)
    base_m = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", n_base, 0.5), 18.0)
    base_m = _node_math(ng, "ADD", base_m, _node_math(ng, "ADD", floor_base, 3.0))
    bank = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", n_bank, 0.40), 3.6, clamp=True)
    px2 = _node_math(ng, "MULTIPLY", px, px)
    py2 = _node_math(ng, "MULTIPLY", py, py)
    r_t = _node_math(ng, "SQRT", _node_math(ng, "ADD", px2, py2))
    near_fade = _node_math(
        ng, "MULTIPLY", _node_math(ng, "SUBTRACT", r_t, 260.0), 0.00625, clamp=True)
    near_zone = _node_math(ng, "SUBTRACT", 1.0, near_fade)
    tau_h = _node_math(ng, "MULTIPLY", height_integral(0.0, 45.0), 0.0024)
    tau_h = _node_math(ng, "MULTIPLY", tau_h, near_fade)
    tau_c = _node_math(ng, "MULTIPLY", L, 0.00020)
    tau_near = _node_math(ng, "MULTIPLY", L, 0.00022)
    tau_near = _node_math(ng, "MULTIPLY", tau_near, near_zone)
    tau_c = _node_math(ng, "ADD", tau_c, tau_near)
    tau_m = _node_math(ng, "MULTIPLY", height_integral(base_m, 18.0), 0.0080)
    tau_m = _node_math(ng, "MULTIPLY", tau_m, bank)
    tau_m = _node_math(ng, "MULTIPLY", tau_m, near_fade)
    tau_old = _node_math(ng, "ADD", _node_math(ng, "ADD", tau_h, tau_c), tau_m)
    frame_t = _node_math(ng, "ADD", _node_math(ng, "MULTIPLY", gin.outputs["Time"], 24.0), 1.0)
    d_t = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", frame_t, 143.0),
                     1.0 / 29.0, clamp=True)
    dt2 = _node_math(ng, "MULTIPLY", d_t, d_t)
    sm = _node_math(ng, "MULTIPLY", dt2,
                    _node_math(ng, "SUBTRACT", 3.0, _node_math(ng, "MULTIPLY", d_t, 2.0)))
    dive_f = _node_math(ng, "ADD", _node_math(ng, "MULTIPLY", d_t, 0.8),
                        _node_math(ng, "MULTIPLY", sm, 0.2))
    lp = ng.nodes.new("ShaderNodeLightPath")
    is_cam = lp.outputs.get("Is Camera Ray")
    if is_cam is None:
        is_cam = lp.outputs[0]
    fog_old = _node_math(ng, "SUBTRACT", 1.0, _exp(_node_math(ng, "MULTIPLY", tau_old, -1.0)))
    fog_old = _node_math(ng, "MINIMUM", _node_math(ng, "MAXIMUM", fog_old, 0.0), 0.97)
    fog_old = _node_math(ng, "MULTIPLY", fog_old, is_cam)
    sun = tuple(float(c) for c in fv.SUN_DIR)
    cos_s = _node_vmath(ng, "DOT_PRODUCT", rdir, sun)
    cos_pos = _node_math(ng, "MAXIMUM", cos_s, 0.0)
    warm_old = _node_math(ng, "MINIMUM",
                          _node_math(ng, "ADD", _node_math(ng, "MULTIPLY",
                                                          _node_math(ng, "POWER", cos_pos, 5.0), 0.42),
                                      0.03), 1.0)
    mixc, mfac, ma, mb, mres = _mix_rgba(ng, 'MIX')
    ma.default_value = (0.23, 0.34, 0.48, 1.0)
    mb.default_value = (1.05, 0.68, 0.31, 1.0)
    ng.links.new(out(warm_old), out(mfac))
    warm_fac = _node_math(ng, "MULTIPLY", _node_math(ng, "MULTIPLY", near_zone, 0.60),
                          _node_math(ng, "SUBTRACT", 1.0, dive_f))
    mixw, wfac, wa, wb, wres = _mix_rgba(ng, 'MIX')
    ng.links.new(out(mres), out(wa))
    wb.default_value = (1.00, 0.66, 0.30, 1.0)
    ng.links.new(out(warm_fac), out(wfac))
    old_col = wres

    # ---- NEW dive fog: depth-effect canopy mist bank (canopy_mist.py) ----
    def _soft(t):
        t2 = _node_math(ng, "MULTIPLY", t, t)
        s = _node_math(ng, "MULTIPLY", t2,
                       _node_math(ng, "SUBTRACT", 3.0, _node_math(ng, "MULTIPLY", t, 2.0)))
        return _node_math(ng, "ADD", _node_math(ng, "MULTIPLY", t, 0.8),
                          _node_math(ng, "MULTIPLY", s, 0.2))
    trise = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", frame_t, 232.0),
                        1.0 / 36.0, clamp=True)
    tfall = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", frame_t, 274.0),
                        1.0 / 38.0, clamp=True)
    srise = _soft(trise)
    sfall = _soft(tfall)
    veil_v = _node_math(ng, "MULTIPLY", _node_math(ng, "MULTIPLY", srise, 0.93),
                        _node_math(ng, "SUBTRACT", 1.0, sfall))
    # drifting 3D world-space noise wisps (drift function of Time only)
    wdx = _node_math(ng, "MULTIPLY", gin.outputs["Time"], 0.045)
    wdy = _node_math(ng, "MULTIPLY", gin.outputs["Time"], 0.030)
    wdz = _node_math(ng, "MULTIPLY", gin.outputs["Time"], 0.012)
    wv = ng.nodes.new("ShaderNodeCombineXYZ")
    ng.links.new(out(_node_math(ng, "ADD", px, wdx)), out(wv.inputs[0]))
    ng.links.new(out(_node_math(ng, "ADD", py, wdy)), out(wv.inputs[1]))
    ng.links.new(out(_node_math(ng, "ADD", pz, wdz)), out(wv.inputs[2]))
    wnoise = ng.nodes.new("ShaderNodeTexNoise")
    try:
        wnoise.noise_dimensions = '3D'
    except Exception:
        pass
    _set_input(wnoise, ["Scale"], 0.055)
    _set_input(wnoise, ["Detail"], 3.0)
    _set_input(wnoise, ["Roughness"], 0.55)
    _set_input(wnoise, ["Distortion"], 0.40)
    ng.links.new(out(wv.outputs[0]), out(_get_input(wnoise, ["Vector"])))
    wf = wnoise.outputs.get("Fac") or wnoise.outputs[0]
    wisp = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", wf, 0.30),
                      1.0 / 0.45, clamp=True)
    wisp = _node_math(ng, "ADD", _node_math(ng, "MULTIPLY", wisp, 0.15), 0.85)
    # depth_m(frame): 70@232 -> 5@268..274 -> 40@312 (canopy_mist.depth_m)
    depth_v = _node_math(ng, "SUBTRACT", 70.0,
                         _node_math(ng, "MULTIPLY", srise, 65.0))
    depth_v = _node_math(ng, "ADD", depth_v,
                         _node_math(ng, "MULTIPLY", sfall, 35.0))
    depth_arg = _node_math(ng, "DIVIDE", _node_math(ng, "MULTIPLY", L, -1.0), depth_v)
    depth = _node_math(ng, "SUBTRACT", 1.0, _exp(depth_arg))
    fog_new = _node_math(ng, "MULTIPLY", _node_math(ng, "MULTIPLY", veil_v, depth), wisp)
    fog_new = _node_math(ng, "MULTIPLY", _node_math(ng, "MAXIMUM", fog_new, 0.0), is_cam)
    fog_new = _node_math(ng, "MINIMUM", fog_new, 0.96)
    # directional mist colour exactly as floor make_fog_group
    warm_n = _node_math(ng, "MINIMUM",
                        _node_math(ng, "ADD", _node_math(ng, "MULTIPLY",
                                                          _node_math(ng, "POWER", cos_pos, 4.0), 0.88),
                                      0.05), 1.0)
    rsep = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(out(rdir), out(rsep.inputs[0]))
    rdx = rsep.outputs[0]
    left_r = _node_math(ng, "MULTIPLY", _node_math(ng, "ADD",
                                                   _node_math(ng, "MULTIPLY", rdx, -1.0), 0.12),
                        1.0 / 0.34, clamp=True)
    warm_n = _node_math(ng, "MULTIPLY", warm_n, left_r)
    mixn, nfac, na, nb, nres = _mix_rgba(ng, 'MIX')
    na.default_value = (0.20, 0.28, 0.36, 1.0)
    nb.default_value = (0.95, 0.66, 0.33, 1.0)
    ng.links.new(out(warm_n), out(nfac))
    # final fog/opacity blend old -> new by dive_f (0 <=143 frozen)
    one_minus = _node_math(ng, "SUBTRACT", 1.0, dive_f)
    fog_final = _node_math(ng, "ADD", _node_math(ng, "MULTIPLY", fog_old, one_minus),
                           _node_math(ng, "MULTIPLY", fog_new, dive_f))
    ng.links.new(out(fog_final), out(gout.inputs["FogFactor"]))
    # thin morning haze in fix window (0 <=143, >=245 frozen): directional
    # floor mist colour, 0 at 60 m, ~25% 200 m, ~40% 400 m, ~62% 800 m
    up_fix = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", frame_t, 143.0),
                        1.0 / 28.0, clamp=True)
    dn_fix = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", 278.0, frame_t),
                        1.0 / 12.0, clamp=True)
    fix_f = _node_math(ng, "MINIMUM", up_fix, dn_fix)
    dn_haze = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", 262.0, frame_t),
                         1.0 / 30.0, clamp=True)
    haze_w = _node_math(ng, "MINIMUM", up_fix, dn_haze)
    # display-space haze compensation: multiply new dive mist/haze emission by
    # ExpComp=2^-exposure inside fix window only (opening/frozen >=278 unchanged)
    compc, cfac, ca, cb, nres_comp = _mix_rgba(ng, 'MULTIPLY')
    cfac.default_value = 1.0
    ng.links.new(out(nres), out(ca))
    ng.links.new(out(gin.outputs["ExpComp"]), out(cb))
    gainc, gfac, ga, gb, nres_adj = _mix_rgba(ng, 'MULTIPLY')
    gfac.default_value = 1.0
    ng.links.new(out(nres_comp), out(ga))
    ng.links.new(out(gin.outputs["MistGain"]), out(gb))
    mixdf, dffac, dfa, dfb, dfres = _mix_rgba(ng, 'MIX')
    ng.links.new(out(old_col), out(dfa))
    ng.links.new(out(nres_adj), out(dfb))
    ng.links.new(out(dive_f), out(dffac))
    ng.links.new(out(dfres), out(gout.inputs["HazeColor"]))
    ht = _node_math(ng, "MULTIPLY", _node_math(ng, "SUBTRACT", L, 60.0),
                    1.0 / 740.0, clamp=True)
    hshape = _node_math(ng, "POWER", ht, 0.55)
    haze_op = _node_math(ng, "MULTIPLY", _node_math(ng, "MULTIPLY", haze_w, hshape),
                         0.60)
    haze_op = _node_math(ng, "MULTIPLY", haze_op, is_cam)
    # composite over base fog: total = 1 - (1 - fog_final) * (1 - haze_op)
    haze_final_fog = _node_math(
        ng, "SUBTRACT", 1.0,
        _node_math(ng, "MULTIPLY",
                   _node_math(ng, "SUBTRACT", 1.0, fog_final),
                   _node_math(ng, "SUBTRACT", 1.0, haze_op)))
    ng.links.new(out(haze_final_fog), out(gout.inputs["FogFactor"]))
    return ng


def _wrap_with_fog(mat, fog_group, fog_nodes):
    try:
        mat.cycles.emission_sampling = 'NONE'
    except Exception as e:
        print("warning: emission_sampling NONE failed:", e, flush=True)
    nt = mat.node_tree
    out_node = None
    for n in nt.nodes:
        if n.type == 'OUTPUT_MATERIAL':
            out_node = n
            break
    if out_node is None:
        return
    surf = _get_input(out_node, ["Surface"])
    if surf is None or not surf.is_linked:
        return
    src = surf.links[0].from_socket
    grp = nt.nodes.new("ShaderNodeGroup")
    grp.node_tree = fog_group
    grp.location = (600, 0)
    fog_nodes.append(grp)
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.location = (600, 180)
    _set_input(emis, ["Strength"], 0.78)
    nt.links.new(out(grp.outputs["HazeColor"]), out(_get_input(emis, ["Color"])))
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (820, 0)
    nt.links.new(out(grp.outputs["FogFactor"]), out(mix.inputs[0]))
    nt.links.new(out(src), out(mix.inputs[1]))
    nt.links.new(out(emis.outputs[0]), out(mix.inputs[2]))
    nt.links.new(out(mix.outputs[0]), out(surf))


def _make_terrain_material():
    import bpy
    m = bpy.data.materials.new("ValleyTerrain")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    fix = nt.nodes.new("ShaderNodeValue")
    fix.name = "ValleyFixMix"
    fix.label = "ValleyFixMix"
    try:
        fix.outputs[0].default_value = 0.0
    except Exception:
        pass
    dm, dmf, dma, dmb, dark = _mix_rgba(nt, 'MULTIPLY')
    dmf.default_value = 1.0
    nt.links.new(out(vc.outputs["Color"]), out(dma))
    dmb.default_value = (0.28, 0.38, 0.24, 1.0)
    base = _get_input(bsdf, ["Base Color"])
    if base is not None:
        mixb = _mix_colour_nodes(nt, fix.outputs[0], vc.outputs["Color"], dark)
        nt.links.new(out(mixb), out(base))
    _set_input(bsdf, ["Roughness"], 0.94)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.18)
    try:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        _set_input(noise, ["Scale"], 0.35)
        _set_input(noise, ["Detail"], 4.0)
        bump = nt.nodes.new("ShaderNodeBump")
        _set_input(bump, ["Strength"], 0.28)
        _set_input(bump, ["Distance"], 0.12)
        nt.links.new(out(noise.outputs.get("Fac") or noise.outputs[0]),
                     out(_get_input(bump, ["Height"])))
        nrm = _get_input(bsdf, ["Normal"])
        if nrm is not None:
            nt.links.new(out(bump.outputs[0]), out(nrm))
    except Exception as e:
        print("warning: terrain bump skipped:", e, flush=True)
    nt.links.new(out(bsdf.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _dive_value_node(nt):
    v = nt.nodes.new("ShaderNodeValue")
    v.name = "ValleyDiveMix"
    v.label = "ValleyDiveMix"
    try:
        v.outputs[0].default_value = 0.0
    except Exception:
        pass
    return v


def _mix_colour_nodes(nt, fac_sock, a_sock, b_sock):
    n, fac, aa, bb, res = _mix_rgba(nt, 'MIX')
    nt.links.new(out(fac_sock), out(fac))
    for sock, dest in ((a_sock, aa), (b_sock, bb)):
        if isinstance(sock, (tuple, list)):
            dest.default_value = (float(sock[0]), float(sock[1]), float(sock[2]), 1.0)
        else:
            nt.links.new(out(sock), out(dest))
    return res


def _grade_vertex_colour(nt, vc_sock, sat, vmin, vmax, tint, random_sock=None):
    """Dark desaturated tree/plant colour path (Hue/Sat/Value + Random value
    variation + tint); falls back to a plain multiply if nodes differ."""
    try:
        hs = nt.nodes.new("ShaderNodeHueSaturation")
        nt.links.new(out(vc_sock), out(_get_input(hs, ["Color"])))
        _set_input(hs, ["Fac"], 1.0)
        _set_input(hs, ["Hue"], 0.5)
        _set_input(hs, ["Saturation"], sat)
        if random_sock is not None:
            mr = nt.nodes.new("ShaderNodeMapRange")
            try:
                mr.clamp = True
            except Exception:
                pass
            _set_input(mr, ["From Min"], 0.0)
            _set_input(mr, ["From Max"], 1.0)
            _set_input(mr, ["To Min"], vmin)
            _set_input(mr, ["To Max"], vmax)
            nt.links.new(out(random_sock), out(_get_input(mr, ["Value"])))
            nt.links.new(out(_get_input(mr, ["Result"])), out(_get_input(hs, ["Value"])))
        else:
            _set_input(hs, ["Value"], (vmin + vmax) * 0.5)
        hres = hs.outputs.get("Color") or hs.outputs[0]
        m, f, aa, bb, res = _mix_rgba(nt, 'MULTIPLY')
        f.default_value = 1.0
        nt.links.new(out(hres), out(aa))
        bb.default_value = (tint[0], tint[1], tint[2], 1.0)
        return res
    except Exception:
        m, f, aa, bb, res = _mix_rgba(nt, 'MULTIPLY')
        f.default_value = 1.0
        nt.links.new(out(vc_sock), out(aa))
        bb.default_value = (tint[0] * (vmin + vmax) * 0.5,
                            tint[1] * (vmin + vmax) * 0.5,
                            tint[2] * (vmin + vmax) * 0.5, 1.0)
        return res


def _make_water_material():
    import bpy
    m = bpy.data.materials.new("ValleyStream")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input(bsdf, ["Base Color"], (0.018, 0.030, 0.026, 1.0))
    _set_input(bsdf, ["Roughness"], 0.17)
    _set_input(bsdf, ["Metallic"], 0.0)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.35)
    try:
        _set_input(bsdf, ["IOR"], 1.333)
    except Exception:
        pass
    try:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        _set_input(noise, ["Scale"], 0.8)
        _set_input(noise, ["Detail"], 3.0)
        _set_input(noise, ["Roughness"], 0.55)
        bump = nt.nodes.new("ShaderNodeBump")
        _set_input(bump, ["Strength"], 0.22)
        _set_input(bump, ["Distance"], 0.06)
        nt.links.new(out(tc.outputs.get("Object") or tc.outputs[0]),
                     out(_get_input(noise, ["Vector"])))
        nt.links.new(out(noise.outputs.get("Fac") or noise.outputs[0]),
                     out(_get_input(bump, ["Height"])))
        nrm = _get_input(bsdf, ["Normal"])
        if nrm is not None:
            nt.links.new(out(bump.outputs[0]), out(nrm))
    except Exception as e:
        print(f"warning: water bump skipped: {e}", flush=True)
    dive = _dive_value_node(nt)
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    mixs = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(out(dive.outputs[0]), out(mixs.inputs[0]))
    nt.links.new(out(bsdf.outputs[0]), out(mixs.inputs[1]))
    nt.links.new(out(trans.outputs[0]), out(mixs.inputs[2]))
    nt.links.new(out(mixs.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_valley_needle_material():
    import bpy
    m = bpy.data.materials.new("ValleyNeedles")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mixs = nt.nodes.new("ShaderNodeMixShader")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    # old approved opening look (vertex colour * object tint)
    mcol, mfac, ma, mb, old_base = _mix_rgba(nt, 'MULTIPLY')
    mfac.default_value = 1.0
    nt.links.new(out(vc.outputs.get("Color") or vc.outputs[0]), out(ma))
    nt.links.new(out(oi.outputs.get("Color") or oi.outputs[0]), out(mb))
    # new dive look: dark desaturated blue-green/olive, value variation 25%,
    # ignores yellow/teal object category tints
    rnd = oi.outputs.get("Random")
    new_base = _grade_vertex_colour(nt, vc.outputs.get("Color") or vc.outputs[0],
                                    sat=0.52, vmin=0.63, vmax=0.81,
                                    tint=(0.92, 1.00, 0.96), random_sock=rnd)
    dive = _dive_value_node(nt)
    base = _mix_colour_nodes(nt, dive.outputs[0], old_base, new_base)
    bcol = _get_input(bsdf, ["Base Color"])
    if bcol is not None:
        nt.links.new(out(base), out(bcol))
    tcol = _get_input(trans, ["Color"])
    if tcol is not None:
        nt.links.new(out(base), out(tcol))
    _set_input(bsdf, ["Roughness"], 0.66)
    _set_input(bsdf, ["Metallic"], 0.0)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.24)
    _set_input(bsdf, ["Transmission Weight"], 0.0)
    mixs.inputs[0].default_value = 0.55
    nt.links.new(out(bsdf.outputs[0]), out(mixs.inputs[1]))
    nt.links.new(out(trans.outputs[0]), out(mixs.inputs[2]))
    nt.links.new(out(mixs.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_dead_needle_material():
    import bpy
    m = bpy.data.materials.new("ValleyDeadNeedles")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mixs = nt.nodes.new("ShaderNodeMixShader")
    dive = _dive_value_node(nt)
    mc = _mix_colour_nodes(nt, dive.outputs[0], (0.078, 0.098, 0.080, 1.0),
                           (0.042, 0.055, 0.034, 1.0))
    mt = _mix_colour_nodes(nt, dive.outputs[0], (0.092, 0.112, 0.092, 1.0),
                           (0.050, 0.062, 0.038, 1.0))
    nt.links.new(out(mc), out(_get_input(bsdf, ["Base Color"])))
    nt.links.new(out(mt), out(_get_input(trans, ["Color"])))
    _set_input(bsdf, ["Roughness"], 0.94)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.12)
    mixs.inputs[0].default_value = 0.18
    nt.links.new(out(bsdf.outputs[0]), out(mixs.inputs[1]))
    nt.links.new(out(trans.outputs[0]), out(mixs.inputs[2]))
    nt.links.new(out(mixs.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_dead_bark_material():
    import bpy
    m = bpy.data.materials.new("TreeDeadBark")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    dive = _dive_value_node(nt)
    mc = _mix_colour_nodes(nt, dive.outputs[0], (0.070, 0.082, 0.070, 1.0),
                           (0.038, 0.045, 0.032, 1.0))
    nt.links.new(out(mc), out(_get_input(bsdf, ["Base Color"])))
    _set_input(bsdf, ["Roughness"], 0.95)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.12)
    nt.links.new(out(bsdf.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_plants_material():
    import bpy
    m = bpy.data.materials.new("ValleyPlants")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mixs = nt.nodes.new("ShaderNodeMixShader")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    mcol, mfac, ma, mb, old_base = _mix_rgba(nt, 'MULTIPLY')
    mfac.default_value = 1.0
    nt.links.new(out(vc.outputs.get("Color") or vc.outputs[0]), out(ma))
    nt.links.new(out(oi.outputs.get("Color") or oi.outputs[0]), out(mb))
    new_base = _grade_vertex_colour(nt, vc.outputs.get("Color") or vc.outputs[0],
                                    sat=0.52, vmin=0.42, vmax=0.55,
                                    tint=(0.55, 0.62, 0.55), random_sock=None)
    dive = _dive_value_node(nt)
    base = _mix_colour_nodes(nt, dive.outputs[0], old_base, new_base)
    if _get_input(bsdf, ["Base Color"]) is not None:
        nt.links.new(out(base), out(_get_input(bsdf, ["Base Color"])))
    if _get_input(trans, ["Color"]) is not None:
        nt.links.new(out(base), out(_get_input(trans, ["Color"])))
    _set_input(bsdf, ["Roughness"], 0.86)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.18)
    mixs.inputs[0].default_value = 0.18
    nt.links.new(out(bsdf.outputs[0]), out(mixs.inputs[1]))
    nt.links.new(out(trans.outputs[0]), out(mixs.inputs[2]))
    nt.links.new(out(mixs.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _make_ground_near_material():
    import bpy
    m = bpy.data.materials.new("ValleyGroundNear")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    obj = tc.outputs.get("Object") or tc.outputs[0]
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    _set_input(n1, ["Scale"], 1.15)
    _set_input(n1, ["Detail"], 4.0)
    _set_input(n1, ["Roughness"], 0.58)
    nt.links.new(out(obj), out(_get_input(n1, ["Vector"])))
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    _set_input(n2, ["Scale"], 3.4)
    _set_input(n2, ["Detail"], 2.5)
    _set_input(n2, ["Roughness"], 0.55)
    nt.links.new(out(obj), out(_get_input(n2, ["Vector"])))
    f1 = n1.outputs.get("Fac") or n1.outputs[0]
    f2 = n2.outputs.get("Fac") or n2.outputs[0]
    # old approved moss/needle variation
    mix1, fa1, aa1, ab1, res1 = _mix_rgba(nt, 'MIX')
    aa1.default_value = (0.030, 0.050, 0.022, 1.0)
    ab1.default_value = (0.072, 0.104, 0.036, 1.0)
    fac1 = _node_math(nt, "MULTIPLY", _node_math(nt, "SUBTRACT", f1, 0.32), 2.2, clamp=True)
    nt.links.new(out(fac1), out(fa1))
    mix2, fa2, aa2, ab2, res2 = _mix_rgba(nt, 'MIX')
    nt.links.new(out(res1), out(aa2))
    ab2.default_value = (0.108, 0.080, 0.045, 1.0)
    fac2 = _node_math(nt, "MULTIPLY", _node_math(nt, "SUBTRACT", f2, 0.50), 1.9, clamp=True)
    nt.links.new(out(fac2), out(fa2))
    mix3, fa3, aa3, ab3, res3 = _mix_rgba(nt, 'MIX')
    nt.links.new(out(res2), out(aa3))
    ab3.default_value = (0.048, 0.072, 0.030, 1.0)
    fac3 = _node_math(nt, "MULTIPLY", _node_math(nt, "SUBTRACT", f1, 0.58), 2.2, clamp=True)
    nt.links.new(out(fac3), out(fa3))
    # new dive ground: dark moss and shade, muted, no yellow/pale patch
    dm1, dfa1, daa1, dab1, dres1 = _mix_rgba(nt, 'MIX')
    daa1.default_value = (0.010, 0.020, 0.008, 1.0)
    dab1.default_value = (0.026, 0.042, 0.017, 1.0)
    nt.links.new(out(fac1), out(dfa1))
    dm2, dfa2, daa2, dab2, dres2 = _mix_rgba(nt, 'MIX')
    nt.links.new(out(dres1), out(daa2))
    dab2.default_value = (0.030, 0.026, 0.015, 1.0)
    nt.links.new(out(fac2), out(dfa2))
    dm3, dfa3, daa3, dab3, dres3 = _mix_rgba(nt, 'MIX')
    nt.links.new(out(dres2), out(daa3))
    dab3.default_value = (0.018, 0.030, 0.014, 1.0)
    nt.links.new(out(fac3), out(dfa3))
    dive = _dive_value_node(nt)
    base = _mix_colour_nodes(nt, dive.outputs[0], res3, dres3)
    if _get_input(bsdf, ["Base Color"]) is not None:
        nt.links.new(out(base), out(_get_input(bsdf, ["Base Color"])))
    _set_input(bsdf, ["Roughness"], 0.96)
    _set_input(bsdf, ["Specular IOR Level", "Specular"], 0.12)
    try:
        bump = nt.nodes.new("ShaderNodeBump")
        _set_input(bump, ["Strength"], 0.42)
        _set_input(bump, ["Distance"], 0.07)
        nt.links.new(out(f2), out(_get_input(bump, ["Height"])))
        nrm = _get_input(bsdf, ["Normal"])
        if nrm is not None:
            nt.links.new(out(bump.outputs[0]), out(nrm))
    except Exception as e:
        print(f"warning: near ground bump skipped: {e}", flush=True)
    nt.links.new(out(bsdf.outputs[0]), out(_get_input(out_node, ["Surface"])))
    return m


def _setup_valley_world(scene):
    import bpy
    import forest_valley as fv
    world = bpy.data.worlds.new("ValleySky")
    world.use_nodes = True
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    gen = tc.outputs.get("Generated") or tc.outputs[0]
    d = _node_vmath(nt, "NORMALIZE", gen)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(out(d), out(sep.inputs[0]))
    dx, dy, dz = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    fac = _node_math(nt, "MULTIPLY", dz, 2.6)
    fac = _node_math(nt, "ADD", fac, 0.025, clamp=True)
    grad, gfac, ga, gb, gres = _mix_rgba(nt, 'MIX')
    ga.default_value = (1.05, 0.72, 0.38, 1.0)
    gb.default_value = (0.16, 0.40, 0.80, 1.0)
    nt.links.new(out(fac), out(gfac))
    sun = tuple(float(c) for c in fv.SUN_DIR)
    cos_s = _node_vmath(nt, "DOT_PRODUCT", d, sun)
    cp = _node_math(nt, "MAXIMUM", cos_s, 0.0)
    g1 = _node_math(nt, "POWER", cp, 18.0)
    g2 = _node_math(nt, "POWER", cp, 3.0)
    glow = _node_math(nt, "MULTIPLY", g1, 1.05)
    glow = _node_math(nt, "ADD", glow, _node_math(nt, "MULTIPLY", g2, 0.26))
    glow = _node_math(nt, "MINIMUM", glow, 1.0)
    glowm, gf, gla, glb, glres = _mix_rgba(nt, 'ADD')
    nt.links.new(out(gres), out(gla))
    glb.default_value = (1.45, 0.88, 0.38, 1.0)
    nt.links.new(out(glow), out(gf))
    cx = _node_math(nt, "MULTIPLY", dx, 2.0)
    cy = _node_math(nt, "MULTIPLY", dy, 2.0)
    cz = _node_math(nt, "MULTIPLY", dz, 11.0)
    cvec = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(out(cx), out(cvec.inputs[0]))
    nt.links.new(out(cy), out(cvec.inputs[1]))
    nt.links.new(out(cz), out(cvec.inputs[2]))
    cn = nt.nodes.new("ShaderNodeTexNoise")
    _set_input(cn, ["Scale"], 1.35)
    _set_input(cn, ["Detail"], 5.0)
    _set_input(cn, ["Roughness"], 0.60)
    _set_input(cn, ["Distortion"], 0.70)
    nt.links.new(out(cvec.outputs[0]), out(_get_input(cn, ["Vector"])))
    cf = cn.outputs.get("Fac") or cn.outputs[0]
    cmask = _node_math(nt, "SUBTRACT", cf, 0.52)
    cmask = _node_math(nt, "MAXIMUM", cmask, 0.0)
    cmask = _node_math(nt, "MULTIPLY", cmask, 1.25)
    cmask = _node_math(nt, "MINIMUM", cmask, 0.55)
    skyc, sfac, sa, sb, sres = _mix_rgba(nt, 'MIX')
    nt.links.new(out(glres), out(sa))
    sb.default_value = (0.92, 0.93, 0.96, 1.0)
    nt.links.new(out(cmask), out(sfac))
    bg_col = _get_input(bg, ["Color"])
    if bg_col is None:
        bg_col = bg.inputs[0]
    nt.links.new(out(sres), out(bg_col))
    lp2 = nt.nodes.new("ShaderNodeLightPath")
    is_cam2 = lp2.outputs.get("Is Camera Ray")
    if is_cam2 is None:
        is_cam2 = lp2.outputs[0]
    stg = _node_math(nt, "MULTIPLY", is_cam2, 0.90)
    stg = _node_math(nt, "ADD", stg, 0.52)
    stg_sock = _get_input(bg, ["Strength"])
    if stg_sock is not None:
        nt.links.new(out(stg), out(stg_sock))
    nt.links.new(out(bg.outputs[0]), out(_get_input(out_node, ["Surface"]) or out_node.inputs[0]))


def _setup_valley_lights(scene):
    import bpy
    from mathutils import Vector
    import forest_valley as fv
    sun_data = bpy.data.lights.new("ValleySun", type='SUN')
    sun_data.energy = 30.0
    sun_data.color = (1.0, 0.74, 0.44)
    sun_data.angle = math.radians(2.5)
    sun = bpy.data.objects.new("ValleySun", sun_data)
    scene.collection.objects.link(sun)
    v = Vector(fv.SUN_DIR); v.normalize()
    sun.rotation_euler = v.to_track_quat('Z', 'Y').to_euler()


def _set_path_camera(cam, st, fstop=11.0):
    from mathutils import Vector, Matrix
    cam.data.lens = float(st.focal_length)
    cam.data.clip_end = 6000.0
    cam.data.clip_start = max(0.005, min(5.0, float(st.focus_distance) * 0.01))
    pos = Vector(st.position)
    f = Vector(st.aim); f.normalize()
    up = Vector((0.0, 0.0, 1.0))
    right = f.cross(up)
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    up2 = right.cross(f); up2.normalize()
    roll = math.radians(float(st.roll))
    cr, sr = math.cos(roll), math.sin(roll)
    r2 = right * cr + up2 * sr
    u2 = up2 * cr - right * sr
    M = Matrix(((r2.x, u2.x, -f.x, pos.x),
                (r2.y, u2.y, -f.y, pos.y),
                (r2.z, u2.z, -f.z, pos.z),
                (0.0, 0.0, 0.0, 1.0)))
    cam.matrix_world = M
    cam.data.dof.focus_distance = float(st.focus_distance)
    cam.data.dof.aperture_fstop = float(fstop)


def _valley_cam_matrix(st):
    from mathutils import Vector, Matrix
    pos = Vector(st.position)
    f = Vector(st.aim); f.normalize()
    up = Vector((0.0, 0.0, 1.0))
    right = f.cross(up)
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    up2 = right.cross(f); up2.normalize()
    roll = math.radians(float(st.roll))
    cr, sr = math.cos(roll), math.sin(roll)
    r2 = right * cr + up2 * sr
    u2 = up2 * cr - right * sr
    return Matrix(((r2.x, u2.x, -f.x, pos.x),
                   (r2.y, u2.y, -f.y, pos.y),
                   (r2.z, u2.z, -f.z, pos.z),
                   (0.0, 0.0, 0.0, 1.0)))


def _set_dive_look(mix):
    """Set ValleyDiveMix value nodes in every material (0 old opening look,
    1 new dive look) and scale plant prototypes (half size in dive)."""
    import bpy
    for mat in bpy.data.materials:
        if not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            continue
        for n in mat.node_tree.nodes:
            if n.name == "ValleyDiveMix":
                try:
                    if abs(float(n.outputs[0].default_value) - float(mix)) > 1e-6:
                        n.outputs[0].default_value = float(mix)
                except Exception:
                    pass
    scale = 1.0 - 0.5 * float(mix)
    for ob in bpy.data.objects:
        if ob.name.startswith("valley_plant_proto_obj_"):
            if abs(float(ob.scale[0]) - scale) > 1e-6:
                ob.scale = (scale, scale, scale)


def _set_fix_look(mix):
    """Set ValleyFixMix Value nodes (terrain darkening in frames 144..244)."""
    import bpy
    for mat in bpy.data.materials:
        if not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            continue
        for n in mat.node_tree.nodes:
            if n.name == "ValleyFixMix":
                try:
                    if abs(float(n.outputs[0].default_value) - float(mix)) > 1e-6:
                        n.outputs[0].default_value = float(mix)
                except Exception:
                    pass


def _valley_prepare_frame(scene, frame, cam, fog_nodes, state, curve):
    """Set ONLY necessary per-frame values (no keyframes/animation, no camera
    data changes except matrix, no DOF rebuild, lamp energies only if changed,
    plant prototype scale/dive look value)."""
    import bpy
    import path as camera_path
    import forest_dive_light as fdl
    import canopy_mist as cm
    t0 = time.perf_counter()
    st = camera_path.state(frame)
    cam.matrix_world = _valley_cam_matrix(st)
    t_sec = (frame - 1) / 24.0
    d = float(st.distance)
    base_exposure = fdl.base_exposure_from_distance(d)
    exposure = base_exposure + fdl.exposure_add_at(curve, frame)
    if abs(scene.view_settings.exposure - exposure) > 1e-6:
        scene.view_settings.exposure = exposure
    for gn in fog_nodes:
        try:
            gn.inputs["CamX"].default_value = float(st.position[0])
            gn.inputs["CamY"].default_value = float(st.position[1])
            gn.inputs["CamZ"].default_value = float(st.position[2])
            gn.inputs["Time"].default_value = float(t_sec)
            if "ExpComp" in gn.inputs:
                gn.inputs["ExpComp"].default_value = float(2.0 ** (-exposure))
            if "MistGain" in gn.inputs:
                gn.inputs["MistGain"].default_value = float(fdl.mist_gain_at(curve, frame))
        except Exception as e:
            print(f"warning: fog node update: {e}", flush=True)
            break
    en = fdl.frame_energies(frame, curve)
    sun_ll = state["light_linking"]
    for key, val in (("sun_near_a", en["A"]), ("sun_near_b", en["B"]),
                     ("sun_far", en["far"]), ("skyfill", en["sky_old"]),
                     ("sun_unified", en["sun_unified"]),
                     ("skyfill_unified", en["sky_unified"]),
                     ("shaft_sun", en["shaft_sun"])):
        data = sun_ll[key].data
        if abs(data.energy - val) > 1e-7:
            data.energy = val
    look = cm.look_mix(frame)
    _set_dive_look(look)
    _set_fix_look(en["fix"])
    bpy.context.view_layer.update()
    return time.perf_counter() - t0, st, exposure, {
        "A": en["A"], "B": en["B"], "skyfill": en["sky_old"],
        "sky_unified": en["sky_unified"], "sun_unified": en["sun_unified"],
        "fix": en["fix"], "sunb_factor": 1.0, "look": look}


def _calibrate_dive(scene, cam, fog_nodes, state, args, base_curve=None, save_path=None):
    """Exposure-only calibration (max 4 rounds, 320x180 / 24 spp), best JSON
    written every round; errors propagate to caller which still renders."""
    import bpy
    import forest_dive_light as fdl
    cal_dir = os.path.join(fdl.ROOT, "work", "calib")
    os.makedirs(cal_dir, exist_ok=True)
    old_w = scene.render.resolution_x
    old_h = scene.render.resolution_y
    old_samples = scene.cycles.samples
    scene.render.resolution_x = fdl.CALIB_RES[0]
    scene.render.resolution_y = fdl.CALIB_RES[1]
    scene.render.resolution_percentage = 100
    old_denoise = scene.cycles.use_denoising
    scene.cycles.samples = fdl.CALIB_SAMPLES
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    print("CALIB: denoising OFF for 320x180 calibration (restored for final)",
          flush=True)

    def render_measure(frame, curve, tag):
        sync_s, st, exposure, ev = _valley_prepare_frame(
            scene, frame, cam, fog_nodes, state, curve)
        tmp = os.path.join(cal_dir, f"cal_{tag}_{frame:03d}.png")
        scene.render.filepath = tmp
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        rs = time.perf_counter() - t0
        stats = fdl.png_stats(tmp)
        try:
            os.remove(tmp)
        except Exception:
            pass
        tgt = fdl.JOB19_TARGETS.get(frame, fdl.JOB18_TARGETS.get(
            frame, fdl.TARGET_MEDIAN.get(frame)))
        tgt_s = f"{tgt:g}" if tgt is not None else "-"
        print(f"{tag} frame {frame}: sync {sync_s:.2f}s render {rs:.2f}s | "
              f"P50 {stats['p50']:.1f} (target {tgt_s}) P95 {stats['p95']:.1f} "
              f"meanRGB {stats['mean_rgb'][0]:.1f},{stats['mean_rgb'][1]:.1f},"
              f"{stats['mean_rgb'][2]:.1f} | A {ev['A']:.2f} B {ev['B']:.2f} "
              f"sky {ev['skyfill']:.2f} look {ev['look']:.2f} "
              f"exp {exposure:+.3f}", flush=True)
        return stats

    if save_path is None:
        save_path = fdl.JSON_PATH
    if getattr(args, "set", "") == "f19":
        best_curve, best_stats, info = fdl.calibrate_job19(
            render_measure, base_curve=base_curve, save_path=save_path,
            print_fn=print, max_rounds=5)
    elif getattr(args, "set", "") == "f18":
        best_curve, best_stats, info = fdl.calibrate_job18(
            render_measure, base_curve=base_curve, save_path=save_path,
            print_fn=print, max_updates=8)
    elif getattr(args, "set", "") == "f17":
        best_curve, best_stats, info = fdl.calibrate_exposure(
            render_measure, save_path=save_path, print_fn=print,
            max_updates=3, base_curve=base_curve,
            cal_frames=[186, 205, 222, 240, 245, 250, 258, 268],
            target_median=20.5, median_range=(19.0, 22.0),
            p95_frames=[186, 205, 222, 240], p95_target=39.0,
            p95_range=(34.0, 44.0), p5_range=(8.0, 14.0))
    else:
        best_curve, best_stats, info = fdl.calibrate_exposure(
            render_measure, save_path=save_path, print_fn=print,
            max_updates=4, base_curve=base_curve)
    fdl.validate_ramp(best_curve, verbose=True)
    best_curve["calibration"]["updates"] = info["updates"]
    best_curve["calibration"]["stop_reason"] = info["reason"]
    fdl.save_curve(best_curve)
    scene.render.resolution_x = old_w
    scene.render.resolution_y = old_h
    scene.cycles.samples = old_samples
    scene.cycles.use_denoising = old_denoise
    return best_curve


def _set_unified_sun_elevation(state, elev_deg):
    from mathutils import Vector
    import forest_dive_light as fdl
    v = Vector(fdl.sun_dir_for_elevation(elev_deg, -37.0))
    v.normalize()
    q = v.to_track_quat('Z', 'Y').to_euler()
    state["light_linking"]["sun_unified"].rotation_euler = q
    if "shaft_sun" in state["light_linking"]:
        state["light_linking"]["shaft_sun"].rotation_euler = q


def _run_variant_test(scene, cam, fog_nodes, state, args):
    import bpy
    import forest_dive_light as fdl
    old_w, old_h = scene.render.resolution_x, scene.render.resolution_y
    old_samples = scene.cycles.samples
    old_denoise = scene.cycles.use_denoising
    cal_dir = os.path.join(fdl.ROOT, "work", "calib")
    os.makedirs(cal_dir, exist_ok=True)
    out_dir = os.path.join(fdl.ROOT, "renders", "f16")
    os.makedirs(out_dir, exist_ok=True)
    # base curve = current film v6 if present, else default; never overwrite it
    base_curve = None
    if os.path.exists(fdl.JSON_PATH) and fdl.curve_version(fdl.JSON_PATH) == fdl.CURVE_VERSION:
        try:
            base_curve = fdl.load_curve(fdl.JSON_PATH)
        except Exception:
            base_curve = None
    if base_curve is None:
        base_curve = fdl.default_curve()
    print(f"VARIANT TEST: building scene once; base curve ratio_scale="
          f"{base_curve.get('sun_fill_scale', 1.0):.2f}; frames 186/205/222/240",
          flush=True)
    scene.render.use_persistent_data = True
    scene.cycles.use_adaptive_sampling = False
    for elev in (10, 16, 24):
        name = f"e{elev}"
        _set_unified_sun_elevation(state, elev)
        vpath = fdl.variant_json_path(name)
        scene.render.resolution_x = fdl.CALIB_RES[0]
        scene.render.resolution_y = fdl.CALIB_RES[1]
        scene.cycles.samples = fdl.CALIB_SAMPLES
        scene.cycles.use_denoising = False

        def measure_var(frame, curve, tag, _name=name):
            sync_s, st, exposure, ev = _valley_prepare_frame(
                scene, frame, cam, fog_nodes, state, curve)
            tmp = os.path.join(cal_dir, f"var_{_name}_{tag}_{frame:03d}.png")
            scene.render.filepath = tmp
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            rs = time.perf_counter() - t0
            stats = fdl.png_stats(tmp)
            try:
                os.remove(tmp)
            except Exception:
                pass
            print(f"VAR {_name} {tag} frame {frame}: P5/P50/P95 "
                  f"{stats['p5']:.1f}/{stats['p50']:.1f}/{stats['p95']:.1f} "
                  f"meanRGB {stats['mean_rgb'][0]:.1f},{stats['mean_rgb'][1]:.1f},"
                  f"{stats['mean_rgb'][2]:.1f} | A {ev['A']:.2f} "
                  f"sunU {ev['sun_unified']:.2f} skyU {ev['sky_unified']:.2f} "
                  f"exp {exposure:+.3f} (render {rs:.2f}s)", flush=True)
            return stats

        best, stats, info = fdl.calibrate_exposure(
            measure_var, save_path=vpath, print_fn=print, max_updates=3,
            base_curve=base_curve,
            cal_frames=[186, 205, 222, 240], target_median=20.0,
            p95_frames=[186, 205, 222, 240], p95_target=45.0,
            p95_range=(42.0, 48.0))
        print(f"VARIANT {name}: calibrated in {info['updates']} rounds "
              f"({info['reason']}); ratio_scale="
              f"{best.get('sun_fill_scale', 1.0):.3f}; JSON {vpath}", flush=True)
        scene.render.resolution_x = 640
        scene.render.resolution_y = 360
        scene.cycles.samples = 32
        scene.cycles.use_denoising = True
        for frame in (186, 205, 222, 240):
            outp = os.path.join(out_dir, f"{name}_{frame:04d}.png")
            _, st, exposure, ev = _valley_prepare_frame(
                scene, frame, cam, fog_nodes, state, best)
            tmp = outp[:-4] + ".part.png"
            scene.render.filepath = tmp
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            rs = time.perf_counter() - t0
            if os.path.exists(tmp):
                os.replace(tmp, outp)
            pst = fdl.picture_stats(outp)
            print(f"VARIANT PICTURE {name}_{frame:04d}: P5 {pst['p5']:.1f} "
                  f"P50 {pst['p50']:.1f} P95 {pst['p95']:.1f} "
                  f"meanRGB {pst['mean_rgb'][0]:.1f},{pst['mean_rgb'][1]:.1f},"
                  f"{pst['mean_rgb'][2]:.1f} leftR/B {pst['left_rb']:.2f} "
                  f"rightR/B {pst['right_rb']:.2f} (render {rs:.2f}s)",
                  flush=True)
    scene.render.resolution_x = old_w
    scene.render.resolution_y = old_h
    scene.cycles.samples = old_samples
    scene.cycles.use_denoising = old_denoise
    print("VARIANT TEST DONE: e10/e16/e24 JSON + renders/f16 pictures", flush=True)


def _render_asset_valley(args):
    import traceback
    import bpy
    import forest_scene as fs
    import forest_dive_light as fdl
    scene = bpy.context.scene
    variant_test = bool(getattr(args, "variant_test", False))
    dive_variant = None if variant_test else fdl.variant_name_from_env()
    json_path = fdl.variant_json_path(dive_variant) if dive_variant else fdl.JSON_PATH
    calibrate = bool(getattr(args, "calibrate_dive", False))
    curve = None
    legacy_base = None
    job18_mode = (getattr(args, "set", "") == "f18")
    job19_mode = (getattr(args, "set", "") == "f19")
    if job18_mode or job19_mode:
        calibrate = True
        if os.path.exists(json_path) and fdl.curve_version(json_path) == fdl.CURVE_VERSION:
            legacy_base = fdl.load_curve(json_path)
            try:
                import shutil
                tag_bak = "before_job19" if job19_mode else "before_job18"
                bak = json_path[:-5] + f"_{tag_bak}.json"
                shutil.copyfile(json_path, bak)
                print(f"{tag_bak.upper()}: copied old curve to {bak}", flush=True)
            except Exception as e:
                print(f"could not copy old curve: {e}", flush=True)
    elif variant_test:
        pass
    elif os.path.exists(json_path):
        ver = fdl.curve_version(json_path)
        if ver == fdl.CURVE_VERSION:
            curve = fdl.load_curve(json_path)
            print(f"DIVE CURVE: loaded {json_path} (v{fdl.CURVE_VERSION}, "
                  f"calibration skipped)", flush=True)
        elif ver == 5:
            legacy_base = fdl.legacy_v5_base(json_path)
            print(f"DIVE CURVE: migrating v5 {json_path} -> v6; preserving "
                  f"frozen exposure <=143 and >=278", flush=True)
            if not calibrate:
                curve = legacy_base
            # keep the v4 file until calibration/save overwrites it, so a
            # crash cannot lose the frozen <=143 / >=245 exposure table
        else:
            print(f"DIVE CURVE: ignoring {json_path} (version {ver} != "
                  f"{fdl.CURVE_VERSION})", flush=True)
            if not calibrate:
                raise SystemExit(
                    f"ERROR: {json_path} has outdated version {ver} (need "
                    f"{fdl.CURVE_VERSION}); rerun jobs/forest_15.sh.")
            try:
                os.remove(json_path)
            except Exception:
                pass
    if dive_variant and curve is None and legacy_base is None and os.path.exists(fdl.JSON_PATH):
        try:
            if fdl.curve_version(fdl.JSON_PATH) == fdl.CURVE_VERSION:
                legacy_base = fdl.load_curve(fdl.JSON_PATH)
                print(f"DIVE VARIANT: using {fdl.JSON_PATH} as base for frozen "
                      f"exposure <=143 / >=278", flush=True)
        except Exception:
            legacy_base = None
    if (not variant_test) and curve is None and not calibrate:
        extra = (f" for DIVE_VARIANT={dive_variant}; choose with jobs/forest_16.sh "
                 f"or unset DIVE_VARIANT") if dive_variant else ""
        raise SystemExit(
            f"ERROR: {json_path} is missing or outdated{extra}. Dive lighting "
            f"curve is required for valley frames.")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    W, H = _parse_res(args.res)
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = False
    scene.render.use_file_extension = False
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    _setup_cycles(scene, args.samples, args.device)
    _setup_color(scene)
    t_build0 = time.perf_counter()
    fs.build(scene, near_floor=True)
    build_s = time.perf_counter() - t_build0
    state = fs.LAST
    cam = state["camera"]
    fog_nodes = state["fog_nodes"]
    # static camera data once: 24 mm, no DOF (f/11 was effectively infinite DOF),
    # small constant clip start; only matrix_world changes per frame.
    cam.data.lens = 24.0
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.clip_start = 0.05
    cam.data.clip_end = 6000.0
    try:
        cam.data.dof.use_dof = False
    except Exception:
        pass
    try:
        for nm in ("sun_near_a", "sun_near_b", "sun_far", "skyfill"):
            lo = state["light_linking"][nm]
            lo.animation_data_clear()
            lo.data.animation_data_clear()
    except Exception:
        pass
    if variant_test:
        _run_variant_test(scene, cam, fog_nodes, state, args)
        return
    if dive_variant:
        _set_unified_sun_elevation(state, fdl.VARIANT_ELEVATIONS[dive_variant])
        print(f"DIVE VARIANT: {dive_variant} sun elevation "
              f"{fdl.VARIANT_ELEVATIONS[dive_variant]:g} deg, curve {json_path}",
              flush=True)
    try:
        import subprocess
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=3).decode().strip()
        print(f"GPU memory used after build: {gpu_out.replace(chr(10), ' / ')} MB",
              flush=True)
    except Exception:
        print("GPU memory: not reported (nvidia-smi unavailable)", flush=True)
    if curve is None:
        print(f"DIVE CURVE: {json_path} missing -> calibrating in this process",
              flush=True)
        try:
            curve = _calibrate_dive(scene, cam, fog_nodes, state, args,
                                    base_curve=legacy_base, save_path=json_path)
        except Exception:
            traceback.print_exc()
            print("CALIBRATION ERROR: using best values so far (or start "
                  "values) and continuing to final render.", flush=True)
            curve = None
            if os.path.exists(json_path) and fdl.curve_version(json_path) == fdl.CURVE_VERSION:
                try:
                    curve = fdl.load_curve(json_path)
                    print(f"CALIBRATION FALLBACK: loaded best-so-far "
                          f"{json_path}", flush=True)
                except Exception:
                    traceback.print_exc()
                    curve = None
            if curve is None:
                curve = fdl.default_curve(base_curve=legacy_base)
                try:
                    fdl.save_curve(curve)
                except Exception:
                    traceback.print_exc()
                print("CALIBRATION FALLBACK: using start/migrated exposure "
                      "values and saved them to work/dive_light.json", flush=True)
            scene.render.resolution_x = W
            scene.render.resolution_y = H
            scene.render.resolution_percentage = 100
            scene.cycles.samples = int(args.samples)
    if os.path.exists(json_path):
        try:
            if fdl.curve_version(json_path) == fdl.CURVE_VERSION:
                curve = fdl.load_curve(json_path)
        except Exception:
            traceback.print_exc()
    try:
        fdl.validate_ramp(curve, verbose=True)
    except Exception:
        traceback.print_exc()
        print("RAMP CHECK ERROR: continuing to final render with current values.",
              flush=True)
    frames = (fdl.JOB19_FRAMES if getattr(args, "set", "") == "f19"
              else fdl.JOB18_FRAMES if getattr(args, "set", "") == "f18"
              else fdl.JOB17_FRAMES if getattr(args, "set", "") == "f17"
              else fdl.FINAL_FRAMES)
    shard = _parse_shard(args.shard)
    if shard is not None:
        si, sn = shard
        total = len(frames)
        a0 = (si - 1) * total // sn
        b0 = si * total // sn
        frames = frames[a0:b0]
        print(f"SHARD {si}/{sn}: valley frames {frames}", flush=True)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    for frame in frames:
        final = os.path.join(out_dir, f"valley_{frame:03d}.png")
        if os.path.exists(final):
            print(f"SKIP {final} (exists)", flush=True)
            try:
                fdl.report_picture(frame, final, print_fn=print)
            except Exception:
                traceback.print_exc()
            continue
        sync_s, st, exposure, ev = _valley_prepare_frame(
            scene, frame, cam, fog_nodes, state, curve)
        tmp = final[:-4] + ".part.png"
        scene.render.filepath = tmp
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        secs = time.perf_counter() - t0
        if os.path.exists(tmp):
            os.replace(tmp, final)
        print(f"RENDERED {final} frame {frame} (dist {float(st.distance):.1f} m, "
              f"exposure {exposure:+.3f}, A {ev['A']:.2f} B {ev['B']:.2f} "
              f"skyfill {ev['skyfill']:.2f} look {ev['look']:.2f}): "
              f"build {build_s:.2f} s, sync {sync_s:.2f} s, "
              f"sampling {secs:.2f} s", flush=True)
        try:
            fdl.report_picture(frame, final, print_fn=print)
        except Exception:
            traceback.print_exc()
        try:
            import subprocess
            out_m = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=3).decode().strip()
            print(f"  GPU memory used: {out_m.replace(chr(10), ' / ')} MB", flush=True)
        except Exception:
            pass
    # ---- optional motion check: frames 240..245 at 640x360 ----
    if getattr(args, "motion_check", False):
        motion_out = getattr(args, "motion_out", "frames/f13move") or "frames/f13move"
        if not os.path.isabs(motion_out):
            motion_out = os.path.join(fdl.ROOT, motion_out)
        os.makedirs(motion_out, exist_ok=True)
        mw, mh = _parse_res(getattr(args, "motion_res", "640x360"))
        old_w, old_h = scene.render.resolution_x, scene.render.resolution_y
        old_samples = scene.cycles.samples
        scene.render.resolution_x = mw
        scene.render.resolution_y = mh
        scene.cycles.samples = int(getattr(args, "motion_samples", 64))
        motion_frames = (fdl.JOB17_MOTION_FRAMES
                         if getattr(args, "set", "") == "f17"
                         else fdl.MOTION_FRAMES)
        print(f"MOTION CHECK: {len(motion_frames)} frames at {mw}x{mh}, "
              f"{scene.cycles.samples} samples -> {motion_out}", flush=True)
        for frame in motion_frames:
            outp = os.path.join(motion_out, f"{frame:04d}.png")
            sync_s, st, exposure, ev = _valley_prepare_frame(
                scene, frame, cam, fog_nodes, state, curve)
            tmp = outp[:-4] + ".part.png"
            scene.render.filepath = tmp
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            secs = time.perf_counter() - t0
            if os.path.exists(tmp):
                os.replace(tmp, outp)
            print(f"MOTION RENDERED {outp} frame {frame}: sync {sync_s:.2f} s, "
                  f"sampling {secs:.2f} s", flush=True)
        for i in range(len(motion_frames) - 1):
            a = motion_frames[i]
            b = motion_frames[i + 1]
            if b != a + 1:
                continue
            pa = os.path.join(motion_out, f"{a:04d}.png")
            pb = os.path.join(motion_out, f"{b:04d}.png")
            if os.path.exists(pa) and os.path.exists(pb):
                rgb_d, lum_d = fdl.png_mean_abs_diff(pa, pb)
                print(f"MOTION DIFF {a}->{b}: mean |delta| = {rgb_d:.2f} "
                      f"RGB/255, {lum_d:.2f} luma points", flush=True)
        scene.render.resolution_x = old_w
        scene.render.resolution_y = old_h
        scene.cycles.samples = old_samples


def main():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    ap = argparse.ArgumentParser(description="Forest film asset renderer")
    ap.add_argument("--asset", default="bough", choices=["bough", "tree", "valley"])
    ap.add_argument("--out", required=True, help="output directory or image path")
    ap.add_argument("--res", default="1280x720", help="WxH, default 1280x720")
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--device", default="OPTIX")
    ap.add_argument("--set", default="", choices=["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19"],
                    help="view set to render (bough default f2, tree default f3)")
    ap.add_argument("--view", default="", help="view name within the set")
    ap.add_argument("--shard", default=os.environ.get("SHARD", ""))
    ap.add_argument("--calibrate-dive", action="store_true", default=False,
                    help="calibrate dive lighting curve if work/dive_light.json is missing")
    ap.add_argument("--variant-test", action="store_true", default=False,
                    help="render sun-elevation variants e10/e16/e24 to renders/f16")
    ap.add_argument("--motion-check", action="store_true", default=False,
                    help="after final frames render the 143..148 and 200..205 motion check")
    ap.add_argument("--motion-out", default="frames/f15move")
    ap.add_argument("--motion-res", default="640x360")
    ap.add_argument("--motion-samples", type=int, default=64)
    args = ap.parse_args(argv)

    if not args.set:
        args.set = ("f2" if args.asset == "bough" else
                    "f5" if args.asset == "valley" else "f4")
    if args.asset == "bough":
        _render_asset_bough(args)
    elif args.asset == "tree":
        _render_asset_tree(args)
    elif args.asset == "valley":
        _render_asset_valley(args)
    else:
        raise SystemExit(f"unsupported asset: {args.asset}")


if __name__ == "__main__":
    main()
