"""Cycles renderer for beat 4 (mossy log top, 1.2 m down to 12 mm).

Run inside Blender:
  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/moss_render.py -- --dist 1.0 0.45 0.18 0.06 0.03 0.019 0.012 \
      --out renders/l1 --res 1280x720 --samples 256 --device OPTIX

  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/moss_render.py -- --frames 530-560 \
      --out frames/moss --res 1920x1080 --samples 256 --device OPTIX

  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/moss_render.py -- --view shoots8 \
      --out renders/l1 --res 1280x720 --samples 256 --device OPTIX

Modes:
  --dist list    stills at distances (metres) inverted through path.py;
                 output names: log_1m.png, moss_45cm.png, moss_18cm.png,
                 moss_6cm.png, moss_3cm.png, moss_19mm.png, leaf_12mm.png
                 (12 mm named leaf_12mm so measure.py picks "Leaf 12-5 mm").
  --frames list  frames 'a-b', 'a,b', 'a' from the film path; written
                 resumable as frames/moss/NNNN.png (tmp then rename, skip
                 existing).
  --view shoots8 asset test: the 8 shoot prototypes side by side on grey.
  --shoots8      also render shoots_8_grey.png in the same process.

Camera: position/aim/roll/focus from src/path.py state(frame).  FOV matches
path.py (24 mm / 36 mm sensor); lens and sensor are scaled together with a
constant macro ratio 0.35 (like micro_render.py) so the 12 mm end focuses.
Aperture is a smooth C1 PCHIP function of ln(distance), matching the micro
leaf renderer at 12 mm (N=18) and opening to f/6 at 1 m: the subject stays
sharp while the backdrop melts (predicted 17-50 px blur at 1280 wide).

Light: low warm sun from behind (path.SUN_DIR, 7 deg elevation, 8 deg west
of north), soft cool sky fill (world + overhead area light), emission
backdrop sphere with large dark green and warm blobs (out-of-focus forest
placeholder).  Cycles OPTIX, OIDN denoise with albedo only.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import path as camera_path
import moss_island as island_mod
import moss_mats
import moss_shoots as ms

FOV_K = float(camera_path.SENSOR_WIDTH_MM) / float(camera_path.FOCAL_LENGTH_MM)
MACRO_M = 0.35
FOCAL_24MM = 0.024
BG_GREY_LINEAR = 0.18

# Aperture knots: (distance m, fstop).  Matches micro_render.py at
# 12 mm (N=18) and 5 mm (N=10.5), then opens out for the moss shots.
FSTOP_KNOTS_D = [0.00002, 0.00004, 0.00012, 0.0004, 0.0015, 0.005,
                 0.012, 0.019, 0.030, 0.060, 0.180, 0.450, 1.0, 1.2]
FSTOP_KNOTS_N = [23.5, 10.5, 4.2, 2.2, 5.9, 10.5,
                 18.0, 16.0, 15.0, 13.0, 8.0, 8.0, 7.0, 7.0]
_FSTOP_U = [math.log(d) for d in FSTOP_KNOTS_D]
_FSTOP_Y = list(FSTOP_KNOTS_N)

EXPOSURE_KNOTS_D = [0.005, 0.012, 0.019, 0.030, 0.060, 0.180, 0.450,
                    1.0, 1.2, 2.5]
EXPOSURE_KNOTS_EV = [0.15, 0.55, 0.45, 0.25, 0.10, 0.45, 0.35,
                     0.35, 0.35, 0.35]
_EXP_U = [math.log(d) for d in EXPOSURE_KNOTS_D]
_EXP_Y = list(EXPOSURE_KNOTS_EV)


def _pchip_slopes(x, y):
    n = len(x)
    m = [0.0] * n
    for i in range(1, n - 1):
        d0 = (y[i] - y[i - 1]) / (x[i] - x[i - 1])
        d1 = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        if d0 * d1 > 0.0:
            w1 = 2.0 * (x[i + 1] - x[i]) + (x[i] - x[i - 1])
            w2 = (x[i + 1] - x[i]) + 2.0 * (x[i] - x[i - 1])
            m[i] = (w1 + w2) / (w1 / d0 + w2 / d1)
        else:
            m[i] = 0.0
    m[0] = (y[1] - y[0]) / (x[1] - x[0])
    m[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return m


_FSTOP_M = _pchip_slopes(_FSTOP_U, _FSTOP_Y)
_EXP_M = _pchip_slopes(_EXP_U, _EXP_Y)


def fstop_for_distance(d_m):
    """Smooth C1 aperture (f-number) as a function of distance in metres."""
    d = max(float(d_m), 1e-9)
    u = math.log(d)
    x, y, m = _FSTOP_U, _FSTOP_Y, _FSTOP_M
    if u <= x[0]:
        return max(0.5, y[0] + m[0] * (u - x[0]))
    if u >= x[-1]:
        return max(0.5, y[-1] + m[-1] * (u - x[-1]))
    i = 0
    for k in range(len(x) - 1):
        if x[k] <= u <= x[k + 1]:
            i = k
            break
    h = x[i + 1] - x[i]
    s = (u - x[i]) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    return max(0.5, h00 * y[i] + h10 * h * m[i]
               + h01 * y[i + 1] + h11 * h * m[i + 1])


def exposure_for_distance(d_m):
    """Smooth C1 exposure in EV as a function of distance in metres."""
    d = max(float(d_m), 1e-9)
    u = math.log(d)
    x, y, m = _EXP_U, _EXP_Y, _EXP_M
    if u <= x[0]:
        return y[0] + m[0] * (u - x[0])
    if u >= x[-1]:
        return y[-1] + m[-1] * (u - x[-1])
    i = 0
    for k in range(len(x) - 1):
        if x[k] <= u <= x[k + 1]:
            i = k
            break
    h = x[i + 1] - x[i]
    s = (u - x[i]) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    return h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1]


def focal_length_for_distance(d_m):
    """Physical focal length (m): 24 mm far away, smoothly 0.35*d close in.

    FOV stays equal to path.py (sensor = FOV_K * focal).  Matches the micro
    renderer below ~5 cm (macro ratio 0.35) and gives normal-lens DOF at
    45 cm / 1 m so the requested sharp depth bands hold.
    """
    d = max(float(d_m), 1e-9)
    x = (MACRO_M * d) / FOCAL_24MM
    return FOCAL_24MM * x / ((1.0 + x ** 6) ** (1.0 / 6.0))


def blur_fraction(point_distance, focus_distance, fstop, res_w=1280):
    """Predicted thin-lens blur disc diameter / frame width."""
    s = float(point_distance)
    d = float(focus_distance)
    if d <= 0 or s <= 0:
        return 0.0
    f = focal_length_for_distance(d)
    Ws = FOV_K * f
    if s <= f * 1.0001:
        return 99.0
    v_s = s * f / (s - f)
    v_d = d * f / (d - f)
    A = f / max(fstop, 0.1)
    c = A * abs(v_s - v_d) / max(v_s, 1e-12)
    return float(c / Ws)


# ----------------------------------------------------------------------------
# CLI / parsing
# ----------------------------------------------------------------------------
def parse_args(argv):
    p = argparse.ArgumentParser(description="Moss beat-4 renderer")
    p.add_argument("--dist", nargs="+", default=None,
                   help="stills: distances in metres (e.g. 1.0 0.45 0.012)")
    p.add_argument("--frames", default=None,
                   help="motion frames: 'a-b', 'a,b', 'a' (1-indexed)")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--view", default=None, choices=["shoots8"])
    p.add_argument("--shoots8", action="store_true",
                   help="also render shoots_8_grey.png")
    p.add_argument("--out", default=None)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--device", default="OPTIX")
    p.add_argument("--seed", type=int, default=island_mod.SEED)
    return p.parse_args(argv)


def _parse_dists(tokens):
    out = []
    for tok in tokens:
        for part in str(tok).replace(",", " ").split():
            out.append(float(part))
    return out


def _parse_res(text):
    s = str(text).lower().replace(" ", "")
    if "x" in s:
        a, b = s.split("x", 1)
        return int(a), int(b)
    v = int(s)
    return v, v


def _parse_frames(spec, step=1):
    spec = str(spec).strip()
    step = max(1, int(step))
    m = re.fullmatch(r"([0-9]+)\s*-\s*([0-9]+)", spec)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1, step))
    m = re.fullmatch(r"([0-9]+)", spec)
    if m:
        return [int(m.group(1))]
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1, step))
        else:
            out.append(int(part))
    if not out:
        raise ValueError("bad --frames '%s'" % spec)
    return out


def dist_filename(d):
    """Stable still filename for a path distance in metres."""
    d = float(d)
    if abs(d - 2.5) < 1e-6:
        return "log_2p5m.png"
    if abs(d - 1.0) < 1e-6:
        return "log_1m.png"
    if d <= 0.0125:
        mm = int(round(d * 1000.0))
        return "leaf_%dmm.png" % mm
    if d >= 0.025:
        cm = int(round(d * 100.0))
        return "moss_%dcm.png" % cm
    mm = d * 1000.0
    if abs(mm - round(mm)) < 1e-3:
        return "moss_%dmm.png" % int(round(mm))
    return "moss_%gmm.png" % mm


# ----------------------------------------------------------------------------
# Blender helpers
# ----------------------------------------------------------------------------
def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras,
                  bpy.data.lights, bpy.data.worlds):
        for item in list(block):
            try:
                block.remove(item)
            except Exception:
                pass


def setup_cycles(scene, device, samples, width, height):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    try:
        scene.render.image_settings.compression = 15
    except Exception:
        pass
    try:
        scene.render.use_motion_blur = False
    except Exception:
        pass

    dev = str(device).upper()
    if dev == "CPU":
        scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "GPU"
        dev_type = dev if dev in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL") else "OPTIX"
        try:
            prefs = None
            addons = bpy.context.preferences.addons
            if "cycles" in addons:
                prefs = addons["cycles"].preferences
            else:
                for key in addons.keys():
                    if "cycles" in key.lower():
                        prefs = addons[key].preferences
                        break
            if prefs is not None:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                enabled = 0
                for d in prefs.devices:
                    d.use = (d.type == dev_type)
                    if d.use:
                        enabled += 1
                print("[moss] Cycles device=%s enabled_devices=%d"
                      % (dev_type, enabled))
        except Exception as exc:
            print("[moss] WARNING: device setup: %s" % exc)

    cy = scene.cycles
    cy.samples = int(samples)
    try:
        cy.use_adaptive_sampling = True
        cy.adaptive_threshold = 0.012
        cy.adaptive_min_samples = 32
    except Exception:
        try:
            cy.use_adaptive_sampling = False
        except Exception:
            pass
    cy.use_denoising = True
    for attr, val in (("denoiser", "OPENIMAGEDENOISE"),
                      ("denoising_input_passes", "RGB_ALBEDO"),
                      ("denoising_prefilter", "ACCURATE")):
        try:
            setattr(cy, attr, val)
        except Exception as exc:
            if attr == "denoising_input_passes":
                try:
                    cy.denoising_input_passes = "ALBEDO"
                except Exception:
                    print("[moss] WARNING: %s: %s" % (attr, exc))
            else:
                print("[moss] WARNING: %s: %s" % (attr, exc))
    for name, val in (("max_bounces", 8), ("diffuse_bounces", 3),
                      ("glossy_bounces", 4), ("transmission_bounces", 12),
                      ("transparent_max_bounces", 8), ("volume_bounces", 0)):
        try:
            setattr(cy, name, val)
        except Exception:
            pass
    for name in ("caustics_reflective", "caustics_refractive"):
        try:
            setattr(cy, name, False)
        except Exception:
            pass
    try:
        scene.display_settings.display_device = "sRGB"
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        try:
            scene.view_settings.view_transform = "Standard"
        except Exception:
            pass
    try:
        scene.view_settings.look = "None"
    except Exception:
        try:
            scene.view_settings.look = ""
        except Exception:
            pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    print("[moss] Cycles samples=%d denoise=OIDN RGB_ALBEDO device=%s"
          % (int(samples), scene.cycles.device))


def _get_input(node, names):
    for nm in names:
        try:
            s = node.inputs.get(nm)
        except Exception:
            s = None
        if s is not None:
            return s
    return None


def _set_input(node, names, value):
    s = _get_input(node, names)
    if s is None:
        return False
    if isinstance(value, (int, float)):
        s.default_value = float(value)
    elif isinstance(value, (tuple, list)):
        if len(value) == 3 and len(s.default_value) == 4:
            s.default_value = (value[0], value[1], value[2], 1.0)
        else:
            s.default_value = value
    return True


def setup_world(scene, grey=False):
    world = moss_mats.build_world(grey=grey)
    scene.world = world
    return world


def setup_lights(scene, grey=False):
    # low warm sun from behind (path.SUN_DIR is direction toward the sun)
    sd = bpy.data.lights.new("MossSun", type="SUN")
    sd.energy = 11.0 if not grey else 3.5
    sd.color = (1.0, 0.76, 0.44) if not grey else (1.0, 0.92, 0.78)
    sd.angle = math.radians(1.5)
    try:
        sd.use_shadow = True
    except Exception:
        pass
    so = bpy.data.objects.new("MossSun", sd)
    scene.collection.objects.link(so)
    v = Vector(camera_path.SUN_DIR).normalized()
    so.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    so.location = (0.0, 0.0, 2.0)

    # soft cool sky fill from a large overhead area light
    try:
        ad = bpy.data.lights.new("MossSkyFill", type="AREA")
        ad.shape = "DISK"
        ad.size = 4.0
        ad.energy = 62.0 if not grey else 32.0
        ad.color = (0.74, 0.86, 1.0) if not grey else (0.92, 0.95, 1.0)
        ao = bpy.data.objects.new("MossSkyFill", ad)
        scene.collection.objects.link(ao)
        ao.location = (0.0, 0.55, 2.0)
        ao.rotation_euler = (0.0, 0.0, 0.0)
    except Exception as exc:
        print("[moss] WARNING: sky fill skipped: %s" % exc)


def setup_camera(scene):
    cd = bpy.data.cameras.new("MossCam")
    cd.type = "PERSP"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = 24.0
    cd.clip_start = 0.0001
    cd.clip_end = 60.0
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cd.dof.aperture_ratio = 1.0
    cd.dof.focus_object = None
    cam = bpy.data.objects.new("MossCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    return cam


def camera_optics_for_distance(d, width=1920, height=1080, focus_distance=None):
    """Pure optics/clip/focus values for moss camera at distance d (m).

    Keeps lens/sensor/fstop above Blender's minimum: if lens or sensor would
    be < 2 mm, multiply lens, sensor_width, sensor_height and fstop by
    s = 2 / min(lens, sensor), preserving view angle and aperture diameter.
    """
    lens_mm = focal_length_for_distance(float(d)) * 1000.0
    sensor_mm = FOV_K * lens_mm
    sensor_h = sensor_mm * float(height) / float(width)
    fstop = float(fstop_for_distance(d))
    if lens_mm < 2.0 or sensor_mm < 2.0:
        s = 2.0 / min(lens_mm, sensor_mm)
        lens_mm *= s
        sensor_mm *= s
        sensor_h *= s
        fstop *= s
    clip_start = max(1e-5, 0.02 * float(d))
    if clip_start < 1e-6:
        clip_start = 1e-5
    if focus_distance is None:
        focus_distance = float(d)
    focus_m = max(1e-6, float(focus_distance))
    return {"lens": lens_mm, "sensor_width": sensor_mm,
            "sensor_height": sensor_h, "fstop": fstop,
            "clip_start": clip_start, "focus_distance": focus_m}


def aim_camera_path(cam, st, width, height):
    """Set camera from path.CameraState; 24 mm far, macro ratio close in."""
    d = float(st.distance)
    opt = camera_optics_for_distance(
        d, width, height,
        focus_distance=float(getattr(st, "focus_distance", d)))
    cd = cam.data
    cd.lens = float(opt["lens"])
    cd.sensor_width = float(opt["sensor_width"])
    cd.sensor_height = float(opt["sensor_height"])
    cd.clip_start = float(opt["clip_start"])
    cd.clip_end = 60.0
    cd.dof.use_dof = True
    cd.dof.focus_distance = float(opt["focus_distance"])
    cd.dof.aperture_fstop = float(opt["fstop"])
    # read back after Blender-like clamps; fail loudly if framing drifts
    rb_lens = float(cd.lens)
    rb_sw = float(cd.sensor_width)
    rb_sh = float(cd.sensor_height)
    if rb_lens <= 0.0 or rb_sw <= 0.0 or rb_sh <= 0.0:
        raise RuntimeError("camera read-back invalid lens/sensor: %r"
                           % ((rb_lens, rb_sw, rb_sh),))
    rb_hfov = math.degrees(2.0 * math.atan(rb_sw / (2.0 * rb_lens)))
    target_hfov = math.degrees(2.0 * math.atan(FOV_K / 2.0))
    if abs(rb_hfov - target_hfov) > 0.1:
        raise RuntimeError(
            "camera read-back hfov %.3f deg differs from %.3f deg > 0.1 "
            "(lens %.4f sensor %.4f clipped?)"
            % (rb_hfov, target_hfov, rb_lens, rb_sw))
    rb_clip = float(cd.clip_start)
    if rb_clip < 1e-6 or abs(rb_clip - opt["clip_start"]) > max(
            1e-9, 1e-6 * opt["clip_start"]):
        raise RuntimeError("camera clip_start read-back %.9g != %.9g "
                           "(Blender min 1e-6)" % (rb_clip, opt["clip_start"]))
    rb_focus = float(cd.dof.focus_distance)
    if rb_focus < 1e-6 or abs(rb_focus - opt["focus_distance"]) > max(
            1e-9, 1e-6 * opt["focus_distance"]):
        raise RuntimeError("camera focus_distance read-back %.9g != %.9g "
                           "(Blender min 1e-6)" % (rb_focus,
                                                   opt["focus_distance"]))
    cam.location = Vector(st.position)
    aim = Vector(st.aim).normalized()
    q = aim.to_track_quat("-Z", "Y")
    roll = float(getattr(st, "roll", 0.0) or 0.0)
    if abs(roll) > 1e-9:
        q = q @ Quaternion((0.0, 0.0, 1.0), math.radians(roll))
    cam.rotation_quaternion = q
    return rb_lens, rb_sw


def apply_distance_look(scene, d_m):
    """Apply smooth per-distance exposure and keep backdrop brightness steady."""
    ev = float(exposure_for_distance(d_m))
    try:
        scene.view_settings.exposure = ev
    except Exception:
        pass
    if scene.world is not None and scene.world.use_nodes:
        nodes = scene.world.node_tree.nodes
        node = nodes.get("MossBackdrop") if hasattr(nodes, "get") else None
        if node is None:
            for n in nodes:
                if n.type == "BACKGROUND":
                    node = n
                    break
        if node is not None:
            # backdrop stays at its authored display level while scene
            # exposure changes; smooth in ln(d) via EV curve
            node.inputs[1].default_value = max(0.02, 2.0 ** (-ev))
    return ev


def _mesh_from_arrays(name, verts, tris, mat_ids=None, info=None,
                      materials=None, smooth=True, uv=None):
    verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
    tris = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    nv = len(verts)
    nf = len(tris)
    mesh = bpy.data.meshes.new(name + "_mesh")
    if nv == 0 or nf == 0:
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj
    mesh.vertices.add(nv)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(int(nf * 3))
    mesh.loops.foreach_set("vertex_index", tris.ravel())
    mesh.polygons.add(nf)
    mesh.polygons.foreach_set("loop_start",
                              (np.arange(nf, dtype=np.int32) * 3))
    mesh.polygons.foreach_set("loop_total", np.full(nf, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.full(nf, bool(smooth),
                                                    dtype=bool))
    if uv is not None:
        arr_uv = np.asarray(uv, dtype=np.float32).reshape(-1, 2)
        if len(arr_uv) == nv:
            loop_uv = np.ascontiguousarray(arr_uv[tris.ravel()],
                                           dtype=np.float32)
            uvl = mesh.uv_layers.new(name="UVMap")
            uvl.data.foreach_set("uv", loop_uv.ravel())
    if info is not None:
        a = mesh.color_attributes.new("info", "FLOAT_COLOR", "POINT")
        arr = np.ascontiguousarray(info, dtype=np.float32).reshape(-1, 4)
        if len(arr) == nv:
            a.data.foreach_set("color", arr.ravel())
    mesh.update(calc_edges=False)
    if materials:
        for m in materials:
            mesh.materials.append(m)
    if mat_ids is not None and len(materials or []) > 1:
        ids = np.ascontiguousarray(mat_ids, dtype=np.int32)
        if len(ids) == nf:
            mesh.polygons.foreach_set("material_index", ids.tolist())
            mesh.update(calc_edges=False)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _instance(name, mesh, M=None):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if M is not None:
        obj.matrix_world = Matrix(np.asarray(M, dtype=np.float64).tolist())
    return obj


def _make_backdrop(scene, mats, radius=3.0, n_seg=48, n_ring=24):
    """Inward-facing emission sphere behind everything (camera-visible only)."""
    verts = [[0.0, 0.0, radius]]
    for k in range(1, n_ring):
        th = math.pi * k / n_ring
        rr = radius * math.sin(th)
        z = radius * math.cos(th)
        for j in range(n_seg):
            ph = 2.0 * math.pi * j / n_seg
            verts.append([rr * math.cos(ph), rr * math.sin(ph), z])
    south = len(verts)
    verts.append([0.0, 0.0, -radius])
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((0, 1 + j, 1 + jn))
    for k in range(n_ring - 2):
        a = 1 + k * n_seg
        b = 1 + (k + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((a + j, b + j, a + jn))
            tris.append((a + j, b + jn, a + jn))
    last = 1 + (n_ring - 2) * n_seg
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((south, last + jn, last + j))
    tris = np.asarray(tris, dtype=np.int32)
    obj = _mesh_from_arrays("backdrop", verts, tris,
                            materials=[mats["backdrop"]], smooth=True)
    try:
        obj.visible_camera = True
        obj.visible_diffuse = False
        obj.visible_glossy = False
        obj.visible_transmission = True
        obj.visible_volume_scatter = False
        obj.visible_shadow = False
    except Exception as exc:
        print("[moss] WARNING: backdrop visibility: %s" % exc)
    return obj


def _forest_floor_z(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = -0.60 + 0.10 * np.maximum(0.0, -y)
    z += (0.055 * np.sin(0.31 * x + 0.17 * y + 0.4)
          * np.cos(0.23 * y - 0.12 * x + 1.1)
          + 0.030 * np.sin(0.83 * x - 0.47 * y + 2.0))
    return z


def _build_forest_floor(scene, mats, radius=34.0, n_r=34, n_theta=72):
    """Soft green forest floor disc out to ~30 m with terrain height."""
    verts = [[0.0, 0.0, float(_forest_floor_z(0.0, 0.0))]]
    rs = radius * (np.arange(1, n_r + 1, dtype=np.float64) / n_r) ** 1.35
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    for r in rs:
        x = r * np.cos(th)
        y = r * np.sin(th)
        z = _forest_floor_z(x, y)
        verts.extend(np.column_stack([x, y, z]).tolist())
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        tris.append((0, 1 + j, 1 + jn))
    for i in range(n_r - 1):
        a = 1 + i * n_theta
        b = 1 + (i + 1) * n_theta
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            tris.append((a + j, b + j, a + jn))
            tris.append((b + j, b + jn, a + jn))
    return _mesh_from_arrays("forest_floor", verts,
                             np.asarray(tris, dtype=np.int32),
                             materials=[mats["floor"]], smooth=True)


def _trunk_proto_mesh(index, seed=20250607 + 91):
    """Unit trunk: height 1, base radius 1, 8 sides, slight bend/taper."""
    rng = np.random.default_rng(seed + index * 17)
    sides = 8
    rings = 6
    bend_x = rng.uniform(-0.18, 0.18)
    bend_y = rng.uniform(-0.18, 0.18)
    verts = []
    for k in range(rings):
        f = k / (rings - 1)
        z = f
        rad = 1.0 - 0.30 * f
        cx = bend_x * math.sin(math.pi * f * 0.8)
        cy = bend_y * math.sin(math.pi * f * 0.8)
        for j in range(sides):
            a = 2.0 * math.pi * j / sides
            verts.append([cx + rad * math.cos(a),
                          cy + rad * math.sin(a), z])
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for k in range(rings - 1):
        a = k * sides
        b = (k + 1) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            tris.append((a + j, b + j, a + jn))
            tris.append((b + j, b + jn, a + jn))
    # caps (top/bottom)
    verts = np.vstack([verts, [bend_x * 0.0, bend_y * 0.0, 0.0],
                       [bend_x * 0.75, bend_y * 0.75, 1.0]])
    nv = len(verts)
    ci_b = nv - 2
    ci_t = nv - 1
    for j in range(sides):
        jn = (j + 1) % sides
        tris.append((ci_b, jn, j))
        last = (rings - 1) * sides
        tris.append((ci_t, last + j, last + jn))
    return verts, np.asarray(tris, dtype=np.int32)


def build_background(scene, mats, seed=20250607, n_trunks=55):
    """Real near-background: forest floor to ~30 m and 55 blurred trunks."""
    floor_obj = _build_forest_floor(scene, mats)
    floor_tris = len(floor_obj.data.polygons)
    trunk_meshes = []
    for i in range(3):
        tv, tt = _trunk_proto_mesh(i, seed)
        tobj = _mesh_from_arrays("trunk_proto_%d" % i, tv, tt,
                                 materials=[mats["trunk"]], smooth=True)
        trunk_meshes.append(tobj.data)
        bpy.data.objects.remove(tobj, do_unlink=True)
    rng = np.random.default_rng(seed + 303)
    sun = np.asarray(camera_path.SUN_DIR, dtype=np.float64)
    sun_h = np.array([sun[0], sun[1]], dtype=np.float64)
    sun_h = sun_h / max(np.linalg.norm(sun_h), 1e-9)
    placed = []
    tries = 0
    trunk_rendered_tris = 0
    while len(placed) < n_trunks and tries < 4000:
        tries += 1
        r = 3.0 + 27.0 * (rng.random() ** 0.72)
        th = rng.uniform(0.0, 2.0 * math.pi)
        x = r * math.cos(th)
        y = r * math.sin(th)
        width = rng.uniform(0.20, 0.60)
        rad = width * 0.5
        # keep a sun gap toward the low sun (ahead-left) so trunks do not
        # shade the log / hero leaf and pale gold-green gaps stay open
        vh = np.array([x, y], dtype=np.float64)
        proj = float(vh @ sun_h)
        perp = abs(float(vh[0] * sun_h[1] - vh[1] * sun_h[0]))
        if proj > 0.0 and perp < 0.95 + proj * 0.16 + rad:
            continue
        # avoid overlapping trunks too closely
        if any((x - px) ** 2 + (y - py) ** 2 < (0.55 * (rad + pr) + 0.3) ** 2
               for px, py, pr in placed):
            continue
        placed.append((x, y, rad))
        height = rng.uniform(8.0, 25.0)
        ground = float(_forest_floor_z(x, y)) - 0.15
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        proto_i = int(rng.integers(0, len(trunk_meshes)))
        R = Matrix.Rotation(yaw, 4, "Z")
        S = Matrix(((rad, 0.0, 0.0, 0.0),
                    (0.0, rad, 0.0, 0.0),
                    (0.0, 0.0, height, 0.0),
                    (0.0, 0.0, 0.0, 1.0)))
        T = Matrix.Translation((x, y, ground))
        obj = _instance("trunk", trunk_meshes[proto_i], None)
        obj.matrix_world = T @ R @ S
        trunk_rendered_tris += len(trunk_meshes[proto_i].polygons)
    stats = {
        "trunks": len(placed), "trunk_protos": len(trunk_meshes),
        "trunk_tris_each": [len(m.polygons) for m in trunk_meshes],
        "trunk_instances_tris": int(trunk_rendered_tris),
        "floor_tris": floor_tris,
        "total_tris": int(trunk_rendered_tris + floor_tris),
    }
    return stats


def _build_mesh_library(scene, proto, mats):
    """Create one shared mesh datablock per prototype (linked instances)."""
    lib = {}
    for kind, protos in (("shoots", proto["shoots"]),
                         ("fronds", proto["fronds"]),
                         ("sporophytes", proto["sporophytes"]),
                         ("needles", proto["needles"]),
                         ("dry_leaves", proto["dry_leaves"]),
                         ("tiny_plants", proto.get("tiny_plants", []))):
        meshes = []
        for i, p in enumerate(protos):
            keys = p.get("mat_keys") or (
                ["leaf", "stem", "hero_leaf"] if kind == "shoots"
                else ["leaf", "stem"] if kind in ("fronds", "tiny_plants")
                else ["stalk", "capsule"] if kind == "sporophytes"
                else ["dry_leaf"] if kind == "dry_leaves"
                else ["needle"])
            materials = [mats[k] for k in keys]
            obj = _mesh_from_arrays(
                "%s_proto_%d" % (kind, i), p["verts"], p["tris"],
                mat_ids=p.get("mat_ids"), info=p.get("info"),
                materials=materials, uv=p.get("uv"))
            meshes.append(obj.data)
            bpy.data.objects.remove(obj, do_unlink=True)
        lib[kind] = meshes
    # single-mesh assets
    for kind in ("log", "bark_ridges", "twig"):
        p = proto[kind]
        keys = p.get("mat_keys") or ["ground"]
        materials = [mats[k] for k in keys]
        obj = _mesh_from_arrays(kind, p["verts"], p["tris"],
                                mat_ids=p.get("mat_ids"), info=p.get("info"),
                                materials=materials)
        lib[kind] = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
    return lib


def _build_island_scene(scene, island, mats, width, height, grey_style=False):
    """Upload all island geometry to Blender as linked mesh instances."""
    proto = island["proto"]
    lib = _build_mesh_library(scene, proto, mats)
    stats = {
        "unique_meshes": sum(len(v) if isinstance(v, list) else 1
                             for v in lib.values()),
        "instances": 0,
        "triangles": 0,
    }

    def add_instances(kind, inst_list, mesh_list, matrix_key="matrix",
                      name_prefix=None):
        n = 0
        tris = 0
        for inst in inst_list:
            mesh = mesh_list[inst["proto"]]
            _instance(name_prefix or kind, mesh, inst[matrix_key])
            n += 1
            tris += len(mesh.polygons)
        stats["instances"] += n
        stats["triangles"] += tris
        return n, tris

    n_shoot, t_shoot = add_instances("shoots", island["shoots"],
                                     lib["shoots"])
    n_frond, t_frond = add_instances("fronds", island["fronds"],
                                     lib["fronds"])
    n_sporo, t_sporo = add_instances("sporophytes", island["sporophytes"],
                                     lib["sporophytes"])
    n_needle, t_needle = add_instances("needles", island["needles"],
                                       lib["needles"])
    n_dry, t_dry = add_instances("dry_leaves", island["dry_leaves"],
                                 lib["dry_leaves"])
    n_tiny, t_tiny = 0, 0
    if lib.get("tiny_plants"):
        n_tiny, t_tiny = add_instances("tiny_plants",
                                       island["tiny_plants"],
                                       lib["tiny_plants"])

    # log, bark ridges, twig
    _instance("log", lib["log"])
    _instance("bark_ridges", lib["bark_ridges"])
    _instance("twig", lib["twig"])
    stats["instances"] += 3
    stats["triangles"] += (len(lib["log"].polygons)
                           + len(lib["bark_ridges"].polygons)
                           + len(lib["twig"].polygons))

    # dew template mesh + linked instances
    ddew = island["dew"]
    dew_obj = _mesh_from_arrays(
        "dew_proto", ddew["template_verts"], ddew["template_tris"],
        info=None,
        materials=[mats["dew"]], smooth=True)
    dew_mesh = dew_obj.data
    bpy.data.objects.remove(dew_obj, do_unlink=True)
    stats["unique_meshes"] += 1
    centers = ddew["centers"]
    normals = ddew["normals"]
    radii = ddew["radii"]
    from mathutils import Matrix as _M
    for i in range(len(centers)):
        c = Vector(centers[i])
        n = Vector(normals[i]).normalized()
        q = n.to_track_quat("Z", "Y")
        R = q.to_matrix().to_4x4()
        rr = float(radii[i])
        S = _M(((rr, 0.0, 0.0, 0.0),
                (0.0, rr, 0.0, 0.0),
                (0.0, 0.0, rr, 0.0),
                (0.0, 0.0, 0.0, 1.0)))
        T = _M.Translation(c)
        obj = _instance("dew", dew_mesh, None)
        obj.matrix_world = T @ R @ S
    stats["instances"] += len(centers)
    stats["triangles"] += len(centers) * len(dew_mesh.polygons)

    return stats, {
        "shoots": (n_shoot, t_shoot), "fronds": (n_frond, t_frond),
        "sporophytes": (n_sporo, t_sporo), "needles": (n_needle, t_needle),
        "dry_leaves": (n_dry, t_dry), "tiny_plants": (n_tiny, t_tiny),
        "dew": (len(centers),
                                             len(centers) * len(dew_mesh.polygons)),
        "log": (1, len(lib["log"].polygons)),
        "bark_ridges": (1, len(lib["bark_ridges"].polygons)),
        "twig": (1, len(lib["twig"].polygons)),
    }


# ----------------------------------------------------------------------------
# Shoot line-up on grey (asset test)
# ----------------------------------------------------------------------------
def build_shoots8_scene(scene, shoots_data, mats, width, height):
    """8 shoot prototypes side by side on a neutral grey studio backdrop."""
    setup_world(scene, grey=True)
    setup_lights(scene, grey=True)

    # grey floor
    S = 1.2
    floor_v = np.array([[-S, -S, -0.0005], [S, -S, -0.0005],
                        [S, S, -0.0005], [-S, S, -0.0005]], dtype=np.float64)
    floor_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    floor_mat = bpy.data.materials.new("grey_floor")
    floor_mat.use_nodes = True
    nt = floor_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input(bs, ("Base Color",), (BG_GREY_LINEAR, BG_GREY_LINEAR,
                                     BG_GREY_LINEAR, 1.0))
    _set_input(bs, ("Roughness",), 0.9)
    _set_input(bs, ("Specular IOR Level", "Specular"), 0.1)
    nt.links.new(bs.outputs[0], out.inputs["Surface"])
    _mesh_from_arrays("grey_floor", floor_v, floor_t,
                      materials=[floor_mat], smooth=False)

    shoots = shoots_data["shoots"]
    spacing = 0.0125
    n = len(shoots)
    # meshes + linked objects, each prototype placed once
    total_tris = 0
    for i, p in enumerate(shoots):
        keys = ["leaf", "stem", "hero_leaf"]
        materials = [mats[k] for k in keys]
        obj = _mesh_from_arrays("shoot8_%d" % i, p["verts"], p["tris"],
                                mat_ids=p.get("mat_ids"), info=p.get("info"),
                                materials=materials, uv=p.get("uv"))
        x = (i - (n - 1) / 2.0) * spacing
        obj.location = (float(x), 0.0, 0.0)
        # slight turn so the rosette shape and hero leaf read clearly
        obj.rotation_euler = (0.0, 0.0, math.radians(18.0 * (i - 3.5)))
        total_tris += len(obj.data.polygons)

    cam = setup_camera(scene)
    # studio camera: look slightly down at the line-up
    d = 0.115
    target = Vector((0.0, 0.0, 0.018))
    az = math.radians(0.0)
    el = math.radians(8.0)
    pos = Vector((d * math.sin(az), -d * math.cos(el) * math.cos(az),
                  target.z + d * math.sin(el)))
    aim = (target - pos).normalized()
    cd = cam.data
    lens_mm = MACRO_M * d * 1000.0
    sensor_mm = FOV_K * lens_mm
    cd.lens = lens_mm
    cd.sensor_width = sensor_mm
    cd.sensor_height = sensor_mm * height / width
    cd.clip_start = 0.001
    cd.clip_end = 20.0
    cd.dof.use_dof = True
    cd.dof.focus_distance = d
    cd.dof.aperture_fstop = 11.0
    cam.location = pos
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = aim.to_track_quat("-Z", "Y")
    print("[moss] shoots8 line-up: 8 prototypes, spacing %.1f mm, "
          "%d triangles, grey studio" % (spacing * 1000.0, total_tris))
    return total_tris


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def render_to_file(scene, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.png"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except Exception:
            pass
    scene.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    if not os.path.exists(tmp):
        raise RuntimeError("render did not write %s" % tmp)
    os.replace(tmp, path)


def _build_full_scene(scene, island, mats, args, width, height):
    setup_cycles(scene, args.device, args.samples, width, height)
    setup_world(scene, grey=False)
    setup_lights(scene, grey=False)
    cam = setup_camera(scene)
    stats, by_kind = _build_island_scene(scene, island, mats, width, height)
    bg = build_background(scene, mats)
    return cam, stats, by_kind, bg


def create_hero_net_image(cmap, name="hero_cell_net"):
    """Create Blender image datablock from baked micro_cells cell net."""
    pix = island_mod.bake_hero_cell_net(cmap)
    h, w = pix.shape[0], pix.shape[1]
    img = bpy.data.images.new(name, width=w, height=h, alpha=True,
                              float_buffer=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    img.pixels.foreach_set(
        np.ascontiguousarray(pix, dtype=np.float32).reshape(-1))
    try:
        img.update()
    except Exception:
        pass
    return img


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    width, height = _parse_res(args.res)

    frames_mode = args.frames is not None
    if args.view == "shoots8":
        out_dir = args.out or "renders/l1"
        out_path = (out_dir if out_dir.lower().endswith(".png")
                    else os.path.join(out_dir, "shoots_8_grey.png"))
        if os.path.exists(out_path):
            print("[moss] SKIP shoots8 exists path=%s" % out_path)
            return
        t_start = time.time()
        t0 = time.time()
        data = ms.build_shoots()
        t_build = time.time() - t0
        scene = bpy.context.scene
        clear_scene()
        setup_cycles(scene, args.device, args.samples, width, height)
        hero_img = create_hero_net_image(data["cmap"])
        mats = moss_mats.build_materials(hero_img)
        total_tris = build_shoots8_scene(scene, data, mats, width=width,
                                         height=height)
        t_r = time.time()
        render_to_file(scene, out_path)
        dt = time.time() - t_r
        print("[moss] BUILD shoots8 total=%.2fs (shoots %.2fs) tris=%d "
              "instances=8 unique_meshes=8 render=%.2fs path=%s"
              % (time.time() - t0, t_build, total_tris, dt, out_path))
        print("[moss] DONE total=%.2fs" % (time.time() - t_start))
        return

    if not frames_mode:
        if args.dist is None:
            raise SystemExit("need --dist, --frames or --view shoots8")
        out_dir = args.out or "renders/l1"
        dists = _parse_dists(args.dist)
        # filter existing stills (resumable)
        todo = []
        for d in dists:
            p = (out_dir if out_dir.lower().endswith(".png")
                 else os.path.join(out_dir, dist_filename(d)))
            if os.path.exists(p):
                print("[moss] SKIP still exists path=%s" % p)
                continue
            todo.append((float(d), p))
        shoots8_path = (os.path.join(out_dir, "shoots_8_grey.png")
                        if args.shoots8 and not out_dir.lower().endswith(".png")
                        else None)
        if shoots8_path and os.path.exists(shoots8_path):
            print("[moss] SKIP shoots8 exists path=%s" % shoots8_path)
            shoots8_path = None
        if not todo and shoots8_path is None:
            print("[moss] DONE all stills exist")
            return
    else:
        out_dir = args.out or "frames/moss"
        frames = _parse_frames(args.frames, args.step)
        todo = []
        for f in frames:
            p = os.path.join(out_dir, "%04d.png" % int(round(f)))
            if os.path.exists(p):
                print("[moss] SKIP frame=%s exists path=%s" % (f, p))
                continue
            todo.append((float(f), p))
        shoots8_path = None
        if not todo:
            print("[moss] DONE all frames exist")
            return

    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene

    # ---- build island + Blender scene once ----
    t0 = time.time()
    island = island_mod.build_island(seed=args.seed)
    t_island = time.time() - t0
    chk = island["checks"]
    c = chk["instances"]
    print("[moss] ISLAND build=%.2fs unique_meshes=%d instances: shoots=%d "
          "fronds=%d sporophytes=%d needles=%d dry=%d dew=%d | triangles=%d "
          "(shoots %d, fronds %d, dew %d)"
          % (t_island, chk["unique_meshes"], c["shoots"], c["fronds"],
             c["sporophytes"], c["needles"], c["dry_leaves"], c["dew"],
             chk["rendered_tris_total"],
             chk["rendered_tris_by_kind"]["shoots"],
             chk["rendered_tris_by_kind"]["fronds"],
             chk["rendered_tris_by_kind"]["dew"]))
    print("[moss] CHECKS path min %.2f mm (>4), view-cone violations %d, "
          "density %.2f/cm2 (<10cm) & %.2f (/cm2 70-80cm), heights "
          "%.1f..%.1f mm, dew %d %.2f..%.2f mm, near drop gap %.2f mm"
          % (chk["path_min_mm"], chk["view_cone_violations"],
             chk["density_inner"], chk["density_80"],
             chk["height_min_mm"], chk["height_max_mm"], chk["dew_count"],
             chk["dew_diam_min_mm"], chk["dew_diam_max_mm"],
             chk["dew_near_hero_gap_mm"]))

    clear_scene()
    hero_img = create_hero_net_image(island["cmap"])
    mats = moss_mats.build_materials(hero_img)
    t_b = time.time()
    cam, stats, by_kind, bg = _build_full_scene(scene, island, mats, args,
                                                width, height)
    t_build = time.time() - t_b
    print("[moss] BUILD blender=%.2fs (island %.2fs + scene %.2fs) "
          "unique_meshes=%d instances=%d triangles=%d device=%s "
          "res=%dx%d samples=%d"
          % (t_build, t_island, t_build - 0.0, stats["unique_meshes"],
             stats["instances"], stats["triangles"], args.device,
             width, height, args.samples))
    print("[moss] BY KIND " + ", ".join(
        "%s=%d/%d" % (k, v[0], v[1]) for k, v in by_kind.items()))
    print("[moss] BACKGROUND trunks=%d (3 prototypes, %s tris each) "
          "trunk_tris=%d floor_tris=%d total_bg_tris=%d; world scene "
          "tris=%d (island+background)"
          % (bg["trunks"], bg["trunk_tris_each"],
             bg["trunk_instances_tris"], bg["floor_tris"],
             bg["total_tris"],
             stats["triangles"] + bg["total_tris"]))
    sys.stdout.flush()

    # ---- stills ----
    if not frames_mode:
        for i, (d, path) in enumerate(todo):
            fr = camera_path.frame_for_distance(d)
            st = camera_path.state(fr)
            lens_mm, sensor_mm = aim_camera_path(cam, st, width, height)
            ev = apply_distance_look(scene, st.distance)
            fstop = fstop_for_distance(st.distance)
            bg_px = blur_fraction(st.distance + 0.5, st.distance, fstop,
                                  width) * width
            t_f = time.time()
            render_to_file(scene, path)
            dt = time.time() - t_f
            size = os.path.getsize(path) if os.path.exists(path) else -1
            print("[moss] STILL %d/%d dist=%.4g m frame=%.2f focus=%.4g "
                  "fstop=%.2f lens=%.1fmm ev=%+.2f bg_blur~%.0fpx "
                  "time=%.2fs path=%s bytes=%d"
                  % (i + 1, len(todo), d, fr, st.focus_distance, fstop,
                     lens_mm, ev, bg_px, dt, path, size))
            sys.stdout.flush()
        if shoots8_path is not None:
            # reuse already-built shoot prototypes for the line-up
            t_s8 = time.time()
            clear_scene()
            setup_cycles(scene, args.device, args.samples, width, height)
            mats2 = moss_mats.build_materials(hero_img)
            build_shoots8_scene(scene, island["shoots_data"], mats2,
                                width, height)
            render_to_file(scene, shoots8_path)
            print("[moss] STILL shoots8 time=%.2fs path=%s"
                  % (time.time() - t_s8, shoots8_path))
        print("[moss] DONE total=%.2fs" % (time.time() - t_start))
        return

    # ---- frames ----
    for i, (f, path) in enumerate(todo):
        st = camera_path.state(f)
        lens_mm, sensor_mm = aim_camera_path(cam, st, width, height)
        ev = apply_distance_look(scene, st.distance)
        fstop = fstop_for_distance(st.distance)
        t_f = time.time()
        render_to_file(scene, path)
        dt = time.time() - t_f
        size = os.path.getsize(path) if os.path.exists(path) else -1
        print("[moss] FRAME %d/%d f=%d t=%.3fs dist=%.4g m focus=%.4g "
              "fstop=%.2f lens=%.1fmm ev=%+.2f time=%.2fs path=%s bytes=%d"
              % (i + 1, len(todo), int(round(f)),
                 camera_path.time_of_frame(f), st.distance,
                 st.focus_distance, fstop, lens_mm, ev, dt, path, size))
        sys.stdout.flush()
    print("[moss] DONE total=%.2fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
