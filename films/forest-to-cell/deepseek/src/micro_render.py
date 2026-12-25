"""Renderer for the moss leaf (beat 5) and hero cell (beat 6).

Units: micrometres, origin at the centre of the hero cell.  Both views read
the same seeded map from micro_cells.py.

Stills:
  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/micro_render.py -- --view leaf --dist 1500 400 \
      --out renders/m2 --res 1280x720 --samples 256 --device OPTIX

Motion frames (follows src/path.py state(frame)):
  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/micro_render.py -- --frames 1000-1001 \
      --out frames/micro --res 1920x1080 --samples 256 --device OPTIX
Writes NNNN.png under a temporary name first and skips existing frames.

Camera: field of view fixed to the path's 24 mm lens / 36 mm sensor, i.e.
frame width = 1.5 * distance.  A constant macro thin-lens ratio
(physical focal length = 0.35 * distance) is kept by scaling lens and sensor
together; Blender treats lens_mm/1000 as scene units, so aperture radius is
0.35 * d / (2 * fstop).  fstop is a smooth C1 function of ln(distance)
through the knots below, solved from the thin-lens blur disc:
  c / frame_width = m^2 * |z| / (N * (1-m) * k * (d - z))
and tuned so the requested sharp zones hold at 1500, 400, 120, 40, 20 um.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
import time

import numpy as np
import bpy
from mathutils import Vector

# make sibling modules importable regardless of Blender's script cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import micro_cells as mc
import micro_mats
import micro_geo
import path as camera_path

# Optics: use the film path's fixed lens/sensor ratio for continuous joining.
FOV_K = float(camera_path.SENSOR_WIDTH_MM) / float(camera_path.FOCAL_LENGTH_MM)  # 1.5
MACRO_M = 0.35
BLUR_BOUND = 0.0014     # sharp-zone blur disc diameter / frame width

# fstop knots (distance um, fstop) in ln(distance); C1 shape-preserving
# interpolation.  Values derived from the blur formula at the sharp-zone
# boundaries: 1500 um central 70 % width, 400 um central 60 %, 120 um hero +
# neighbours, 40/20 um |z| <= 4 um sharp.
FSTOP_KNOTS_D = [20.0, 40.0, 120.0, 400.0, 1500.0, 5000.0, 12000.0]
FSTOP_KNOTS_N = [23.5, 10.5, 4.2, 2.2, 5.9, 10.5, 18.0]
_FSTOP_U = [math.log(d) for d in FSTOP_KNOTS_D]
_FSTOP_Y = list(FSTOP_KNOTS_N)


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


def fstop_for_distance(d_um):
    """Smooth C1 aperture function of ln(distance) (um)."""
    d = max(float(d_um), 1e-6)
    u = math.log(d)
    x = _FSTOP_U
    y = _FSTOP_Y
    m = _FSTOP_M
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
    return max(0.5, h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1])


def blur_fraction(z_um, d_um, fstop):
    """Blur disc diameter / frame width for a point z above focus plane."""
    z = float(z_um)
    d = float(d_um)
    s2 = d - z
    if s2 <= 0.0:
        return 99.0
    return (MACRO_M * MACRO_M * abs(z)) / (fstop * (1.0 - MACRO_M) * FOV_K * s2)


def parse_args(argv):
    p = argparse.ArgumentParser(description="Micro leaf/cell renderer")
    p.add_argument("--view", choices=["leaf", "cell"], default=None)
    p.add_argument("--dist", nargs="+", default=None,
                   help="stills: camera distances to target in um")
    p.add_argument("--frames", default=None,
                   help="motion frames 'a-b' (inclusive) or 'a', 1-indexed")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--res", default=None,
                   help="default 1920x1080 for --frames, 1280x720 for stills")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--device", default="OPTIX")
    p.add_argument("--shard", default=None,
                   help="i/n: render frames with frame % n == (i-1)")
    p.add_argument("--match", default=None,
                   help="work/micro_match.json exposure/colour-gain fade")
    p.add_argument("--calib", action="store_true",
                   help="render calibration frames to leaf_A/B/C_micro.png")
    p.add_argument("--calib-frames", default=None,
                   help="A,B,C frame numbers for --calib (default 823,829,835)")
    p.add_argument("--exposure", type=float, default=None)
    p.add_argument("--gain", nargs=3, type=float, default=None)
    p.add_argument("--fade-start", type=int, default=None)
    p.add_argument("--fade-end", type=int, default=None)
    p.add_argument("--time", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=mc.SEED)
    p.add_argument("--radius", type=float, default=None)
    return p.parse_args(argv)


def _parse_dists(tokens):
    out = []
    for tok in tokens:
        for part in str(tok).replace(",", " ").split():
            out.append(float(part))
    return out


def _parse_res(text):
    text = text.lower().replace(" ", "")
    if "x" in text:
        w, h = text.split("x", 1)
        return int(w), int(h)
    v = int(text)
    return v, v


def _parse_frames(spec, step):
    spec = str(spec).strip()
    m = re.fullmatch(r"([0-9]+)\s*-\s*([0-9]+)", spec)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        step = max(1, int(step))
        return list(range(a, b + 1, step))
    m = re.fullmatch(r"([0-9]+)", spec)
    if m:
        return [int(m.group(1))]
    # comma-separated fallback
    vals = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            vals.extend(range(int(a), int(b) + 1, max(1, int(step))))
        elif part:
            vals.append(int(part))
    if not vals:
        raise ValueError(f"bad --frames '{spec}'")
    return vals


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
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    try:
        scene.render.use_persistent_data = True
    except Exception:
        pass
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    try:
        scene.render.image_settings.compression = 15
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
                print(f"[render] Cycles device={dev_type} enabled_devices={enabled}")
            else:
                print("[render] WARNING: cycles preferences not found; relying on scene.cycles.device=GPU")
        except Exception as exc:
            print(f"[render] WARNING: could not configure {dev_type} devices: {exc}")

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
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
    except Exception as exc:
        print(f"[render] WARNING: denoiser OIDN: {exc}")
    for _val in ("RGB_ALBEDO", "ALBEDO"):
        try:
            cy.denoising_input_passes = _val
            break
        except Exception as exc:
            if _val == "ALBEDO":
                print(f"[render] WARNING: denoising_input_passes albedo: {exc}")
    try:
        cy.denoising_prefilter = "ACCURATE"
    except Exception:
        pass
    for name, val in (("max_bounces", 4), ("diffuse_bounces", 1),
                      ("glossy_bounces", 2), ("transmission_bounces", 2),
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
        scene.view_settings.view_transform = "Standard"
    except Exception as exc:
        print(f"[render] WARNING: view_transform Standard: {exc}")
    try:
        scene.view_settings.look = "None"
    except Exception:
        try:
            scene.view_settings.look = ""
        except Exception:
            pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def setup_world(scene):
    world = bpy.data.worlds.new("micro_world")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is None:
        nt.nodes.clear()
        bg = nt.nodes.new("ShaderNodeBackground")
        out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs[0], out.inputs[0])
    bg.inputs[0].default_value = (0.30, 0.32, 0.22, 1.0)
    bg.inputs[1].default_value = 0.40
    return world


def setup_lights(scene):
    specs = [
        ("sun_back", (0.38, -0.48, 0.79), micro_mats.srgb(255, 242, 205), 1.25, 0.11),
        ("sun_fill", (0.45, -0.55, -0.70), micro_mats.srgb(240, 244, 232), 0.35, 0.30),
        ("sun_spec", (0.50, -0.60, -0.62), micro_mats.srgb(255, 250, 238), 1.90, 0.020),
    ]
    for name, direction, color, energy, angle in specs:
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = energy
        ld.color = color
        ld.angle = angle
        try:
            ld.use_shadow = True
        except Exception:
            pass
        ob = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(ob)
        d = Vector(direction).normalized()
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        ob.location = (0.0, 0.0, 500.0)


def setup_camera(scene):
    cd = bpy.data.cameras.new("micro_cam")
    cd.type = "PERSP"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = 50.0
    cd.clip_start = 0.05
    cd.clip_end = 50000.0
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cd.dof.aperture_ratio = 1.0
    cd.dof.focus_object = None
    cam = bpy.data.objects.new("micro_cam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_euler = (0.0, 0.0, 0.0)
    return cam


def aim_camera(cam, dist_um, focus_um=None, roll_deg=0.0, shift=(0.0, 0.0)):
    """Place camera above hero cell centre, square to the leaf."""
    d = float(dist_um)
    lens_mm = MACRO_M * d * 1000.0
    sensor_mm = FOV_K * lens_mm
    cd = cam.data
    cd.lens = lens_mm
    cd.sensor_width = sensor_mm
    cd.sensor_height = sensor_mm * 9.0 / 16.0
    cd.clip_start = max(0.01, 0.0005 * d)
    cd.clip_end = 50000.0
    cd.dof.use_dof = True
    cd.dof.focus_distance = float(focus_um) if focus_um is not None else d
    cd.dof.aperture_fstop = fstop_for_distance(d)
    cam.location = (float(shift[0]), float(shift[1]), d)
    cam.rotation_euler = (0.0, 0.0, math.radians(float(roll_deg)))
    return lens_mm, sensor_mm


def view_for_distance(d_um, override):
    if override in ("leaf", "cell"):
        return override
    return "leaf" if d_um > 250.0 else "cell"


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_or_build_map(seed):
    """Use cached map in old/ when available (same seed), else build."""
    cache = os.path.join(_project_root(), "old", "micro_map_v4.pkl")
    if int(seed) == int(mc.SEED) and os.path.exists(cache):
        try:
            with open(cache, "rb") as fh:
                cmap = pickle.load(fh)
            if len(cmap.get("cells", [])) > 1000 and "hero" in cmap:
                t0 = time.time()
                print(f"[render] MAP cached={cache} cells={len(cmap['cells'])} "
                      f"hero_id={cmap['hero_id']} load={time.time() - t0:.2f}s")
                return cmap, True
        except Exception as exc:
            print(f"[render] MAP cache failed ({exc}); building")
    t0 = time.time()
    cmap = mc.build_map(seed=seed)
    print(f"[render] MAP leaf_cells={len(cmap['cells'])} hero_id={cmap['hero_id']} "
          f"hero_chloroplasts={len(cmap['hero']['chloro']['pos'])} "
          f"build={time.time() - t0:.2f}s fov_k={FOV_K}")
    return cmap, False


_BLEND = None


def blend_bounds():
    """Leaf/cell crossfade in ln(distance) centred on 250 um and spanning
    at least 24 fractional frames (frame 829..1104 path)."""
    global _BLEND
    if _BLEND is None:
        try:
            f250 = camera_path.frame_for_distance(250.0e-6)
        except Exception:
            f250 = 885.36
        fa = math.ceil(f250 - 13.0)
        fb = math.floor(f250 + 13.0)
        d_hi = camera_path.state(fa).distance * 1e6
        d_lo = camera_path.state(fb).distance * 1e6
        _BLEND = (fa, fb, d_hi, d_lo)
    return _BLEND


def cell_weight(d_um):
    """0 = leaf version, 1 = cell version; C1 smoothstep in ln(distance)."""
    fa, fb, d_hi, d_lo = blend_bounds()
    if d_um >= d_hi:
        return 0.0
    if d_um <= d_lo:
        return 1.0
    u = (math.log(d_hi) - math.log(d_um)) / (math.log(d_hi) - math.log(d_lo))
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def leaf_join_factor(d_um):
    """0 = moss matte leaf look (>=5 mm), 1 = glowing micro (<=1.5 mm),
    smoothstep in ln(distance)."""
    d = max(float(d_um), 1e-9)
    if d >= 5000.0:
        return 0.0
    if d <= 1500.0:
        return 1.0
    u = (math.log(5000.0) - math.log(d)) / (math.log(5000.0) - math.log(1500.0))
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def leaf_fill_distance_um(cmap, width=1280, height=720):
    """Largest distance (um) whose frame rectangle is inside the leaf outline."""
    outline = cmap["leaf_outline"]
    aspect = float(width) / float(height)

    def fills(d):
        hw = 0.5 * FOV_K * d
        hh = hw / aspect
        cs = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        return all(mc._point_in_convex(c, outline) for c in cs)

    lo, hi = 50.0, 4000.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if fills(mid):
            lo = mid
        else:
            hi = mid
    return lo


def start_frame_6mm():
    """First integer frame whose path distance is <= 6 mm."""
    f0 = int(math.floor(camera_path.frame_for_distance(0.006))) - 3
    for f in range(max(1, f0), f0 + 12):
        if camera_path.state(f).distance <= 0.006 + 1e-12:
            return f
    return int(round(camera_path.frame_for_distance(0.006)))


def set_join_factor(factor):
    """Update every MICRO_JOIN Value node in the scene materials."""
    fac = float(factor)
    for mat in bpy.data.materials:
        if not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if getattr(node, "name", "") == "MICRO_JOIN":
                try:
                    node.outputs[0].default_value = fac
                except Exception:
                    pass


def set_output_mode(scene, transparent):
    """Opaque RGB or leaf-only RGBA PNG with film_transparent."""
    scene.render.film_transparent = bool(transparent)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.image_settings.color_depth = "8"


def _srgb_to_lin_np(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb_np(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * (x ** (1.0 / 2.4)) - 0.055)


def _load_bpy_rgb(path):
    """Read PNG with bpy.data.images (Non-Color raw display values 0..1),
    returns HxWx3 float32 bottom-up."""
    img = bpy.data.images.load(path, check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    w, h = img.size
    ch = int(getattr(img, "channels", 4) or 4)
    buf = np.empty(w * h * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, ch)[:, :, :3].astype(np.float32)
    bpy.data.images.remove(img)
    return arr


def _save_bpy_png(arr, out_path):
    """Write HxWx3 display values (0..1, bottom-up) as PNG via bpy image."""
    h, w = arr.shape[:2]
    img = bpy.data.images.new("micro_blend_out", width=w, height=h,
                              alpha=False, float_buffer=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    ch = int(getattr(img, "channels", 4) or 4)
    buf = np.ones((h, w, ch), dtype=np.float32)
    buf[:, :, :3] = np.clip(arr, 0.0, 1.0)
    img.pixels.foreach_set(buf.ravel())
    img.filepath_raw = os.path.abspath(out_path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def blend_files(leaf_path, cell_path, out_path, w_cell):
    """Linear-light crossfade inside the renderer (numpy + bpy images only)."""
    a = _load_bpy_rgb(leaf_path)
    b = _load_bpy_rgb(cell_path)
    if a.shape != b.shape:
        raise RuntimeError(f"blend size mismatch: {a.shape} vs {b.shape}")
    w = float(w_cell)
    lin = (1.0 - w) * _srgb_to_lin_np(a) + w * _srgb_to_lin_np(b)
    out = _lin_to_srgb_np(lin)
    tmp = out_path + ".tmp.png"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except Exception:
            pass
    _save_bpy_png(out, tmp)
    os.replace(tmp, out_path)


def _image_stats(path):
    arr = _load_bpy_rgb(path)
    y = (arr[:, :, 0] * 0.2126 + arr[:, :, 1] * 0.7152 +
         arr[:, :, 2] * 0.0722).mean() * 100.0
    rgb = arr.reshape(-1, 3).mean(axis=0) * 100.0
    return float(y), rgb


def compare_files(leaf_path, cell_path, label):
    ly, lrgb = _image_stats(leaf_path)
    cy, crgb = _image_stats(cell_path)
    dy = abs(ly - cy)
    drgb = np.abs(lrgb - crgb)
    ok = (dy < 3.0) and bool(np.all(drgb < 3.0))
    return (f"[render] COMPARE {label} leaf={leaf_path} cell={cell_path} "
            f"brightness leaf={ly:.2f}% cell={cy:.2f}% diff={dy:.2f} | "
            f"colour leaf=({lrgb[0]:.1f},{lrgb[1]:.1f},{lrgb[2]:.1f}) "
            f"cell=({crgb[0]:.1f},{crgb[1]:.1f},{crgb[2]:.1f}) "
            f"diff=({drgb[0]:.2f},{drgb[1]:.2f},{drgb[2]:.2f}) -> "
            f"{'PASS' if ok else 'FAIL'} (limit <3 points)")


def load_match_params(args):
    """Defaults: no correction.  Reads work/micro_match.json if given, then
    CLI --exposure/--gain/--fade-start/--fade-end override."""
    ev = 0.0
    gain = [1.0, 1.0, 1.0]
    fs = fe = None
    p = getattr(args, "match", None)
    if p and os.path.exists(p):
        try:
            with open(p, "r") as fh:
                d = json.load(fh)
            ev = float(d.get("exposure_ev", 0.0))
            g = d.get("color_gain", [1.0, 1.0, 1.0])
            gain = [float(g[0]), float(g[1]), float(g[2])]
            if d.get("fade_start_frame") is not None:
                fs = int(d["fade_start_frame"])
            if d.get("fade_end_frame") is not None:
                fe = int(d["fade_end_frame"])
        except Exception as exc:
            print(f"[render] WARNING: match json {p} unreadable: {exc}")
    if getattr(args, "exposure", None) is not None:
        ev = float(args.exposure)
    if getattr(args, "gain", None) is not None:
        gain = [float(args.gain[0]), float(args.gain[1]), float(args.gain[2])]
    if getattr(args, "fade_start", None) is not None:
        fs = int(args.fade_start)
    if getattr(args, "fade_end", None) is not None:
        fe = int(args.fade_end)
    return {"exposure_ev": ev, "color_gain": gain,
            "fade_start_frame": fs, "fade_end_frame": fe}


def match_fade(frame, params):
    """1 before fade_start, smoothly 0 at fade_end (smoothstep in frame)."""
    fs = params.get("fade_start_frame")
    fe = params.get("fade_end_frame")
    if fs is None or fe is None or int(fe) <= int(fs):
        return 1.0
    if frame <= fs:
        return 1.0
    if frame >= fe:
        return 0.0
    t = (float(frame) - float(fs)) / (float(fe) - float(fs))
    t = max(0.0, min(1.0, t))
    sm = t * t * (3.0 - 2.0 * t)
    return 1.0 - sm


def _load_bpy_rgba(path):
    img = bpy.data.images.load(path, check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    w, h = img.size
    ch = int(getattr(img, "channels", 4) or 4)
    buf = np.empty(w * h * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, ch)
    if ch == 3:
        rgb = arr[:, :, :3].astype(np.float32)
        alpha = np.ones((h, w), dtype=np.float32)
    else:
        rgb = arr[:, :, :3].astype(np.float32)
        alpha = arr[:, :, 3].astype(np.float32)
    bpy.data.images.remove(img)
    return rgb, alpha


def _save_bpy_png_rgba(rgb, alpha, out_path, transparent):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new("micro_match_out", width=w, height=h,
                              alpha=bool(transparent), float_buffer=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    ch = int(getattr(img, "channels", 4) or 4)
    buf = np.ones((h, w, ch), dtype=np.float32)
    buf[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    if transparent and ch >= 4:
        buf[:, :, 3] = np.clip(alpha, 0.0, 1.0)
    img.pixels.foreach_set(buf.ravel())
    img.filepath_raw = os.path.abspath(out_path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def apply_match_correction(path, frame, is_rgba, params):
    """Apply our exposure + colour gain (linear RGB) with fade to 0/1 by
    fade_end_frame, preserving alpha; clamps instead of failing."""
    if not params:
        return
    fade = match_fade(frame, params)
    ev = float(params.get("exposure_ev", 0.0)) * fade
    gain = [1.0 + (float(g) - 1.0) * fade
            for g in params.get("color_gain", [1.0, 1.0, 1.0])]
    if abs(ev) < 1e-7 and max(abs(g - 1.0) for g in gain) < 1e-7:
        return
    rgb, alpha = _load_bpy_rgba(path)
    lin = _srgb_to_lin_np(rgb)
    scale = np.array([(2.0 ** ev) * gain[0], (2.0 ** ev) * gain[1],
                      (2.0 ** ev) * gain[2]], dtype=np.float32)
    out = _lin_to_srgb_np(lin * scale[None, None, :])
    tmp = path + ".tmp.png"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except Exception:
            pass
    _save_bpy_png_rgba(out, alpha, tmp, is_rgba)
    os.replace(tmp, path)


def resolve_mode(args):
    """Pure mode selection: calib > frames > stills (no bpy needed)."""
    if getattr(args, "calib", False):
        return "calib"
    if getattr(args, "frames", None) is not None:
        return "frames"
    return "stills"


def select_out_dir(args):
    """Mode -> output dir / resolution; stills arguments checked only in
    stills mode (calib and frames need no --view/--dist)."""
    mode = resolve_mode(args)
    frames_mode = (mode == "frames")
    res_text = args.res if args.res is not None else (
        "1920x1080" if frames_mode else "1280x720")
    if mode == "calib":
        out_dir = args.out or "renders/m7"
    elif frames_mode:
        out_dir = args.out or "frames/micro"
    else:
        out_dir = args.out or "renders/m1"
        if args.view is None or args.dist is None:
            raise SystemExit("stills mode needs --view leaf|cell and --dist ...")
    return mode, out_dir, res_text


def stage_values(frame):
    """Smooth staged appearance: hold moss look through calibration frame
    821, then light spot -> wall contrast -> fresh green -> chloroplasts,
    all finished by frame 894.  Values only depend on frame number."""
    f = float(frame)

    def ss(a, b):
        if f <= a:
            return 0.0
        if f >= b:
            return 1.0
        t = (f - a) / (b - a)
        return t * t * (3.0 - 2.0 * t)

    return {"MICRO_SPOT": ss(836.0, 860.0),
            "MICRO_WALL": ss(832.0, 852.0),
            "MICRO_GREEN": ss(846.0, 878.0),
            "MICRO_CHLORO": ss(852.0, 894.0)}


def set_stage_factors(frame):
    vals = stage_values(frame)
    for mat in bpy.data.materials:
        if not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            nm = getattr(node, "name", "")
            if nm in vals:
                try:
                    node.outputs[0].default_value = float(vals[nm])
                except Exception:
                    pass
    return vals


def state_extras(state, frame):
    """Optional roll/shake extras (path.state currently has roll only)."""
    roll = float(getattr(state, "roll", 0.0) or 0.0)
    dx = dy = 0.0
    sh = getattr(state, "shake", None)
    if sh is not None:
        try:
            if isinstance(sh, (int, float)):
                roll += float(sh)
            elif len(sh) >= 3:
                dx += float(sh[0]); dy += float(sh[1]); roll += float(sh[2])
        except Exception:
            pass
    for fn in ("shake", "shake_offset", "shake_deg"):
        if hasattr(camera_path, fn):
            try:
                sh = getattr(camera_path, fn)(frame)
                if isinstance(sh, (int, float)):
                    roll += float(sh)
                elif len(sh) >= 3:
                    dx += float(sh[0]); dy += float(sh[1]); roll += float(sh[2])
            except Exception:
                pass
    return roll, (dx, dy)


def build_scene_for_view(view, cmap, device, samples, width, height,
                         max_dist, radius_override=None):
    clear_scene()
    scene = bpy.context.scene
    setup_cycles(scene, device, samples, width, height)
    setup_world(scene)
    setup_lights(scene)
    cam = setup_camera(scene)
    mats = micro_mats.build_materials(view, cmap=cmap)
    half_w = 0.5 * FOV_K * max_dist
    half_h = half_w * height / width
    margin = 95.0 if view == "leaf" else 65.0
    bbox = (-half_w - margin, half_w + margin, -half_h - margin, half_h + margin)
    if radius_override is not None:
        bbox = None
        radius = float(radius_override)
    else:
        radius = 1e9
    if view == "leaf":
        stats = micro_geo.build_leaf_geometry(cmap, mats, radius=radius, bbox=bbox)
    else:
        stats = micro_geo.build_cell_geometry(cmap, mats, radius=radius, bbox=bbox)
    n_objects = len(scene.objects)
    return scene, cam, stats, n_objects


def frame_filename(view, dist):
    if view == "leaf" and dist >= 999.5:
        mm = float(dist) / 1000.0
        txt = f"{mm:.2f}".rstrip("0").rstrip(".")
        return f"leaf_{txt}mm.png"
    return f"{view}_{int(round(dist))}um.png"


def render_to_file(scene, path):
    tmp = path + ".tmp.png"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except Exception:
            pass
    scene.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    if not os.path.exists(tmp):
        raise RuntimeError(f"render did not write {tmp}")
    os.replace(tmp, path)


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    mode, out_dir, res_text = select_out_dir(args)
    frames_mode = (mode == "frames")
    width, height = _parse_res(res_text)
    os.makedirs(out_dir, exist_ok=True)

    t_start = time.time()
    # map once per process (cached in old/ when available)
    cmap, cached_map = load_or_build_map(args.seed)
    t_map = 0.0 if cached_map else 0.0
    mparams = load_match_params(args)
    if mode == "calib":
        if args.calib_frames:
            vals = [int(x) for x in str(args.calib_frames).replace(",", " ").split()]
            if len(vals) != 3:
                raise SystemExit(f"bad --calib-frames '{args.calib_frames}' (need A,B,C)")
            fA, fB, fC = vals
        else:
            fA, fB, fC = 823, 829, 835
        out_dir = args.out or "renders/m7"
        os.makedirs(out_dir, exist_ok=True)
        print(f"[render] CALIB frames A={fA} ({camera_path.state(fA).distance*1e3:.3f}mm) "
              f"B={fB} ({camera_path.state(fB).distance*1e3:.3f}mm) "
              f"C={fC} ({camera_path.state(fC).distance*1e3:.3f}mm) "
              f"exposure={mparams['exposure_ev']:+.4f} gain={mparams['color_gain']} "
              f"fade={mparams['fade_start_frame']}..{mparams['fade_end_frame']}")
        t_b = time.time()
        scene, cam, stats, n_obj = build_scene_for_view(
            "leaf", cmap, args.device, args.samples, width, height, 6000.0,
            args.radius)
        t_build = time.time() - t_b
        print(f"[render] BUILD view=leaf calib total={t_build:.2f}s "
              f"objects={stats['objects']} cells={stats['cells']} "
              f"chloroplasts={stats['chloroplasts']} verts={stats['verts']} "
              f"tris={stats['tris']} persistent_data=True")
        ch_obj = stats.get("_chloro_obj")
        ch_state = stats.get("_chloro_state")
        for tag, f in (("A", fA), ("B", fB), ("C", fC)):
            st = camera_path.state(f)
            d_um = st.distance * 1e6
            t = camera_path.time_of_frame(f)
            focus_um = st.focus_distance * 1e6
            roll, shift = state_extras(st, f)
            lens_mm, sensor_mm = aim_camera(cam, d_um, focus_um, roll, shift)
            jf = float(match_fade(f, mparams))
            stg = set_stage_factors(f)
            set_output_mode(scene, False)
            if ch_obj is not None and ch_state is not None:
                micro_geo.update_chloro_object(ch_obj, ch_state, t)
            path = os.path.join(out_dir, f"leaf_{tag}_micro.png")
            t_f = time.time()
            render_to_file(scene, path)
            apply_match_correction(path, f, False, mparams)
            dt = time.time() - t_f
            print(f"[render] CALIB {tag} f={f} dist={d_um:.1f}um "
                  f"fade={jf:.3f} stage=({stg['MICRO_SPOT']:.2f},"
                  f"{stg['MICRO_WALL']:.2f},{stg['MICRO_GREEN']:.2f},"
                  f"{stg['MICRO_CHLORO']:.2f}) rgba=1 time={dt:.2f}s path={path}")
            sys.stdout.flush()
        print(f"[render] DONE calib total={time.time() - t_start:.2f}s")
        return

    if frames_mode:
        frames = _parse_frames(args.frames, args.step)
        if args.shard:
            m = re.fullmatch(r"\s*([0-9]+)\s*/\s*([0-9]+)\s*", str(args.shard))
            if not m:
                raise SystemExit(f"bad --shard '{args.shard}' (expected i/n)")
            sh_i, sh_n = int(m.group(1)), int(m.group(2))
            if sh_n < 1 or sh_i < 1 or sh_i > sh_n:
                raise SystemExit(f"bad --shard '{args.shard}' (need 1<=i<=n)")
            frames = [f for f in frames
                      if (int(round(f)) % sh_n) == ((sh_i - 1) % sh_n)]
            print(f"[render] SHARD {sh_i}/{sh_n} selected_frames={len(frames)} "
                  f"(frame % n == {sh_i - 1})")
            if not frames:
                print("[render] DONE shard has no frames in range")
                return
        fa, fb, d_hi, d_lo = blend_bounds()
        f_start6 = start_frame_6mm()
        d_start6 = camera_path.state(f_start6).distance * 1e6
        print(f"[render] PATH 6MM first frame={f_start6} dist={d_start6:.3f}um "
              f"({d_start6/1000.0:.3f}mm) via path.py; leaf RGBA above fill")
        if any(f < f_start6 for f in frames):
            n_before = sum(1 for f in frames if f < f_start6)
            print(f"[render] SKIP {n_before} frames before 6 mm start frame {f_start6}")
            frames = [f for f in frames if f >= f_start6]
            if not frames:
                print("[render] DONE no frames at/after 6 mm")
                return
        items = []
        for f in frames:
            st = camera_path.state(f)
            d_um = st.distance * 1e6
            w = cell_weight(d_um)
            path = os.path.join(out_dir, f"{int(round(f)):04d}.png")
            if os.path.exists(path):
                for tmpf in (path[:-4] + ".leaf.png", path[:-4] + ".cell.png"):
                    if os.path.exists(tmpf):
                        try:
                            os.remove(tmpf)
                        except Exception:
                            pass
                print(f"[render] SKIP frame={f} exists path={path}")
                continue
            items.append({"f": f, "st": st, "d": d_um, "w": w, "path": path})
        if not items:
            print("[render] DONE all frames exist")
            return
        trans = [it for it in items if 0.0 < it["w"] < 1.0]
        cmp_item = (min(trans, key=lambda it: abs(it["d"] - 250.0))
                    if trans else None)
        print(f"[render] FRAMES={len(items)} blend_window=frames {fa}..{fb} "
              f"dist {d_hi:.1f}..{d_lo:.1f}um fractional_frames={len(trans)} "
              f"weight=cell")
        # Fixed per-version geometry extents so a frame renders identically
        # whatever range or SHARD subset it was requested in.
        fill_um = leaf_fill_distance_um(cmap, width, height)
        print(f"[render] FILL transparent leaf-only above {fill_um:.1f}um "
              f"(frame {camera_path.frame_for_distance(fill_um*1e-6):.2f}); "
              f"start6mm={f_start6}")
        fixed_max = {"leaf": 6000.0, "cell": max(d_hi + 5.0, 200.0)}
        for version in ("leaf", "cell"):
            if version == "leaf":
                grp = [it for it in items if it["w"] < 1.0 - 1e-9]
            else:
                grp = [it for it in items if it["w"] > 1e-9]
            if not grp:
                continue
            max_dist = fixed_max[version]
            t_b = time.time()
            scene, cam, stats, n_obj = build_scene_for_view(
                version, cmap, args.device, args.samples, width, height,
                max_dist, args.radius)
            t_build = time.time() - t_b
            print(f"[render] view={version} device={args.device} samples={args.samples} "
                  f"res={width}x{height} frames={len(grp)} max_dist={max_dist:.1f}um")
            print(f"[render] BUILD view={version} total={t_build:.2f}s")
            print(f"[render] OBJECTS scene={n_obj} geometry_objects={stats['objects']} "
                  f"cells={stats['cells']} chloroplasts={stats['chloroplasts']} "
                  f"verts={stats['verts']} tris={stats['tris']} "
                  f"persistent_data={getattr(scene.render, 'use_persistent_data', None)}")
            ch_obj = stats.get("_chloro_obj")
            ch_state = stats.get("_chloro_state")
            st_obj = stats.get("_strand_obj")
            st_state = stats.get("_strand_state")
            sp_obj = stats.get("_speck_obj")
            sp_state = stats.get("_speck_state")
            for it in grp:
                f = it["f"]
                st = it["st"]
                d_um = it["d"]
                w = it["w"]
                path = it["path"]
                t = camera_path.time_of_frame(f)
                focus_um = st.focus_distance * 1e6
                roll, shift = state_extras(st, f)
                lens_mm, sensor_mm = aim_camera(cam, d_um, focus_um, roll, shift)
                is_rgba = False  # extended opaque cell sheet fills frame
                stg = set_stage_factors(f)
                set_output_mode(scene, is_rgba)
                if ch_obj is not None and ch_state is not None:
                    micro_geo.update_chloro_object(ch_obj, ch_state, t)
                if st_obj is not None and st_state is not None:
                    micro_geo.update_strand_object(st_obj, st_state, t)
                if sp_obj is not None and sp_state is not None:
                    micro_geo.update_speck_object(sp_obj, sp_state, t)
                t_f = time.time()
                is_trans = (0.0 < w < 1.0)
                if is_trans:
                    temp = path[:-4] + f".{version}.png"
                    render_to_file(scene, temp)
                    dt = time.time() - t_f
                    if version == "leaf":
                        print(f"[render] LEAF-PASS f={f} dist={d_um:.2f}um "
                              f"w_cell={w:.3f} temp={temp} time={dt:.2f}s")
                    else:
                        leaf_temp = path[:-4] + ".leaf.png"
                        if cmp_item is not None and f == cmp_item["f"]:
                            try:
                                print(compare_files(leaf_temp, temp,
                                                    f"f={f} dist={d_um:.2f}um"))
                            except Exception as exc:
                                print(f"[render] COMPARE failed: {exc}")
                        blend_files(leaf_temp, temp, path, w)
                        apply_match_correction(path, f, False, mparams)
                        size = os.path.getsize(path) if os.path.exists(path) else -1
                        print(f"[render] BLEND f={f} leaf={leaf_temp} cell={temp} "
                              f"weight={w:.4f} result={path}")
                        for tmpf in (leaf_temp, temp):
                            try:
                                os.remove(tmpf)
                            except Exception:
                                pass
                        print(f"[render] FRAME f={f} t={t:.4f}s dist={d_um:.3f}um "
                              f"focus={focus_um:.3f}um roll={roll:.3f}deg "
                              f"fstop={fstop_for_distance(d_um):.3f} "
                              f"lens={lens_mm:.0f}mm blend_cell={w:.3f} "
                              f"time={dt:.2f}s path={path} bytes={size}")
                else:
                    render_to_file(scene, path)
                    apply_match_correction(path, f, is_rgba, mparams)
                    dt = time.time() - t_f
                    size = os.path.getsize(path) if os.path.exists(path) else -1
                    print(f"[render] FRAME f={f} t={t:.4f}s dist={d_um:.3f}um "
                          f"focus={focus_um:.3f}um roll={roll:.3f}deg "
                          f"fstop={fstop_for_distance(d_um):.3f} "
                          f"lens={lens_mm:.0f}mm view={version} "
                          f"rgba={1 if is_rgba else 0} "
                          f"stage=({stg['MICRO_SPOT']:.2f},{stg['MICRO_WALL']:.2f},"
                          f"{stg['MICRO_GREEN']:.2f},{stg['MICRO_CHLORO']:.2f}) "
                          f"time={dt:.2f}s path={path} bytes={size}")
                sys.stdout.flush()
        print(f"[render] DONE total={time.time() - t_start:.2f}s")
        return

    # stills
    dists = _parse_dists(args.dist)
    view = args.view
    max_dist = max(dists)
    t_b = time.time()
    scene, cam, stats, n_obj = build_scene_for_view(
        view, cmap, args.device, args.samples, width, height, max_dist, args.radius)
    t_build = time.time() - t_b
    print(f"[render] view={view} device={args.device} samples={args.samples} "
          f"res={width}x{height} fov_k={FOV_K} macro_m={MACRO_M}")
    print(f"[render] BUILD total={t_build:.2f}s (map {t_map:.2f}s included in process)")
    print(f"[render] OBJECTS scene={n_obj} geometry_objects={stats['objects']} "
          f"cells={stats['cells']} chloroplasts={stats['chloroplasts']} "
          f"verts={stats['verts']} tris={stats['tris']}")
    fill_um = leaf_fill_distance_um(cmap, width, height)
    for i, dist in enumerate(dists):
        roll, shift = 0.0, (0.0, 0.0)
        lens_mm, sensor_mm = aim_camera(cam, dist, dist, roll, shift)
        is_rgba = False
        if view == "leaf":
            fr_stage = int(round(camera_path.frame_for_distance(dist * 1e-6)))
            stg = set_stage_factors(fr_stage)
        else:
            stg = set_stage_factors(10**9)
        set_output_mode(scene, is_rgba)
        path = os.path.join(out_dir, frame_filename(view, dist))
        t_f = time.time()
        render_to_file(scene, path)
        if args.match or args.exposure is not None or args.gain is not None:
            apply_match_correction(path, 0, is_rgba, mparams)
        dt = time.time() - t_f
        size = os.path.getsize(path) if os.path.exists(path) else -1
        print(f"[render] FRAME {i + 1}/{len(dists)} {view} dist={dist:g}um "
              f"lens={lens_mm:.0f}mm sensor={sensor_mm:.0f}mm focus={dist:g} "
              f"fstop={fstop_for_distance(dist):.3f} rgba={1 if is_rgba else 0} "
              f"stage=({stg['MICRO_SPOT']:.2f},{stg['MICRO_WALL']:.2f},"
              f"{stg['MICRO_GREEN']:.2f},{stg['MICRO_CHLORO']:.2f}) "
              f"time={dt:.2f}s path={path} bytes={size}")
        sys.stdout.flush()
    print(f"[render] DONE total={time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
