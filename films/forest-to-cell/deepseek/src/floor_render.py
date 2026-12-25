"""Full forest-floor scene renderer (frames 240-700 + moss close-ups).

Builds the real place around the log: detailed 40 x 40 m ground + outer terrain
matching forest_valley.height(), 4.5 m tapered/sunk log with bark flanks and
moss top/spill, needle litter/twigs/cones/dead leaves/moss patches/stones/
roots, 60-90 ferns, low plants, and the forest_valley trees within 60 m of the
target (NEAR class where forest_valley assigns it).  The moss island (hero
shoot/hero leaf, dense moss carpet and dew) is embedded unchanged around the
origin; only the outer log/moss ring is replaced by the 4.5 m log.

Run inside Blender:
  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/floor_render.py -- \
      --frames 258 290 330 380 440 500 560 610 650 \
      --dist 1.0 0.45 0.18 0.03 0.012 0.005 \
      --out renders/l4 --res 1280x720 --samples 256 --device OPTIX

Fog is camera-ray only; every material has cycles.emission_sampling = 'NONE'.
Persistent data is enabled; all repeated geometry uses linked mesh/collection
instances.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
import traceback
import zlib

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import path as camera_path
import forest_valley as fv
import forest_trees as ft
import floor_geo as fg
import floor_mats as fm
import moss_island as mi
import moss_mats as mm
import moss_render as mr

LIGHT_JSON = os.path.join(_HERE, "..", "work", "floor_light.json")
MIST_JSON = os.path.join(_HERE, "..", "work", "floor_mist.json")
MIST_GAIN = [1.0, 1.0, 1.0]
# renders/f13/valley_* display stats (0..100 per channel) for self-calibration
MIST_REF = {
    268: {"median": (31.37, 36.47, 40.39), "mean": (32.55, 37.14, 40.43)},
    274: {"median": (31.37, 36.86, 40.39), "mean": (32.82, 37.22, 40.35)},
    280: {"median": (28.24, 32.94, 35.69), "mean": (29.53, 33.18, 35.45)},
    290: {"median": (20.78, 23.14, 23.92), "mean": (21.57, 23.73, 24.00)},
}
DEFAULT_SKY_ENERGY = 45.0
CURVE_D = [0.005, 0.012, 0.019, 0.030, 0.060, 0.180, 0.450,
           1.0, 2.5, 4.672081, 8.0, 11.9887, 25.0, 60.0]
CURVE_EV_DEFAULT = [0.10, 0.30, 0.35, 0.35, 0.30, 0.30, 0.30,
                    0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30]
CURVE_D_GLOBAL = list(CURVE_D)
CURVE_EV_GLOBAL = list(CURVE_EV_DEFAULT)
_FEXP_U = [math.log(d) for d in CURVE_D_GLOBAL]
_FEXP_M = mr._pchip_slopes(_FEXP_U, list(CURVE_EV_GLOBAL))
CURRENT_SKY_ENERGY = float(DEFAULT_SKY_ENERGY)

# calibration points: (distance, label, (P5,P50,P95), (R,G,B) percentages)
CALIB_POINTS = [
    (0.005, "5mm", (5, 31, 54), (28, 34, 17)),
    (0.030, "3cm", (5, 22, 50), (22, 27, 14)),
    (0.180, "18cm", (4, 18, 48), (18, 21, 11)),
    (1.0, "1m", (11, 24, 56), (28, 29, 20)),
    (4.67207964456025, "frame440", (13, 28, 52), (28, 29, 25)),
    (11.988699768713527, "frame330", (13, 28, 52), (28, 29, 25)),
]


def floor_exposure_ev(d_m):
    d = max(float(d_m), 1e-9)
    u = math.log(d)
    x, y, m = _FEXP_U, list(CURVE_EV_GLOBAL), _FEXP_M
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


def set_exposure_curve(dists, evs):
    global CURVE_D_GLOBAL, CURVE_EV_GLOBAL, _FEXP_U, _FEXP_M
    pairs = sorted(zip([float(d) for d in dists], [float(e) for e in evs]))
    CURVE_D_GLOBAL = [p[0] for p in pairs]
    CURVE_EV_GLOBAL = [p[1] for p in pairs]
    _FEXP_U = [math.log(d) for d in CURVE_D_GLOBAL]
    _FEXP_M = mr._pchip_slopes(_FEXP_U, list(CURVE_EV_GLOBAL))


def fill_curve_from_calibrated(cal_ev):
    """Smooth curve over log distance; fill non-calibration knots by PCHIP."""
    cd = [p[0] for p in CALIB_POINTS]
    cy = [float(cal_ev[p[0]]) for p in CALIB_POINTS]
    cu = [math.log(d) for d in cd]
    cm = mr._pchip_slopes(cu, cy)
    evs = []
    for d in CURVE_D:
        u = math.log(d)
        if u <= cu[0]:
            v = cy[0] + cm[0] * (u - cu[0])
        elif u >= cu[-1]:
            v = cy[-1] + cm[-1] * (u - cu[-1])
        else:
            i = 0
            for k in range(len(cu) - 1):
                if cu[k] <= u <= cu[k + 1]:
                    i = k
                    break
            h = cu[i + 1] - cu[i]
            s = (u - cu[i]) / h
            h00 = 2 * s ** 3 - 3 * s ** 2 + 1
            h10 = s ** 3 - 2 * s ** 2 + s
            h01 = -2 * s ** 3 + 3 * s ** 2
            h11 = s ** 3 - s ** 2
            v = (h00 * cy[i] + h10 * h * cm[i] + h01 * cy[i + 1]
                 + h11 * h * cm[i + 1])
        evs.append(v)
    # enforce no neighbour EV jump above 3.0 points (soft clamp)
    for i in range(len(evs) - 1):
        if evs[i + 1] - evs[i] > 3.0:
            evs[i + 1] = evs[i] + 3.0
        elif evs[i] - evs[i + 1] > 3.0:
            evs[i + 1] = evs[i] - 3.0
    set_exposure_curve(CURVE_D, evs)
    return max(abs(evs[i + 1] - evs[i]) for i in range(len(evs) - 1))


def load_light_json(path=LIGHT_JSON):
    global CURRENT_SKY_ENERGY
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        CURRENT_SKY_ENERGY = float(data.get("sky_energy",
                                            DEFAULT_SKY_ENERGY))
        knots = data.get("exposure_knots") or []
        if knots:
            set_exposure_curve([k["distance"] for k in knots],
                               [k["ev"] for k in knots])
        print("[floor] light json loaded: %s sky=%.2fW ev_knots=%d"
              % (os.path.abspath(path), CURRENT_SKY_ENERGY, len(knots)),
              flush=True)
        return data
    except Exception as exc:
        print("[floor] WARNING: could not read light json: %s" % exc,
              flush=True)
        return None


def _srgb_to_lin(v):
    x = max(0.0, min(1.0, float(v) / 100.0))
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def set_mist_gain(rgb):
    global MIST_GAIN
    MIST_GAIN = [float(max(0.05, min(5.0, c))) for c in rgb]


def default_mist_gain():
    """Exposure/emission corrected starting gain before self-calibration."""
    evs = [floor_exposure_ev(camera_path.state(f).distance)
           for f in (268, 274, 280)]
    ev0 = sum(evs) / max(1, len(evs))
    g = (0.78 / 0.82) * (2.0 ** (-ev0))
    return [max(0.05, min(5.0, g))] * 3


def load_mist_json(path=MIST_JSON):
    if not os.path.exists(path):
        set_mist_gain(default_mist_gain())
        print("[floor] mist gain initial (exposure-corrected) = "
              "%.3f,%.3f,%.3f" % tuple(MIST_GAIN), flush=True)
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        g = data.get("gain", [1.0, 1.0, 1.0])
        set_mist_gain(g)
        print("[floor] mist json loaded: %s gain=%.3f,%.3f,%.3f"
              % (os.path.abspath(path), *MIST_GAIN), flush=True)
        return data
    except Exception as exc:
        print("[floor] WARN could not read mist json: %s" % exc, flush=True)
        set_mist_gain(default_mist_gain())
        return None


def measure_png_rgb_stats(path):
    arr = read_png_rgb(path).astype(np.float64) / 255.0 * 100.0
    flat = arr.reshape(-1, 3)
    med = np.median(flat, axis=0)
    mean = flat.mean(axis=0)
    return {"median": tuple(float(v) for v in med),
            "mean": tuple(float(v) for v in mean)}


def calibrate_mist(scene, cam, fog_nodes, args):
    """Self-calibrate one mist gain per channel against valley references."""
    width, height = 480, 270
    old_samples = args.samples
    args.samples = 16
    cy = scene.cycles
    old_cy_samples = int(cy.samples)
    cy.samples = 16
    old_rx, old_ry = int(scene.render.resolution_x), int(
        scene.render.resolution_y)
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    cal_dir = os.path.join(os.path.dirname(os.path.abspath(MIST_JSON)),
                           "calib_mist")
    os.makedirs(cal_dir, exist_ok=True)
    started = time.time()
    frames = (268, 274, 280)
    rounds_data = []
    set_mist_gain(MIST_GAIN)
    last_stats = {}
    for rnd in range(1, 5):
        stats = {}
        for fr in frames:
            st = camera_path.state(fr)
            aim_camera(cam, st, width, height, scene, is_closeup=False)
            update_fog(fog_nodes, st, fr)
            p = os.path.join(cal_dir, "r%d_%04d.png" % (rnd, fr))
            render_to_file(scene, p)
            stats[fr] = measure_png_rgb_stats(p)
        last_stats = stats
        max_err = 0.0
        ratios = [[], [], []]
        for fr in frames:
            tmed = MIST_REF[fr]["median"]
            tmean = MIST_REF[fr]["mean"]
            cmed = stats[fr]["median"]
            cmean = stats[fr]["mean"]
            for ch in range(3):
                max_err = max(max_err, abs(cmed[ch] - tmed[ch]),
                              abs(cmean[ch] - tmean[ch]))
                cl = 0.5 * (_srgb_to_lin(cmed[ch]) + _srgb_to_lin(cmean[ch]))
                tl = 0.5 * (_srgb_to_lin(tmed[ch]) + _srgb_to_lin(tmean[ch]))
                ratios[ch].append(tl / max(cl, 1e-4))
            print("[floor] MIST CAL r%d f=%d med %.1f,%.1f,%.1f "
                  "(ref %.1f,%.1f,%.1f) mean %.1f,%.1f,%.1f "
                  "(ref %.1f,%.1f,%.1f)"
                  % (rnd, fr, *cmed, *tmed, *cmean, *tmean), flush=True)
        rec = {"round": rnd, "gain_before": list(MIST_GAIN),
               "max_error_points": float(max_err), "stats": {
                   str(f): {"median": list(stats[f]["median"]),
                            "mean": list(stats[f]["mean"])}
                   for f in frames}}
        print("[floor] MIST CAL r%d max error %.2f points gain %.3f,%.3f,%.3f"
              % (rnd, max_err, *MIST_GAIN), flush=True)
        if max_err <= 3.0:
            rec["gain_after"] = list(MIST_GAIN)
            rounds_data.append(rec)
            print("[floor] MIST CAL converged round %d" % rnd, flush=True)
            break
        new_gain = []
        for ch in range(3):
            rs = sorted(ratios[ch])
            ratio = rs[len(rs) // 2] if rs else 1.0
            ratio = max(0.25, min(4.0, ratio))
            new_gain.append(max(0.05, min(5.0,
                MIST_GAIN[ch] * (ratio ** 0.85))))
        set_mist_gain(new_gain)
        rec["gain_after"] = list(MIST_GAIN)
        rounds_data.append(rec)
        update_fog(fog_nodes, camera_path.state(268), 268)
    data = {"gain": list(MIST_GAIN), "rounds": rounds_data,
            "seconds": time.time() - started,
            "frames": list(frames), "reference": {
                str(f): {"median": list(MIST_REF[f]["median"]),
                         "mean": list(MIST_REF[f]["mean"])}
                for f in frames}}
    try:
        os.makedirs(os.path.dirname(os.path.abspath(MIST_JSON)),
                    exist_ok=True)
        tmp = MIST_JSON + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, MIST_JSON)
        print("[floor] MIST CAL saved %s gain=%.3f,%.3f,%.3f rounds=%d "
              "time=%.1fs"
              % (os.path.abspath(MIST_JSON), *MIST_GAIN, len(rounds_data),
                 time.time() - started), flush=True)
    except Exception as exc:
        print("[floor] WARN could not save mist json: %s" % exc, flush=True)
    args.samples = old_samples
    try:
        cy.samples = old_cy_samples
        scene.render.resolution_x = old_rx
        scene.render.resolution_y = old_ry
    except Exception:
        pass
    return last_stats


def floor_fstop(d_m):
    d = float(d_m)
    if d >= 15.0:
        return 8.0
    if d >= 8.0:
        return 7.0
    if d >= 3.5:
        return 6.3
    if d >= 1.2:
        return 5.6
    return mr.fstop_for_distance(d)


def clear_scene():
    for obj in list(bpy.data.objects):
        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            pass
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras,
                  bpy.data.lights, bpy.data.worlds, bpy.data.collections,
                  bpy.data.images):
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
    scene.render.use_file_extension = False
    try:
        scene.render.image_settings.compression = 15
    except Exception:
        pass
    scene.render.use_persistent_data = True
    try:
        scene.render.use_motion_blur = False
    except Exception:
        pass
    dev = str(device).upper()
    if dev == "CPU":
        scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "GPU"
        dev_type = dev if dev in ("OPTIX", "CUDA", "HIP", "ONEAPI") else "OPTIX"
        try:
            prefs = None
            addons = bpy.context.preferences.addons
            if "cycles" in addons:
                prefs = addons["cycles"].preferences
            for key in addons.keys():
                if prefs is None and "cycles" in key.lower():
                    prefs = addons[key].preferences
            if prefs is not None:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                for d in prefs.devices:
                    d.use = (d.type == dev_type)
        except Exception as exc:
            print("[floor] WARNING device:", exc)
    cy = scene.cycles
    cy.samples = int(samples)
    try:
        cy.use_adaptive_sampling = True
        cy.adaptive_threshold = 0.012
        cy.adaptive_min_samples = 32
    except Exception:
        pass
    cy.use_denoising = True
    for attr, val in (("denoiser", "OPENIMAGEDENOISE"),
                      ("denoising_input_passes", "RGB_ALBEDO"),
                      ("denoising_prefilter", "ACCURATE")):
        try:
            setattr(cy, attr, val)
        except Exception:
            if attr == "denoising_input_passes":
                try:
                    cy.denoising_input_passes = "ALBEDO"
                except Exception:
                    pass
    for name, val in (("max_bounces", 6), ("diffuse_bounces", 3),
                      ("glossy_bounces", 3), ("transmission_bounces", 8),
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
            scene.view_settings.look = "NONE"
        except Exception:
            pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


# ----------------------------------------------------------------------------
# Mesh helpers
# ----------------------------------------------------------------------------
def _new_obj(name, mesh, linked=True):
    obj = bpy.data.objects.new(name, mesh)
    if linked:
        bpy.context.scene.collection.objects.link(obj)
    return obj


def _mesh_geom(name, verts, tris, mat_ids=None, colors=None, info=None,
               uv=None, materials=None, smooth=True, colors_domain="POINT"):
    verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
    tris = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(verts), len(tris)
    mesh = bpy.data.meshes.new(name + "_mesh")
    if nv == 0 or nf == 0:
        return _new_obj(name, mesh)
    mesh.vertices.add(nv)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(nf * 3)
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
        arr = np.ascontiguousarray(info, dtype=np.float32).reshape(-1, 4)
        if len(arr) == nv:
            a = mesh.color_attributes.new("info", "FLOAT_COLOR", "POINT")
            a.data.foreach_set("color", arr.ravel())
    if colors is not None:
        arr = np.asarray(colors, dtype=np.float32)
        if colors_domain == "CORNER" and len(arr) == nf:
            rgba = np.ones((nf * 3, 4), dtype=np.float32)
            rgba[:, :3] = np.repeat(arr[:, :3], 3, axis=0)
            a = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
            a.data.foreach_set("color", rgba.ravel())
        else:
            arr = arr.reshape(-1, 4) if arr.ndim > 1 and arr.shape[1] == 4 \
                else np.column_stack([arr[:, :3], np.ones(len(arr))])
            if len(arr) == nv:
                a = mesh.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
                a.data.foreach_set("color",
                                   np.ascontiguousarray(arr, dtype=np.float32).ravel())
    mesh.update(calc_edges=False)
    if materials:
        for m in materials:
            mesh.materials.append(m)
    if mat_ids is not None and len(materials or []) > 1:
        ids = np.ascontiguousarray(mat_ids, dtype=np.int32)
        if len(ids) == nf:
            mesh.polygons.foreach_set("material_index", ids.tolist())
            mesh.update(calc_edges=False)
    return _new_obj(name, mesh)


def _instance_obj(name, mesh, M=None, collection=None):
    obj = bpy.data.objects.new(name, mesh)
    if collection is not None:
        collection.objects.link(obj)
    else:
        bpy.context.scene.collection.objects.link(obj)
    if M is not None:
        obj.matrix_world = Matrix(np.asarray(M, dtype=np.float64).tolist())
    return obj


def _tree_mesh(name, verts, tris, face_mats, face_colors, materials):
    verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
    tris = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    nv, nf = len(verts), len(tris)
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.vertices.add(nv)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(nf * 3)
    mesh.loops.foreach_set("vertex_index", tris.ravel())
    mesh.polygons.add(nf)
    mesh.polygons.foreach_set("loop_start",
                              (np.arange(nf, dtype=np.int32) * 3))
    mesh.polygons.foreach_set("loop_total", np.full(nf, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.full(nf, True, dtype=bool))
    fc = np.asarray(face_colors, dtype=np.float32)
    rgba = np.ones((nf * 3, 4), dtype=np.float32)
    if fc.ndim == 2 and fc.shape[1] >= 3:
        rgba[:, :3] = np.repeat(fc[:, :3], 3, axis=0)
    else:
        rgba[:, :3] = 0.1
    ca = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", rgba.ravel())
    mesh.update(calc_edges=False)
    for m in materials:
        mesh.materials.append(m)
    if face_mats is not None and len(materials) > 1:
        ids = np.ascontiguousarray(face_mats, dtype=np.int32)
        if len(ids) == nf:
            mesh.polygons.foreach_set("material_index", ids.tolist())
    obj = bpy.data.objects.new(name, mesh)
    try:
        obj.color = (1.0, 1.0, 1.0, 1.0)
    except Exception:
        pass
    return obj


def _trunk_profile(td, zmax=9.0, nbin=36):
    tv = np.asarray(td.trunk_vertices, dtype=np.float64)
    if len(tv) == 0:
        return None
    rr = np.hypot(tv[:, 0], tv[:, 1])
    zz = tv[:, 2]
    prof = np.zeros(nbin, dtype=np.float64)
    for i in range(nbin):
        z0 = zmax * i / nbin
        z1 = zmax * (i + 1) / nbin
        m = (zz >= z0) & (zz < z1)
        if np.any(m):
            prof[i] = float(np.percentile(rr[m], 92))
    # fill empty bins from neighbours
    for i in range(nbin):
        if prof[i] <= 0.0:
            for d in range(1, nbin):
                if i - d >= 0 and prof[i - d] > 0:
                    prof[i] = prof[i - d]
                    break
                if i + d < nbin and prof[i + d] > 0:
                    prof[i] = prof[i + d]
                    break
    return prof


def _roughen_trunk(verts, height, prof=None, zmax=8.0, strength=0.055):
    """Slightly irregular trunk outline (radial noise, keeps roots/bark)."""
    v = np.asarray(verts, dtype=np.float64).copy()
    if len(v) == 0:
        return v
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    r = np.hypot(x, y)
    ang = np.arctan2(y, x)
    m = (z > 0.03) & (z < min(zmax, max(1.0, height * 0.8))) & (r > 0.04)
    if prof is not None:
        nbin = len(prof)
        zi = np.clip((z / 9.0 * nbin).astype(int), 0, nbin - 1)
        rmax = prof[zi]
        m &= (r <= rmax * 1.18 + 0.06)
    if not np.any(m):
        return v
    fac = 1.0 + strength * (
        0.55 * np.sin(5.0 * ang + 1.3 * z)
        + 0.30 * np.sin(9.0 * ang - 2.1 * z + 0.7)
        + 0.15 * np.sin(14.0 * ang + 3.7 * z))
    v[m, 0] = x[m] * fac[m]
    v[m, 1] = y[m] * fac[m]
    return v


def _instance_matrix(pos, yaw=0.0, scale=1.0):
    M = np.eye(4, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    M[0, 0], M[0, 1] = c * scale, -s * scale
    M[1, 0], M[1, 1] = s * scale, c * scale
    M[2, 2] = scale
    M[:3, 3] = np.asarray(pos, dtype=np.float64)
    return M


def _tile_matrix(pos, normal, yaw, scale):
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    ax = np.array([1.0, float(fg.LOG_DIAG_K), 0.0])
    ax = ax - n * float(ax @ n)
    if np.linalg.norm(ax) < 1e-6:
        ax = np.array([1.0, 0.0, 0.0])
    ax /= np.linalg.norm(ax)
    by = np.cross(n, ax)
    cy, sy = math.cos(yaw), math.sin(yaw)
    xa = ax * cy + by * sy
    ya = np.cross(n, xa)
    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = xa * scale
    M[:3, 1] = ya * scale
    M[:3, 2] = n * scale
    M[:3, 3] = np.asarray(pos, dtype=np.float64)
    return M


def _add_instances(name, mesh, insts, prefix):
    n = 0
    for inst in insts:
        M = inst.get("matrix")
        if M is None:
            M = _instance_matrix(inst["pos"], inst.get("yaw", 0.0),
                                 inst.get("scale", 1.0))
        _instance_obj(prefix, mesh, M)
        n += 1
    return n


def _run_optional(scene, group, fn):
    """Run one optional build group; on error print full traceback + group
    name, remove any objects it added and carry on without it."""
    before = {o.name for o in bpy.data.objects}
    try:
        return fn()
    except Exception:
        print("[floor] OPTIONAL GROUP FAILED: %s\n%s"
              % (group, traceback.format_exc()), flush=True)
        for o in list(bpy.data.objects):
            if o.name not in before:
                try:
                    bpy.data.objects.remove(o, do_unlink=True)
                except Exception:
                    pass
        return None


# ----------------------------------------------------------------------------
# Scene build
# ----------------------------------------------------------------------------
def build_floor_scene(scene, width, height, args):
    t_b0 = time.time()
    # --- moss island (moss close-up layout around the origin) ---
    t0 = time.time()
    smoke = bool(getattr(args, "smoke", False))
    if smoke:
        # fast minimal micro-cell map: skip the slow island/map build in smoke
        import micro_cells as mc
        shift = np.array([194.66837269, 461.68596535])
        outline = mc.leaf_outline_local(64) + shift
        cmap = {"leaf_center": shift, "leaf_outline": outline,
                "cells": [], "seed": 0}
        island = mi.build_island(cmap=cmap, target_shoots=200,
                                 attempts=400, do_validate=False)
    else:
        island = mi.build_island(do_validate=False)
    t_island = time.time() - t0
    print("[floor] island build %.2f s (no validation%s)"
          % (t_island, ", SMOKE minimal" if smoke else ""), flush=True)
    clear_scene()
    setup_cycles(scene, args.device, args.samples, width, height)
    fm.setup_floor_world(scene)
    fm.setup_floor_lights(scene, sky_energy=CURRENT_SKY_ENERGY)

    hero_img = mr.create_hero_net_image(island["cmap"])
    mats = mm.build_materials(hero_img)
    mats.update(fm.make_floor_materials())

    def _apply_haze():
        fog_group = fm.make_fog_group()
        nodes = []
        for key, m in mats.items():
            g = fm.wrap_with_fog(m, fog_group)
            if g is not None:
                nodes.append(g)
        return nodes

    fog_nodes = _run_optional(scene, "haze", _apply_haze)
    if fog_nodes is None:
        fog_nodes = []
    fm.force_emission_sampling_none()
    print("[floor] materials=%d fog_wrapped=%d" % (len(mats), len(fog_nodes)),
          flush=True)

    # --- island geometry (central moss carpet unchanged, clipped to core) ---
    proto = island["proto"]
    lib = mr._build_mesh_library(scene, proto, mats)
    core_lim = 0.55
    n_island_inst = 0

    def _newlog_delta(x, y):
        # seat old island instances on the thicker round trunk top
        return float(fg.log_top_height(x, y)) - float(mi.log_height(x, y))

    def add_filtered(key, inst_list, mesh_list, pos_key="pos"):
        nonlocal n_island_inst
        for inst in inst_list:
            if abs(float(inst[pos_key][0])) > core_lim:
                continue
            p = inst[pos_key]
            dz = _newlog_delta(float(p[0]), float(p[1]))
            M = np.asarray(inst["matrix"], dtype=np.float64).copy()
            M[2, 3] += dz
            _instance_obj(key, mesh_list[inst["proto"]], M)
            n_island_inst += 1

    add_filtered("shoots", island["shoots"], lib["shoots"])
    add_filtered("fronds", island["fronds"], lib["fronds"])
    add_filtered("sporophytes", island["sporophytes"], lib["sporophytes"])
    add_filtered("needles", island["needles"], lib["needles"])
    add_filtered("dry_leaves", island["dry_leaves"], lib["dry_leaves"])
    if lib.get("tiny_plants"):
        add_filtered("tiny_plants", island.get("tiny_plants", []),
                     lib["tiny_plants"])
    # dew within core
    ddew = island["dew"]
    dew_obj = _mesh_geom("dew_proto", ddew["template_verts"],
                         ddew["template_tris"],
                         materials=[mats["dew"]], smooth=True)
    dew_mesh = dew_obj.data
    bpy.data.objects.remove(dew_obj, do_unlink=True)
    for i in range(len(ddew["centers"])):
        if abs(float(ddew["contacts"][i][0])) > core_lim:
            continue
        ct = ddew["contacts"][i]
        dz = _newlog_delta(float(ct[0]), float(ct[1]))
        c = Vector(ddew["centers"][i]) + Vector((0.0, 0.0, dz))
        n = Vector(ddew["normals"][i]).normalized()
        q = n.to_track_quat("Z", "Y")
        R = q.to_matrix().to_4x4()
        rr = float(ddew["radii"][i])
        S = Matrix(((rr, 0, 0, 0), (0, rr, 0, 0), (0, 0, rr, 0),
                    (0, 0, 0, 1)))
        o = _instance_obj("dew", dew_mesh, None)
        o.matrix_world = Matrix.Translation(c) @ R @ S
        n_island_inst += 1

    # --- detailed floor geometry ---
    t0 = time.time()
    ground = fg.build_ground()
    _mesh_geom("floor_ground", ground["verts"], ground["tris"],
               colors=ground["colors"],
               materials=[mats["floor_ground"]], smooth=True)
    mp = fg.build_ground_moss_patches(ground)
    _mesh_geom("far_ground_moss_patch", mp["verts"], mp["tris"],
               colors=mp["colors"], materials=[mats["moss_carpet"]],
               smooth=True)
    logm = fg.build_log_mesh()
    log_stats = fg.log_report(logm)
    if log_stats["flat_area"] > 0.05:
        raise RuntimeError("log flat area %.4f m2 > 0.05"
                           % log_stats["flat_area"])
    _mesh_geom("log_4p5m", logm["verts"], logm["tris"],
               mat_ids=logm["mat_ids"], colors=logm["colors"],
               materials=[mats["log_moss"], mats["log_bark"],
                          mats["log_wood"]], smooth=True)
    rpatch = fg.build_rotten_patch()
    _mesh_geom("log_rotten_patch", rpatch["verts"], rpatch["tris"],
               colors=rpatch["colors"], materials=[mats["rotten_wood"]],
               smooth=True)
    print("[floor] rotten wood patch area %.4f m2 at x=%.2f (half old, "
          "off camera track)" % (rpatch["area"], rpatch["center"][0]),
          flush=True)
    roots = fg.build_roots()
    _mesh_geom("floor_roots", roots["verts"], roots["tris"],
               colors=roots["colors"], materials=[mats["litter_root"]],
               smooth=True)

    # --- MOSS TILES: 8 prototypes of 150-250 simplified moss shoots each ---
    tile_counts = {"log": 0, "ground": 0, "log_planned": 0,
                   "ground_planned": 0}
    litter_state = {}
    tile_protos = fg.build_moss_tile_protos()
    tile_meshes = []
    for i, p in enumerate(tile_protos):
        obj = _mesh_geom("moss_tile_%d" % i, p["verts"], p["tris"],
                         mat_ids=p.get("mat_ids"), info=p.get("info"),
                         materials=[mats["leaf"], mats["stem"]], smooth=True)
        tile_meshes.append(obj.data)
        bpy.data.objects.remove(obj, do_unlink=True)
    print("[floor] moss tiles: protos=%d width %.3f..%.3f m height "
          "%.3f..%.3f m shoots=%d..%d max_tris=%d"
          % (len(tile_protos),
             min(t["width"] for t in tile_protos),
             max(t["width"] for t in tile_protos),
             min(t["height"] for t in tile_protos),
             max(t["height"] for t in tile_protos),
             min(t["n_shoots"] for t in tile_protos),
             max(t["n_shoots"] for t in tile_protos),
             max(len(t["tris"]) for t in tile_protos)), flush=True)
    # log tiles: closed top carpet + ragged hanging side tongues
    lts_full = fg.log_tile_specs()
    tile_counts["log_planned"] = len(lts_full)
    lts = lts_full[:40] if smoke else lts_full
    rng_t = np.random.default_rng(551)
    n_log_tiles = 0
    for spec in lts:
        mesh = tile_meshes[int(rng_t.integers(0, len(tile_meshes)))]
        _instance_obj("log_moss_tile", mesh,
                      _tile_matrix(spec["pos"], spec["normal"],
                                   spec["yaw"], spec["scale"]))
        n_log_tiles += 1
        tile_counts["log"] += 1
    # ground within 7 m: connected soft moss mounds (<=6cm) + closed tile carpet
    gtd = fg.place_ground_tiles(ground, max_mounds=None)
    ground_tiles_full = gtd["tiles"]
    tile_counts["ground_planned"] = len(ground_tiles_full)
    ground_tile_specs = ground_tiles_full[:400] if smoke else ground_tiles_full
    ov = gtd["overlay"]
    _mesh_geom("moss_mound_overlay", ov["verts"], ov["tris"],
               colors=ov["colors"], materials=[mats["moss_carpet"]],
               smooth=True)
    n_ground_tiles = 0
    for spec in ground_tile_specs:
        mesh = tile_meshes[int(rng_t.integers(0, len(tile_meshes)))]
        _instance_obj("ground_moss_tile", mesh,
                      _tile_matrix(spec["pos"], spec["normal"],
                                   spec["yaw"], spec["scale"]))
        n_ground_tiles += 1
        tile_counts["ground"] += 1
    print("[floor] ground moss overlay: mask coverage %.1f%% within 7 m; "
          "ground tiles=%d (planned %d)"
          % (100.0 * gtd["mask_coverage"], n_ground_tiles,
             len(gtd["tiles"])), flush=True)
    print("[floor] tile instances: log=%d ground=%d total=%d"
          % (n_log_tiles, n_ground_tiles, n_log_tiles + n_ground_tiles),
          flush=True)
    # far smooth cushions (>6 m from track) with irregular outline/bump
    moss_place = fg.place_ground_moss(ground)
    cushion_meshes = []
    for p in fg.build_moss_cushion_protos():
        obj = _mesh_geom("far_smooth_dome_proto", p["verts"], p["tris"],
                         colors=p["colors"], materials=[mats["moss_carpet"]],
                         smooth=True)
        cushion_meshes.append(obj.data)
        bpy.data.objects.remove(obj, do_unlink=True)
    f_cush = moss_place["cushions"][:4] if smoke else moss_place["cushions"]
    for c in f_cush:
        _instance_obj("far_moss_cushion", cushion_meshes[c["proto"]],
                      _instance_matrix(c["pos"], c["yaw"], c["scale"]))
    # ragged moss shoots around the rotten patch only
    rclump = fg.rotten_patch_clump_specs()
    if smoke:
        rclump = rclump[:4]
    clump_meshes = lib["shoots"][1:]
    rng_c = np.random.default_rng(777)
    n_clumps = 0
    for (x, y, z, yaw, sc) in rclump:
        p = clump_meshes[int(rng_c.integers(0, len(clump_meshes)))]
        _instance_obj("moss_clump", p, _instance_matrix((x, y, z), yaw, sc))
        n_clumps += 1

    # --- optional groups: each has its own try block + traceback ---
    def _add_litter():
        litter = fg.build_forest_litter()
        litter_state["full"] = {
            "instances": {k: list(v)
                          for k, v in litter["instances"].items()}}
        if smoke:
            # keep smoke fast; counts below report full planned counts
            cut = {"needle_clumps": 400, "twigs": 150, "dead_leaves": 60,
                   "bark_flakes": 40, "cones": 30}
            for k, v in cut.items():
                litter["instances"][k] = litter["instances"][k][:v]
        n = 0
        spec_map = (("needle_clumps", "litter_needle"),
                    ("twigs", "litter_twig"),
                    ("dead_leaves", "litter_leaf"),
                    ("bark_flakes", "litter_twig"),
                    ("cones", "litter_cone"))
        for kind, key in spec_map:
            protos = litter["protos"][kind]
            meshes = []
            for p in protos:
                obj = _mesh_geom("litter_%s" % kind, p["verts"], p["tris"],
                                 colors=p["colors"], materials=[mats[key]],
                                 smooth=True)
                meshes.append(obj.data)
                bpy.data.objects.remove(obj, do_unlink=True)
            for inst in litter["instances"][kind]:
                _instance_obj(kind, meshes[inst["proto"]],
                              _tile_matrix(inst["pos"], inst["normal"],
                                           inst["yaw"], inst["scale"]))
                n += 1
        litter_state["data"] = litter
        litter_state["lit_counts"] = litter["counts"]
        print("[floor] litter counts: %s" % litter["counts"], flush=True)
        return n

    def _add_stones():
        data = fg.build_litter(include_litter=False)
        protos = data["protos"]["stones"]
        meshes = []
        for p in protos:
            obj = _mesh_geom("litter_stones", p["verts"], p["tris"],
                             colors=p["colors"], materials=[mats["stone"]],
                             smooth=True)
            meshes.append(obj.data)
            bpy.data.objects.remove(obj, do_unlink=True)
        n = 0
        n_stone_tiles = 0
        rng_s = np.random.default_rng(771)
        for inst in data["instances"]["stones"]:
            _instance_obj("stone", meshes[inst["proto"]],
                          _instance_matrix(inst["pos"], inst["yaw"],
                                           inst["scale"]))
            n += 1
            x, y, z = inst["pos"]
            sc = float(inst["scale"])
            if sc >= 0.34 and math.hypot(x, y) <= 9.0:
                n_t = min(120, max(8, int(0.55 * (sc / 0.045) ** 2)))
                for _k in range(n_t):
                    a = rng_s.uniform(0.0, 6.28)
                    rho = math.sqrt(rng_s.random()) * sc * 0.86
                    px = x + rho * math.cos(a)
                    py = y + rho * math.sin(a)
                    q = max(0.05, 1.0 - (rho / max(sc, 1e-4)) ** 2)
                    pz = z + 0.62 * sc * math.sqrt(q) + 0.003
                    nrm = np.array([0.75 * (rho / sc) * math.cos(a),
                                    0.75 * (rho / sc) * math.sin(a),
                                    math.sqrt(q)])
                    nrm /= max(np.linalg.norm(nrm), 1e-9)
                    mesh_t = tile_meshes[
                        int(rng_s.integers(0, len(tile_meshes)))]
                    _instance_obj("stone_moss_tile", mesh_t,
                                  _tile_matrix((px, py, pz), nrm,
                                               rng_s.uniform(0, 6.28),
                                               rng_s.uniform(0.70, 1.15)))
                    n_stone_tiles += 1
                    tile_counts["ground"] += 1
        if n_stone_tiles:
            print("[floor] stone moss tiles=%d" % n_stone_tiles, flush=True)
        return n

    def _add_low_plants():
        low = fg.build_low_plants(include_dead=False)
        n = 0
        for key in ("wood_sorrel", "bushes", "seedlings"):
            protos = low["protos"][key]
            meshes = []
            for p in protos:
                obj = _mesh_geom("low_%s" % key, p["verts"], p["tris"],
                                 mat_ids=p.get("mat_ids"), info=p.get("info"),
                                 materials=[mats["leaf"], mats["stem"]],
                                 smooth=True)
                meshes.append(obj.data)
                bpy.data.objects.remove(obj, do_unlink=True)
            for inst in low["instances"][key]:
                _instance_obj(key, meshes[inst["proto"]],
                              _instance_matrix(inst["pos"], inst["yaw"],
                                               inst["scale"]))
                n += 1
        # grass tufts (translucent yellow-green blades)
        protos = low["protos"]["grass"]
        meshes = []
        for p in protos:
            obj = _mesh_geom("low_grass", p["verts"], p["tris"],
                             colors=p["colors"],
                             materials=[mats["fern_leaf"]], smooth=True)
            meshes.append(obj.data)
            bpy.data.objects.remove(obj, do_unlink=True)
        for inst in low["instances"]["grass"]:
            _instance_obj("grass", meshes[inst["proto"]],
                          _instance_matrix(inst["pos"], inst["yaw"],
                                           inst["scale"]))
            n += 1
        print("[floor] low plants band 1-8m counts=%s total=%d"
              % (low.get("band_counts"), n), flush=True)
        return n

    def _add_dead_branches():
        data = fg.build_low_plants(include_low=False)
        protos = data["protos"]["dead_branches"]
        meshes = []
        for p in protos:
            obj = _mesh_geom("dead_branch", p["verts"], p["tris"],
                             colors=p["colors"],
                             materials=[mats["litter_twig"]], smooth=True)
            meshes.append(obj.data)
            bpy.data.objects.remove(obj, do_unlink=True)
        n = 0
        for inst in data["instances"]["dead_branches"]:
            _instance_obj("dead_branch", meshes[inst["proto"]],
                          _instance_matrix(inst["pos"], inst["yaw"],
                                           inst["scale"]))
            n += 1
        # larger fallen branches with bark
        fprotos = data["protos"]["fallen_branches"]
        fmeshes = []
        for p in fprotos:
            obj = _mesh_geom("fallen_branch", p["verts"], p["tris"],
                             colors=p["colors"],
                             materials=[mats["branch_bark"]], smooth=True)
            fmeshes.append(obj.data)
            bpy.data.objects.remove(obj, do_unlink=True)
        for inst in data["instances"]["fallen_branches"]:
            _instance_obj("fallen_branch", fmeshes[inst["proto"]],
                          _instance_matrix(inst["pos"], inst["yaw"],
                                           inst["scale"]))
            n += 1
        return n

    def _add_ferns():
        ferns = fg.build_fern_protos()
        fern_inst = fg.place_ferns(ferns, n_plants=3 if smoke else 84)
        fern_meshes = []
        for p in ferns:
            obj = _mesh_geom("fern_%d" % p["index"], p["verts"], p["tris"],
                             colors=p["colors"],
                             materials=[mats["fern_leaf"], mats["fern_stem"]],
                             smooth=True)
            fern_meshes.append(obj.data)
            bpy.data.objects.remove(obj, do_unlink=True)
        for f in fern_inst:
            _instance_obj("fern", fern_meshes[f["proto"]], f["matrix"])
        return len(fern_inst)

    r_ferns = _run_optional(scene, "ferns", _add_ferns)
    r_low = _run_optional(scene, "low plants", _add_low_plants)
    r_stones = _run_optional(scene, "stones", _add_stones)
    r_litter = _run_optional(scene, "litter", _add_litter)
    r_dead = _run_optional(scene, "dead branches", _add_dead_branches)
    cover_litter = litter_state.get("full")
    cov = {}
    if cover_litter is not None and ground_tiles_full:
        cov = fg.visible_ground_coverage(ground_tiles_full, cover_litter)
    print("[floor] ground cover within 7m (tiles or litter): " + ", ".join(
        "f%d=%.1f%%" % (f, 100.0 * v) for f, v in cov.items()),
        flush=True)
    if smoke:
        lc = litter_state.get("full", {}).get("instances", {})
        nc = litter_state.get("lit_counts", {})
        print("[floor] SMOKE COUNTS planned: log_tiles=%d ground_tiles=%d "
              "needle_clump_instances=%d needles_total=%d twigs=%d "
              "dead_leaves=%d bark_flakes=%d cones=%d stones=%s low_plants=%s "
              "ferns=%s"
              % (tile_counts["log_planned"], tile_counts["ground_planned"],
                 nc.get("needle_clump_instances",
                        len(lc.get("needle_clumps", []))),
                 nc.get("needles_total", 0),
                 len(lc.get("twigs", [])), len(lc.get("dead_leaves", [])),
                 len(lc.get("bark_flakes", [])), len(lc.get("cones", [])),
                 r_stones, r_low, r_ferns), flush=True)
        if not cov or min(cov.values()) < 0.90:
            raise RuntimeError(
                "SMOKE FAIL: ground cover within 7m < 90%%: %s" % cov)

    def _stat(v):
        return "FAILED" if v is None else str(v)

    t_floor = time.time() - t0
    print("[floor] floor geometry %.2f s: ground tris=%d log tris=%d "
          "clumps=%d litter=%s stones=%s low=%s dead_branches=%s ferns=%s "
          "(fern clearance>=0.30m)"
          % (t_floor, len(ground["tris"]), len(logm["tris"]), n_clumps,
             _stat(r_litter), _stat(r_stones), _stat(r_low), _stat(r_dead),
             _stat(r_ferns)), flush=True)

    # --- forest trees from forest_valley within 60 m of target ---
    t0 = time.time()
    F = fv.build_forest(verbose=False, use_cache=True)
    xa, ya = F["x"], F["y"]
    rr = np.hypot(xa, ya)
    sel = np.where(rr <= 60.0)[0]
    classes = []
    for i in sel:
        c = int(F["cls"][i])
        classes.append("near" if c == 2 else ("mid" if c == 1 else "far"))
    if smoke:
        near_sel = [int(i) for j, i in enumerate(sel)
                    if classes[j] == "near"]
        mid_sel = [int(i) for j, i in enumerate(sel)
                   if classes[j] == "mid"]
        other = [int(i) for j, i in enumerate(sel)
                 if classes[j] not in ("near", "mid")]
        picked = []
        if near_sel:
            picked.append(near_sel[0])
        for i in mid_sel + near_sel[1:] + other:
            if len(picked) >= 10:
                break
            picked.append(i)
        sel = np.asarray(picked[:10], dtype=np.int64)
        classes = []
        for i in sel:
            c = int(F["cls"][i])
            classes.append("near" if c == 2 else
                           ("mid" if c == 1 else "far"))
    needed = sorted(set((classes[j], int(F["individual"][i]))
                        for j, i in enumerate(sel)))
    tree_cache = {}
    for cls, ind in needed:
        tree_cache[(cls, ind)] = ft.build_tree(ind, cls)
    t_trees_build = time.time() - t0
    # near bough collections
    def hue_group(ind):
        u = float(ft.INDIVIDUALS[ind].get("hue_shift", 0.0))
        return -1 if u <= -0.5 else (1 if u >= 0.5 else 0)

    bough_cols = {}
    needed_near_inds = sorted(set(int(F["individual"][i])
                                  for j, i in enumerate(sel)
                                  if classes[j] == "near"))
    if needed_near_inds:
        needed_boughs = set()
        for ind in needed_near_inds:
            grp = hue_group(ind)
            for inst in tree_cache[("near", ind)].instances:
                needed_boughs.add((int(inst.seed), grp))
        for seed, grp in sorted(needed_boughs):
            b = ft._get_bough_mesh(seed, "full")
            b2 = b if grp == 0 else b._replace(
                face_color=ft._hue_shift_array(b.face_color, grp))
            col = bpy.data.collections.new(
                "floor_bough_%d_%d" % (seed, grp))
            ob = _tree_mesh("floor_bough_%d_%d" % (seed, grp),
                            b2.vertices, b2.triangles,
                            b2.face_material, b2.face_color,
                            [mats["tree_needle"], mats["tree_bark"]])
            col.objects.link(ob)
            bough_cols[(seed, grp)] = col
    near_protos = {}
    for ind in needed_near_inds:
        td = tree_cache[("near", ind)]
        grp = hue_group(ind)
        tm = _tree_mesh("floor_near_trunk_%d" % ind,
                        _roughen_trunk(td.trunk_vertices, td.height),
                        td.trunk_triangles, td.trunk_face_material,
                        td.trunk_face_color, [mats["tree_bark"]])
        col = bpy.data.collections.new("floor_near_proto_%d" % ind)
        col.objects.link(tm)
        for k, inst in enumerate(td.instances):
            e = bpy.data.objects.new("floor_near_bough_%d_%d" % (ind, k),
                                     None)
            col.objects.link(e)
            e.instance_type = "COLLECTION"
            e.instance_collection = bough_cols[(inst.seed, grp)]
            e.matrix_world = Matrix(inst.matrix.tolist())
        near_protos[ind] = col

    mid_meshes = {}
    for cls, ind in needed:
        if cls != "near":
            td = tree_cache[(cls, ind)]
            prof = _trunk_profile(td)
            vv = _roughen_trunk(td.far_vertices, td.height, prof=prof)
            obj = _tree_mesh(
                "floor_%s_%s_%d" % (cls, "tree", ind), vv,
                td.far_triangles, td.far_face_material, td.far_face_color,
                [mats["tree_needle"], mats["tree_bark"]])
            mid_meshes[(cls, ind)] = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)

    # mid tree models of the forest (scaled down) for the distant young trees
    young_meshes = []
    young_heights = []
    for ind in range(len(ft.INDIVIDUALS)):
        key = ("mid", ind)
        if key not in tree_cache:
            tree_cache[key] = ft.build_tree(ind, "mid")
        td = tree_cache[key]
        if key not in mid_meshes:
            prof = _trunk_profile(td)
            vv = _roughen_trunk(td.far_vertices, td.height, prof=prof)
            obj = _tree_mesh("floor_mid_tree_%d" % ind, vv,
                             td.far_triangles, td.far_face_material,
                             td.far_face_color,
                             [mats["tree_needle"], mats["tree_bark"]])
            mid_meshes[key] = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
        young_meshes.append(mid_meshes[key])
        young_heights.append(float(td.height))

    n_near = n_mid = n_far = 0
    near_rendered_tris = 0
    placed_trees = []
    for j, i in enumerate(sel):
        cls = classes[j]
        ind = int(F["individual"][i])
        x, y = float(xa[i]), float(ya[i])
        z = fg.ground_z(x, y) - 0.05
        yaw = math.radians(float(F["yaw"][i]))
        sc = float(F["scale"][i])
        M = (Matrix.Translation((x, y, z))
             @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix().to_4x4()
             @ Matrix.Scale(sc, 4))
        placed_trees.append((cls, ind, x, y, sc, tree_cache[(cls, ind)]))
        if cls == "near":
            o = bpy.data.objects.new("floor_vn_%d" % i, None)
            scene.collection.objects.link(o)
            o.instance_type = "COLLECTION"
            o.instance_collection = near_protos[ind]
            o.matrix_world = M
            n_near += 1
            td = tree_cache[("near", ind)]
            near_rendered_tris += (
                len(td.trunk_triangles)
                + sum(len(ft._get_bough_mesh(it.seed, "full").triangles)
                      for it in td.instances))
        else:
            o = bpy.data.objects.new("floor_v%s_%d" % (cls, i),
                                     mid_meshes[(cls, ind)])
            scene.collection.objects.link(o)
            try:
                o.color = (1.0, 1.0, 1.0, 1.0)
            except Exception:
                pass
            o.matrix_world = M
            if cls == "mid":
                n_mid += 1
            else:
                n_far += 1
    # extra far trunks and young trees 25-60 m to close the horizon
    n_extra_trunks = n_extra_young = 0
    if not smoke:
        far_protos = fg.build_far_protos()
        ex_mask = rr <= 75.0
        extra = fg.place_far_extra(
            np.column_stack([xa[ex_mask], ya[ex_mask]]))
        trunk_meshes = []
        for p in far_protos["trunks"]:
            o = _mesh_geom("far_trunk", p["verts"], p["tris"],
                           colors=p["colors"], materials=[mats["tree_bark"]],
                           smooth=True)
            trunk_meshes.append(o.data)
            bpy.data.objects.remove(o, do_unlink=True)
        for t in extra["trunks"]:
            x, y, z = t["pos"]
            h = float(t["scale"])
            rad = float(t["radius_scale"])
            S = Matrix(((rad, 0.0, 0.0, 0.0), (0.0, rad, 0.0, 0.0),
                        (0.0, 0.0, h, 0.0), (0.0, 0.0, 0.0, 1.0)))
            M = (Matrix.Translation((x, y, z))
                 @ Euler((0.0, 0.0, float(t["yaw"])),
                         "XYZ").to_matrix().to_4x4()
                 @ S)
            o = bpy.data.objects.new("floor_far_trunk_%d" % n_extra_trunks,
                                     trunk_meshes[t["proto"]])
            scene.collection.objects.link(o)
            try:
                o.color = (1.0, 1.0, 1.0, 1.0)
            except Exception:
                pass
            o.matrix_world = M
            n_extra_trunks += 1
        for t in extra["young"]:
            x, y, z = t["pos"]
            h = float(t["scale"])
            pi = int(t["proto"]) % len(young_meshes)
            sc_young = h / max(young_heights[pi], 1.0)
            M = (Matrix.Translation((x, y, z))
                 @ Euler((0.0, 0.0, float(t["yaw"])),
                         "XYZ").to_matrix().to_4x4()
                 @ Matrix.Scale(sc_young, 4))
            o = bpy.data.objects.new("floor_young_tree_%d" % n_extra_young,
                                     young_meshes[pi])
            scene.collection.objects.link(o)
            try:
                o.color = (1.0, 1.0, 1.0, 1.0)
            except Exception:
                pass
            o.matrix_world = M
            n_extra_young += 1
        print("[floor] extra far trunks=%d young trees=%d (25-60 m, "
              "sun gap kept)"
              % (n_extra_trunks, n_extra_young), flush=True)
        # moss at the foot of a few near/mid trunks
        foot_trees = [t for t in placed_trees
                      if math.hypot(t[2], t[3]) <= 12.0]
        n_foot_clumps = 0
        rng_f = np.random.default_rng(991)
        for idx_f, (cls_t, ind_t, tx, ty, tsc, td_t) in enumerate(
                foot_trees[:8]):
            if idx_f % 2 == 1:
                continue
            tv = np.asarray(td_t.trunk_vertices)
            if len(tv) == 0:
                continue
            selz = tv[:, 2] < 0.4
            if not np.any(selz):
                selz = tv[:, 2] < 1.0
            if not np.any(selz):
                selz = np.ones(len(tv), dtype=bool)
            rbase = float(np.hypot(tv[selz, 0], tv[selz, 1]).max()) * tsc
            n_moss = 26
            for k in range(n_moss):
                a = 2.0 * math.pi * k / n_moss + rng_f.uniform(-0.12, 0.12)
                rr = rbase * rng_f.uniform(1.05, 1.32)
                px = tx + rr * math.cos(a)
                py = ty + rr * math.sin(a)
                pz = fg.ground_z(px, py) + 0.006
                p = clump_meshes[int(rng_f.integers(0, len(clump_meshes)))]
                _instance_obj("trunk_moss_clump", p,
                              _instance_matrix((px, py, pz),
                                               rng_f.uniform(0, 6.28),
                                               rng_f.uniform(0.65, 1.1)))
                n_foot_clumps += 1
        print("[floor] moss at trunk feet: %d clumps around %d trees"
              % (n_foot_clumps, max(0, len(foot_trees[:8]) // 2)),
              flush=True)
    mid_unique = {k: len(tree_cache[k].far_triangles)
                  for k in tree_cache if k[0] != "near"}
    print("[floor] trees within60m=%d near=%d mid=%d far=%d; tree build "
          "%.2fs (unique near=%d mid=%d); near prototype rendered tris ~%d "
          "mid unique tris=%s"
          % (len(sel), n_near, n_mid, n_far, t_trees_build,
             len(needed_near_inds), len(mid_unique), near_rendered_tris,
             mid_unique), flush=True)
    t_build = time.time() - t_b0
    print("[floor] BUILD TOTAL %.2f s (island %.2f s, scene %.2f s); "
          "island instances(kept)=%d; material emission_sampling=NONE; "
          "persistent_data=%s"
          % (t_build, t_island, t_build - t_island, n_island_inst,
             scene.render.use_persistent_data), flush=True)
    return {"island": island, "fog_nodes": fog_nodes, "ground": ground,
            "tiles": tile_counts}


# ----------------------------------------------------------------------------
# Camera / render
# ----------------------------------------------------------------------------
def setup_camera(scene):
    cd = bpy.data.cameras.new("FloorCam")
    cd.type = "PERSP"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = 24.0
    cd.clip_start = 0.01
    cd.clip_end = 600.0
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    cd.dof.aperture_ratio = 1.0
    cd.dof.focus_object = None
    cam = bpy.data.objects.new("FloorCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    return cam


def aim_camera(cam, st, width, height, scene, is_closeup):
    """Frames and stills share exactly the same camera function.

    path.py focal_length is already in mm; aim_camera_path handles the
    macro focal scaling, sensor ratio, focus/DOF and roll.
    """
    d = float(st.distance)
    mr.aim_camera_path(cam, st, width, height)
    cam.data.clip_end = 600.0
    lens_mm = float(cam.data.lens)
    sensor_mm = float(cam.data.sensor_width)
    hfov = math.degrees(2.0 * math.atan(sensor_mm / (2.0 * lens_mm)))
    if not (20.0 <= hfov <= 90.0):
        raise RuntimeError(
            "camera horizontal view angle %.2f deg outside 20..90 "
            "(distance %.4g m, lens %.3f mm, sensor %.3f mm)"
            % (hfov, d, lens_mm, sensor_mm))
    ev = floor_exposure_ev(d)
    scene.view_settings.exposure = ev
    if scene.world is not None and scene.world.use_nodes:
        for n in scene.world.node_tree.nodes:
            if n.type == "BACKGROUND":
                n.inputs[1].default_value = 1.0
                break
    return ev, hfov, lens_mm


def verify_camera_agreement(scene, cam, width, height):
    """Frame/still camera agreement check at frame 547 (1 m)."""
    st = camera_path.state(547)
    aim_camera(cam, st, width, height, scene, is_closeup=False)
    s1 = (float(cam.data.lens), float(cam.data.sensor_width),
          Vector(cam.location).copy(),
          Quaternion(cam.rotation_quaternion).copy(),
          float(cam.data.dof.aperture_fstop),
          float(cam.data.dof.focus_distance))
    aim_camera(cam, st, width, height, scene, is_closeup=True)
    s2 = (float(cam.data.lens), float(cam.data.sensor_width),
          Vector(cam.location).copy(),
          Quaternion(cam.rotation_quaternion).copy(),
          float(cam.data.dof.aperture_fstop),
          float(cam.data.dof.focus_distance))
    lens_diff = abs(s1[0] - s2[0])
    loc_diff_mm = (s1[2] - s2[2]).length * 1000.0
    dot = abs(max(-1.0, min(1.0, s1[3].dot(s2[3]))))
    ang_diff = math.degrees(2.0 * math.acos(min(1.0, dot)))
    f_diff = abs(s1[4] - s2[4])
    foc_diff_mm = abs(s1[5] - s2[5]) * 1000.0
    print("[floor] CAMERA CHECK frame547/1m: lens diff %.4f mm, position "
          "diff %.4f mm, angle diff %.4f deg, fstop diff %.4f, focus diff "
          "%.4f mm (limits 0.1 mm / 0.1 deg)"
          % (lens_diff, loc_diff_mm, ang_diff, f_diff, foc_diff_mm),
          flush=True)
    if lens_diff > 0.1 or loc_diff_mm > 0.1 or ang_diff > 0.1 \
            or f_diff > 1e-4 or foc_diff_mm > 0.1:
        raise RuntimeError(
            "frame/still camera mismatch at frame 547: lens %.4f mm, "
            "pos %.4f mm, angle %.4f deg"
            % (lens_diff, loc_diff_mm, ang_diff))


def update_fog(fog_nodes, st, frame):
    t = camera_path.time_of_frame(frame)
    pos = st.position
    for g in fog_nodes:
        try:
            g.inputs["CamX"].default_value = float(pos[0])
            g.inputs["CamY"].default_value = float(pos[1])
            g.inputs["CamZ"].default_value = float(pos[2])
            g.inputs["Time"].default_value = float(t)
            if "MistGain" in g.inputs:
                g.inputs["MistGain"].default_value = (
                    MIST_GAIN[0], MIST_GAIN[1], MIST_GAIN[2], 1.0)
        except Exception:
            pass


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


def read_png_rgb(path):
    """Read 8-bit RGB/RGBA non-interlaced PNG with stdlib zlib only."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("not a PNG: %s" % path)
    pos = 8
    idat = []
    width = height = bit = ctype = interlace = 0
    while pos + 8 <= len(data):
        ln, typ = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            width, height, bit, ctype, _comp, _filt, interlace = \
                struct.unpack(">IIBBBBB", chunk)
        elif typ == b"IDAT":
            idat.append(chunk)
        elif typ == b"IEND":
            break
    if bit != 8 or ctype not in (2, 6) or interlace != 0:
        raise RuntimeError("unsupported PNG format in %s" % path)
    bpp = 3 if ctype == 2 else 4
    raw = zlib.decompress(b"".join(idat))
    stride = width * bpp
    out = np.zeros((height, width, 3), dtype=np.uint8)
    prev = bytearray(stride)
    off = 0
    for row in range(height):
        ft = raw[off]
        off += 1
        line = bytearray(raw[off:off + stride])
        off += stride
        if ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        elif ft != 0:
            raise RuntimeError("bad PNG filter %d" % ft)
        row_arr = np.frombuffer(bytes(line), dtype=np.uint8).reshape(
            width, bpp)
        out[row] = row_arr[:, :3]
        prev = line
    return out


def measure_png_file(path):
    arr = read_png_rgb(path).astype(np.float64) / 255.0
    y = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1]
         + 0.0722 * arr[..., 2]) * 100.0
    p5, p50, p95 = np.percentile(y, [5, 50, 95])
    rgb = arr.reshape(-1, 3).mean(axis=0) * 100.0
    white = float((y > 90.0).mean())
    return {"pct": (float(p5), float(p50), float(p95)),
            "rgb": tuple(float(v) for v in rgb),
            "white_frac": white}


def run_calibration(args):
    """Self-calibrate cool sky light + exposure curve in one Blender process."""
    width, height = 480, 270
    args.smoke = False
    args.samples = 32
    scene = bpy.context.scene
    t_all = time.time()
    had_json = os.path.exists(LIGHT_JSON) and not bool(
        getattr(args, "force_recalibrate", False))
    if had_json:
        load_light_json()
    cal_dir = os.path.join(os.path.dirname(os.path.abspath(LIGHT_JSON)),
                           "calib")
    os.makedirs(cal_dir, exist_ok=True)
    state = build_floor_scene(scene, width, height, args)
    fog_nodes = state["fog_nodes"]
    if args.smoke:
        tiles = state.get("tiles", {})
        print("[floor] SMOKE tile instances: log instantiated=%d planned=%d, "
              "ground instantiated=%d planned=%d"
              % (tiles.get("log", 0), tiles.get("log_planned", 0),
                 tiles.get("ground", 0), tiles.get("ground_planned", 0)),
              flush=True)
        bad_names = ("log_moss_tongues", "log_moss_cushion",
                     "moss_cushion_proto",
                     "ground_moss_patches", "log_core_top")
        found = []
        for o in bpy.data.objects:
            if (o.name == "moss_cushion"
                    or o.name.startswith("moss_cushion.")
                    or any(b in o.name for b in bad_names)):
                found.append("object:" + o.name)
        for m in bpy.data.meshes:
            if (m.name == "moss_cushion_mesh"
                    or m.name.startswith("moss_cushion_proto")
                    or any(b in m.name for b in bad_names)):
                found.append("mesh:" + m.name)
        if found:
            raise RuntimeError(
                "SMOKE FAIL: old cap/plate mesh still in scene: %s"
                % ", ".join(found[:8]))
        if (tiles.get("log_planned", 0) <= 0
                or tiles.get("ground_planned", 0) <= 0):
            raise RuntimeError(
                "SMOKE FAIL: missing moss tiles on log/ground %s" % tiles)
    cam = setup_camera(scene)
    verify_camera_agreement(scene, cam, width, height)
    sky_light = bpy.data.objects.get("FloorSkyCool")
    if sky_light is None:
        for o in bpy.data.objects:
            if o.type == "LIGHT" and "SkyCool" in o.name:
                sky_light = o
                break

    def apply_sky(energy):
        global CURRENT_SKY_ENERGY
        CURRENT_SKY_ENERGY = float(energy)
        if sky_light is not None:
            try:
                sky_light.data.energy = float(energy)
            except Exception as exc:
                print("[floor] WARN sky light update: %s" % exc, flush=True)

    apply_sky(CURRENT_SKY_ENERGY)
    if had_json:
        # recalibrate only if a median leaves its target by > 3 points
        errs = []
        for d, label, tpct, trgb in CALIB_POINTS:
            fr = camera_path.frame_for_distance(d)
            st = camera_path.state(fr)
            aim_camera(cam, st, width, height, scene, is_closeup=True)
            update_fog(fog_nodes, st, fr)
            p = os.path.join(cal_dir, "check_%s.png" % label)
            render_to_file(scene, p)
            stt = measure_png_file(p)
            err = stt["pct"][1] - tpct[1]
            errs.append(abs(err))
            print("[floor] CAL CHECK %-8s median %.1f target %.1f "
                  "(diff %+.1f)" % (label, stt["pct"][1], tpct[1], err),
                  flush=True)
        if max(errs) <= 3.0:
            print("[floor] CAL CHECK PASS: all medians within 3 points "
                  "(max %.2f) — keeping existing %s"
                  % (max(errs), os.path.abspath(LIGHT_JSON)), flush=True)
            return
        print("[floor] CAL CHECK FAILED: max median error %.2f > 3 — "
              "recalibrating" % max(errs), flush=True)
    cal_ev = {p[0]: floor_exposure_ev(p[0]) for p in CALIB_POINTS}
    fill_curve_from_calibrated(cal_ev)
    hist_ev = {p[0]: [] for p in CALIB_POINTS}
    hist_sky = []
    rec_rounds = []
    print("[floor] CALIBRATION start sky=%.2fW points=%s"
          % (CURRENT_SKY_ENERGY, [p[1] for p in CALIB_POINTS]), flush=True)
    for rnd in range(1, 5):
        results = []
        for d, label, tpct, trgb in CALIB_POINTS:
            fr = camera_path.frame_for_distance(d)
            st = camera_path.state(fr)
            aim_camera(cam, st, width, height, scene, is_closeup=True)
            update_fog(fog_nodes, st, fr)
            p = os.path.join(cal_dir, "r%d_%s.png" % (rnd, label))
            render_to_file(scene, p)
            stt = measure_png_file(p)
            results.append((d, label, tpct, trgb, stt))
            print("[floor] CAL r%d %-8s d=%.4gm P %5.1f/%5.1f/%5.1f "
                  "RGB %5.1f,%5.1f,%5.1f white %.1f%%"
                  % (rnd, label, d, *stt["pct"], *stt["rgb"],
                     100.0 * stt["white_frac"]), flush=True)
        comp_err = {}
        for d, label, tpct, trgb, stt in results:
            o50 = stt["pct"][1]
            o95 = stt["pct"][2]
            comp_err[d] = 0.65 * (tpct[1] - o50) + 0.35 * (tpct[2] - o95)
        b_obs = sum(r[4]["rgb"][2] for r in results) / len(results)
        b_tgt = sum(r[3][2] for r in results) / len(results)
        r_sky = b_obs - b_tgt
        x_sky = math.log(max(CURRENT_SKY_ENERGY, 0.1))
        if not hist_sky:
            dx = -r_sky / 8.0
        else:
            px, pr = hist_sky[-1]
            slope = (r_sky - pr) / (x_sky - px) if abs(x_sky - px) > 1e-5 \
                else 8.0
            if slope < 1.0:
                slope = 8.0
            dx = -r_sky / slope
        dx = max(-0.80, min(0.80, dx))
        new_energy = max(6.0, min(240.0, math.exp(x_sky + dx)))
        hist_sky.append((x_sky, r_sky))
        new_cal_ev = {}
        ev_info = []
        for d in cal_ev:
            ev = cal_ev[d]
            e = comp_err[d]
            hist = hist_ev[d]
            if hist:
                pev, pe = hist[-1]
                slope = (e - pe) / (ev - pev) if abs(ev - pev) > 1e-5 \
                    else -10.0
                if slope > -3.0 or slope < -30.0:
                    slope = -10.0
                dev = -e / slope
            else:
                dev = e / 10.0
            dev = max(-1.2, min(1.5, dev))
            hist_ev[d].append((ev, e))
            new_cal_ev[d] = ev + dev
            ev_info.append((d, ev, new_cal_ev[d], e))
        cal_ev = new_cal_ev
        max_step = fill_curve_from_calibrated(cal_ev)
        apply_sky(new_energy)
        rec = {"round": rnd,
               "sky_energy_before": math.exp(x_sky),
               "sky_energy_after": new_energy,
               "blue_residual_pct": r_sky,
               "max_neighbour_ev_step": max_step,
               "points": []}
        for d, label, tpct, trgb, stt in results:
            rec["points"].append({
                "distance": d, "label": label,
                "p5": stt["pct"][0], "p50": stt["pct"][1],
                "p95": stt["pct"][2], "rgb": list(stt["rgb"]),
                "white_frac": stt["white_frac"],
                "target_pct": list(tpct), "target_rgb": list(trgb),
                "ev_used": hist_ev[d][-1][0],
                "ev_new": new_cal_ev[d]})
        rec_rounds.append(rec)
        print("[floor] CAL r%d update sky %.2f->%.2fW (B residual %+.1f) "
              "max_ev_step=%.2f errors=%s"
              % (rnd, math.exp(x_sky), new_energy, r_sky, max_step,
                 ", ".join("%s:%+.1f" % (p[1], comp_err[p[0]])
                           for p in CALIB_POINTS)), flush=True)
        max_p50 = max(abs(r[4]["pct"][1] - r[2][1]) for r in results)
        max_p95 = max(abs(r[4]["pct"][2] - r[2][2]) for r in results)
        if rnd >= 2 and max_p50 <= 1.5 and max_p95 <= 3.0 \
                and abs(r_sky) <= 2.0:
            print("[floor] CALIBRATION converged at round %d" % rnd,
                  flush=True)
            break
    data = {
        "version": 1,
        "sky_energy": CURRENT_SKY_ENERGY,
        "exposure_knots": [
            {"distance": float(d), "ev": float(e)}
            for d, e in zip(CURVE_D_GLOBAL, CURVE_EV_GLOBAL)],
        "max_neighbour_ev_step": float(max(
            abs(CURVE_EV_GLOBAL[i + 1] - CURVE_EV_GLOBAL[i])
            for i in range(len(CURVE_EV_GLOBAL) - 1))),
        "calibration_points": [
            {"distance": p[0], "label": p[1],
             "target_pct": list(p[2]), "target_rgb": list(p[3])}
            for p in CALIB_POINTS],
        "rounds": rec_rounds,
        "seconds": time.time() - t_all,
    }
    os.makedirs(os.path.dirname(os.path.abspath(LIGHT_JSON)),
                exist_ok=True)
    tmp = LIGHT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, LIGHT_JSON)
    print("[floor] CALIBRATION saved %s sky=%.2fW knots=%d max_ev_step=%.2f "
          "time=%.1fs"
          % (os.path.abspath(LIGHT_JSON), CURRENT_SKY_ENERGY,
             len(CURVE_EV_GLOBAL), data["max_neighbour_ev_step"],
             time.time() - t_all), flush=True)


def parse_args(argv):
    p = argparse.ArgumentParser(description="Forest floor renderer")
    p.add_argument("--smoke", action="store_true",
                   help="fast same-path test: 3 ferns, 20 clumps, 10 trees, "
                        "one frame at 320x180 / 8 samples, minimal island")
    p.add_argument("--frames", nargs="*", default=None)
    p.add_argument("--dist", nargs="*", default=None)
    p.add_argument("--out", default="renders/l5")
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--device", default="OPTIX")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--plain-frames", action="store_true",
                   help="name frames NNNN.png instead of floor_NNNN.png")
    p.add_argument("--force-recalibrate", action="store_true")
    p.add_argument("--force-mist-calibrate", action="store_true",
                   help="re-run the 4-round mist gain self-calibration")
    p.add_argument("--calibrate", action="store_true",
                   help="self-calibrate sky light + exposure curve into "
                        "work/floor_light.json (6 low-res views, <=4 rounds, "
                        "one Blender process)")
    return p.parse_args(argv)


def _parse_res(text):
    s = str(text).lower().replace(" ", "")
    if "x" in s:
        a, b = s.split("x", 1)
        return int(a), int(b)
    v = int(s)
    return v, v


def print_gap_ray_colors():
    """Print world/haze colour through the previously orange right-side gaps."""
    for frame, x, y in ((440, 820, 280), (500, 880, 275), (500, 1080, 285)):
        st = camera_path.state(frame)
        aim = np.asarray(st.aim, dtype=np.float64)
        aim /= np.linalg.norm(aim)
        right = np.cross(aim, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, aim)
        nx = x / 1280.0 * 2.0 - 1.0
        ny = -(y / 720.0 * 2.0 - 1.0)
        f = float(st.focal_length)
        sw = float(camera_path.SENSOR_WIDTH_MM)
        sh = sw * 720.0 / 1280.0
        rd = aim * f + right * (nx * sw / 2.0) + up * (ny * sh / 2.0)
        rd /= np.linalg.norm(rd)
        waz = max(0.0, min(1.0, (-rd[0] + 0.12) / 0.34))
        horizon = np.array([0.16, 0.24, 0.33]) * (1 - waz) \
            + np.array([0.78, 0.55, 0.30]) * waz
        sun = np.asarray(fv.SUN_DIR, dtype=np.float64)
        warm_fog = min(1.0, max(0.0, (float(rd @ sun) ** 4) * 0.88 + 0.05)) * waz
        haze = np.array([0.20, 0.28, 0.36]) * (1 - warm_fog) \
            + np.array([0.95, 0.66, 0.33]) * warm_fog
        print("[floor] GAP RAY f=%d px=(%d,%d): world horizon RGB "
              "%.3f,%.3f,%.3f R/B=%.2f; mist RGB %.3f,%.3f,%.3f R/B=%.2f "
              "(orange source was warm world gap + warm fog at right; now "
              "directional cool mist)"
              % (frame, x, y, horizon[0], horizon[1], horizon[2],
                 horizon[0] / max(horizon[2], 1e-6),
                 haze[0], haze[1], haze[2],
                 haze[0] / max(haze[2], 1e-6)), flush=True)


def main(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    if args.calibrate:
        run_calibration(args)
        return
    load_light_json()
    if args.smoke:
        args.samples = 8
        width, height = 320, 180
        frames = [380]
        dists = []
        if args.out == "renders/l5":
            args.out = "renders/l5_smoke"
        print("[floor] SMOKE MODE: 3 ferns, 20 clumps, 10 trees, "
              "frame 380 at 320x180 / 8 samples, minimal island", flush=True)
    else:
        width, height = _parse_res(args.res)
        frames = [int(float(x)) for x in (args.frames or [])]
        dists = [float(x) for x in (args.dist or [])]
    scene = bpy.context.scene
    if args.skip_existing and frames and not dists:
        all_exist = True
        for f in frames:
            pth = os.path.join(args.out,
                               ("%04d.png" % f) if args.plain_frames
                               else ("floor_%04d.png" % f))
            if not os.path.exists(pth):
                all_exist = False
                break
        if all_exist:
            print("[floor] DONE all %d frames exist in %s (skip-existing)"
                  % (len(frames), args.out), flush=True)
            return
    t_start = time.time()
    state = build_floor_scene(scene, width, height, args)
    fog_nodes = state["fog_nodes"]
    print_gap_ray_colors()
    cam = setup_camera(scene)
    verify_camera_agreement(scene, cam, width, height)
    mist_frames = [f for f in frames if 258 <= f <= 312]
    if mist_frames:
        old_rx = int(scene.render.resolution_x)
        old_ry = int(scene.render.resolution_y)
        old_samp = int(scene.cycles.samples)
        try:
            loaded = load_mist_json()
            if loaded is None or getattr(args, "force_mist_calibrate", False):
                calibrate_mist(scene, cam, fog_nodes, args)
        except Exception as exc:
            print("[floor] WARN mist calibration failed (pictures still "
                  "render): %s" % exc, flush=True)
            try:
                traceback.print_exc()
            except Exception:
                pass
        finally:
            try:
                scene.render.resolution_x = old_rx
                scene.render.resolution_y = old_ry
                scene.cycles.samples = old_samp
            except Exception:
                pass
    os.makedirs(args.out, exist_ok=True)
    n_total = len(frames) + len(dists)
    idx = 0
    for f in frames:
        idx += 1
        if args.plain_frames:
            path = os.path.join(args.out, "%04d.png" % f)
        else:
            path = os.path.join(args.out, "floor_%04d.png" % f)
        if args.skip_existing and os.path.exists(path):
            print("[floor] SKIP existing f=%d path=%s" % (f, path),
                  flush=True)
            continue
        st = camera_path.state(f)
        ev, hfov, lens_mm = aim_camera(
            cam, st, width, height, scene, is_closeup=False)
        update_fog(fog_nodes, st, f)
        t = time.time()
        render_to_file(scene, path)
        dt = time.time() - t
        stt = measure_png_file(path)
        print("[floor] FRAME %d/%d f=%d dist=%.2fm lens=%.2fmm hfov=%.2fdeg "
              "fstop=%.1f ev=%+.2f P %5.1f/%5.1f/%5.1f RGB %5.1f,%5.1f,%5.1f "
              "white %.1f%% render=%.2fs path=%s"
              % (idx, n_total, f, st.distance, lens_mm, hfov,
                 cam.data.dof.aperture_fstop, ev,
                 *stt["pct"], *stt["rgb"], 100.0 * stt["white_frac"],
                 dt, path), flush=True)
        if args.smoke:
            spread = stt["pct"][2] - stt["pct"][0]
            print("[floor] SMOKE P95-P5=%.1f points (fail if <8)"
                  % spread, flush=True)
            if spread < 8.0:
                raise RuntimeError(
                    "SMOKE FAIL: blank/flat picture P95-P5=%.1f < 8 "
                    "(P5/P50/P95 %.1f/%.1f/%.1f, %s)"
                    % (spread, *stt["pct"], path))
    for d in dists:
        idx += 1
        fr = camera_path.frame_for_distance(d)
        st = camera_path.state(fr)
        ev, hfov, lens_mm = aim_camera(
            cam, st, width, height, scene, is_closeup=True)
        update_fog(fog_nodes, st, fr)
        path = os.path.join(args.out, mr.dist_filename(d))
        t = time.time()
        render_to_file(scene, path)
        dt = time.time() - t
        stt = measure_png_file(path)
        print("[floor] STILL %d/%d dist=%.4gm frame=%.2f lens=%.2fmm "
              "hfov=%.2fdeg fstop=%.2f ev=%+.2f P %5.1f/%5.1f/%5.1f RGB "
              "%5.1f,%5.1f,%5.1f white %.1f%% render=%.2fs path=%s"
              % (idx, n_total, d, fr, lens_mm, hfov,
                 cam.data.dof.aperture_fstop, ev,
                 *stt["pct"], *stt["rgb"], 100.0 * stt["white_frac"],
                 dt, path), flush=True)
    print("[floor] DONE %d pictures total=%.2fs" %
          (n_total, time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
