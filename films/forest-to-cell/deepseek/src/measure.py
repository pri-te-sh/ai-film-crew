#!/usr/bin/env python3
"""Measure rendered PNGs against the brief's display-luminance targets.

Display luminance is Rec.709 luma computed on the sRGB-encoded display values
(0..255): Y = 0.2126 R + 0.7152 G + 0.0722 B, expressed in percent.  Mean R,
G and B are also in percent of 255.  Percentiles are over all pixels.

Usage:
  python src/measure.py renders/m1/leaf_1500um.png ...
  python src/measure.py --dir renders/m1
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
from PIL import Image

try:
    import path as camera_path
    FOV_K = float(camera_path.SENSOR_WIDTH_MM) / float(camera_path.FOCAL_LENGTH_MM)
except Exception:
    FOV_K = 1.5

# (P5, P50, P95, (R, G, B)) in percent of full display brightness
TARGETS = {
    "Leaf 12-5 mm": ((5, 31, 54), (28, 34, 17)),
    "Leaf 1.5 mm": ((14, 45, 66), (42, 49, 24)),
    "Leaf 400 um": ((27, 53, 68), (49, 55, 28)),
    "Cell 150-60 um": ((23, 55, 78), (49, 58, 24)),
    "Cell 40-20 um": ((23, 57, 79), (51, 60, 27)),
    # additional brief rows for completeness
    "Aerial 900-480 m": ((12, 37, 83), (45, 39, 31)),
    "Treetops 150 m": ((13, 29, 53), (30, 31, 23)),
    "Floor 9-4 m": ((13, 28, 52), (28, 29, 25)),
    "Log at 1 m": ((11, 24, 56), (28, 29, 20)),
    "Moss 25-5 cm": ((4, 18, 48), (18, 21, 11)),
}


def target_for(filename):
    base = os.path.basename(filename).lower()
    m = re.search(r"(leaf|cell)[_-]?(\d+(?:\.\d+)?)\s*(um|mm)", base)
    if not m:
        return None
    view = m.group(1)
    dist = float(m.group(2))
    unit = m.group(3)
    dist_um = dist * 1000.0 if unit == "mm" else dist
    if view == "leaf":
        if dist_um >= 4000.0:
            return "Leaf 12-5 mm"
        if dist_um >= 1000.0:
            return "Leaf 1.5 mm"
        return "Leaf 400 um"
    else:
        if dist_um >= 55.0:
            return "Cell 150-60 um"
        return "Cell 40-20 um"


def display_luma(rgb):
    """rgb float 0..1 display sRGB -> Rec.709 luma 0..1."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def measure_image(path):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    y = display_luma(arr) * 100.0
    p5, p50, p95 = np.percentile(y, [5, 50, 95])
    mean_rgb = arr.reshape(-1, 3).mean(axis=0) * 100.0
    return (float(p5), float(p50), float(p95)), tuple(float(v) for v in mean_rgb), img.size


def fmt_row(label, pct, rgb, tpct, trgb, width=26):
    if tpct is None:
        tstr = "-"
    else:
        tstr = (f"target {tpct[0]:2.0f}/{tpct[1]:2.0f}/{tpct[2]:2.0f}  "
                f"RGB {trgb[0]:2.0f},{trgb[1]:2.0f},{trgb[2]:2.0f}")
    return (f"{label:<{width}} P5/P50/P95 = {pct[0]:5.1f} / {pct[1]:5.1f} / {pct[2]:5.1f} %  "
            f"mean RGB = {rgb[0]:5.1f}, {rgb[1]:5.1f}, {rgb[2]:5.1f} %   {tstr}")



def _bilinear(img, xs, ys):
    """Bilinear sample 2D array img[y, x] at float arrays xs, ys."""
    h, w = img.shape
    xs = np.clip(xs, 0.0, w - 1.001)
    ys = np.clip(ys, 0.0, h - 1.001)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    x1 = x0 + 1
    y1 = y0 + 1
    v00 = img[y0, x0]
    v10 = img[y0, x1]
    v01 = img[y1, x0]
    v11 = img[y1, x1]
    return (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) +
            v01 * (1 - fx) * fy + v11 * fx * fy)


def _project_points(x, y, z, dist_um, width, height):
    """Project world um points (z toward camera) to pixel cols/rows."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    dz = dist_um - z
    scale = width / (FOV_K * dz)
    cols = 0.5 * width + x * scale
    rows = 0.5 * height - y * scale
    return cols, rows


def _point_in_poly(p, poly):
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        e = b - a
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0.0:
            return False
    return True


def honeycomb_check(path_png, cmap, view="leaf", dist_um=1500.0):
    """Project wall lines and 6 um-inside samples into the finished still.

    For each cell whose projected centre is in the central half of the frame,
    mean display luminance on its wall polygon (sampled every ~0.5 um) is
    compared with the mean 6 um inside the walls (inward normal).  Passes if
    wall >= 1.25 * inside for >= 80 % of those cells.
    """
    img = Image.open(path_png).convert("RGB")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    H, W = arr.shape[0], arr.shape[1]
    luma = display_luma(arr)
    ok_cells = 0
    n_cells = 0
    wall_means = []
    inside_means = []
    for c in cmap["cells"]:
        poly = c["outline"]
        # cell centre projected at the cell plane (leaf surface + half cell)
        try:
            import micro_cells as _mc
            zc = float(_mc.leaf_z(c["center"][0], c["center"][1])) + _mc.CELL_HALF + 0.4
        except Exception:
            zc = 5.4
        col_c, row_c = _project_points(np.array([c["center"][0]]),
                                       np.array([c["center"][1]]),
                                       np.array([zc]), dist_um, W, H)
        u = col_c[0] / W
        v = row_c[0] / H
        # central half of the frame
        if not (0.25 <= u <= 0.75 and 0.25 <= v <= 0.75):
            continue
        try:
            import micro_cells as _mc
        except Exception:
            _mc = None
        wall_pts = []
        inside_pts = []
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            e = b - a
            L = float(np.hypot(e[0], e[1]))
            if L < 1e-6:
                continue
            inner = np.array([-e[1], e[0]]) / L  # CCW inward normal
            k = max(1, int(L / 0.5))
            for t in np.linspace(0.0, 1.0, k, endpoint=False):
                p = a + e * t
                wall_pts.append(p)
                q = p + inner * 6.0
                if _point_in_poly(q, poly):
                    inside_pts.append(q)
        if not wall_pts or not inside_pts:
            continue
        wall_pts = np.asarray(wall_pts)
        inside_pts = np.asarray(inside_pts)
        if _mc is not None:
            zw = _mc.leaf_z(wall_pts[:, 0], wall_pts[:, 1]) + _mc.CELL_HALF + 0.95
            zi = _mc.leaf_z(inside_pts[:, 0], inside_pts[:, 1]) + _mc.CELL_HALF + 0.25
        else:
            zw = np.full(len(wall_pts), zc + 0.45)
            zi = np.full(len(inside_pts), zc - 0.05)
        wc, wr = _project_points(wall_pts[:, 0], wall_pts[:, 1], zw, dist_um, W, H)
        ic, ir = _project_points(inside_pts[:, 0], inside_pts[:, 1], zi, dist_um, W, H)
        valid_w = (wc >= 0) & (wc <= W - 1) & (wr >= 0) & (wr <= H - 1)
        valid_i = (ic >= 0) & (ic <= W - 1) & (ir >= 0) & (ir <= H - 1)
        if not np.any(valid_w) or not np.any(valid_i):
            continue
        wval = float(_bilinear(luma, wc[valid_w], wr[valid_w]).mean())
        ival = float(_bilinear(luma, ic[valid_i], ir[valid_i]).mean())
        n_cells += 1
        wall_means.append(wval)
        inside_means.append(ival)
        if ival > 1e-6 and wval >= 1.25 * ival:
            ok_cells += 1
    if n_cells == 0:
        return {"pass": False, "cells": 0, "frac": 0.0,
                "wall_pct": 0.0, "inside_pct": 0.0}
    frac = ok_cells / n_cells
    return {
        "pass": bool(frac >= 0.80),
        "cells": n_cells,
        "frac": frac,
        "wall_pct": 100.0 * float(np.mean(wall_means)),
        "inside_pct": 100.0 * float(np.mean(inside_means)),
    }


def collect_files(args):
    files = []
    for path in args.paths:
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if name.lower().endswith(".png"):
                    files.append(os.path.join(path, name))
        else:
            files.append(path)
    if not files and args.dir:
        for name in sorted(os.listdir(args.dir)):
            if name.lower().endswith(".png"):
                files.append(os.path.join(args.dir, name))
    return files


def _srgb_to_lin(x):
    x = np.asarray(x, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055) * 255.0


def blend_png(leaf_path, cell_path, out_path, weight_cell):
    """Linear-light crossfade leaf->cell (same exposure) and save RGB PNG."""
    a = np.asarray(Image.open(leaf_path).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(cell_path).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        raise SystemExit(f"blend size mismatch: {a.shape} vs {b.shape}")
    w = float(weight_cell)
    lin = (1.0 - w) * _srgb_to_lin(a) + w * _srgb_to_lin(b)
    out = np.clip(_lin_to_srgb(lin) + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out, "RGB").save(out_path)


def image_stats(path):
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    y = (0.2126 * im[:, :, 0] + 0.7152 * im[:, :, 1] + 0.0722 * im[:, :, 2]) / 255.0 * 100.0
    rgb = im.reshape(-1, 3).mean(axis=0) / 255.0 * 100.0
    return float(y.mean()), rgb


def compare_versions(leaf_path, cell_path, label=""):
    ly, lrgb = image_stats(leaf_path)
    cy, crgb = image_stats(cell_path)
    dy = abs(ly - cy)
    drgb = np.abs(lrgb - crgb)
    ok = (dy < 3.0) and bool(np.all(drgb < 3.0))
    print(f"[compare{(' ' + label) if label else ''}] brightness leaf={ly:.2f}% cell={cy:.2f}% "
          f"diff={dy:.2f} | colour leaf=({lrgb[0]:.1f},{lrgb[1]:.1f},{lrgb[2]:.1f}) "
          f"cell=({crgb[0]:.1f},{crgb[1]:.1f},{crgb[2]:.1f}) "
          f"diff=({drgb[0]:.2f},{drgb[1]:.2f},{drgb[2]:.2f}) -> "
          f"{'PASS' if ok else 'FAIL'} (limit <3 points)")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Measure rendered PNGs vs brief targets")
    ap.add_argument("paths", nargs="*", help="PNG files or directories")
    ap.add_argument("--dir", default="renders/m1", help="directory when no paths given")
    ap.add_argument("--blend", nargs=4, metavar=("LEAF", "CELL", "OUT", "W_CELL"),
                    help="linear-light crossfade leaf->cell PNG")
    ap.add_argument("--compare", nargs=2, metavar=("LEAF", "CELL"),
                    help="print brightness/colour difference between two versions")
    ap.add_argument("--honeycomb", action="store_true",
                    help="project wall lines and check wall vs 6um-inside brightness")
    args = ap.parse_args(argv)
    if args.blend:
        leaf, cell, out, w = args.blend
        blend_png(leaf, cell, out, float(w))
        print(f"[blend] leaf={leaf} cell={cell} w_cell={float(w):.4f} -> {out}")
        return 0
    if args.compare:
        ok = compare_versions(args.compare[0], args.compare[1], "versions")
        return 0 if ok else 1
    files = collect_files(args)
    if not files:
        print("no PNG files found")
        return 1
    for path in files:
        if not os.path.exists(path):
            print(f"{path}: missing")
            continue
        try:
            pct, rgb, size = measure_image(path)
        except Exception as exc:
            print(f"{path}: could not read PNG ({exc})")
            continue
        tname = target_for(path)
        if tname is not None and tname in TARGETS:
            tpct, trgb = TARGETS[tname]
            label = f"{os.path.basename(path)} [{tname}]"
        else:
            tpct, trgb = None, None
            label = os.path.basename(path)
        print(fmt_row(label, pct, rgb, tpct, trgb, width=40) + f"  ({size[0]}x{size[1]})")

    if args.honeycomb:
        try:
            import micro_cells
            cmap = micro_cells.build_map(verbose=False)
        except Exception as exc:
            print(f"honeycomb check: could not build map ({exc})")
            return 0
        print("== honeycomb check (wall lines vs 6 um inside) ==")
        for path in files:
            base = os.path.basename(path).lower()
            m = re.search(r"(leaf|cell)[_-]?(\d+(?:\.\d+)?)um", base)
            if not m or m.group(1) != "leaf":
                continue
            if not os.path.exists(path):
                continue
            dist_um = float(m.group(2))
            res = honeycomb_check(path, cmap, "leaf", dist_um)
            print(f"{os.path.basename(path)}: cells={res['cells']} "
                  f"wall_mean={res['wall_pct']:.1f}% inside6um={res['inside_pct']:.1f}% "
                  f"ratio={res['wall_pct'] / max(res['inside_pct'], 1e-6):.2f} "
                  f"pass_cells={res['frac'] * 100:.1f}% "
                  f"[{'PASS' if res['pass'] else 'FAIL'}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
