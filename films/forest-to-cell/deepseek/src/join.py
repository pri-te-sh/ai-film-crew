#!/usr/bin/env python3
"""Join moss frames, our leaf RGBA frames and our opaque frames.

For each frame:
  * reads moss/floor frame (frames/moss/NNNN.png),
  * reads our leaf frame (frames/micro_test6/NNNN.png) and our opaque frame,
  * weight w(frame) = 0 through frame A, 1 from frame A+12, smoothstep
    between (A = first frame where the leaf outline is out of picture with
    4 % margin, computed from leaf outline + path.py),
  * lays our RGBA leaf over the moss frame: out = (1 - w*a)*moss + w*a*ours
    in linear light (a = alpha), or uses the opaque frame directly when the
    leaf fills the frame / no moss frame is available,
  * writes joined frame (resumable: skips existing output, temp then rename),
  * prints mean brightness and colour of moss and ours inside the leaf
    outline (alpha > 0.5 mask, or full frame for opaque leaf-filled frames),
  * prints the remaining step (mean |dY| and mean |dRGB|) between
    consecutive joined frames.

Runs on Linux and macOS with numpy + PIL only.
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import re

import numpy as np
from PIL import Image

import path as camera_path

W_HIGH_MM = 4.5
W_LOW_MM = 2.2
LUM = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _s2l(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _l2s(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * (x ** (1.0 / 2.4)) - 0.055)


_JOIN_A = None


def _leaf_outline():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache = os.path.join(root, "old", "micro_map_v4.pkl")
    try:
        with open(cache, "rb") as fh:
            cmap = pickle.load(fh)
        if "leaf_outline" in cmap:
            return np.asarray(cmap["leaf_outline"], dtype=np.float64)
    except Exception:
        pass
    import micro_cells as mc
    cmap = mc.build_map(verbose=False)
    return np.asarray(cmap["leaf_outline"], dtype=np.float64)


def _point_in_convex(p, poly):
    ax = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1)
                      - poly[:, 1] * np.roll(poly[:, 0], -1))
    sg = 1.0 if ax >= 0.0 else -1.0
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        cr = (b[0] - a[0]) * (p[1] - a[1]) \
            - (b[1] - a[1]) * (p[0] - a[0])
        if cr * sg < -1e-9:
            return False
    return True


def join_A(margin=0.04):
    """First integer frame with no part of the leaf outline in picture.

    Micro leaf camera (path.py distance, FOV 73.74 deg, 16:9), 4 % margin
    on every side.
    """
    global _JOIN_A
    if _JOIN_A is not None:
        return _JOIN_A
    outline = _leaf_outline()
    fov_k = float(camera_path.SENSOR_WIDTH_MM) / float(
        camera_path.FOCAL_LENGTH_MM)
    scale = 1.0 - 2.0 * float(margin)
    found = None
    for f in range(700, 920):
        d_um = camera_path.state(f).distance * 1e6
        hw = 0.5 * fov_k * d_um * scale
        hh = hw * 9.0 / 16.0
        cs = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        if all(_point_in_convex(c, outline) for c in cs):
            found = f
            break
    if found is None:
        found = 842
    _JOIN_A = found
    return found


def weight_cell(frame, A=None):
    """Frame-based crossfade: 0 through A, smoothstep to 1 at A+12."""
    if A is None:
        A = join_A()
    f = float(frame)
    if f <= float(A):
        return 0.0
    if f >= float(A) + 12.0:
        return 1.0
    t = (f - float(A)) / 12.0
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def start_frame_6mm():
    f0 = int(math.floor(camera_path.frame_for_distance(0.006))) - 3
    for f in range(max(1, f0), f0 + 12):
        if camera_path.state(f).distance <= 0.006 + 1e-12:
            return f
    return int(round(camera_path.frame_for_distance(0.006)))


def _load(path):
    im = Image.open(path)
    arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    return arr  # HxWx4 display sRGB 0..1


def _stats(rgb, mask):
    px = rgb[mask]
    if px.size == 0:
        return 0.0, np.zeros(3, dtype=np.float32)
    y = (px @ LUM).mean() * 100.0
    return float(y), (px.mean(axis=0) * 100.0)


def _png_frames(directory):
    out = []
    if not directory or not os.path.isdir(directory):
        return out
    for nm in os.listdir(directory):
        m = re.fullmatch(r"(\d+)\.png", nm)
        if m:
            out.append(int(m.group(1)))
    return out


def join_frame(f, moss_dir, rgba_dir, opaque_dir, out_dir, force=False):
    moss_p = os.path.join(moss_dir, f"{f:04d}.png")
    rgba_p = os.path.join(rgba_dir, f"{f:04d}.png")
    opaque_p = os.path.join(opaque_dir, f"{f:04d}.png")
    out_p = os.path.join(out_dir, f"{f:04d}.png")
    has_moss = os.path.exists(moss_p)
    has_rgba = os.path.exists(rgba_p)
    has_opaque = os.path.exists(opaque_p)
    if not (has_moss or has_rgba or has_opaque):
        return None
    d_mm = camera_path.state(f).distance * 1e3
    w = weight_cell(f)

    ours = None
    alpha = None
    if has_rgba:
        a4 = _load(rgba_p)
        ours = a4[:, :, :3]
        alpha = a4[:, :, 3]
    elif has_opaque:
        ours = _load(opaque_p)[:, :, :3]
        alpha = np.ones(ours.shape[:2], dtype=np.float32)
    moss = _load(moss_p)[:, :, :3] if has_moss else None
    if ours is None:
        ours = _load(opaque_p)[:, :, :3]
        alpha = np.ones(ours.shape[:2], dtype=np.float32)

    # leaf-outline mask: alpha for RGBA leaf, full frame for opaque leaf
    is_rgba = bool(has_rgba and float(alpha.min()) < 0.98)
    mask = (alpha > 0.5) if is_rgba else np.ones(ours.shape[:2], dtype=bool)

    if os.path.exists(out_p) and not force:
        joined = _load(out_p)[:, :, :3]
        skipped = True
    else:
        skipped = False
        if moss is not None:
            a = alpha[:, :, None] if is_rgba else np.ones(
                (ours.shape[0], ours.shape[1], 1), dtype=np.float32)
            lin = ((1.0 - w * a) * _s2l(moss) + (w * a) * _s2l(ours))
        elif has_opaque and not is_rgba:
            lin = _s2l(ours)
        elif is_rgba and w >= 1.0:
            # no moss background available: lay over a deep-green ground
            bg = np.array([32 / 255.0, 54 / 255.0, 26 / 255.0],
                          dtype=np.float32)
            a = alpha[:, :, None]
            lin = _s2l(bg) * (1.0 - a) + _s2l(ours) * a
        else:
            lin = _s2l(ours)
        joined = _l2s(lin)
        os.makedirs(out_dir, exist_ok=True)
        tmp = out_p + ".tmp.png"
        Image.fromarray(np.clip(joined * 255.0 + 0.5, 0, 255).astype(np.uint8),
                        "RGB").save(tmp)
        os.replace(tmp, out_p)

    moss_y, moss_rgb = (_stats(moss, mask) if moss is not None else (None, None))
    ours_y, ours_rgb = _stats(ours, mask)
    msg = (f"[join] f={f} d={d_mm:.3f}mm w={w:.3f} "
           f"{'RGBA' if is_rgba else 'OPAQUE'} mask={int(mask.sum())}px")
    if moss_y is not None:
        msg += (f" moss Y={moss_y:.2f} RGB=({moss_rgb[0]:.1f},{moss_rgb[1]:.1f},"
                f"{moss_rgb[2]:.1f}) | ours Y={ours_y:.2f} RGB=({ours_rgb[0]:.1f},"
                f"{ours_rgb[1]:.1f},{ours_rgb[2]:.1f}) "
                f"dY={abs(moss_y - ours_y):.2f} dRGB=("
                f"{abs(moss_rgb[0] - ours_rgb[0]):.2f},"
                f"{abs(moss_rgb[1] - ours_rgb[1]):.2f},"
                f"{abs(moss_rgb[2] - ours_rgb[2]):.2f})")
    else:
        msg += (f" moss=n/a | ours Y={ours_y:.2f} RGB=({ours_rgb[0]:.1f},"
                f"{ours_rgb[1]:.1f},{ours_rgb[2]:.1f})")
    if skipped:
        msg += " [SKIP existing]"
    return msg, joined


def main(argv=None):
    ap = argparse.ArgumentParser(description="Join moss + micro leaf frames")
    ap.add_argument("--moss", default="frames/moss")
    ap.add_argument("--rgba", default="frames/micro_test6")
    ap.add_argument("--opaque", default="frames/micro_test6")
    ap.add_argument("--out", default="frames/micro_join6")
    ap.add_argument("--frames", nargs="+", default=None,
                    help="explicit frame numbers (overrides --start/--end)")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--force", action="store_true",
                    help="recompute existing joined frames")
    args = ap.parse_args(argv)

    f_start6 = start_frame_6mm()
    if args.frames:
        frames = sorted(int(round(float(x))) for x in args.frames
                        if int(round(float(x))) >= f_start6)
    elif args.start is None or args.end is None:
        present = set(_png_frames(args.rgba)) | set(_png_frames(args.opaque)) \
            | set(_png_frames(args.moss))
        frames = sorted(f for f in present if f >= f_start6)
        if args.start is not None:
            frames = [f for f in frames if f >= args.start]
        if args.end is not None:
            frames = [f for f in frames if f <= args.end]
    else:
        frames = list(range(args.start, args.end + 1, max(1, args.step)))
        frames = [f for f in frames if f >= f_start6]
    if not frames:
        print(f"[join] no frames found (start6mm={f_start6})")
        return 1
    os.makedirs(args.out, exist_ok=True)
    d0 = camera_path.state(frames[0]).distance * 1e3
    A = join_A()
    print(f"[join] frames={len(frames)} {frames[0]}..{frames[-1]} "
          f"start6mm={f_start6} ({d0:.3f}mm) moss={args.moss} "
          f"rgba={args.rgba} opaque={args.opaque} out={args.out} "
          f"A={A} weight frames {A}->{A+12}")

    prev_joined = None
    prev_f = None
    for f in frames:
        res = join_frame(f, args.moss, args.rgba, args.opaque, args.out,
                         force=args.force)
        if res is None:
            print(f"[join] f={f} SKIP no moss/rgba/opaque input")
            continue
        msg, joined = res
        if prev_joined is not None:
            dy = abs(float(((joined @ LUM).mean() -
                            (prev_joined @ LUM).mean()) * 100.0))
            drgb = np.abs(joined.reshape(-1, 3).mean(axis=0) -
                          prev_joined.reshape(-1, 3).mean(axis=0)) * 100.0
            dabs = np.abs(joined - prev_joined)
            msg += (f" | step f={prev_f}->{f} dY={dy:.3f}pts "
                    f"dRGB=({drgb[0]:.3f},{drgb[1]:.3f},{drgb[2]:.3f}) "
                    f"meanAbsRGB=({dabs[:, :, 0].mean() * 100.0:.3f},"
                    f"{dabs[:, :, 1].mean() * 100.0:.3f},"
                    f"{dabs[:, :, 2].mean() * 100.0:.3f})")
        print(msg)
        prev_joined = joined
        prev_f = f
    return 0


if __name__ == "__main__":
    main()
