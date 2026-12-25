"""Blend frames/valley and frames/floor in linear light with canopy_mist.floor_weight.

Resumable: skips existing output frames, writes temp then renames.  Run:
  .venv/bin/python src/join_valley.py --start 1 --end 340 --out frames/join
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import canopy_mist as cm


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def blend_linear(a_u8, b_u8, weight):
    a = srgb_to_linear(np.asarray(a_u8, dtype=np.float64) / 255.0)
    b = srgb_to_linear(np.asarray(b_u8, dtype=np.float64) / 255.0)
    w = float(weight)
    out = a * (1.0 - w) + b * w
    return np.clip(linear_to_srgb(out) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def join_frame(frame, valley_dir, floor_dir, out_dir, skip_existing=True):
    out_path = os.path.join(out_dir, f"{frame:04d}.png")
    if skip_existing and os.path.exists(out_path):
        return "skip"
    w = cm.floor_weight(frame)
    vp = os.path.join(valley_dir, f"{frame:04d}.png")
    fp = os.path.join(floor_dir, f"{frame:04d}.png")
    use_v = w < 1.0
    use_f = w > 0.0
    if use_v and not os.path.exists(vp):
        return "missing_valley"
    if use_f and not os.path.exists(fp):
        return "missing_floor"
    va = np.asarray(Image.open(vp).convert("RGB")) if use_v else None
    fb = np.asarray(Image.open(fp).convert("RGB")) if use_f else None
    if w <= 0.0:
        out = va
    elif w >= 1.0:
        out = fb
    else:
        out = blend_linear(va, fb, w)
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_path[:-4] + ".part.png"
    Image.fromarray(out, "RGB").save(tmp)
    os.replace(tmp, out_path)
    return f"ok w={w:.3f}"


def main():
    ap = argparse.ArgumentParser(description="Join valley and floor frames")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=340)
    ap.add_argument("--valley", default="frames/valley")
    ap.add_argument("--floor", default="frames/floor")
    ap.add_argument("--out", default="frames/join")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(root, p)
    vd, fd, od = resolve(args.valley), resolve(args.floor), resolve(args.out)
    os.makedirs(od, exist_ok=True)
    n = 0
    for f in range(args.start, args.end + 1):
        res = join_frame(f, vd, fd, od, skip_existing=not args.overwrite)
        if res != "skip":
            print(f"JOIN {f:04d}: {res}")
            if res.startswith("ok"):
                n += 1
    print(f"JOIN done: {n} frames -> {od}")


if __name__ == "__main__":
    main()
