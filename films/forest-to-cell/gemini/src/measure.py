"""Measure display luminance percentiles and RGB channel means for rendered PNG stills.

Usage:
    python3 src/measure.py renders/m1/ref1
    python3 src/measure.py renders/m1/ref1/d_0900m.png ...

Pure Python stdlib (zero external packages). Decodes 8-bit RGB/RGBA PNGs and
reports display luminance (Rec.709 Y on sRGB [0..100]%) 5th/50th/95th
percentiles and mean R/G/B (%) against the reference film targets:
  - aerial 900-480 m : P05 12 / Med 37 / P95 83  |  RGB 45, 39, 31
  - tree tops 150 m  : P05 13 / Med 29 / P95 53  |  RGB 30, 31, 23
  - floor 9-4 m      : P05 13 / Med 28 / P95 52  |  RGB 28, 29, 25
  - subject at 1 m   : P05 11 / Med 24 / P95 56  |  RGB 28, 29, 20
  - moss 25-5 cm     : P05  4 / Med 18 / P95 48  |  RGB 18, 21, 11
  - leaf 12-5 mm     : P05  5 / Med 31 / P95 54  |  RGB 28, 34, 17
"""

from __future__ import annotations

import os
import re
import struct
import sys
import zlib
from typing import List, Optional, Tuple


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgb8(path: str) -> Tuple[int, int, bytearray]:
    """Decode an 8-bit RGB or RGBA PNG into (width, height, rgb_bytes)."""
    with open(path, "rb") as f:
        data = f.read()

    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: List[bytes] = []

    while pos < len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
                raise ValueError(f"Unsupported PNG format (depth={bit_depth}, type={color_type}, interlace={interlace}): {path}")
        elif ctype == b"IDAT":
            idat_chunks.append(chunk)
        elif ctype == b"IEND":
            break

    raw = zlib.decompress(b"".join(idat_chunks))
    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    recon = bytearray(height * stride)

    src = 0
    for y in range(height):
        ftype = raw[src]
        src += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        for i in range(stride):
            x = raw[src + i]
            a = recon[row_start + i - bpp] if i >= bpp else 0
            b = recon[prev_start + i] if y > 0 else 0
            c = recon[prev_start + i - bpp] if (y > 0 and i >= bpp) else 0
            if ftype == 0:
                val = x
            elif ftype == 1:
                val = (x + a) & 0xFF
            elif ftype == 2:
                val = (x + b) & 0xFF
            elif ftype == 3:
                val = (x + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                val = (x + _paeth(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Unknown PNG filter {ftype}")
            recon[row_start + i] = val
        src += stride

    if bpp == 3:
        return width, height, recon

    rgb = bytearray(width * height * 3)
    di = 0
    for si in range(0, len(recon), 4):
        rgb[di] = recon[si]
        rgb[di + 1] = recon[si + 1]
        rgb[di + 2] = recon[si + 2]
        di += 3
    return width, height, rgb


def measure_image(path: str) -> dict:
    w, h, rgb = decode_png_rgb8(path)
    n_pix = w * h

    hist = [0] * 1001
    sum_r = 0
    sum_g = 0
    sum_b = 0

    for i in range(0, len(rgb), 3):
        r = rgb[i]
        g = rgb[i + 1]
        b = rgb[i + 2]
        sum_r += r
        sum_g += g
        sum_b += b
        y_bin = int((0.2126 * r + 0.7152 * g + 0.0722 * b) * (1000.0 / 255.0) + 0.5)
        if y_bin > 1000:
            y_bin = 1000
        hist[y_bin] += 1

    def pct(p: float) -> float:
        target = p * n_pix
        acc = 0
        for b_idx, cnt in enumerate(hist):
            acc += cnt
            if acc >= target:
                return b_idx * 0.1
        return 100.0

    scale = 100.0 / (255.0 * n_pix)
    return {
        "file": os.path.basename(path),
        "width": w,
        "height": h,
        "p05": pct(0.05),
        "p50": pct(0.50),
        "p95": pct(0.95),
        "mean_r": sum_r * scale,
        "mean_g": sum_g * scale,
        "mean_b": sum_b * scale,
    }


def _parse_distance_m(fname: str) -> Optional[float]:
    m = re.search(r"d_([0-9]+(?:p[0-9]+)?)(mm|cm|m)\b", fname)
    if not m:
        return None
    val = float(m.group(1).replace("p", "."))
    unit = m.group(2)
    if unit == "m":
        return val
    if unit == "cm":
        return val * 1.0e-2
    if unit == "mm":
        return val * 1.0e-3
    return None


def _ref_target_for(fname: str) -> Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]:
    """Return (band_label, (p05, med, p95), (r, g, b)) from reference film measurements."""
    d_m = _parse_distance_m(fname)
    if d_m is None:
        return ("floor", (13.0, 28.0, 52.0), (28.0, 29.0, 25.0))
    if d_m >= 250.0:
        return ("aerial", (12.0, 37.0, 83.0), (45.0, 39.0, 31.0))
    if d_m >= 25.0:
        return ("treetop", (13.0, 29.0, 53.0), (30.0, 31.0, 23.0))
    if d_m >= 2.2:
        return ("floor", (13.0, 28.0, 52.0), (28.0, 29.0, 25.0))
    if d_m >= 0.40:
        return ("subject", (11.0, 24.0, 56.0), (28.0, 29.0, 20.0))
    if d_m >= 0.025:
        return ("moss", (4.0, 18.0, 48.0), (18.0, 21.0, 11.0))
    return ("leaf", (5.0, 31.0, 54.0), (28.0, 34.0, 17.0))


def check_and_print(paths: List[str]) -> bool:
    print("=" * 116)
    print(
        f"{'File':<16} {'Band':<8} {'P05%':>5} {'Med%':>5} {'P95%':>5} "
        f"{'(Ref)':>11} | {'R%':>5} {'G%':>5} {'B%':>5} {'(Ref RGB)':>11} | {'Status'}"
    )
    print("-" * 116)
    all_ok = True
    for p in paths:
        m = measure_image(p)
        band, (t05, t50, t95), (tr, tg, tb) = _ref_target_for(m["file"])
        issues = []
        if abs(m["p50"] - t50) > 7.0:
            issues.append(f"med{m['p50'] - t50:+.0f}")
        if abs(m["p05"] - t05) > 6.0:
            issues.append(f"p05{m['p05'] - t05:+.0f}")
        if abs(m["p95"] - t95) > 14.0:
            issues.append(f"p95{m['p95'] - t95:+.0f}")
        if band != "aerial" and m["mean_b"] > m["mean_g"] + 1.0:
            issues.append("B>G")
        status = "OK" if not issues else ", ".join(issues)
        if issues:
            all_ok = False
        ref_y = f"{t05:.0f}/{t50:.0f}/{t95:.0f}"
        ref_rgb = f"{tr:.0f}/{tg:.0f}/{tb:.0f}"
        print(
            f"{m['file']:<16} {band:<8} {m['p05']:5.1f} {m['p50']:5.1f} {m['p95']:5.1f} "
            f"{ref_y:>11} | {m['mean_r']:5.1f} {m['mean_g']:5.1f} {m['mean_b']:5.1f} "
            f"{ref_rgb:>11} | {status}"
        )
    print("=" * 116)
    return all_ok


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 src/measure.py <dir_or_png_files...>")
        sys.exit(1)

    def sort_key(path: str):
        bn = os.path.basename(path)
        d_m = _parse_distance_m(bn)
        if d_m is not None:
            return (0, -d_m, bn)
        return (1, 0.0, bn)

    files: List[str] = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            for fn in os.listdir(arg):
                if fn.lower().endswith(".png"):
                    files.append(os.path.join(arg, fn))
        elif os.path.isfile(arg):
            files.append(arg)
    files.sort(key=sort_key)

    if not files:
        print("No PNG files found.")
        sys.exit(1)

    check_and_print(files)


if __name__ == "__main__":
    main()
