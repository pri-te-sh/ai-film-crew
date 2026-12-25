#!/usr/bin/env python3
"""Colour-match calibration helpers + film frame validation (numpy + PIL).

Branches:
  stats / compare-three: P5/P50/P95 and mean RGB of the middle third
  adjust: one exposure value + one colour gain, clamped
  write-json: work/micro_match.json
  prepare-range: remove bad existing frames, print missing list for SHARD
  validate-range: fail (exit 1) if any frame missing or P95<5 / P5>95
Runs on Linux and macOS; f-strings only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

LUM = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
EV_CLAMP = (-4.0, 4.0)
GAIN_CLAMP = (0.25, 4.0)


def _s2l(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _l2s(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * (x ** (1.0 / 2.4)) - 0.055)


def center_third(arr):
    h, w = arr.shape[:2]
    return arr[h // 3:2 * h // 3, w // 3:2 * w // 3]


def stats_pixels(rgb):
    """rgb float 0..1 crop -> p5/p50/p95 luma %, mean rgb %, linear mean."""
    y = rgb @ LUM
    p5, p50, p95 = np.percentile(y * 100.0, [5, 50, 95])
    mrgb = rgb.reshape(-1, 3).mean(axis=0) * 100.0
    lin = _s2l(rgb).reshape(-1, 3).mean(axis=0)
    return {"p5": float(p5), "p50": float(p50), "p95": float(p95),
            "rgb": [float(mrgb[0]), float(mrgb[1]), float(mrgb[2])],
            "lin": [float(lin[0]), float(lin[1]), float(lin[2])]}


def stats_image(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float64) / 255.0
    return stats_pixels(center_third(arr))


def compare_pair(micro_path, floor_path, label):
    m = stats_image(micro_path)
    f = stats_image(floor_path)
    dy = m["p50"] - f["p50"]
    drgb = [m["rgb"][i] - f["rgb"][i] for i in range(3)]
    print(f"[match {label}] micro P5/P50/P95 = {m['p5']:.1f} / {m['p50']:.1f} / {m['p95']:.1f} %  "
          f"mean RGB = {m['rgb'][0]:.1f}, {m['rgb'][1]:.1f}, {m['rgb'][2]:.1f} %")
    print(f"[match {label}] floor P5/P50/P95 = {f['p5']:.1f} / {f['p50']:.1f} / {f['p95']:.1f} %  "
          f"mean RGB = {f['rgb'][0]:.1f}, {f['rgb'][1]:.1f}, {f['rgb'][2]:.1f} %")
    print(f"[match {label}] diff (micro - floor) dP50 = {dy:+.2f} pts  "
          f"dRGB = {drgb[0]:+.2f}, {drgb[1]:+.2f}, {drgb[2]:+.2f}")
    return m, f, dy, drgb


def pair_ok(m, f):
    return (abs(m["p50"] - f["p50"]) <= 2.0 and
            all(abs(m["rgb"][i] - f["rgb"][i]) <= 3.0 for i in range(3)))


def next_adjust(ev, gain, pairs):
    """pairs = [(micro_stats, floor_stats), ...].  Returns new (ev, gain,
    clamped_ev, clamped_gain) so micro linear RGB -> floor linear RGB."""
    ratios = []
    for m, f in pairs:
        lm = max(float(np.dot(LUM, m["lin"])), 1e-9)
        lf = max(float(np.dot(LUM, f["lin"])), 1e-9)
        ratios.append(lf / lm)
    if not ratios:
        return ev, list(gain), False, False
    log_scale = float(np.mean([np.log2(r) for r in ratios]))
    new_ev = ev + log_scale
    clamped_ev = not (EV_CLAMP[0] <= new_ev <= EV_CLAMP[1])
    new_ev = min(EV_CLAMP[1], max(EV_CLAMP[0], new_ev))
    # residual chromatic ratios after average luminance exposure
    g_logs = [[], [], []]
    for m, f in pairs:
        lm = max(float(np.dot(LUM, m["lin"])), 1e-9)
        lf = max(float(np.dot(LUM, f["lin"])), 1e-9)
        sc = lf / lm
        for i in range(3):
            tgt = max(f["lin"][i], 1e-9)
            cur = max(m["lin"][i] * sc, 1e-9)
            g_logs[i].append(np.log(tgt / cur))
    new_gain = []
    clamped_gain = False
    for i in range(3):
        g = gain[i] * float(np.exp(np.mean(g_logs[i])))
        if not (GAIN_CLAMP[0] <= g <= GAIN_CLAMP[1]):
            clamped_gain = True
            g = min(GAIN_CLAMP[1], max(GAIN_CLAMP[0], g))
        new_gain.append(g)
    return new_ev, new_gain, clamped_ev, clamped_gain


def write_match_json(path, ev, gain, fade_start, fade_end, frames,
                     rounds, converged, note=""):
    d = {
        "exposure_ev": float(ev),
        "color_gain": [float(gain[0]), float(gain[1]), float(gain[2])],
        "fade_start_frame": int(fade_start),
        "fade_end_frame": int(fade_end),
        "calibration_frames": {k: int(v) for k, v in frames.items()},
        "rounds": int(rounds),
        "converged": bool(converged),
        "note": note,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    print(f"[match] saved {path}: exposure_ev={ev:+.4f} gain={gain} "
          f"fade={fade_start}..{fade_end} rounds={rounds} converged={converged}")
    return d


def _pcts(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float64) / 255.0
    y = (arr @ LUM) * 100.0
    p5, p50, p95 = np.percentile(y, [5, 50, 95])
    return float(p5), float(p50), float(p95)


def frame_is_good(path):
    if not os.path.exists(path) or os.path.getsize(path) < 100:
        return False
    try:
        p5, _p50, p95 = _pcts(path)
    except Exception as exc:
        print(f"[match] bad file {path}: {exc}", file=sys.stderr)
        return False
    if p95 < 5.0 or p5 > 95.0:
        print(f"[match] broken frame {path}: P5={p5:.2f} P95={p95:.2f}", file=sys.stderr)
        return False
    return True


def prepare_range(directory, start, end, mod, rem):
    need = []
    for f in range(start, end + 1):
        if mod > 1 and (f % mod) != rem:
            continue
        p = os.path.join(directory, f"{f:04d}.png")
        if os.path.exists(p):
            if frame_is_good(p):
                continue
            print(f"[match] remove broken existing {p}", file=sys.stderr)
            try:
                os.remove(p)
            except Exception as exc:
                print(f"[match] could not remove {p}: {exc}", file=sys.stderr)
        need.append(f)
    return need


def validate_range(directory, start, end, mod, rem):
    bad = []
    total = 0
    for f in range(start, end + 1):
        if mod > 1 and (f % mod) != rem:
            continue
        total += 1
        p = os.path.join(directory, f"{f:04d}.png")
        if not frame_is_good(p):
            bad.append((f, p))
    if bad:
        for f, p in bad:
            print(f"[match] ERROR frame {f} missing/broken: {p}", file=sys.stderr)
        return False, total, bad
    return True, total, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Micro colour-match + frame check")
    ap.add_argument("--compare3", nargs=6, metavar=("MA", "MB", "MC", "FA", "FB", "FC"))
    ap.add_argument("--adjust3", nargs=11,
                    metavar=("MA", "MB", "MC", "FA", "FB", "FC", "EV", "GR", "GG", "GB", "UNUSED"),
                    help="compare + print new ev gr gg gb (last arg ignored/rounds)")
    ap.add_argument("--write-json", nargs=8,
                    metavar=("PATH", "EV", "GR", "GG", "GB", "FS", "FE", "ROUNDS"))
    ap.add_argument("--prepare-range", nargs=5, metavar=("DIR", "START", "END", "MOD", "REM"))
    ap.add_argument("--validate-range", nargs=5, metavar=("DIR", "START", "END", "MOD", "REM"))
    ap.add_argument("--frames-json", nargs=2, metavar=("PATH", "A,B,C"))
    args = ap.parse_args(argv)

    if args.compare3:
        ma, mb, mc, fa, fb, fc = args.compare3
        all_ok = True
        for tag, m, f in (("A", ma, fa), ("B", mb, fb), ("C", mc, fc)):
            if not (os.path.exists(m) and os.path.exists(f)):
                print(f"[match {tag}] ERROR missing micro or floor picture")
                print(f"[match {tag}] micro={m} floor={f}")
                all_ok = False
                continue
            ms, fs, _dy, _drgb = compare_pair(m, f, tag)
            ok = pair_ok(ms, fs)
            print(f"[match {tag}] result={'PASS' if ok else 'ADJUST'} "
                  f"(limit |dP50|<=2, |dRGB|<=3)")
            all_ok = all_ok and ok
        return 0 if all_ok else 1

    if args.adjust3:
        ma, mb, mc, fa, fb, fc, ev, gr, gg, gb, _r = args.adjust3
        pairs = []
        for m, f in ((ma, fa), (mb, fb), (mc, fc)):
            if os.path.exists(m) and os.path.exists(f):
                pairs.append((stats_image(m), stats_image(f)))
        new_ev, new_gain, cev, cgain = next_adjust(
            float(ev), [float(gr), float(gg), float(gb)], pairs)
        print(f"{new_ev:.6f} {new_gain[0]:.6f} {new_gain[1]:.6f} {new_gain[2]:.6f}")
        print(f"[match] adjust exposure={new_ev:+.4f} gain="
              f"({new_gain[0]:.3f},{new_gain[1]:.3f},{new_gain[2]:.3f}) "
              f"clamped_ev={cev} clamped_gain={cgain}", file=sys.stderr)
        return 0

    if args.write_json:
        path, ev, gr, gg, gb, fs, fe, rounds = args.write_json
        frames = {"A": 0, "B": 0, "C": 0}
        conv = False
        note = ""
        if os.path.exists(path):
            try:
                with open(path) as fh:
                    old = json.load(fh)
                frames = old.get("calibration_frames", frames)
                conv = bool(old.get("converged", False))
                note = old.get("note", "")
            except Exception:
                pass
        write_match_json(path, float(ev), [float(gr), float(gg), float(gb)],
                         int(fs), int(fe), frames, int(float(rounds)), conv, note)
        return 0

    if args.prepare_range:
        directory, start, end, mod, rem = args.prepare_range
        need = prepare_range(directory, int(start), int(end), int(mod), int(rem))
        print(",".join(str(f) for f in need))
        return 0

    if args.validate_range:
        directory, start, end, mod, rem = args.validate_range
        ok, total, bad = validate_range(directory, int(start), int(end),
                                        int(mod), int(rem))
        print(f"[match] validated {total} frames, bad={len(bad)}")
        return 0 if ok else 1

    if args.frames_json:
        path, txt = args.frames_json
        d = {}
        if os.path.exists(path):
            try:
                with open(path) as fh:
                    d = json.load(fh)
            except Exception:
                d = {}
        vals = txt.split(",")
        d["calibration_frames"] = {"A": int(vals[0]), "B": int(vals[1]),
                                   "C": int(vals[2])}
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(d, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
