"""Dive exposure curve + targets + ramp validation + PNG measurement (job 13).

Pure Python/numpy (no bpy).  Version-4 work/dive_light.json stores only the
per-frame exposure table (frames 140..330); sky fill is one constant cool blue
ramp (0 <=143 -> full at 172), sun B factor is fixed 1.0 (A/B crossfade), and
only exposure is fitted per frame.
"""
from __future__ import annotations

import copy
import json
import math
import os
import struct
import zlib

import numpy as np

import canopy_mist as cm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JSON_PATH = os.path.join(ROOT, "work", "dive_light.json")
CURVE_VERSION = 6

FINAL_FRAMES = [165, 172, 186, 195, 205, 213, 222, 231, 240, 245,
                250, 258, 264, 268, 274]
CAL_FRAMES = [186, 205, 222, 240, 245, 250, 258, 268]
DIVE_KEYS = [143, 172, 186, 205, 222, 240, 245, 250, 258, 268, 278]
MOTION_FRAMES = [228, 229, 230, 231, 232, 233]
JOB17_FRAMES = [150, 158, 165, 172, 179, 186, 195, 205, 213, 222, 231,
                240, 245, 250, 258, 264, 268, 274]
JOB17_MOTION_FRAMES = [214, 215, 216, 217, 218, 219, 236, 237, 238, 239, 240, 241]
JUMP_FRAMES = [150, 200, 201, 250]
TABLE_START = 140
TABLE_END = 330
TABLE_FRAMES = list(range(TABLE_START, TABLE_END + 1))

# Lighting: constant cool blue sky fill ramped 143->172, fixed sun A/B
# crossfade smoothstep 143->250 with sun B factor 1.0 (exposure only fitted).
SUN_BASE = 30.0
SKYFILL_ENERGY = 5.0
SKYFILL_FIX_ENERGY = 12.0          # old unified fill (f14)
SKYFILL_FIX_SCALE = 0.6            # new unified fill = 0.6 x old unified fill
SUN_FILL_RATIO_SCALE_INIT = 3.0    # 3x sun/fill vs f14 (fill 0.6 -> sun1.8x)
SUN_FILL_RATIO_SCALE_MIN = 1.5
SUN_FILL_RATIO_SCALE_MAX = 10.0
SKY_COLOR = (0.55, 0.70, 1.0)
SKY_ANGLE_DEG = 120.0
EXP_MIN, EXP_MAX = -0.75, 1.8
CALIB_RES = (320, 180)
CALIB_SAMPLES = 24
JUMP_RES = (480, 270)

# Targets (P50, P95, mean R:G:B, left/right third R/B)
TARGET_MEDIAN = {186: 20.5, 205: 20.5, 222: 20.5, 240: 20.5,
                 245: 23.0, 250: 26.0, 258: 30.0, 268: 36.0}
TARGET_MEDIAN_RANGE = {186: (19.0, 22.0), 205: (19.0, 22.0),
                        222: (19.0, 22.0), 240: (19.0, 22.0),
                        245: (20.0, 26.0), 250: (23.0, 29.0),
                        258: (27.0, 33.0), 268: (33.0, 39.0)}
P95_TARGET_FRAMES = [186, 205, 222, 240]
TARGET_P95 = {f: 39.0 for f in P95_TARGET_FRAMES}
TARGET_P95_RANGE = (34.0, 44.0)
TARGET_P5_RANGE = (8.0, 14.0)
TARGET_RGB_RATIO = (1.0, 1.03, 0.90)
LEFT_RB_RANGE = (1.1, 1.5)
RIGHT_RB_RANGE = (0.75, 1.0)


def smoothstep(t):
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def sunb_weight(frame):
    return smoothstep((float(frame) - 143.0) / (250.0 - 143.0))


def fog_dive_f(frame):
    return cm.skyfill_ramp(frame)


def base_exposure_from_distance(d):
    tt = max(0.0, min(1.0, math.log(900.0 / max(float(d), 45.0)) / math.log(900.0 / 45.0)))
    return -0.25 - 0.15 * tt


def pchip_eval(keys, frame):
    items = sorted((int(k), float(v)) for k, v in keys.items())
    xs = [k for k, _ in items]
    ys = [v for _, v in items]
    x = float(frame)
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return float(ys[0] + d[0] * (x - xs[0]))
    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def end_slope(h0, h1, d0, d1):
        s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0.0:
            return 0.0
        if d0 * d1 <= 0.0 and abs(s) > 3.0 * abs(d0):
            return 3.0 * d0
        return s
    m[0] = end_slope(h[0], h[1], d[0], d[1])
    m[-1] = end_slope(h[-1], h[-2], d[-1], d[-2])
    i = 0
    for j in range(n - 1):
        if x <= xs[j + 1]:
            i = j
            break
    t = (x - xs[i]) / h[i]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    return float(h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1])


def _limit_array(arr, lock_last_frame=143, lo=EXP_MIN, hi=EXP_MAX,
                 max_frac=0.032, end_frame=292):
    a = np.array(arr, dtype=np.float64)
    lock_idx = max(0, int(lock_last_frame - TABLE_START))
    nwin = int(end_frame - TABLE_START) + 1
    for _ in range(4000):
        win = a[:nwin]
        rng = float(win.max() - win.min())
        if rng < 1e-9:
            break
        lim = max_frac * rng
        changed = False
        for i in range(lock_idx + 1, len(a)):
            d = a[i] - a[i - 1]
            if abs(d) > lim:
                a[i] = a[i - 1] + math.copysign(lim, d)
                changed = True
        for i in range(len(a) - 2, lock_idx, -1):
            d = a[i] - a[i + 1]
            if abs(d) > lim:
                a[i] = a[i + 1] + math.copysign(lim, d)
                changed = True
        if lock_idx + 1 < len(a):
            a[lock_idx + 1:] = np.clip(a[lock_idx + 1:], lo, hi)
        if not changed:
            break
    return [float(v) for v in a]


def _limit_adjustable(a, lo=EXP_MIN, hi=EXP_MAX, max_frac=0.032):
    """Slope-limit only frames 144..277; frames <=143 and >=278 frozen."""
    a = np.array(a, dtype=np.float64)
    i0 = 144 - TABLE_START
    i1 = 277 - TABLE_START
    for _ in range(4000):
        win = a[143 - TABLE_START:278 - TABLE_START + 1]
        rng = float(win.max() - win.min())
        if rng < 1e-9:
            break
        lim = max_frac * rng
        changed = False
        for i in range(i0, i1 + 1):
            d = a[i] - a[i - 1]
            if abs(d) > lim:
                a[i] = a[i - 1] + math.copysign(lim, d); changed = True
        for i in range(i1, i0 - 1, -1):
            d = a[i] - a[i + 1]
            if abs(d) > lim:
                a[i] = a[i + 1] + math.copysign(lim, d); changed = True
        a[i0:i1 + 1] = np.clip(a[i0:i1 + 1], lo, hi)
        if not changed:
            break
    return [float(v) for v in a]


def _base_table(base_curve):
    if base_curve and base_curve.get("exposure_add") and len(base_curve["exposure_add"]) == len(TABLE_FRAMES):
        return [float(v) for v in base_curve["exposure_add"]]
    return [0.0] * len(TABLE_FRAMES)


def build_curve(exposure_keys, base_curve=None, ratio_scale=SUN_FILL_RATIO_SCALE_INIT):
    """v6 exposure table: frames <=143 and >=278 frozen from base (v5);
    frames 144..277 fitted/interpolated from keys (<=268 fitted, 269..277
    transition hidden by closed canopy mist)."""
    base = _base_table(base_curve)
    keys = {int(k): float(v) for k, v in exposure_keys.items()}
    keys[143] = base[143 - TABLE_START]
    keys[278] = base[278 - TABLE_START]
    tbl = list(base)
    for f in range(144, 278):
        tbl[f - TABLE_START] = min(EXP_MAX, max(EXP_MIN, pchip_eval(keys, f)))
    tbl = _limit_adjustable(tbl)
    return {
        "version": CURVE_VERSION,
        "frames": list(TABLE_FRAMES),
        "exposure_add": tbl,
        "sun_fill_scale": float(ratio_scale),
        "keys": {"exposure_add": {str(k): float(v) for k, v in sorted(keys.items())}},
        "calibration": {},
    }


def default_curve(base_curve=None):
    base = _base_table(base_curve)
    keys = {143: base[143 - TABLE_START], 278: base[278 - TABLE_START]}
    for f in CAL_FRAMES:
        keys[f] = base[f - TABLE_START]
    return build_curve(keys, base_curve=base_curve,
                       ratio_scale=SUN_FILL_RATIO_SCALE_INIT)


def legacy_v5_base(path=JSON_PATH):
    """Read old v5 exposure table so frozen <=143 and >=278 exposure is kept."""
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if int(data.get("version", 0)) == 5 and len(data.get("exposure_add", [])) == len(TABLE_FRAMES):
            return {"version": CURVE_VERSION, "frames": list(TABLE_FRAMES),
                    "exposure_add": [float(v) for v in data["exposure_add"]],
                    "sun_fill_scale": SUN_FILL_RATIO_SCALE_INIT,
                    "keys": data.get("keys", {}), "calibration": {}}
    except Exception:
        pass
    return None


def exposure_add_at(curve, frame):
    if frame <= 143:
        return 0.0
    tbl = curve.get("exposure_add") if curve else None
    if not tbl:
        return 0.0
    f = int(round(float(frame)))
    if f <= TABLE_START:
        return 0.0
    if f >= TABLE_END:
        v = float(tbl[-1])
    else:
        v = float(tbl[f - TABLE_START])
    return min(EXP_MAX, max(EXP_MIN, v))


def skyfill_at(curve, frame):
    return SKYFILL_ENERGY * cm.skyfill_ramp(frame)


def sunb_factor_at(curve, frame):
    return 1.0


def curve_version(path=JSON_PATH):
    try:
        with open(path, "r") as f:
            return int(json.load(f).get("version", 0))
    except Exception:
        return 0


def load_curve(path=JSON_PATH):
    with open(path, "r") as f:
        data = json.load(f)
    ver = int(data.get("version", 0))
    if ver != CURVE_VERSION:
        raise ValueError(f"dive_light.json version {ver} != required {CURVE_VERSION}")
    if "exposure_add" not in data or len(data["exposure_add"]) != len(TABLE_FRAMES):
        raise ValueError("dive_light.json invalid exposure table")
    return data


def save_curve(curve, path=JSON_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(curve, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def frame_energies(frame, curve=None):
    """Per-frame lamp energies.  Unified fill = 0.6*old unified fill; unified
    sun = fill * (30/12) * ratio_scale (ratio_scale 3 => 3x relative to f14,
    sun 54 / fill 7.2).  Old lamps return outside fix window."""
    fix = cm.fix_weight(frame)
    w = sunb_weight(frame)
    ratio = float(curve.get("sun_fill_scale", SUN_FILL_RATIO_SCALE_INIT)) if curve else SUN_FILL_RATIO_SCALE_INIT
    sky_u = SKYFILL_FIX_ENERGY * SKYFILL_FIX_SCALE * fix
    sun_u = sky_u * (SUN_BASE / SKYFILL_FIX_ENERGY) * ratio
    return {
        "A": SUN_BASE * (1.0 - w) * (1.0 - fix),
        "B": SUN_BASE * w * (1.0 - fix),
        "far": SUN_BASE * (1.0 - fix),
        "sky_old": skyfill_at(None, frame) * (1.0 - fix),
        "sun_unified": sun_u,
        "sky_unified": sky_u,
        "shaft_sun": SUN_BASE * fix,
        "fix": fix,
    }


def validate_ramp(curve, verbose=True, start=143, end=292):
    """Print veil/haze/exposure/lights/fix for frames start..end.  Adjacent
    changes must be <=4% of range unless hidden by high canopy mist veil
    (visibility-weighted step: factor 1 - 0.9*min(veil))."""
    import path as camera_path
    rows = []
    for f in range(start, end + 1):
        en = frame_energies(f, curve)
        st = camera_path.state(f)
        exp = base_exposure_from_distance(st.distance) + exposure_add_at(curve, f)
        veil = cm.veil(f)
        look = cm.look_mix(f)
        hz = cm.haze_opacity(f, 200.0)
        hw = cm.haze_weight(f)
        rows.append((f, en["A"], en["B"], en["far"], en["sky_old"],
                     en["sun_unified"], en["sky_unified"], en["fix"],
                     exp, veil, look, hz, hw, en["shaft_sun"]))
    if verbose:
        for r in rows:
            print(f"RAMP {r[0]}: A={r[1]:.3f} B={r[2]:.3f} far={r[3]:.3f} "
                  f"skyOld={r[4]:.3f} sunU={r[5]:.3f} skyU={r[6]:.3f} "
                  f"fix={r[7]:.3f} exposure={r[8]:+.4f} veil={r[9]:.4f} "
                  f"look={r[10]:.4f} haze200={r[11]:.4f} hazeW={r[12]:.3f} "
                  f"shaft={r[13]:.3f}", flush=True)
    names = ["A", "B", "far", "sky_old", "sun_unified", "sky_unified",
             "fix", "exposure", "veil", "look", "haze200", "hazeW",
             "shaft_sun"]
    worst = {}
    for col, name in enumerate(names, start=1):
        arr = [r[col] for r in rows]
        rng = max(arr) - min(arr)
        md_masked = 0.0
        for i in range(len(arr) - 1):
            vis = 1.0 - 0.9 * min(rows[i][9], rows[i + 1][9])
            md_masked = max(md_masked, abs(arr[i + 1] - arr[i]) * vis)
        frac = (md_masked / rng) if rng > 1e-9 else 0.0
        worst[name] = frac
        if frac > 0.04 + 1e-9:
            raise RuntimeError(
                f"RAMP CHECK FAILED: {name} max visible adjacent change "
                f"{md_masked:.4f} is {frac * 100.0:.2f}% of range {rng:.4f} (>4%)")
    summary = ", ".join(f"{k} {worst[k] * 100.0:.2f}%" for k in names)
    print(f"RAMP CHECK OK (visibility-weighted by veil): max adjacent change "
          f"as % of range over {start}..{end}: {summary}", flush=True)
    return worst


# ---- pure exposure calibration core (Blender-free, fake-testable) ----
def calibrate_exposure(measure_fn, save_path=None, print_fn=print,
                        max_updates=4, base_curve=None, cal_frames=None,
                        target_median=None, p95_frames=None, p95_target=48.5,
                        p95_range=None, median_range=None, p5_range=None):
    """Fit exposure per key frame and one global sun/fill ratio_scale
    (clamped 1.5..6.0x f14 ratio; initial 3.0). Best JSON every round."""
    if save_path is None:
        save_path = JSON_PATH
    cframes = list(cal_frames) if cal_frames else list(CAL_FRAMES)
    if isinstance(target_median, dict):
        tmed = {f: float(target_median[f]) for f in cframes}
    elif target_median is not None:
        tmed = {f: float(target_median) for f in cframes}
    else:
        tmed = {f: TARGET_MEDIAN[f] for f in cframes}
    p95f = list(p95_frames) if p95_frames else [f for f in cframes if f in TARGET_P95]
    tp95 = {f: (float(p95_target[f]) if isinstance(p95_target, dict) else float(p95_target)) for f in p95f}
    p95r = tuple(p95_range) if p95_range is not None else TARGET_P95_RANGE
    mrange = tuple(median_range) if median_range is not None else None
    p5r = tuple(p5_range) if p5_range is not None else None
    base_tbl = _base_table(base_curve)
    exp_val = {f: base_tbl[f - TABLE_START] for f in cframes}
    ratio = float((base_curve or {}).get("sun_fill_scale", SUN_FILL_RATIO_SCALE_INIT))
    ratio = min(SUN_FILL_RATIO_SCALE_MAX, max(SUN_FILL_RATIO_SCALE_MIN, ratio))
    hist = {f: [] for f in cframes}
    hist_ratio = []
    ratio_locked = (ratio <= SUN_FILL_RATIO_SCALE_MIN * 1.001
                    or ratio >= SUN_FILL_RATIO_SCALE_MAX * 0.999)
    best = {"score": 1e18, "curve": None, "stats": None, "round": None}

    def clamp_exp(f, v, tag):
        if v < EXP_MIN:
            print_fn(f"CALIB WARNING {tag}: exposure frame {f} proposed {v:+.3f} "
                     f"clamped to {EXP_MIN:+.3f}; continuing")
            return EXP_MIN
        if v > EXP_MAX:
            print_fn(f"CALIB WARNING {tag}: exposure frame {f} proposed {v:+.3f} "
                     f"clamped to {EXP_MAX:+.3f}; continuing")
            return EXP_MAX
        return v

    def clamp_ratio(v, tag):
        if v < SUN_FILL_RATIO_SCALE_MIN:
            print_fn(f"CALIB WARNING {tag}: sun/fill ratio scale proposed {v:.3f} "
                     f"clamped to {SUN_FILL_RATIO_SCALE_MIN:.2f}; continuing")
            return SUN_FILL_RATIO_SCALE_MIN
        if v > SUN_FILL_RATIO_SCALE_MAX:
            print_fn(f"CALIB WARNING {tag}: sun/fill ratio scale proposed {v:.3f} "
                     f"clamped to {SUN_FILL_RATIO_SCALE_MAX:.2f}; continuing")
            return SUN_FILL_RATIO_SCALE_MAX
        return v

    def print_keys(tag, curve):
        vals = {f: round(exposure_add_at(curve, f), 4) for f in cframes}
        print_fn(f"EXPOSURE KEYS {tag}: {vals} ratio_scale="
                 f"{curve.get('sun_fill_scale', 1.0):.3f} "
                 f"(sunU={frame_energies(200, curve)['sun_unified']:.2f} "
                 f"skyU={frame_energies(200, curve)['sky_unified']:.2f})")

    def score(sts):
        med = sum(abs(sts[f]["p50"] - tmed[f]) for f in cframes)
        p95 = sum(abs(sts[f]["p95"] - tp95[f]) for f in p95f)
        return med + 0.5 * p95

    def stop_ok(sts):
        if mrange is not None:
            if not all(mrange[0] <= sts[f]["p50"] <= mrange[1] for f in cframes):
                return False
        elif not all(abs(sts[f]["p50"] - tmed[f]) <= 3.0 for f in cframes):
            return False
        if not all(p95r[0] <= sts[f]["p95"] <= p95r[1] for f in p95f):
            return False
        if p5r is not None and not all(p5r[0] <= sts[f]["p5"] <= p5r[1] for f in p95f):
            return False
        return True

    def record_round(tag, curve, sts, updates_n):
        nonlocal best
        sc = score(sts)
        if sc < best["score"]:
            best = {"score": sc, "curve": copy.deepcopy(curve),
                    "stats": copy.deepcopy(sts), "round": tag}
        out = copy.deepcopy(best["curve"])
        out["calibration"] = {
            "version": CURVE_VERSION,
            "best_round": best["round"], "current_round": tag,
            "best_score": best["score"], "current_score": sc,
            "updates": updates_n, "calib_frames": list(cframes),
            "p95_frames": list(p95f),
            "sun_fill_scale": out.get("sun_fill_scale", ratio),
            "targets_median": {str(k): v for k, v in tmed.items()},
            "targets_p95": {str(k): v for k, v in tp95.items()},
            "best_measured": {str(f): best["stats"][f] for f in cframes},
            "current_measured": {str(f): sts[f] for f in cframes},
        }
        save_curve(out, path=save_path)
        meds = [f"{sts[f]['p50']:.1f}" for f in cframes]
        p95s = [f"{sts[f]['p95']:.1f}" for f in p95f]
        print_fn(f"CALIB ROUND {tag}: score {sc:.2f} (best {best['round']} "
                 f"{best['score']:.2f}) ratio_scale={curve.get('sun_fill_scale', ratio):.3f} "
                 f"| med {meds} | P95 {p95s}")
        print_keys(tag, curve)
        return out

    curve = build_curve(exp_val, base_curve=base_curve, ratio_scale=ratio)
    stats = {f: measure_fn(f, curve, "r0") for f in cframes}
    record_round("r0", curve, stats, 0)
    updates = 0
    reason = "max_rounds"
    while updates < max_updates:
        if stop_ok(stats):
            reason = "targets_reached"
            break
        # exposure per key frame from median
        for f in cframes:
            med = max(stats[f]["p50"], 0.05)
            x = exposure_add_at(curve, f)
            y = math.log(med)
            hist[f].append((x, y))
            if len(hist[f]) >= 2 and abs(hist[f][-1][0] - hist[f][-2][0]) > 1e-5:
                slope = ((hist[f][-1][1] - hist[f][-2][1]) /
                         (hist[f][-1][0] - hist[f][-2][0]))
                if slope < 0.15:
                    slope = 0.15
                step = (math.log(tmed[f]) - y) / slope
            else:
                step = (math.log(tmed[f]) - y) / 0.8
            step = max(-0.30, min(0.30, step))
            exp_val[f] = clamp_exp(f, x + step, f"update{updates + 1}")
        # global sun/fill ratio from P95 on sun-tip target frames
        if not ratio_locked:
            avg_p95 = math.exp(sum(math.log(max(stats[f]["p95"], 0.5))
                                   for f in p95f) / len(p95f))
            target95 = math.exp(sum(math.log(tp95[f]) for f in p95f) / len(p95f))
            xr = math.log(max(ratio, 1e-4))
            yr = math.log(avg_p95)
            hist_ratio.append((xr, yr))
            if len(hist_ratio) >= 2 and abs(hist_ratio[-1][0] - hist_ratio[-2][0]) > 1e-5:
                slope_r = ((hist_ratio[-1][1] - hist_ratio[-2][1]) /
                           (hist_ratio[-1][0] - hist_ratio[-2][0]))
                if slope_r < 0.12:
                    slope_r = 0.12
                step_r = (math.log(target95) - yr) / slope_r
            else:
                step_r = (math.log(target95) - yr) / 0.6
            step_r = max(-0.6, min(0.6, step_r))
            ratio = clamp_ratio(math.exp(xr + step_r), f"update{updates + 1}")
            if (ratio <= SUN_FILL_RATIO_SCALE_MIN * 1.001
                    or ratio >= SUN_FILL_RATIO_SCALE_MAX * 0.999):
                ratio_locked = True
                print_fn(f"CALIB NOTE: ratio_scale hit clamp {ratio:.3f}; "
                         f"not pushing further (exposure may still update)")
        curve = build_curve(exp_val, base_curve=base_curve, ratio_scale=ratio)
        updates += 1
        tag = f"r{updates}"
        stats = {f: measure_fn(f, curve, tag) for f in cframes}
        record_round(tag, curve, stats, updates)
        if stop_ok(stats):
            reason = "targets_reached"
            break
    if stop_ok(stats):
        reason = "targets_reached"
    if reason != "targets_reached":
        print_fn(f"CALIB NOTE: ending with best round {best['round']} "
                 f"(reason {reason}); final pictures use best values.")
    best_curve = best["curve"]
    best_curve["calibration"].update({
        "stop_reason": reason, "updates": updates,
        "best_round": best["round"], "best_score": best["score"],
        "sun_fill_scale": best_curve.get("sun_fill_scale", ratio),
    })
    save_curve(best_curve, path=save_path)
    print_fn(f"CALIB BEST {best['round']} (score {best['score']:.2f}) ratio_scale="
             f"{best_curve.get('sun_fill_scale', ratio):.3f}")
    print_keys("best", best_curve)
    return best_curve, best["stats"], {"reason": reason, "updates": updates,
                                       "best_round": best["round"],
                                       "score": best["score"]}


VARIANT_ELEVATIONS = {"e10": 10.0, "e16": 16.0, "e24": 24.0}


def variant_name_from_env():
    v = os.environ.get("DIVE_VARIANT", "").strip().lower()
    return v if v in VARIANT_ELEVATIONS else None


def variant_json_path(name):
    return os.path.join(ROOT, "work", f"dive_light_{name}.json")


def sun_dir_for_elevation(elev_deg, az_deg=-37.0):
    el = math.radians(float(elev_deg)); az = math.radians(float(az_deg))
    return (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))


JOB18_KEYS = [150, 158, 165, 172, 179, 186, 195, 205, 213, 222, 231,
              240, 245, 250, 258, 264, 268, 274, 280]
JOB18_TARGETS = {150: 30, 158: 29, 165: 28, 172: 26, 179: 24, 186: 22,
                 195: 21, 205: 20.5, 213: 20, 222: 19.5, 231: 19.5,
                 240: 20.5, 245: 23, 250: 26, 258: 30, 264: 34,
                 268: 36, 274: 36.5, 280: 33}
JOB18_FRAMES = [144, 150, 158, 165, 172, 186, 205, 222, 231, 240,
                250, 258, 264, 268, 274, 280]
MIST_KEYS = [258, 264, 268, 274, 280]
MIST_GAIN_MIN, MIST_GAIN_MAX = 0.05, 5.0


def _gain_table(curve):
    tbl = curve.get("mist_gain") if curve else None
    if tbl and len(tbl) == len(TABLE_FRAMES):
        return [float(v) for v in tbl]
    return [1.0] * len(TABLE_FRAMES)


def mist_gain_at(curve, frame):
    tbl = curve.get("mist_gain") if curve else None
    if not tbl:
        return 1.0
    f = int(round(float(frame)))
    if f <= TABLE_START:
        return float(tbl[0])
    if f >= TABLE_END:
        return float(tbl[-1])
    return float(tbl[f - TABLE_START])


def build_job18_curve(exp_keys, gain_keys, base_curve):
    """PCHIP through every key (monotone, no overshoot); frozen <=143 and
    >=283 from base; ratio unchanged; adds mist_gain table."""
    base_exp = _base_table(base_curve)
    base_gain = _gain_table(base_curve)
    ek = {int(k): float(v) for k, v in exp_keys.items()}
    ek[143] = base_exp[143 - TABLE_START]
    ek[283] = base_exp[283 - TABLE_START]
    gk = {int(k): float(v) for k, v in gain_keys.items()}
    gk[143] = base_gain[143 - TABLE_START]
    gk[283] = base_gain[283 - TABLE_START]
    exp_tbl = list(base_exp)
    gain_tbl = list(base_gain)
    for f in range(144, 283):
        exp_tbl[f - TABLE_START] = min(EXP_MAX, max(EXP_MIN, pchip_eval(ek, f)))
        gain_tbl[f - TABLE_START] = min(MIST_GAIN_MAX, max(MIST_GAIN_MIN,
                                                           pchip_eval(gk, f)))
    return {
        "version": CURVE_VERSION,
        "frames": list(TABLE_FRAMES),
        "exposure_add": exp_tbl,
        "mist_gain": gain_tbl,
        "sun_fill_scale": float((base_curve or {}).get("sun_fill_scale",
                                                        SUN_FILL_RATIO_SCALE_INIT)),
        "keys": {"exposure_add": {str(k): float(v) for k, v in sorted(ek.items())},
                 "mist_gain": {str(k): float(v) for k, v in sorted(gk.items())}},
        "calibration": {},
    }


def calibrate_job18(measure_fn, base_curve, save_path=None, print_fn=print,
                    max_updates=8):
    """Exposure keys 150..280 from targets (secant in exposure stops, first
    step log2(T/med)*1.3, max 0.8 stop, skip within 0.8, stop all within 1.2).
    For mist-dominated keys 258..280, if measured exposure slope is weak, fit
    mist_gain instead (display-space mist brightness)."""
    if save_path is None:
        save_path = JSON_PATH
    base_exp = _base_table(base_curve)
    base_gain = _gain_table(base_curve)
    exp_val = {f: base_exp[f - TABLE_START] for f in JOB18_KEYS}
    gain_val = {f: base_gain[f - TABLE_START] for f in MIST_KEYS}
    hist_exp = {f: [] for f in JOB18_KEYS}
    hist_gain = {f: [] for f in MIST_KEYS}
    mode = {f: "exp" for f in JOB18_KEYS}
    best = {"score": 1e18, "curve": None, "stats": None, "round": None}

    def make_curve():
        gk = {f: 1.0 for f in JOB18_KEYS}
        for f in MIST_KEYS:
            gk[f] = gain_val[f]
        # keep base gain at other keys if base had non-1 values
        for f in JOB18_KEYS:
            if f not in MIST_KEYS:
                gk[f] = base_gain[f - TABLE_START]
        return build_job18_curve(exp_val, gk, base_curve)

    def clamp_exp(f, v, tag):
        if v < EXP_MIN:
            print_fn(f"CALIB WARNING {tag}: exposure {f} clamped to {EXP_MIN:+.3f}")
            return EXP_MIN
        if v > EXP_MAX:
            print_fn(f"CALIB WARNING {tag}: exposure {f} clamped to {EXP_MAX:+.3f}")
            return EXP_MAX
        return v

    def clamp_gain(f, v, tag):
        if v < MIST_GAIN_MIN:
            print_fn(f"CALIB WARNING {tag}: mist_gain {f} clamped to {MIST_GAIN_MIN:.2f}")
            return MIST_GAIN_MIN
        if v > MIST_GAIN_MAX:
            print_fn(f"CALIB WARNING {tag}: mist_gain {f} clamped to {MIST_GAIN_MAX:.2f}")
            return MIST_GAIN_MAX
        return v

    def print_keys(tag, curve):
        ek = {f: round(exposure_add_at(curve, f), 4) for f in JOB18_KEYS}
        gk = {f: round(mist_gain_at(curve, f), 4) for f in MIST_KEYS}
        print_fn(f"JOB18 KEYS {tag}: exp={ek} mist_gain={gk}")

    def record_round(tag, curve, sts, updates_n):
        nonlocal best
        errs = [abs(sts[f]["p50"] - JOB18_TARGETS[f]) for f in JOB18_KEYS]
        sc = sum(errs)
        if sc < best["score"]:
            best = {"score": sc, "curve": copy.deepcopy(curve),
                    "stats": copy.deepcopy(sts), "round": tag}
        out = copy.deepcopy(best["curve"])
        out["calibration"] = {
            "version": CURVE_VERSION, "best_round": best["round"],
            "current_round": tag, "best_score": best["score"],
            "current_score": sc, "updates": updates_n,
            "keys": list(JOB18_KEYS), "targets": {str(k): v for k, v in JOB18_TARGETS.items()},
            "best_measured": {str(f): best["stats"][f] for f in JOB18_KEYS},
            "current_measured": {str(f): sts[f] for f in JOB18_KEYS},
        }
        save_curve(out, path=save_path)
        meds = {f: round(sts[f]["p50"], 1) for f in JOB18_KEYS}
        print_fn(f"JOB18 ROUND {tag}: best {best['round']} sumerr={sc:.2f} "
                 f"median={meds}")
        print_keys(tag, curve)
        return out

    curve = make_curve()
    stats = {f: measure_fn(f, curve, "r0") for f in JOB18_KEYS}
    record_round("r0", curve, stats, 0)
    updates = 0
    reason = "max_rounds"
    while updates < max_updates:
        errs = {f: stats[f]["p50"] - JOB18_TARGETS[f] for f in JOB18_KEYS}
        if all(abs(v) <= 1.2 for v in errs.values()):
            reason = "targets_reached"
            break
        for f in JOB18_KEYS:
            m = max(stats[f]["p50"], 0.05)
            T = JOB18_TARGETS[f]
            if abs(m - T) <= 0.8:
                continue
            lr = math.log2(T / m)
            if mode[f] == "exp":
                e = exposure_add_at(curve, f)
                hist_exp[f].append((e, math.log2(m)))
                if len(hist_exp[f]) >= 2 and abs(hist_exp[f][-1][0] - hist_exp[f][-2][0]) > 1e-5:
                    slope = ((hist_exp[f][-1][1] - hist_exp[f][-2][1]) /
                             (hist_exp[f][-1][0] - hist_exp[f][-2][0]))
                else:
                    slope = None
                if f in MIST_KEYS and slope is not None and abs(slope) < 0.25:
                    mode[f] = "mist"
                    print_fn(f"JOB18: frame {f} exposure slope {slope:.3f} too "
                             f"weak (mist-dominated) -> switch to mist_gain")
                elif slope is None:
                    step = max(-0.8, min(0.8, lr * 1.3))
                    exp_val[f] = clamp_exp(f, e + step, f"u{updates+1}")
                else:
                    if abs(slope) < 0.08:
                        slope = 0.08 if slope >= 0 else -0.08
                    step = max(-0.8, min(0.8, lr / slope))
                    exp_val[f] = clamp_exp(f, e + step, f"u{updates+1}")
            if mode[f] == "mist":
                if abs(m - T) <= 0.8:
                    continue
                g = gain_val[f]
                # first mist step or secant in log2 gain vs log2 median
                hist_gain[f].append((math.log2(max(g, 1e-4)), math.log2(m)))
                if len(hist_gain[f]) >= 2 and abs(hist_gain[f][-1][0] - hist_gain[f][-2][0]) > 1e-5:
                    sl = ((hist_gain[f][-1][1] - hist_gain[f][-2][1]) /
                          (hist_gain[f][-1][0] - hist_gain[f][-2][0]))
                    if abs(sl) < 0.15:
                        sl = 0.15 if sl >= 0 else -0.15
                    gstep = max(-1.5, min(1.5, lr / sl))
                else:
                    gstep = max(-1.5, min(1.5, lr * 1.3))
                gain_val[f] = clamp_gain(f, g * (2.0 ** gstep), f"u{updates+1}")
        curve = make_curve()
        updates += 1
        tag = f"r{updates}"
        stats = {f: measure_fn(f, curve, tag) for f in JOB18_KEYS}
        record_round(tag, curve, stats, updates)
        if all(abs(stats[f]["p50"] - JOB18_TARGETS[f]) <= 1.2 for f in JOB18_KEYS):
            reason = "targets_reached"
            break
    if all(abs(stats[f]["p50"] - JOB18_TARGETS[f]) <= 1.2 for f in JOB18_KEYS):
        reason = "targets_reached"
    if reason != "targets_reached":
        print_fn(f"JOB18 NOTE: best round {best['round']} reason {reason}")
    best_curve = best["curve"]
    best_curve["calibration"].update({"stop_reason": reason, "updates": updates,
                                      "best_round": best["round"],
                                      "best_score": best["score"]})
    save_curve(best_curve, path=save_path)
    print_fn(f"JOB18 BEST {best['round']} score={best['score']:.2f}")
    print_keys("best", best_curve)
    return best_curve, best["stats"], {"reason": reason, "updates": updates,
                                       "best_round": best["round"],
                                       "score": best["score"]}


JOB19_FROZEN_EXP = [150, 158, 165, 172, 179, 186, 195, 205, 213]
JOB19_EXP_CAL = [222, 231, 240, 245]
JOB19_MIST_CAL = [250, 258, 264, 268, 274, 280]
JOB19_TARGETS = {222: 19.5, 231: 19.5, 240: 20.5, 245: 23.0,
                 250: 26.0, 258: 30.0, 264: 34.0, 268: 36.0,
                 274: 36.5, 280: 33.0}
JOB19_ACTIVE = [222, 231, 240, 245, 250, 258, 264, 268, 274, 280]
JOB19_FRAMES = [205, 213, 222, 226, 231, 236, 240, 245, 250, 254,
                258, 264, 268, 274, 280]


def build_job19_curve(exp_cal, gain_cal, base_curve):
    """Exposure keys: frozen 150..213 from base, calibrated 222..245,
    250 fixed +0.116, no exposure keys 258..280 (PCHIP monotone to base@283).
    Mist gain keys: 250,258,264,268,274,280. Frozen <=143 / >=283."""
    base_exp = _base_table(base_curve)
    base_gain = _gain_table(base_curve)
    ek = {f: base_exp[f - TABLE_START] for f in JOB19_FROZEN_EXP}
    for f in JOB19_EXP_CAL:
        ek[f] = float(exp_cal[f])
    ek[250] = 0.116
    ek[143] = base_exp[143 - TABLE_START]
    ek[283] = base_exp[283 - TABLE_START]
    gk = {f: float(gain_cal[f]) for f in JOB19_MIST_CAL}
    gk[143] = base_gain[143 - TABLE_START]
    gk[283] = base_gain[283 - TABLE_START]
    exp_tbl = list(base_exp)
    gain_tbl = list(base_gain)
    for f in range(144, 283):
        exp_tbl[f - TABLE_START] = min(EXP_MAX, max(EXP_MIN, pchip_eval(ek, f)))
        gain_tbl[f - TABLE_START] = min(MIST_GAIN_MAX, max(MIST_GAIN_MIN,
                                                           pchip_eval(gk, f)))
    return {
        "version": CURVE_VERSION, "frames": list(TABLE_FRAMES),
        "exposure_add": exp_tbl, "mist_gain": gain_tbl,
        "sun_fill_scale": float((base_curve or {}).get("sun_fill_scale",
                                                        SUN_FILL_RATIO_SCALE_INIT)),
        "keys": {"exposure_add": {str(k): float(v) for k, v in sorted(ek.items())},
                 "mist_gain": {str(k): float(v) for k, v in sorted(gk.items())}},
        "calibration": {},
    }


def calibrate_job19(measure_fn, base_curve, save_path=None, print_fn=print,
                    max_rounds=5):
    """Job19: freeze 150..213, exposure-fit 222/231/240/245 (EXP_MAX 1.8),
    mist-gain fit 250..280. Finished keys (<=1.0) are not re-rendered unless a
    neighbour key changed; keys clamped two consecutive rounds are reported and
    dropped. At most max_rounds total measurement rounds (r0 + updates)."""
    if save_path is None:
        save_path = JSON_PATH
    base_exp = _base_table(base_curve)
    base_gain = _gain_table(base_curve)
    exp_val = {f: base_exp[f - TABLE_START] for f in JOB19_EXP_CAL}
    gain_val = {f: base_gain[f - TABLE_START] for f in JOB19_MIST_CAL}
    hist_exp = {f: [] for f in JOB19_EXP_CAL}
    hist_gain = {f: [] for f in JOB19_MIST_CAL}
    finished = {f: False for f in JOB19_ACTIVE}
    dropped = {f: False for f in JOB19_ACTIVE}
    clamp_count = {f: 0 for f in JOB19_ACTIVE}
    last_stats = {}
    pending = set(JOB19_ACTIVE)
    best = {"score": 1e18, "curve": None, "stats": None, "round": None}

    def make_curve():
        return build_job19_curve(exp_val, gain_val, base_curve)

    def clamp_exp_key(f, proposed, current, tag):
        val = min(EXP_MAX, max(EXP_MIN, proposed))
        hit = (proposed <= EXP_MIN + 1e-6 or proposed >= EXP_MAX - 1e-6)
        if abs(val - proposed) > 1e-9:
            print_fn(f"CALIB WARNING {tag}: exposure {f} proposed {proposed:+.3f} "
                     f"clamped to {val:+.3f}")
        if hit:
            clamp_count[f] += 1
            if clamp_count[f] >= 2:
                print_fn(f"JOB19 CLAMP DROP: exposure key {f} on clamp "
                         f"{val:+.3f} for 2 rounds -> dropped from loop")
                dropped[f] = True
        else:
            clamp_count[f] = 0
        return val

    def clamp_gain_key(f, proposed, tag):
        val = min(MIST_GAIN_MAX, max(MIST_GAIN_MIN, proposed))
        hit = (proposed <= MIST_GAIN_MIN + 1e-6 or proposed >= MIST_GAIN_MAX - 1e-6)
        if abs(val - proposed) > 1e-9:
            print_fn(f"CALIB WARNING {tag}: mist_gain {f} proposed {proposed:.3f} "
                     f"clamped to {val:.3f}")
        if hit:
            clamp_count[f] += 1
            if clamp_count[f] >= 2:
                print_fn(f"JOB19 CLAMP DROP: mist_gain key {f} on clamp "
                         f"{val:.3f} for 2 rounds -> dropped from loop")
                dropped[f] = True
        else:
            clamp_count[f] = 0
        return val

    def print_keys(tag, curve):
        ek = {f: round(exposure_add_at(curve, f), 4) for f in
              JOB19_FROZEN_EXP + JOB19_EXP_CAL + [250]}
        gk = {f: round(mist_gain_at(curve, f), 4) for f in JOB19_MIST_CAL}
        print_fn(f"JOB19 KEYS {tag}: exp={ek} mist_gain={gk}")

    def record_round(tag, curve, sts, updates_n):
        nonlocal best
        errs = [abs(sts[f]["p50"] - JOB19_TARGETS[f]) for f in JOB19_ACTIVE
                if f in sts]
        sc = sum(errs)
        if sc < best["score"]:
            best = {"score": sc, "curve": copy.deepcopy(curve),
                    "stats": copy.deepcopy(sts), "round": tag}
        out = copy.deepcopy(best["curve"])
        out["calibration"] = {
            "version": CURVE_VERSION, "best_round": best["round"],
            "current_round": tag, "best_score": best["score"],
            "current_score": sc, "updates": updates_n,
            "frozen_exp": list(JOB19_FROZEN_EXP),
            "targets": {str(k): v for k, v in JOB19_TARGETS.items()},
            "dropped": [f for f in JOB19_ACTIVE if dropped[f]],
            "best_measured": {str(f): best["stats"][f] for f in JOB19_ACTIVE
                              if f in best["stats"]},
            "current_measured": {str(f): sts[f] for f in JOB19_ACTIVE if f in sts},
        }
        save_curve(out, path=save_path)
        meds = {f: round(last_stats[f]["p50"], 1) for f in JOB19_ACTIVE
                if f in last_stats}
        print_fn(f"JOB19 ROUND {tag}: best {best['round']} sumerr={sc:.2f} "
                 f"median={meds}")
        print_keys(tag, curve)
        return out

    def measure_frames(tag):
        for f in sorted(pending):
            if dropped[f]:
                continue
            last_stats[f] = measure_fn(f, curve, tag)
            finished[f] = abs(last_stats[f]["p50"] - JOB19_TARGETS[f]) <= 1.0
        pending.clear()

    curve = make_curve()
    measure_frames("r0")
    record_round("r0", curve, dict(last_stats), 0)
    updates = 0
    reason = "max_rounds"
    while updates + 1 < max_rounds:
        active = [f for f in JOB19_ACTIVE if not dropped[f]]
        if all(finished[f] for f in active):
            reason = "targets_reached"
            break
        changed = []
        for f in active:
            if f not in last_stats:
                pending.add(f)
                continue
            if finished[f]:
                continue
            err = last_stats[f]["p50"] - JOB19_TARGETS[f]
            if abs(err) <= 1.0:
                finished[f] = True
                continue
            lr = math.log2(JOB19_TARGETS[f] / max(last_stats[f]["p50"], 0.05))
            if f in JOB19_EXP_CAL:
                x = exposure_add_at(curve, f)
                y = math.log2(max(last_stats[f]["p50"], 0.05))
                hist_exp[f].append((x, y))
                if len(hist_exp[f]) >= 2 and abs(hist_exp[f][-1][0] - hist_exp[f][-2][0]) > 1e-5:
                    slope = ((hist_exp[f][-1][1] - hist_exp[f][-2][1]) /
                             (hist_exp[f][-1][0] - hist_exp[f][-2][0]))
                    if abs(slope) < 0.08:
                        slope = 0.08 if slope >= 0 else -0.08
                    step = lr / slope
                else:
                    step = lr * 1.3
                step = max(-0.8, min(0.8, step))
                nv = clamp_exp_key(f, x + step, x, f"u{updates + 1}")
                if abs(nv - exp_val[f]) > 1e-7:
                    exp_val[f] = nv
                    changed.append(f)
            else:
                g = gain_val[f]
                hist_gain[f].append((math.log2(max(g, 1e-4)),
                                     math.log2(max(last_stats[f]["p50"], 0.05))))
                if len(hist_gain[f]) >= 2 and abs(hist_gain[f][-1][0] - hist_gain[f][-2][0]) > 1e-5:
                    sl = ((hist_gain[f][-1][1] - hist_gain[f][-2][1]) /
                          (hist_gain[f][-1][0] - hist_gain[f][-2][0]))
                    if abs(sl) < 0.15:
                        sl = 0.15 if sl >= 0 else -0.15
                    gstep = lr / sl
                else:
                    gstep = lr * 1.3
                gstep = max(-1.5, min(1.5, gstep))
                nv = clamp_gain_key(f, g * (2.0 ** gstep), f"u{updates + 1}")
                if abs(nv - gain_val[f]) > 1e-7:
                    gain_val[f] = nv
                    changed.append(f)
        # pending: unfinished active keys + changed keys + their sorted neighbours
        for f in active:
            if dropped[f]:
                continue
            if (not finished[f]) or (f in changed):
                pending.add(f)
        for f in changed:
            idx = JOB19_ACTIVE.index(f)
            for nb in (idx - 1, idx + 1):
                if 0 <= nb < len(JOB19_ACTIVE):
                    nf = JOB19_ACTIVE[nb]
                    if not dropped[nf]:
                        pending.add(nf)
        for f in changed:
            if f in JOB19_MIST_CAL and f not in JOB19_EXP_CAL:
                pass
        if not pending:
            reason = "no_pending"
            break
        curve = make_curve()
        updates += 1
        tag = f"r{updates}"
        measure_frames(tag)
        record_round(tag, curve, dict(last_stats), updates)
    active = [f for f in JOB19_ACTIVE if not dropped[f]]
    if all(finished[f] for f in active):
        reason = "targets_reached"
    if reason != "targets_reached":
        print_fn(f"JOB19 NOTE: ending with best round {best['round']} "
                 f"(reason {reason})")
    best_curve = best["curve"]
    best_curve["calibration"].update({
        "stop_reason": reason, "updates": updates,
        "best_round": best["round"], "best_score": best["score"],
        "dropped": [f for f in JOB19_ACTIVE if dropped[f]]})
    save_curve(best_curve, path=save_path)
    print_fn(f"JOB19 BEST {best['round']} score={best['score']:.2f} "
             f"updates={updates} reason={reason}")
    print_keys("best", best_curve)
    return best_curve, best["stats"], {"reason": reason, "updates": updates,
                                       "best_round": best["round"],
                                       "score": best["score"],
                                       "dropped": [f for f in JOB19_ACTIVE
                                                   if dropped[f]]}


# ---- PNG statistics / picture target report ----
def _paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a); pb = abs(p - b); pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png_rgb(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    pos = 8
    idat = []
    w = h = bit = ctype = None
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bit, ctype, comp, filt, inter = struct.unpack(">IIBBBBB", chunk)
            if bit != 8 or inter != 0 or ctype not in (0, 2, 6):
                raise ValueError(f"unsupported PNG format bit={bit} "
                                 f"type={ctype} inter={inter}")
        elif typ == b"IDAT":
            idat.append(chunk)
        elif typ == b"IEND":
            break
    if w is None:
        raise ValueError("PNG missing IHDR")
    raw = zlib.decompress(b"".join(idat))
    nch = 1 if ctype == 0 else (3 if ctype == 2 else 4)
    stride = w * nch
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    p = 0
    for y in range(h):
        ft = raw[p]; p += 1
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=p).astype(np.int32)
        p += stride
        if ft == 0:
            cur = row
        elif ft == 1:
            cur = row.copy()
            for i in range(nch, stride):
                cur[i] = (cur[i] + cur[i - nch]) & 255
        elif ft == 2:
            cur = (row + prev.astype(np.int32)) & 255
        elif ft == 3:
            cur = row.copy()
            for i in range(stride):
                a = cur[i - nch] if i >= nch else 0
                cur[i] = (cur[i] + ((a + int(prev[i])) >> 1)) & 255
        elif ft == 4:
            cur = row.copy()
            for i in range(stride):
                a = int(cur[i - nch]) if i >= nch else 0
                b = int(prev[i])
                c = int(prev[i - nch]) if i >= nch else 0
                cur[i] = (cur[i] + _paeth(a, b, c)) & 255
        else:
            raise ValueError(f"bad PNG filter {ft}")
        out[y] = cur.astype(np.uint8)
        prev = out[y]
    img = out.reshape(h, w, nch)
    if nch == 1:
        img = np.repeat(img, 3, axis=2)
    elif nch == 4:
        img = img[:, :, :3]
    return img


def png_stats(path):
    arr = read_png_rgb(path).astype(np.float64) / 255.0
    y = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1]
         + 0.0722 * arr[:, :, 2]) * 100.0
    p5, p50, p95 = np.percentile(y, [5, 50, 95])
    mean_rgb = arr.reshape(-1, 3).mean(axis=0) * 100.0
    return {"p5": float(p5), "p50": float(p50), "p95": float(p95),
            "mean_rgb": [float(v) for v in mean_rgb]}


def picture_stats(path):
    img = read_png_rgb(path).astype(np.float64) / 255.0
    h, w, _ = img.shape
    y = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1]
         + 0.0722 * img[:, :, 2]) * 100.0
    p5, p50, p95 = np.percentile(y, [5, 50, 95])
    mean_rgb = img.reshape(-1, 3).mean(axis=0) * 100.0
    third = max(1, w // 3)
    left = img[:, :third, :]
    right = img[:, -third:, :]
    lrb = float((left[:, :, 0].mean() + 1e-9) / (left[:, :, 2].mean() + 1e-9))
    rrb = float((right[:, :, 0].mean() + 1e-9) / (right[:, :, 2].mean() + 1e-9))
    return {"p5": float(p5), "p50": float(p50), "p95": float(p95),
            "mean_rgb": [float(v) for v in mean_rgb],
            "ratio": [float(mean_rgb[0] / max(mean_rgb[2], 1e-9)),
                      float(mean_rgb[1] / max(mean_rgb[2], 1e-9)),
                      float(mean_rgb[2] / max(mean_rgb[2], 1e-9))],
            "left_rb": lrb, "right_rb": rrb}


def report_picture(frame, path, print_fn=print):
    st = picture_stats(path)
    tag = ""
    if frame in TARGET_MEDIAN:
        lo, hi = TARGET_MEDIAN_RANGE[frame]
        okmed = lo <= st["p50"] <= hi
        parts = [f"target med {lo:g}-{hi:g} medOK={okmed}"]
        if frame in P95_TARGET_FRAMES:
            p95ok = TARGET_P95_RANGE[0] <= st["p95"] <= TARGET_P95_RANGE[1]
            p5ok = TARGET_P5_RANGE[0] <= st["p5"] <= TARGET_P5_RANGE[1]
            rgbok = (abs(st["ratio"][0] / st["ratio"][2] - TARGET_RGB_RATIO[0] / TARGET_RGB_RATIO[2]) <= 0.12
                     and abs(st["ratio"][1] / st["ratio"][2] - TARGET_RGB_RATIO[1] / TARGET_RGB_RATIO[2]) <= 0.12)
            lgok = LEFT_RB_RANGE[0] <= st["left_rb"] <= LEFT_RB_RANGE[1]
            rgok = RIGHT_RB_RANGE[0] <= st["right_rb"] <= RIGHT_RB_RANGE[1]
            parts.append(f"P95 {TARGET_P95_RANGE[0]:g}-{TARGET_P95_RANGE[1]:g} p95OK={p95ok} "
                         f"P5 {TARGET_P5_RANGE[0]:g}-{TARGET_P5_RANGE[1]:g} p5OK={p5ok} "
                         f"RGB 1:1.03:0.90 rgbOK={rgbok} L/R {LEFT_RB_RANGE[0]:g}-"
                         f"{LEFT_RB_RANGE[1]:g}/{RIGHT_RB_RANGE[0]:g}-{RIGHT_RB_RANGE[1]:g} "
                         f"thirdsOK={lgok and rgok}")
        tag = " | " + " ".join(parts)
    print_fn(f"PICTURE {frame:03d}: P5 {st['p5']:.1f} P50 {st['p50']:.1f} "
             f"P95 {st['p95']:.1f} meanRGB {st['mean_rgb'][0]:.1f},"
             f"{st['mean_rgb'][1]:.1f},{st['mean_rgb'][2]:.1f} R:G:B "
             f"{st['ratio'][0]:.2f}:{st['ratio'][1]:.2f}:{st['ratio'][2]:.2f} "
             f"leftR/B {st['left_rb']:.2f} rightR/B {st['right_rb']:.2f}{tag}")
    return st


def png_mean_abs_diff(path_a, path_b):
    a = read_png_rgb(path_a).astype(np.float64)
    b = read_png_rgb(path_b).astype(np.float64)
    rgb = float(np.abs(a - b).mean())
    la = (0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]) / 255.0 * 100.0
    lb = (0.2126 * b[:, :, 0] + 0.7152 * b[:, :, 1] + 0.0722 * b[:, :, 2]) / 255.0 * 100.0
    return rgb, float(np.abs(la - lb).mean())
