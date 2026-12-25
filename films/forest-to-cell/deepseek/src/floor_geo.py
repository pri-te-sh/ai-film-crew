"""Forest floor geometry around the fallen log (pure numpy, no bpy).

Real place for path frames 240-700: 40 x 40 m detailed ground (uneven bumps,
hollows, needle litter, twigs, cones, dead leaves, moss patches, stones,
roots), the 4.5 m tapered log sunk 6 cm into the ground with bark flanks,
broken end and moss spilling down, ferns, wood sorrel carpets, blueberry-like
bushes, spruce seedlings and dead branches.

Terrain height agrees with forest_valley.height() outside the 40 x 40 m
detailed patch (detail fades to zero at the boundary and the outer apron uses
fv.height directly).

Run `python src/floor_geo.py` for geometry/placement checks (no bpy).
"""

from __future__ import annotations

import math

import numpy as np

import path as camera_path
import forest_valley as fv
import moss_shoots as ms

SEED = 20250607

GROUND_HALF = 20.0
OUTER_HALF = 110.0
GROUND_Z = -0.60
LOG_X0 = -3.10
LOG_X1 = 2.50
LOG_HALF_X = 2.80
LOG_CORE_HALF = 0.53
LOG_R_CORE = 0.32
LOG_DIAG_K = 0.12
LOG_TOP_Z = -0.0385
LOG_BOTTOM_Z = -0.68
LOG_SINK = 0.08
CAM_FRAMES = (240, 700)

SUN_DIR = np.asarray(fv.SUN_DIR, dtype=np.float64)


# ----------------------------------------------------------------------------
# Local ground height
# ----------------------------------------------------------------------------
def _smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


_HOLLOWS = (
    ((1.8, -1.7), (1.5, 1.1), 0.065),
    ((-1.5, 2.3), (1.2, 1.4), 0.060),
    ((4.6, 3.1), (2.0, 1.6), 0.075),
    ((-4.2, -3.8), (1.8, 1.5), 0.065),
)


def floor_height(x, y):
    """Detailed local ground height; equals fv.height at/beyond +/-20 m."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    base = fv.height(x, y)
    # fine uneven relief 2-10 cm, no broad 1 m soft waves
    det = (0.030 * (fv.fbm(x * 1.45 + 3.1, y * 1.45 + 1.7, 11.0, 3) - 0.5)
           + 0.020 * (fv.fbm(x * 4.3 + 0.3, y * 4.3 + 4.2, 23.0, 3) - 0.5)
           + 0.015 * (fv.fbm(x * 8.2 + 1.1, y * 8.2 + 3.7, 29.0, 2) - 0.5)
           + 0.010 * (fv.fbm(x * 13.5 + 4.2, y * 13.5 + 0.6, 31.0, 2) - 0.5)
           + 0.008 * np.sin(23.0 * x + 0.4) * np.cos(19.3 * y - 0.7))
    for (cx, cy), (rx, ry), depth in _HOLLOWS:
        det -= depth * np.exp(-0.5 * (((x - cx) / rx) ** 2
                                      + ((y - cy) / ry) ** 2))
    # gentle mound under the log / roots
    det += 0.035 * np.exp(-((x / 2.8) ** 2 + (y / 0.8) ** 2))
    # fade to zero over the last 3 m before the +/-20 m boundary
    em = (_smoothstep(0.0, 3.0, GROUND_HALF - np.abs(x))
          * _smoothstep(0.0, 3.0, GROUND_HALF - np.abs(y)))
    # beyond 40 m the ground rises gently into low banks to close the horizon
    rr = np.hypot(x, y)
    rise = 0.024 * np.maximum(rr - 40.0, 0.0)
    rise += 0.55 * (fv.fbm(x * 0.055 + 7.0, y * 0.055 + 2.0, 71.0, 3) - 0.5) \
        * _smoothstep(40.0, 75.0, rr)
    return base + det * em + rise


def ground_z(x, y):
    return float(floor_height(x, y))


# ----------------------------------------------------------------------------
# Path samples / clearance helpers
# ----------------------------------------------------------------------------
def _path_frames(a=240, b=700, step=1):
    out = []
    for f in range(a, b + 1, step):
        st = camera_path.state(f)
        out.append((f, np.asarray(st.position, dtype=np.float64)))
    return out


def path_clearance_points():
    return np.asarray([p for _f, p in _path_frames(240, 700, 2)],
                      dtype=np.float64)


def _min_dist_to_points(pts, cams):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return 1e9
    d2 = ((pts[:, None, :] - cams[None, :, :]) ** 2).sum(axis=2)
    return float(np.sqrt(d2.min()))


# ----------------------------------------------------------------------------
# Ground mesh + colour attributes
# ----------------------------------------------------------------------------
def _axis_coords():
    c = np.linspace(-GROUND_HALF, GROUND_HALF, 321)
    pos = []
    x = GROUND_HALF
    step = 2.0
    while x < OUTER_HALF - 0.01:
        step *= 1.32
        x = min(OUTER_HALF, x + step)
        pos.append(x)
    return np.concatenate([-np.asarray(pos[::-1]), c, np.asarray(pos)])


def _moss_patch_specs(rng):
    patches = []
    # clusters near/around log and along path sides, plus scattered
    fixed = [
        (-2.2, -0.9, 0.85, 0.55), (2.7, 1.1, 0.70, 0.50),
        (-1.3, 1.6, 0.45, 0.40), (0.8, -2.3, 0.60, 0.42),
        (-3.5, 2.8, 0.95, 0.65), (3.3, -2.7, 0.75, 0.55),
        (-0.6, 4.1, 0.80, 0.62), (4.3, 3.4, 0.55, 0.45),
    ]
    for x, y, rx, ry in fixed:
        patches.append({"x": x, "y": y, "rx": rx, "ry": ry,
                        "ang": float(rng.uniform(0, 6.28))})
    for _ in range(18):
        x = float(rng.uniform(-22, 22))
        y = float(rng.uniform(-22, 22))
        if abs(x) < 3.0 and abs(y) < 1.1:
            continue
        rx = float(rng.uniform(0.25, 1.0))
        ry = rx * float(rng.uniform(0.65, 1.0))
        patches.append({"x": x, "y": y, "rx": rx, "ry": ry,
                        "ang": float(rng.uniform(0, 6.28))})
    return patches


def _patch_mask(x, y, patches, rag=0.28):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.zeros_like(x, dtype=np.float64)
    jag = (rag * np.sin(7.1 * x + 3.3 * y + 0.7)
           * np.cos(5.7 * y - 2.1 * x + 1.1)
           + rag * 0.5 * np.sin(15.0 * x - 9.0 * y + 2.0)
           * np.cos(13.0 * y + 11.0 * x))
    for p in patches:
        dx = x - p["x"]
        dy = y - p["y"]
        ca, sa = math.cos(p["ang"]), math.sin(p["ang"])
        u = (ca * dx + sa * dy) / p["rx"]
        v = (-sa * dx + ca * dy) / p["ry"]
        q = np.sqrt(u * u + v * v) + jag
        m = np.maximum(m, 1.0 - _smoothstep(0.55, 1.05, q))
    # keep the log footprint itself clear of ground moss discs
    log_clear = _smoothstep(0.0, 0.35, np.maximum(np.abs(x) - 3.2,
                                                   np.abs(y) - 0.45))
    return m * log_clear


def _ground_patch_score(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    na = fv.fbm(x * 1.12 + 3.3, y * 1.12 + 1.9, 81.0, 4)
    nb = fv.fbm(x * 3.25 + 0.7, y * 3.25 + 2.6, 83.0, 3)
    return 0.62 * na + 0.38 * nb


def ground_is_moss(x, y, ground):
    return float(_ground_patch_score(x, y)) <= float(
        ground.get("moss_threshold", 0.5))


def build_ground(seed=SEED):
    rng = np.random.default_rng(seed + 3)
    patches = _moss_patch_specs(rng)
    xs = _axis_coords()
    ys = _axis_coords()
    gx, gy = np.meshgrid(xs, ys)
    gx = gx.ravel()
    gy = gy.ravel()
    gz = floor_height(gx, gy)
    nx, ny = len(xs), len(ys)
    verts = np.column_stack([gx, gy, gz])
    tris = []
    for j in range(ny - 1):
        row = j * nx
        row2 = (j + 1) * nx
        for i in range(nx - 1):
            a = row + i
            b = a + 1
            c = row2 + i
            d = c + 1
            tris.append((a, c, b))
            tris.append((b, c, d))
    tris = np.asarray(tris, dtype=np.int32)
    # uniform dark brown soil (linear ~0.060,0.042,0.028); no green
    # blotches, no pink/beige fields.  Cover comes from tiles and litter.
    nc = fv.fbm(gx * 8.5 + 1.7, gy * 8.5 + 4.1, 87.0, 2)
    nd = fv.fbm(gx * 13.0 + 5.2, gy * 13.0 + 1.4, 89.0, 2)
    nbig = fv.fbm(gx * 0.7 + 2.2, gy * 0.7 + 1.1, 91.0, 3)
    soil_base = np.array([0.060, 0.042, 0.028])
    var = (0.72 + 0.30 * nc + 0.18 * nd + 0.16 * (nbig - 0.5))[:, None]
    col = soil_base[None, :] * np.clip(var, 0.55, 1.30)
    # a little cooler/darker damp soil mottling, never green/red
    damp = np.clip((nd - 0.58) * 1.8, 0.0, 0.35)[:, None]
    col = col * (1 - damp * 0.25)
    green_frac = 0.0
    colors = np.column_stack([np.clip(col, 0.0, 1.0),
                              np.ones(len(col))]).astype(np.float32)
    return {
        "verts": verts, "tris": tris, "colors": colors,
        "patches": patches, "mat_keys": ["floor_ground"],
        "stats": {"verts": int(len(verts)), "tris": int(len(tris)),
                  "moss_patches": len(patches),
                  "green_fraction_15m": green_frac,
                  "moss_threshold": 0.5},
        "moss_threshold": 0.5,
    }


def build_ground_moss_patches(ground, seed=SEED):
    """Low green smooth domes, only farther than 6 m from the track."""
    rng = np.random.default_rng(seed + 7)
    tpts = _track_pts()[:, :2]
    vs, ts, cols = [], [], []
    off = 0
    for p in ground["patches"]:
        if float(np.hypot(tpts[:, 0] - p["x"],
                          tpts[:, 1] - p["y"]).min()) < 7.0:
            continue
        nseg = 12
        nring = 4
        ca, sa = math.cos(p["ang"]), math.sin(p["ang"])
        cx, cy = p["x"], p["y"]
        rx, ry = p["rx"] * 0.95, p["ry"] * 0.95
        ring_verts = []
        for k in range(nring):
            f = (k + 1) / nring
            for j in range(nseg):
                a = 2.0 * math.pi * j / nseg
                lx = rx * f * math.cos(a)
                ly = ry * f * math.sin(a)
                x = cx + lx * ca - ly * sa
                y = cy + lx * sa + ly * ca
                z = ground_z(x, y) + 0.010 + 0.028 * (1.0 - f * f)
                ring_verts.append([x, y, z])
        ring_verts = np.asarray(ring_verts, dtype=np.float64)
        center = np.array([[cx, cy, ground_z(cx, cy) + 0.040]])
        base_v = np.vstack([center, ring_verts])
        nloc = len(base_v)
        # triangles: center fan to first ring, then bands
        loc_t = []
        for j in range(nseg):
            jn = (j + 1) % nseg
            loc_t.append((0, 1 + j, 1 + jn))
        for k in range(nring - 1):
            a0 = 1 + k * nseg
            b0 = 1 + (k + 1) * nseg
            for j in range(nseg):
                jn = (j + 1) % nseg
                loc_t.append((a0 + j, b0 + j, a0 + jn))
                loc_t.append((b0 + j, b0 + jn, a0 + jn))
        vs.append(base_v)
        ts.append(np.asarray(loc_t, dtype=np.int32) + off)
        g = np.clip(0.5 + 0.35 * rng.random(nloc), 0, 1)
        c = np.column_stack([
            0.035 + 0.045 * g, 0.075 + 0.065 * g, 0.020 + 0.020 * g,
            np.ones(nloc)])
        cols.append(c)
        off += nloc
    return {
        "verts": np.vstack(vs), "tris": np.vstack(ts),
        "colors": np.vstack(cols).astype(np.float32),
        "mat_ids": None, "mat_keys": ["moss_carpet"],
    }


def _track_pts():
    return np.asarray([camera_path.state(f).position
                       for f in range(280, 881, 2)], dtype=np.float64)


def _in_log_footprint(x, y, margin=0.35):
    if abs(x) > LOG_X1 + 0.35 or x < LOG_X0 - 0.35:
        return False
    yc = LOG_DIAG_K * x
    return abs(y - yc) < float(log_radius(x)) + margin


_TRACK_CURVE_CACHE = {}
_MOSS_BAND_CACHE = {}


def _track_curve():
    if "curve" in _TRACK_CURVE_CACHE:
        return _TRACK_CURVE_CACHE["curve"]
    pts = _track_pts()[:, :2]
    seg = np.diff(pts, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    normals = np.column_stack([-tang[:, 1], tang[:, 0]])
    out = (pts, cum, tang, normals, float(cum[-1]))
    _TRACK_CURVE_CACHE["curve"] = out
    return out


def _track_pos(s_arr):
    pts, cum, tang, normals, L = _track_curve()
    s = np.clip(np.asarray(s_arr, dtype=np.float64), 0.0, L)
    idx = np.clip(np.searchsorted(cum, s), 1, len(cum) - 1)
    s0 = cum[idx - 1]
    s1 = cum[idx]
    f = np.clip((s - s0) / np.maximum(s1 - s0, 1e-9), 0.0, 1.0)
    x = pts[idx - 1, 0] * (1 - f) + pts[idx, 0] * f
    y = pts[idx - 1, 1] * (1 - f) + pts[idx, 1] * f
    nx = normals[idx - 1, 0] * (1 - f) + normals[idx, 0] * f
    ny = normals[idx - 1, 1] * (1 - f) + normals[idx, 1] * f
    return x, y, nx, ny


def _dist_track(x, y):
    pp = _track_pts()[:, :2]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    flat_x = x.ravel()
    flat_y = y.ravel()
    out = np.empty(len(flat_x), dtype=np.float64)
    for i in range(0, len(flat_x), 256):
        sl = slice(i, i + 256)
        out[sl] = np.sqrt(
            ((flat_x[sl, None] - pp[None, :, 0]) ** 2
             + (flat_y[sl, None] - pp[None, :, 1]) ** 2)).min(axis=1)
    return out.reshape(x.shape)


def _moss_score(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (0.65 * fv.fbm(x * 0.42 + 11.0, y * 0.42 + 3.0, 201.0, 3)
            + 0.35 * fv.fbm(x * 1.25 + 2.0, y * 1.25 + 5.0, 203.0, 2))


def _moss_band_info():
    if "info" in _MOSS_BAND_CACHE:
        return _MOSS_BAND_CACHE["info"]
    pts = _track_pts()[:, :2]
    x0, x1 = float(pts[:, 0].min()) - 7.2, float(pts[:, 0].max()) + 7.2
    y0, y1 = float(pts[:, 1].min()) - 7.2, float(pts[:, 1].max()) + 7.2
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1e-6, 0.35),
                         np.arange(y0, y1 + 1e-6, 0.35))
    px, py = gx.ravel(), gy.ravel()
    d = _dist_track(px, py)
    band = d <= 7.0
    sc = _moss_score(px, py)
    thr = float(np.quantile(sc[band], 0.55))
    inlog = _in_log_footprint_vec(px, py, 0.35)
    m = band & (sc <= thr) & (~inlog)
    frac = float(m.sum()) / max(1, int((band & (~inlog)).sum()))
    info = {"threshold": thr, "coverage": frac,
            "bbox": (x0, x1, y0, y1)}
    _MOSS_BAND_CACHE["info"] = info
    return info


def _in_log_footprint_vec(x, y, margin=0.35):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    yc = LOG_DIAG_K * x
    r = log_radius(x)
    return ((x >= LOG_X0 - 0.35) & (x <= LOG_X1 + 0.35)
            & (np.abs(y - yc) < r + margin))


def _moss_overlay_profile(x, y):
    """Return (z_offset relative to floor_height, edge_weight) for mound."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    info = _moss_band_info()
    sc = _moss_score(x, y)
    m = np.clip((info["threshold"] - sc) / 0.065, 0.0, 1.0)
    sm = _smoothstep(0.20, 0.95, m)
    bandf = 1.0 - _smoothstep(6.65, 7.0, _dist_track(x, y))
    inlog = _in_log_footprint_vec(x, y, 0.32)
    edge = sm * bandf * (~inlog)
    hn = 0.034 + 0.020 * (0.5 + 0.5 * fv.fbm(
        x * 2.1 + 4.0, y * 2.1 + 1.5, 205.0, 2))
    zoff = -0.032 + (hn + 0.032) * edge
    return zoff, edge


def build_moss_cushion_protos(seed=SEED + 91, n_protos=4):
    """Low lumpy moss cushions (unit radius 1, unit height ~0.18)."""
    protos = []
    for i in range(n_protos):
        rng = np.random.default_rng(seed + i * 13)
        nseg, nring = 12, 4
        ph = rng.uniform(0, 6.28)
        vs = [[0.0, 0.0, 0.18]]
        cs = [[0.030, 0.072, 0.018, 1.0]]
        for ir in range(1, nring + 1):
            f = ir / nring
            for j in range(nseg):
                a = 2.0 * math.pi * j / nseg
                rag = 1.0 + 0.13 * math.sin(3 * a + ph) \
                    + 0.07 * math.sin(7 * a - 1.3 * ph)
                rr = f * rag
                z = 0.18 * (1.0 - f * f) \
                    + 0.025 * math.sin(5 * a + 3 * f + ph) * f
                vs.append([rr * math.cos(a), rr * math.sin(a), z])
                g = 0.4 + 0.35 * math.sin(4 * a + 2 * f + ph)
                cs.append([0.028 + 0.030 * g, 0.068 + 0.050 * g,
                           0.017 + 0.013 * g, 1.0])
        ts = []
        for j in range(nseg):
            jn = (j + 1) % nseg
            ts.append((0, 1 + j, 1 + jn))
        for ir in range(nring - 1):
            a0 = 1 + ir * nseg
            b0 = 1 + (ir + 1) * nseg
            for j in range(nseg):
                jn = (j + 1) % nseg
                ts.append((a0 + j, b0 + j, a0 + jn))
                ts.append((b0 + j, b0 + jn, a0 + jn))
        protos.append({"verts": np.asarray(vs, dtype=np.float64),
                       "tris": np.asarray(ts, dtype=np.int32),
                       "colors": np.asarray(cs, dtype=np.float32),
                       "mat_keys": ["moss_carpet"]})
    return protos


def place_ground_moss(ground, seed=SEED + 93):
    """Smooth cushions may stay only farther than 6 m from the track."""
    rng = np.random.default_rng(seed)
    pts = _track_pts()
    pp = pts[:, :2]
    x0, x1 = float(pp[:, 0].min()) - 13.0, float(pp[:, 0].max()) + 13.0
    y0, y1 = float(pp[:, 1].min()) - 13.0, float(pp[:, 1].max()) + 13.0
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1e-6, 0.48),
                         np.arange(y0, y1 + 1e-6, 0.48))
    cx = gx.ravel() + rng.uniform(-0.16, 0.16, gx.size)
    cy = gy.ravel() + rng.uniform(-0.16, 0.16, gy.size)
    keep = np.zeros(len(cx), dtype=bool)
    for i in range(len(cx)):
        d = float(np.hypot(pp[:, 0] - cx[i], pp[:, 1] - cy[i]).min())
        if d <= 7.0 or d > 15.0:
            continue
        if _in_log_footprint(cx[i], cy[i], 0.45):
            continue
        keep[i] = True
    cx, cy = cx[keep], cy[keep]
    if len(cx) == 0:
        return {"cushions": [], "clumps": [], "coverage": 0.0}
    score = _ground_patch_score(cx, cy)
    thr = float(np.quantile(score, 0.58))
    sel = score <= thr
    cx, cy = cx[sel], cy[sel]
    if len(cx) > 700:
        idx = np.linspace(0, len(cx) - 1, 700).astype(int)
        cx, cy = cx[idx], cy[idx]
    cushions = []
    for x, y in zip(cx, cy):
        rad = float(rng.uniform(0.19, 0.30))
        z = ground_z(float(x), float(y)) + 0.002
        cushions.append({"proto": int(rng.integers(0, 4)),
                         "pos": (float(x), float(y), z),
                         "yaw": rng.uniform(0, 6.28), "scale": rad,
                         "radius": rad})
    return {"cushions": cushions, "clumps": [], "coverage": 0.0}


def build_moss_tile_protos(seed=SEED + 111, n_protos=8):
    """8 round irregular moss tiles (~9 cm) of 150-250 low-poly moss shoots."""
    protos = []
    for pi in range(n_protos):
        rng = np.random.default_rng(seed + pi * 17)
        R = float(rng.uniform(0.042, 0.049))
        ph = float(rng.uniform(0.0, 6.28))
        dome_h = float(rng.uniform(0.008, 0.013))
        sh_center = float(rng.uniform(0.013, 0.017))
        n_shoots = int(rng.integers(150, 251))
        vs, ts, mids, infos = [], [], [], []
        for s in range(n_shoots):
            rr = R * 0.94 * math.sqrt((s + 0.5) / n_shoots)
            th = 2.0 * math.pi * s * 0.381966 + rng.uniform(-0.12, 0.12)
            reff = R * (1.0 + 0.10 * math.sin(3 * th + ph)
                        + 0.055 * math.sin(5 * th - 1.3 * ph))
            if rr > reff:
                rr = reff * rng.uniform(0.78, 0.98)
            rn = min(1.0, rr / max(reff, 1e-6))
            x = rr * math.cos(th)
            y = rr * math.sin(th)
            base_z = dome_h * (1.0 - rn ** 1.7) + rng.uniform(0.0, 0.0008)
            sh = sh_center * (0.60 + 0.40 * (1.0 - rn)) * rng.uniform(0.85, 1.10)
            # low-poly 3-sided stem (2 rings, 6 tris)
            stem_r = 0.00055 * (0.85 + 0.25 * (1.0 - rn))
            sbase = len(vs)
            for kz in (base_z, base_z + sh):
                for j in range(3):
                    a = 2.0 * math.pi * j / 3 + th
                    vs.append([x + stem_r * math.cos(a),
                               y + stem_r * math.sin(a), kz])
                    infos.append([rng.uniform(0.35, 0.65),
                                  rng.uniform(0.25, 0.55), 0.0, 1.0])
                    mids.append(1)
            for j in range(3):
                jn = (j + 1) % 3
                ts.append((sbase + j, sbase + 3 + j, sbase + jn))
                ts.append((sbase + 3 + j, sbase + 3 + jn, sbase + jn))
                mids.extend([1, 1])
            # 2 or 3 whorls of 5-6 low-poly leaves (4 tris each)
            n_wh = 2 if rng.random() < 0.45 else 3
            for w in range(n_wh):
                zf = 0.28 + 0.62 * w / max(1, n_wh - 1)
                leaf_base = np.array([x, y, base_z + sh * zf])
                n_lf = int(rng.integers(5, 7))
                a0 = rng.uniform(0.0, 6.28)
                for li in range(n_lf):
                    a = a0 + 2.0 * math.pi * li / n_lf + rng.uniform(-0.18, 0.18)
                    tilt = rng.uniform(0.55, 1.05) * (0.9 + 0.15 * (1.0 - rn))
                    d = np.array([math.sin(tilt) * math.cos(a),
                                  math.sin(tilt) * math.sin(a),
                                  math.cos(tilt)])
                    d /= max(np.linalg.norm(d), 1e-9)
                    side = np.cross(d, np.array([0.0, 0.0, 1.0]))
                    if np.linalg.norm(side) < 1e-5:
                        side = np.array([1.0, 0.0, 0.0])
                    side /= np.linalg.norm(side)
                    nrm = np.cross(side, d)
                    nrm /= np.linalg.norm(nrm)
                    L = rng.uniform(0.0026, 0.0042) * (0.85 + 0.25 * (1.0 - rn))
                    wl = L * rng.uniform(0.34, 0.48)
                    p0 = leaf_base
                    p1 = leaf_base + d * L
                    p2 = leaf_base + d * (0.45 * L) - side * wl
                    p3 = leaf_base + d * (0.45 * L) + side * wl
                    p4 = leaf_base + d * (0.45 * L) + nrm * (0.35 * wl)
                    lb = len(vs)
                    vs.extend([p0.tolist(), p1.tolist(), p2.tolist(),
                               p3.tolist(), p4.tolist()])
                    tint = rng.uniform(0.35, 0.65)
                    age = rng.uniform(0.0, 0.16)
                    for _ in range(5):
                        infos.append([tint, age, 0.0, 1.0])
                        mids.append(0)
                    ts.extend([(lb, lb + 2, lb + 4),
                               (lb, lb + 4, lb + 3),
                               (lb + 2, lb + 1, lb + 4),
                               (lb + 4, lb + 1, lb + 3)])
                    mids.extend([0, 0, 0, 0])
        vv = np.asarray(vs, dtype=np.float64)
        tarr = np.asarray(ts, dtype=np.int32)
        protos.append({
            "verts": vv, "tris": tarr,
            "mat_ids": np.asarray(mids, dtype=np.int32),
            "info": np.asarray(infos, dtype=np.float32),
            "mat_keys": ["leaf", "stem"],
            "width": 2.0 * R, "height": float(vv[:, 2].max()),
            "n_shoots": n_shoots,
        })
    return protos


def log_tile_specs(seed=SEED + 121):
    """Blue-noise moss tiles on the log: closed top, ragged side tongues."""
    rng = np.random.default_rng(seed)
    specs = []
    rp_cx, rp_cy = 0.48, float(log_diag_y(0.48)) - 0.085

    def blocked(x, y):
        return math.hypot(x - rp_cx, y - rp_cy) < 0.13

    def blue_noise(inside_fn, attempts, factor=0.52, cell=0.11,
                   max_tiles=None, sink_lo=0.0, sink_hi=0.40):
        """Dart throwing in surface metric (x, phi*0.30)."""
        grid = {}
        out = []
        for _ in range(attempts):
            if max_tiles is not None and len(out) >= max_tiles:
                break
            q = inside_fn()
            if q is None:
                continue
            x, ph, sc_lo, sc_hi, part = q
            sc = float(rng.uniform(sc_lo, sc_hi))
            rad = 0.045 * sc
            u = x
            v = ph * 0.30
            gx, gy = int(math.floor(u / cell)), int(math.floor(v / cell))
            ok = True
            for ix in (gx - 1, gx, gx + 1):
                for iy in (gy - 1, gy, gy + 1):
                    for (au, av, arad) in grid.get((ix, iy), ()):
                        if (u - au) ** 2 + (v - av) ** 2 < (rad + arad) ** 2 \
                                * factor * factor:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                continue
            r = float(log_radius(x))
            yc = float(log_diag_y(x))
            y = yc + (r + 0.0015) * math.sin(ph)
            z = (LOG_TOP_Z - r) + (r + 0.0015) * math.cos(ph)
            if blocked(x, y):
                continue
            normal = np.array([0.0, math.sin(ph), math.cos(ph)])
            sink = float(rng.uniform(sink_lo, sink_hi)) * 0.028 * sc
            pos = (x - normal[0] * sink, y - normal[1] * sink,
                   z - normal[2] * sink)
            spec = {"pos": pos, "normal": tuple(normal.tolist()),
                    "scale": sc, "yaw": float(rng.uniform(0.0, 6.28)),
                    "part": part}
            out.append(spec)
            grid.setdefault((gx, gy), []).append((u, v, rad))
        return out

    # 1) closed top carpet: blue noise over x and angle
    def top_inside():
        x = float(rng.uniform(LOG_X0 + 0.02, LOG_X1 - 0.02))
        ph = float(rng.uniform(-LOG_TOP_HALF_ANGLE * 1.03,
                               LOG_TOP_HALF_ANGLE * 1.03))
        return x, ph, 0.50, 1.50, "top"
    specs.extend(blue_noise(top_inside, attempts=90000, factor=0.54,
                            cell=0.10, max_tiles=1900))
    # 2) 8-12 ragged tongues of different width (15-60 cm) and length
    tongue_defs = []
    n_t = int(rng.integers(9, 13))
    for k in range(n_t):
        near = k < max(7, n_t - 3)
        xc = LOG_X0 + 0.28 + (k + 0.5) * (LOG_X1 - LOG_X0 - 0.56) / n_t
        xc += rng.uniform(-0.12, 0.12)
        width = float(rng.uniform(0.15, 0.60))
        frac = float(rng.uniform(0.20, 0.66))     # lower third mostly bare
        phase = float(rng.uniform(0.0, 6.28))
        tongue_defs.append((xc, width, frac, phase, near))
    side_arc = math.pi - LOG_TOP_HALF_ANGLE
    for (xc, width, frac, phase, near) in tongue_defs:
        phi_top = (-LOG_TOP_HALF_ANGLE + 0.02) if near \
            else (LOG_TOP_HALF_ANGLE - 0.02)
        sgn = -1.0 if near else 1.0

        def fshape(u):
            val = frac * (1.0 + 0.24 * math.sin(2.7 * u + phase)
                          + 0.14 * math.sin(5.1 * u - 1.4 * phase))
            val *= (1.0 - 0.20 * u * u)
            return max(0.08, min(0.66, val))

        def tongue_inside():
            u = float(rng.uniform(-1.0, 1.0))
            fmax = fshape(u)
            d = float(rng.uniform(0.0, fmax * 1.06))
            taper = 1.0 - 0.22 * min(1.0, d / max(fmax, 1e-4))
            x = xc + 0.5 * width * taper * u
            ph = phi_top + sgn * d * side_arc
            if d > fshape(u):
                return None
            # tongue tile size shrinks slightly toward the tip
            shrink = 1.0 - 0.30 * min(1.0, d / max(fmax, 1e-4))
            return x, ph, 0.50 * shrink, 1.50 * shrink, "side"

        specs.extend(blue_noise(tongue_inside, attempts=9000, factor=0.55,
                                cell=0.09, max_tiles=130,
                                sink_lo=0.0, sink_hi=0.40))

        def fringe_inside():
            u = float(rng.uniform(-1.25, 1.25))
            fmax = fshape(max(-1.0, min(1.0, u)))
            if rng.random() < 0.55:
                d = fmax + float(rng.uniform(-0.05, 0.11))
                if not (0.0 <= d <= 0.68):
                    return None
            else:
                if abs(u) > 1.0:
                    return None
                d = float(rng.uniform(0.05, fmax))
            taper = 1.0 - 0.22 * min(1.0, d / max(fmax, 1e-4))
            x = xc + 0.5 * width * taper * u * (1.0 if abs(u) <= 1.0 else 1.0)
            if abs(u) > 1.0:
                x = xc + math.copysign(0.5 * width * taper, u) \
                    * (1.0 + 0.10 * (abs(u) - 1.0))
            ph = phi_top + sgn * d * side_arc
            return x, ph, 0.50, 0.78, "side_fringe"

        specs.extend(blue_noise(fringe_inside, attempts=1800, factor=0.95,
                                cell=0.07, max_tiles=26,
                                sink_lo=0.0, sink_hi=0.40))
    return specs


def build_mound_protos(seed=SEED + 131, n_protos=3):
    """Low soft moss mound: unit radius 1, unit height 1, blurred edge."""
    protos = []
    for i in range(n_protos):
        rng = np.random.default_rng(seed + i * 11)
        nseg = 16
        ph = rng.uniform(0, 6.28)
        rings = [0.25, 0.50, 0.75, 1.0, 1.28]
        vs = [[0.0, 0.0, 1.0]]
        cs = [[0.044, 0.094, 0.024, 1.0]]
        for f in rings:
            for j in range(nseg):
                a = 2.0 * math.pi * j / nseg
                rag = 1.0 + 0.11 * math.sin(3 * a + ph) \
                    + 0.055 * math.sin(7 * a - 1.2 * ph)
                rr = f * rag if f <= 1.0 else f * rag
                if f <= 1.0:
                    z = 1.0 - f ** 1.7 + 0.04 * math.sin(5 * a + ph) * f
                else:
                    z = -0.35
                vs.append([rr * math.cos(a), rr * math.sin(a), z])
                gg = 0.6 + 0.4 * (1.0 - min(f, 1.0))
                cs.append([0.030 + 0.022 * gg, 0.068 + 0.040 * gg,
                           0.017 + 0.012 * gg, 1.0])
        ts = []
        for j in range(nseg):
            jn = (j + 1) % nseg
            ts.append((0, 1 + j, 1 + jn))
        for ir in range(len(rings) - 1):
            a0 = 1 + ir * nseg
            b0 = 1 + (ir + 1) * nseg
            for j in range(nseg):
                jn = (j + 1) % nseg
                ts.append((a0 + j, b0 + j, a0 + jn))
                ts.append((b0 + j, b0 + jn, a0 + jn))
        protos.append({"verts": np.asarray(vs, dtype=np.float64),
                       "tris": np.asarray(ts, dtype=np.int32),
                       "colors": np.asarray(cs, dtype=np.float32),
                       "mat_keys": ["moss_carpet"]})
    return protos


def place_ground_tiles(ground, seed=SEED + 141, max_mounds=None):
    """Closed blue-noise moss tile carpet on connected soft mounds <=7 m."""
    rng = np.random.default_rng(seed)
    info = _moss_band_info()
    thr = info["threshold"]
    pts, cum, tang, normals, L = _track_curve()
    # ---- soft moss mound overlay mesh (<= 6 cm high, blurred sunken edge)
    x0, x1, y0, y1 = info["bbox"]
    step = 0.16
    ox = np.arange(x0, x1 + 1e-6, step)
    oy = np.arange(y0, y1 + 1e-6, step)
    gx, gy = np.meshgrid(ox, oy)
    px, py = gx.ravel(), gy.ravel()
    zoff, edge = _moss_overlay_profile(px, py)
    pz = floor_height(px, py) + zoff
    nx, ny = len(ox), len(oy)
    tris = []
    for j in range(ny - 1):
        row = j * nx
        row2 = (j + 1) * nx
        for i in range(nx - 1):
            a = row + i
            b = a + 1
            c = row2 + i
            d = c + 1
            tris.append((a, c, b))
            tris.append((b, c, d))
    tris = np.asarray(tris, dtype=np.int32)
    gg = np.clip(0.5 + 0.35 * fv.fbm(px * 4.5 + 2.0, py * 4.5 + 1.0,
                                     207.0, 2), 0.0, 1.0)
    cols = np.column_stack([
        0.026 + 0.026 * gg, 0.060 + 0.046 * gg, 0.016 + 0.013 * gg,
        np.ones(len(px))]).astype(np.float32)
    overlay = {"verts": np.column_stack([px, py, pz]), "tris": tris,
               "colors": cols}
    # ---- blue-noise dart throwing in (x,y), dense around the visible
    # near-log track region and end cap, sparser back along the dive track
    endx, endy = float(pts[-1, 0]), float(pts[-1, 1])
    cell = 0.085
    grid = {}
    tiles = []
    max_tiles = 39000
    attempts = 0
    max_attempts = 900000
    s_dense0 = max(0.0, L - 10.5)
    while len(tiles) < max_tiles and attempts < max_attempts:
        B = min(6000, max_attempts - attempts)
        attempts += B
        mode = rng.random(B)
        xxb = np.empty(B)
        yyb = np.empty(B)
        m_cap = mode < 0.38
        m_back = (mode >= 0.94)
        m_main = ~(m_cap | m_back)
        nc = int(m_cap.sum())
        if nc:
            ang = rng.uniform(0.0, 6.28, nc)
            rr = np.sqrt(rng.random(nc)) * 6.95
            xxb[m_cap] = endx + rr * np.cos(ang)
            yyb[m_cap] = endy + rr * np.sin(ang)
        nm = int(m_main.sum())
        if nm:
            sv = rng.uniform(s_dense0, L, nm)
            lat = rng.uniform(-6.95, 6.95, nm)
            cx, cy, nx_, ny_ = _track_pos(sv)
            xxb[m_main] = cx + nx_ * lat
            yyb[m_main] = cy + ny_ * lat
        nb = int(m_back.sum())
        if nb:
            sv = rng.uniform(0.0, s_dense0, nb)
            lat = rng.uniform(-6.95, 6.95, nb)
            cx, cy, nx_, ny_ = _track_pos(sv)
            xxb[m_back] = cx + nx_ * lat
            yyb[m_back] = cy + ny_ * lat
        scv = _moss_score(xxb, yyb)
        ok = (scv <= thr) & (~_in_log_footprint_vec(xxb, yyb, 0.34))
        for idx in np.where(ok)[0]:
            if len(tiles) >= max_tiles:
                break
            x = float(xxb[idx])
            y = float(yyb[idx])
            sc = float(scv[idx])
            mval = (thr - sc) / 0.065
            edgew = min(1.0, max(0.0, mval))
            if edgew < 0.10:
                continue
            sca = float(rng.uniform(0.80, 1.48)
                        * (0.78 + 0.22 * min(1.0, edgew * 1.3)))
            if edgew < 0.55 and rng.random() < 0.35 * (1.0 - edgew):
                continue
            rad = 0.045 * sca
            gx_i = int(math.floor(x / cell))
            gy_i = int(math.floor(y / cell))
            okn = True
            for ix in (gx_i - 1, gx_i, gx_i + 1):
                for iy in (gy_i - 1, gy_i, gy_i + 1):
                    for (ax, ay, arad) in grid.get((ix, iy), ()):
                        mind = 0.54 * (rad + arad)
                        if (x - ax) ** 2 + (y - ay) ** 2 < mind * mind:
                            okn = False
                            break
                    if not okn:
                        break
                if not okn:
                    break
            if not okn:
                continue
            grid.setdefault((gx_i, gy_i), []).append((x, y, rad))
            tiles.append([x, y, sca, edgew, rad])
    # vectorised placement heights / normals / sink
    n = len(tiles)
    if n == 0:
        return {"tiles": [], "overlay": overlay,
                "mask_coverage": info["coverage"]}
    arr = np.asarray(tiles, dtype=np.float64)
    xx, yy, sca = arr[:, 0], arr[:, 1], arr[:, 2]
    zo, _e = _moss_overlay_profile(xx, yy)
    hz = floor_height(xx, yy) + zo
    eps = 0.07
    hx = (floor_height(xx + eps, yy) - floor_height(xx - eps, yy)) \
        / (2 * eps)
    hy = (floor_height(xx, yy + eps) - floor_height(xx, yy - eps)) \
        / (2 * eps)
    nrm = np.column_stack([-hx, -hy, np.ones(n)])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    sink = rng.uniform(0.30, 0.50, n) * 0.028 * sca
    zz = hz - sink + 0.0005
    yaw = rng.uniform(0.0, 6.28, n)
    specs = []
    for k in range(n):
        specs.append({"pos": (float(xx[k]), float(yy[k]), float(zz[k])),
                      "normal": (float(nrm[k, 0]), float(nrm[k, 1]),
                                 float(nrm[k, 2])),
                      "scale": float(sca[k]), "yaw": float(yaw[k]),
                      "part": "ground"})
    # a few moss tiles right in front of the log (frames 500-545 strip)
    rng_fs = np.random.default_rng(seed + 701)
    tpts = np.empty((0, 2))
    for _c in range(9):
        cx0 = float(rng_fs.uniform(-2.55, 2.55))
        for _k in range(int(rng_fs.integers(12, 22))):
            x = cx0 + float(rng_fs.uniform(-0.24, 0.24))
            if x < LOG_X0 + 0.05 or x > LOG_X1 - 0.05:
                continue
            r = float(log_radius(x))
            yc = float(log_diag_y(x))
            depth = float(rng_fs.uniform(0.025, 0.58))
            y = yc - (r + depth)
            tpts = np.vstack([tpts, [[x, y]]])
    if len(tpts):
        eps = 0.07
        hx = (floor_height(tpts[:, 0] + eps, tpts[:, 1])
              - floor_height(tpts[:, 0] - eps, tpts[:, 1])) / (2 * eps)
        hy = (floor_height(tpts[:, 0], tpts[:, 1] + eps)
              - floor_height(tpts[:, 0], tpts[:, 1] - eps)) / (2 * eps)
        gz = floor_height(tpts[:, 0], tpts[:, 1])
        nr = np.column_stack([-hx, -hy, np.ones(len(tpts))])
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
        scf = rng_fs.uniform(0.55, 1.0, len(tpts))
        sinkf = rng_fs.uniform(0.35, 0.50, len(tpts)) * 0.028 * scf
        yawf = rng_fs.uniform(0, 6.28, len(tpts))
        for k in range(len(tpts)):
            specs.append({
                "pos": (float(tpts[k, 0]), float(tpts[k, 1]),
                        float(gz[k] - sinkf[k] + 0.001)),
                "normal": (float(nr[k, 0]), float(nr[k, 1]),
                           float(nr[k, 2])),
                "scale": float(scf[k]), "yaw": float(yawf[k]),
                "part": "ground_front"})
    return {"tiles": specs, "overlay": overlay,
            "mask_coverage": info["coverage"]}


def place_track_litter(seed=SEED + 99, n_needles=8000, n_twigs=700):
    """Dense needles/small twigs within 8 m of the camera track."""
    rng = np.random.default_rng(seed)
    pts = _track_pts()
    pp = pts[:, :2]
    out = {"needles": [], "twigs": []}

    def sample_point():
        for _try in range(20):
            k = int(rng.integers(2, len(pts) - 2))
            tg = pts[k + 2, :2] - pts[k - 2, :2]
            nrm = np.linalg.norm(tg)
            if nrm < 1e-6:
                continue
            tg = tg / nrm
            nx, ny = -tg[1], tg[0]
            lat = rng.uniform(-8.0, 8.0)
            x = float(pts[k, 0] + nx * lat + tg[0] * rng.uniform(-0.5, 0.5))
            y = float(pts[k, 1] + ny * lat + tg[1] * rng.uniform(-0.5, 0.5))
            if _in_log_footprint(x, y, 0.35):
                continue
            if float(np.hypot(pp[:, 0] - x, pp[:, 1] - y).min()) > 8.0:
                continue
            return x, y
        return None

    for _ in range(n_needles):
        p = sample_point()
        if p is None:
            continue
        x, y = p
        out["needles"].append({
            "proto": int(rng.integers(0, 4)),
            "pos": (x, y, ground_z(x, y) + 0.004),
            "yaw": rng.uniform(0, 6.28), "scale": rng.uniform(0.75, 1.25)})
    for _ in range(n_twigs):
        p = sample_point()
        if p is None:
            continue
        x, y = p
        out["twigs"].append({
            "proto": int(rng.integers(0, 3)),
            "pos": (x, y, ground_z(x, y) + 0.010),
            "yaw": rng.uniform(0, 6.28), "scale": rng.uniform(0.45, 0.95)})
    return out


def build_fallen_branches(seed=SEED + 97, n=10):
    """Fallen branches near the log: irregular barky shapes with stubs."""
    rng = np.random.default_rng(seed)
    cams = np.asarray([camera_path.state(f).position
                       for f in range(280, 881, 4)], dtype=np.float64)
    protos = []
    for i in range(3):
        L = rng.uniform(1.2, 2.4)
        rad = rng.uniform(0.045, 0.075)
        nst = 10
        us = np.linspace(0, 1, nst)
        wig = rng.uniform(0.05, 0.14)
        ph = rng.uniform(0, 6.28)
        pts = np.column_stack([
            us * L,
            wig * np.sin(math.pi * 1.3 * us + ph)
            + 0.035 * np.sin(5.0 * us + ph * 0.7),
            0.045 * np.sin(math.pi * us)
            + 0.012 * np.sin(4.5 * us + ph)])
        # slightly irregular taper/knots
        radii = rad * (1.0 - 0.52 * us) * (
            1.0 + 0.14 * np.sin(7.0 * us + ph)
            + 0.08 * np.sin(13.0 * us - ph)) + 0.006
        v, t, _ = ms._tube(pts, radii, sides=7, cap=True)
        cols = np.tile(np.array([[0.065, 0.050, 0.036, 1.0]]),
                       (len(v), 1)).astype(np.float32)
        cols[:, :3] *= rng.uniform(0.7, 1.2, (len(v), 1)).astype(np.float32)
        # a few tapering side stubs
        n_stubs = int(rng.integers(3, 5))
        off = len(v)
        for k in range(n_stubs):
            f = 0.20 + 0.62 * (k + rng.uniform(0.1, 0.8)) / n_stubs
            idx = min(nst - 1, max(0, int(round(f * (nst - 1)))))
            b0 = pts[idx]
            ang = rng.uniform(0.0, 2.0 * math.pi)
            up_bias = rng.uniform(0.05, 0.65)
            sdir = np.array([rng.uniform(0.15, 0.55),
                             math.cos(ang) * 0.85,
                             abs(math.sin(ang)) * 0.45 + up_bias])
            sdir /= max(float(np.linalg.norm(sdir)), 1e-9)
            sl = rad * rng.uniform(3.2, 6.8)
            su = np.linspace(0, 1, 5)
            sp = np.column_stack([
                b0[0] + sdir[0] * sl * su,
                b0[1] + sdir[1] * sl * su + 0.03 * np.sin(np.pi * su),
                b0[2] + sdir[2] * sl * su])
            sr = radii[idx] * 0.62 * (1.0 - su) ** 1.15 + 0.0018
            sv, st, _ = ms._tube(sp, sr, sides=5, cap=True)
            v = np.vstack([v, sv])
            t = np.vstack([t, st + off])
            off += len(sv)
            cols = np.vstack([
                cols, np.tile(np.array([[0.060, 0.046, 0.033, 1.0]]),
                              (len(sv), 1)).astype(np.float32)])
        protos.append({"verts": v, "tris": t, "colors": cols})
    inst = []
    tries = 0
    while len(inst) < n and tries < 3000:
        tries += 1
        side = -1.0 if rng.random() < 0.5 else 1.0
        x = side * rng.uniform(1.5, 8.0)
        y = rng.uniform(-6.0, 6.0)
        if _in_log_footprint(x, y, 0.6):
            continue
        if float(np.hypot(cams[:, 0] - x, cams[:, 1] - y).min()) < 0.55:
            continue
        inst.append({"proto": int(rng.integers(0, 3)),
                     "pos": (x, y, ground_z(x, y) + 0.035),
                     "yaw": rng.uniform(0, 6.28),
                     "scale": rng.uniform(0.85, 1.2)})
    return {"protos": protos, "instances": inst}


# ----------------------------------------------------------------------------
# The fallen trunk (round section 0.56-0.67 m thick, diagonal, broken end)
# ----------------------------------------------------------------------------
LOG_SIDES = 40
LOG_TOP_HALF_ANGLE = math.radians(58.0)


def log_diag_y(x):
    return LOG_DIAG_K * np.asarray(x, dtype=np.float64)


def log_radius(x):
    """Section radius along the trunk (0.28..0.335 m -> 0.56..0.67 m thick)."""
    x = np.asarray(x, dtype=np.float64)
    t = (x - LOG_X0) / (LOG_X1 - LOG_X0)
    r = 0.335 - 0.055 * t
    fade = _smoothstep(0.0, 0.35, np.abs(x) - 0.55)
    r = r + fade * (0.007 * np.sin(5.3 * x + 0.4)
                    + 0.004 * np.sin(11.1 * x - 1.2))
    return np.clip(r, 0.275, 0.340)


def log_top_height(x, y):
    """Top surface height of the round log (crest -0.0385 at origin)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = log_radius(x)
    yc = log_diag_y(x)
    zc = LOG_TOP_Z - r
    q = np.maximum(r * r - (y - yc) ** 2, 0.0)
    return zc + np.sqrt(q)


def log_surface_point(x, phi, r_off=0.0):
    x = np.asarray(x, dtype=np.float64)
    r = log_radius(x) + r_off
    yc = log_diag_y(x)
    zc = LOG_TOP_Z - log_radius(x)
    return (yc + r * np.sin(phi), zc + r * np.cos(phi))


def build_log_mesh(seed=SEED + 19):
    """Round fallen trunk from -3.1 to +2.5 m, diagonal, broken right end.

    Section radius varies 0.28-0.335 m (thickness 0.56-0.67 m).  Top cap
    carries moss substrate (mat 0), flanks dark bark (mat 1), ends cut /
    broken wood (mat 2).  The 40-sided ring puts all face normals >= 4.5 deg
    away from level, so no flat plate area exists.
    """
    rng = np.random.default_rng(seed)
    n_ring = LOG_SIDES
    phi = 2.0 * math.pi * np.arange(n_ring) / n_ring
    is_top_ring = np.abs(np.arctan2(np.sin(phi), np.cos(phi))) \
        <= LOG_TOP_HALF_ANGLE
    x_st = np.unique(np.concatenate([
        np.linspace(LOG_X0, LOG_X1, 121),
        [LOG_X0, LOG_CORE_HALF, -LOG_CORE_HALF, LOG_X1]]))
    n_st = len(x_st)
    verts = []
    cols = []
    for i, x in enumerate(x_st):
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        zc = LOG_TOP_Z - r
        for j in range(n_ring):
            xx = float(x)
            if i == n_st - 1 and x > 0:
                xx += float(rng.uniform(0.0, 0.24))
            yy = yc + r * math.sin(phi[j])
            zz = zc + r * math.cos(phi[j])
            verts.append([xx, yy, zz])
            if is_top_ring[j]:
                g = rng.uniform(0.0, 1.0)
                cols.append([0.038 + 0.040 * g, 0.070 + 0.055 * g,
                             0.019 + 0.016 * g, 1.0])
            else:
                g = rng.uniform(0.0, 1.0)
                cols.append([0.030 + 0.035 * g, 0.022 + 0.024 * g,
                             0.014 + 0.014 * g, 1.0])
    verts = np.asarray(verts, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float32)
    tris = []
    mats = []
    for i in range(n_st - 1):
        a = i * n_ring
        b = (i + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            top_face = bool(is_top_ring[j] and is_top_ring[jn])
            tris.append((a + j, b + j, a + jn))
            tris.append((b + j, b + jn, a + jn))
            mats.append(0 if top_face else 1)
            mats.append(0 if top_face else 1)
    # end caps: left clean cut, right recessed broken wood
    for end_i, sign in ((0, -1.0), (n_st - 1, 1.0)):
        a = end_i * n_ring
        xend = float(LOG_X0 if sign < 0 else LOG_X1)
        yc = float(log_diag_y(xend))
        r = float(log_radius(xend))
        zc = LOG_TOP_Z - r
        cx = LOG_X0 - 0.012 if sign < 0 else LOG_X1 - 0.02
        cy = yc
        cz = zc + (0.0 if sign < 0 else -0.03)
        ci = len(verts)
        verts = np.vstack([verts, [cx, cy, cz]])
        cols = np.vstack([cols, [[0.14, 0.095, 0.045, 1.0]]])
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            if sign > 0:
                tris.append((ci, a + jn, a + j))
            else:
                tris.append((ci, a + j, a + jn))
            mats.append(2)
    # broken splinters at the right end
    for _ in range(12):
        base_i = (n_st - 1) * n_ring + int(rng.integers(0, n_ring))
        p0 = verts[base_i]
        tip = p0 + np.array([rng.uniform(0.10, 0.32),
                             rng.uniform(-0.05, 0.05),
                             rng.uniform(-0.08, 0.08)])
        ci = len(verts)
        verts = np.vstack([verts, tip])
        cols = np.vstack([cols, [[0.15, 0.105, 0.050, 1.0]]])
        prev = (n_st - 2) * n_ring + int(rng.integers(0, n_ring))
        tris.append((ci, base_i, prev))
        mats.append(2)
    return {
        "verts": verts, "tris": np.asarray(tris, dtype=np.int32),
        "mat_ids": np.asarray(mats, dtype=np.int32),
        "colors": cols,
        "mat_keys": ["log_moss", "log_bark", "log_wood"],
    }


def build_moss_tongues(seed=SEED + 61):
    """Irregular tapering ragged moss tongues + small islands on the flanks."""
    rng = np.random.default_rng(seed)
    vs, ts, cs = [], [], []
    tongue_specs = []
    # 9 near-side tongues (phi negative), 3 far-side short mats
    for k in range(12):
        near = k < 9
        xc = LOG_X0 + 0.35 + (k + 0.5) * (LOG_X1 - LOG_X0 - 0.7) / 12.0
        xc += rng.uniform(-0.12, 0.12)
        w = rng.uniform(0.18, 0.38)
        if near:
            phi0 = math.radians(rng.uniform(-30.0, -10.0))
            phi1 = math.radians(rng.uniform(-112.0, -72.0))
        else:
            phi0 = math.radians(rng.uniform(5.0, 22.0))
            phi1 = math.radians(rng.uniform(45.0, 78.0))
        phase = rng.uniform(0.0, 6.28)
        nx, nv = 15, 14
        base = len(vs)
        for iu in range(nx):
            u = -1.0 + 2.0 * iu / (nx - 1)
            for iv in range(nv):
                v = iv / (nv - 1)
                # taper strongly toward the ragged tip; noisy width/length
                taper = (1.0 - 0.70 * v ** 1.15)
                edge_rag = (0.13 * math.sin(4.7 * v + phase)
                            * (0.35 + 0.65 * abs(u)))
                half = 0.5 * w * taper * (1.0 + edge_rag)
                xj = 0.030 * math.sin(6.5 * v + 1.2 * phase) * (0.4 + 0.6 * abs(u))
                x = xc + half * u * (1.0 + 0.07 * math.sin(9 * u + phase)) + xj
                rag = (0.26 * math.sin(3.1 * u + phase)
                       + 0.17 * math.sin(6.8 * u - 1.7 * phase)
                       + 0.10 * math.sin(12.3 * u + 0.6 * phase))
                ph_end = phi1 + (0.28 if near else 0.20) * rag * (0.55 + 0.45 * abs(u))
                ph = phi0 + (ph_end - phi0) * v
                # fractal notch near the bottom edge (occasional missing patch)
                notch = 0.08 * math.sin(8.3 * u + 4.1 * v + phase)
                ph += notch * v * (1.0 - 0.5 * v)
                roff = (0.008 + 0.006 * math.sin(3.1 * u + phase) * v
                        + 0.004 * math.sin(9.0 * v + phase)
                        + 0.003 * math.sin(15.0 * u + phase))
                yy, zz = log_surface_point(x, ph, roff)
                vs.append([x, float(yy), float(zz)])
                g = 0.45 + 0.25 * math.sin(5 * u + 4 * v + phase)
                cs.append([0.032 + 0.026 * g, 0.066 + 0.048 * g,
                           0.017 + 0.013 * g, 1.0])
        for iu in range(nx - 1):
            for iv in range(nv - 1):
                # drop a few lower-edge cells to leave ragged gaps/islands
                uu = -1.0 + 2.0 * (iu + 0.5) / (nx - 1)
                vv = (iv + 0.5) / (nv - 1)
                notch = math.sin(8.3 * uu + 4.1 * vv + phase)
                if vv > 0.68 and notch > 0.55:
                    continue
                a = base + iu * nv + iv
                b = base + (iu + 1) * nv + iv
                ts.append((a, b, a + 1))
                ts.append((b, b + 1, a + 1))
        tongue_specs.append((xc, w, near, phi0, phi1, phase))
    # small moss islands on bark between/around tongues
    for _ in range(14):
        near = rng.random() < 0.72
        xc = rng.uniform(LOG_X0 + 0.3, LOG_X1 - 0.3)
        phc = rng.uniform(math.radians(-105), math.radians(-35)) if near \
            else rng.uniform(math.radians(25), math.radians(70))
        rx = rng.uniform(0.035, 0.10)
        rp = rng.uniform(0.20, 0.55)
        ns = 10
        ph = rng.uniform(0, 6.28)
        base = len(vs)
        cx_s, cz_s = log_surface_point(xc, phc, 0.005)
        vs.append([xc, float(cx_s), float(cz_s)])
        cs.append([0.038, 0.076, 0.020, 1.0])
        for j in range(ns):
            a = 2.0 * math.pi * j / ns
            rag = 1.0 + 0.25 * math.sin(3 * a + ph) + 0.12 * math.sin(5 * a)
            x = xc + rx * rag * math.cos(a)
            phj = phc + rp * rag * math.sin(a)
            yy, zz = log_surface_point(x, phj, 0.006)
            vs.append([x, float(yy), float(zz)])
            cs.append([0.036, 0.072, 0.019, 1.0])
        for j in range(ns):
            jn = (j + 1) % ns
            ts.append((base, base + 1 + j, base + 1 + jn))
    return {
        "verts": np.asarray(vs, dtype=np.float64),
        "tris": np.asarray(ts, dtype=np.int32),
        "colors": np.asarray(cs, dtype=np.float32),
        "mat_keys": ["log_moss"],
        "tongues": tongue_specs,
    }


def build_rotten_patch(seed=SEED + 67, cx=0.48, cy_off=-0.085,
                       rx=0.085, ry=0.045):
    """Dark brown rough softly cracked rotten-wood patch, ragged edge.

    Half the old bare patch area, placed 0.48 m off the camera track
    (invisible at 45 cm and closer, visible at 1 m+).
    """
    rng = np.random.default_rng(seed)
    n_seg = 24
    n_ring = 4
    ph = rng.uniform(0.0, 6.28)
    cy = float(log_diag_y(cx)) + cy_off
    vs = []
    cs = []
    # center
    zc = float(log_top_height(cx, cy)) + 0.004
    vs.append([cx, cy, zc])
    cs.append([0.050, 0.032, 0.020, 1.0])
    for ir in range(1, n_ring + 1):
        f = ir / n_ring
        for j in range(n_seg):
            a = 2.0 * math.pi * j / n_seg
            rag = (1.0 + 0.17 * math.sin(5 * a + ph)
                   + 0.10 * math.sin(9 * a - 2 * ph)
                   + 0.05 * math.sin(13 * a + 1.7))
            x = cx + rx * f * rag * math.cos(a)
            y = cy + ry * f * rag * math.sin(a)
            # clamp onto the top surface
            yc = float(log_diag_y(x))
            rr = float(log_radius(x))
            y = max(yc - rr * 0.88, min(yc + rr * 0.88, y))
            z = float(log_top_height(x, y)) + 0.0045
            vs.append([x, y, z])
            g = 0.4 + 0.25 * math.sin(4 * a + 3 * f + ph)
            cs.append([0.045 + 0.030 * g, 0.028 + 0.022 * g,
                       0.017 + 0.012 * g, 1.0])
    tris = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((0, 1 + j, 1 + jn))
    for ir in range(n_ring - 1):
        a0 = 1 + ir * n_seg
        b0 = 1 + (ir + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((a0 + j, b0 + j, a0 + jn))
            tris.append((b0 + j, b0 + jn, a0 + jn))
    return {
        "verts": np.asarray(vs, dtype=np.float64),
        "tris": np.asarray(tris, dtype=np.int32),
        "colors": np.asarray(cs, dtype=np.float32),
        "mat_keys": ["rotten_wood"],
        "area": float(math.pi * rx * ry),
        "center": (cx, cy),
    }


def rotten_patch_clump_specs(seed=SEED + 71, cx=0.48, cy_off=-0.085,
                             rx=0.085, ry=0.045, n=22):
    rng = np.random.default_rng(seed)
    cy = float(log_diag_y(cx)) + cy_off
    ph = rng.uniform(0.0, 6.28)
    specs = []
    for k in range(n):
        a = 2.0 * math.pi * k / n + rng.uniform(-0.08, 0.08)
        rag = (1.0 + 0.17 * math.sin(5 * a + ph)
               + 0.10 * math.sin(9 * a - 2 * ph)
               + 0.05 * math.sin(13 * a + 1.7))
        x = cx + rx * 1.06 * rag * math.cos(a)
        y = cy + ry * 1.06 * rag * math.sin(a)
        yc = float(log_diag_y(x))
        rr = float(log_radius(x))
        y = max(yc - rr * 0.88, min(yc + rr * 0.88, y))
        z = float(log_top_height(x, y)) + 0.002
        specs.append((x, y, z, rng.uniform(0, 6.28),
                      rng.uniform(0.45, 0.75)))
    return specs


def log_clump_specs(seed=SEED + 23):
    """Dense moss clumps over the trunk top, tongues and ragged edges."""
    rng = np.random.default_rng(seed)
    specs = []
    # top: dense moss cover over the whole length (fills old bare patch)
    for _ in range(3600):
        x = rng.uniform(LOG_X0 + 0.06, LOG_X1 - 0.06)
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        phi = rng.uniform(-LOG_TOP_HALF_ANGLE * 0.97,
                          LOG_TOP_HALF_ANGLE * 0.97)
        y = yc + r * math.sin(phi)
        z = float(log_top_height(x, y)) - 0.003
        specs.append((x, y, z, rng.uniform(0.0, 6.28),
                      rng.uniform(0.60, 1.05)))
    # explicit dense fill around the old centre bald patch (heart area)
    for _ in range(420):
        x = rng.uniform(-0.28, 0.28)
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        y = yc + rng.uniform(-0.27, 0.27)
        if abs(y - yc) >= r * 0.96:
            continue
        z = float(log_top_height(x, y)) - 0.003
        specs.append((x, y, z, rng.uniform(0.0, 6.28),
                      rng.uniform(0.75, 1.15)))
    tinfo = build_moss_tongues(seed=SEED + 61)["tongues"]
    near_t = [t for t in tinfo if t[2]]
    far_t = [t for t in tinfo if not t[2]]
    # dense clumps on tongues + fuzzy clumps along their ragged edges
    for _ in range(1500):
        xc, w, _near, phi0, phi1, phase = near_t[
            int(rng.integers(0, len(near_t)))]
        if rng.random() < 0.62:
            # interior
            u = rng.uniform(-0.92, 0.92)
            v = rng.uniform(0.05, 0.92)
            taper = 1.0 - 0.70 * v ** 1.15
            x = xc + 0.5 * w * taper * u + 0.025 * math.sin(6.5 * v + phase)
            rag = (0.26 * math.sin(3.1 * u + phase)
                   + 0.17 * math.sin(6.8 * u - 1.7 * phase))
            phi = phi0 + (phi1 + 0.28 * rag - phi0) * v
        else:
            # edge: sides and ragged bottom
            if rng.random() < 0.5:
                v = rng.uniform(0.0, 0.95)
                u = 1.0 if rng.random() < 0.5 else -1.0
                u += rng.uniform(-0.12, 0.12)
                taper = 1.0 - 0.70 * v ** 1.15
                x = xc + 0.5 * w * taper * u
                rag = (0.26 * math.sin(3.1 * u + phase)
                       + 0.17 * math.sin(6.8 * u - 1.7 * phase))
                phi = phi0 + (phi1 + 0.28 * rag - phi0) * v
            else:
                u = rng.uniform(-1.0, 1.0)
                v = rng.uniform(0.88, 1.06)
                taper = 1.0 - 0.70 * min(1.0, v) ** 1.15
                x = xc + 0.5 * w * taper * u
                rag = (0.26 * math.sin(3.1 * u + phase)
                       + 0.17 * math.sin(6.8 * u - 1.7 * phase))
                phi = phi0 + (phi1 + 0.28 * rag - phi0) * v
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        if abs(x - 0.48) < 0.11 and phi < -0.1:
            continue
        roff = rng.uniform(0.006, 0.020)
        y = yc + (r + roff) * math.sin(phi)
        z = (LOG_TOP_Z - r) + (r + roff) * math.cos(phi)
        specs.append((x, y, z, rng.uniform(0.0, 6.28),
                      rng.uniform(0.48, 0.82)))
    for _ in range(280):
        xc, w, _near, phi0, phi1, _phase = far_t[
            int(rng.integers(0, len(far_t)))]
        x = xc + rng.uniform(-0.45, 0.45) * w
        v = rng.uniform(0.05, 0.94)
        phi = phi0 + (phi1 - phi0) * v
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        roff = rng.uniform(0.006, 0.016)
        y = yc + (r + roff) * math.sin(phi)
        z = (LOG_TOP_Z - r) + (r + roff) * math.cos(phi)
        specs.append((x, y, z, rng.uniform(0.0, 6.28),
                      rng.uniform(0.48, 0.80)))
    return specs


def log_report(mesh=None):
    """Print section radius profile and largest level (<3 deg) flat area."""
    if mesh is None:
        mesh = build_log_mesh()
    xs = np.linspace(LOG_X0, LOG_X1, 9)
    radii = log_radius(xs)
    print("[log] length %.2f m (x %.2f..%.2f), centreline y=%.3f*x"
          % (LOG_X1 - LOG_X0, LOG_X0, LOG_X1, LOG_DIAG_K))
    print("[log] section radius along length: " + ", ".join(
        "x=%+.2f r=%.3f (thick %.3f)" % (x, r, 2 * r)
        for x, r in zip(xs, radii)))
    print("[log] thickness range %.3f..%.3f m (target 0.55..0.70)"
          % (2 * float(radii.min()), 2 * float(radii.max())))
    v = mesh["verts"]
    t = mesh["tris"]
    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.linalg.norm(n, axis=1)
    nz = np.abs(n[:, 2]) / np.maximum(2.0 * area, 1e-12)
    level = nz >= math.cos(math.radians(3.0))
    flat_area = float(area[level].sum())
    # connected near-level patch area (largest component via adjacency)
    print("[log] largest flat area within 3 deg of level: %.4f m2 "
        "(fail if > 0.05 m2)" % flat_area)
    print("[log] tris=%d verts=%d section sides=%d"
          % (len(t), len(v), LOG_SIDES))
    return {"radius_min": float(radii.min()), "radius_max": float(radii.max()),
            "flat_area": flat_area, "length": LOG_X1 - LOG_X0}


def ground_clump_specs(ground, seed=SEED + 29, total=1200):
    rng = np.random.default_rng(seed)
    areas = np.array([p["rx"] * p["ry"] for p in ground["patches"]])
    probs = areas / areas.sum()
    specs = []
    counts = np.maximum(12, (probs * total).astype(int))
    for p, n in zip(ground["patches"], counts):
        ca, sa = math.cos(p["ang"]), math.sin(p["ang"])
        for _ in range(int(n)):
            rr = math.sqrt(rng.random()) * 0.95
            th = rng.uniform(0.0, 2.0 * math.pi)
            lx = p["rx"] * rr * math.cos(th)
            ly = p["ry"] * rr * math.sin(th)
            x = p["x"] + lx * ca - ly * sa
            y = p["y"] + lx * sa + ly * ca
            z = ground_z(x, y) + 0.028 * (1.0 - rr * rr) + 0.005
            specs.append((x, y, z, rng.uniform(0.0, 6.28),
                          rng.uniform(0.9, 1.65)))
    return specs


# ----------------------------------------------------------------------------
# Litter: needles, twigs, cones, dead leaves, stones, roots
# ----------------------------------------------------------------------------
def _needle_proto(index, seed):
    rng = np.random.default_rng(seed + index * 7)
    L = rng.uniform(0.045, 0.085)
    w = rng.uniform(0.0012, 0.0017)
    n = 4
    vs = []
    for k in range(n + 1):
        f = k / n
        taper = max(0.15, math.sin(math.pi * (0.08 + 0.84 * f)) ** 0.5)
        x = f * L
        y = 0.008 * math.sin(math.pi * f + rng.uniform(-0.2, 0.2))
        z = 0.003 * math.sin(math.pi * f)
        hw = w * taper
        vs.extend([[x, y - hw, z], [x, y + hw, z]])
    vs = np.asarray(vs, dtype=np.float64)
    ts = []
    for k in range(n):
        a = k * 2
        b = (k + 1) * 2
        ts.append((a, b, a + 1))
        ts.append((a + 1, b, b + 1))
    cols = np.tile(np.array([[0.12, 0.075, 0.035, 1.0]]),
                   (len(vs), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.65, 1.15, (len(vs), 1)).astype(np.float32)
    return {"verts": vs, "tris": np.asarray(ts, dtype=np.int32),
            "colors": cols, "mat_keys": ["litter_needle"]}


def _twig_proto(index, seed):
    """Small clean flat twig lying on the ground (no loop/self-shadow)."""
    rng = np.random.default_rng(seed + index * 11)
    L = rng.uniform(0.22, 0.62)
    n = 6
    us = np.linspace(0, 1, n + 1)
    rad0 = rng.uniform(0.004, 0.008)
    cents = np.column_stack([
        us * L,
        rng.uniform(-0.025, 0.025) * np.sin(math.pi * us),
        rad0 * 0.75 + 0.004 * np.sin(math.pi * us)])
    radii = rad0 * (1.0 - 0.55 * us) + 0.0018
    v, t, ts = ms._tube(cents, radii, sides=5, cap=True)
    # small in-plane fork (flat, low)
    b0 = cents[n // 2]
    ang = rng.uniform(-0.9, 0.9)
    b1 = b0 + np.array([L * 0.16 * math.cos(ang),
                        L * 0.16 * math.sin(ang), 0.0])
    sv, st, _ = ms._tube(np.array([b0, b1]),
                         np.array([rad0 * 0.55, 0.0014]),
                         sides=4, cap=True)
    base = len(v)
    v = np.vstack([v, sv])
    t = np.vstack([t, st + base])
    cols = np.tile(np.array([[0.105, 0.080, 0.056, 1.0]]),
                   (len(v), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.75, 1.18, (len(v), 1)).astype(np.float32)
    return {"verts": v, "tris": t, "colors": cols,
            "mat_keys": ["litter_twig"], "length": L}


def _cone_proto(index, seed):
    rng = np.random.default_rng(seed + index * 13)
    L = rng.uniform(0.045, 0.075)
    R = rng.uniform(0.018, 0.028)
    sides = 8
    rings = 8
    vs = []
    for k in range(rings):
        f = k / (rings - 1)
        z = f * L
        rad = R * math.sin(math.pi * (0.12 + 0.86 * f)) ** 0.75
        rad *= 0.86 + 0.18 * (k % 2)
        for j in range(sides):
            a = 2.0 * math.pi * j / sides
            vs.append([rad * math.cos(a), rad * math.sin(a), z])
    vs = np.asarray(vs, dtype=np.float64)
    ts = []
    for k in range(rings - 1):
        a = k * sides
        b = (k + 1) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            ts.append((a + j, b + j, a + jn))
            ts.append((b + j, b + jn, a + jn))
    # cap tips
    ci0 = len(vs)
    vs = np.vstack([vs, [0, 0, 0], [rng.uniform(-0.005, 0.005),
                                     rng.uniform(-0.005, 0.005), L * 1.04]])
    for j in range(sides):
        jn = (j + 1) % sides
        ts.append((ci0, jn, j))
        last = (rings - 1) * sides
        ts.append((ci0 + 1, last + j, last + jn))
    cols = np.tile(np.array([[0.085, 0.060, 0.033, 1.0]]),
                   (len(vs), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.75, 1.15, (len(vs), 1)).astype(np.float32)
    return {"verts": vs, "tris": np.asarray(ts, dtype=np.int32),
            "colors": cols, "mat_keys": ["litter_cone"]}


def _dead_leaf_proto(index, seed):
    rng = np.random.default_rng(seed + index * 17)
    L = rng.uniform(0.045, 0.085)
    W = rng.uniform(0.025, 0.045)
    n_u = 5
    fs = np.linspace(-1.0, 1.0, 5)
    us = np.arange(1, n_u, dtype=np.float64) / n_u
    rows = []
    for u in us:
        hw = 0.5 * W * math.sin(math.pi * (0.08 + 0.84 * u)) ** 0.7
        row = []
        for f in fs:
            x = u * L
            y = f * hw
            z = (0.35 * W * abs(f) ** 2
                 + 0.25 * W * math.sin(2 * math.pi * 1.7 * u + 0.4) * abs(f))
            row.append([x, y, z])
        rows.append(np.asarray(row))
    vs = np.vstack([[[0, 0, 0]]] + rows + [[[L, 0, 0.01]]])
    ts = []
    for j in range(4):
        ts.append((0, 1 + j + 1, 1 + j))
    for k in range(len(us) - 1):
        a = 1 + k * 5
        b = 1 + (k + 1) * 5
        for j in range(4):
            ts.append((a + j, b + j, a + j + 1))
            ts.append((b + j, b + j + 1, a + j + 1))
    tip = len(vs) - 1
    last = 1 + (len(us) - 1) * 5
    for j in range(4):
        ts.append((last + j, tip, last + j + 1))
    cols = np.tile(np.array([[0.13, 0.085, 0.035, 1.0]]),
                   (len(vs), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.7, 1.2, (len(vs), 1)).astype(np.float32)
    return {"verts": vs, "tris": np.asarray(ts, dtype=np.int32),
            "colors": cols, "mat_keys": ["litter_leaf"]}


def _stone_proto(index, seed):
    rng = np.random.default_rng(seed + index * 19)
    n_lat = 5
    n_lon = 9
    vs = []
    for i in range(n_lat):
        th = math.pi * (i + 0.5) / n_lat
        for j in range(n_lon):
            ph = 2.0 * math.pi * j / n_lon
            rr = 1.0 + 0.16 * math.sin(3 * ph + i) * math.cos(2 * th + ph)
            x = rr * math.sin(th) * math.cos(ph)
            y = rr * math.sin(th) * math.sin(ph) * rng.uniform(0.8, 1.15)
            z = rr * math.cos(th) * 0.62
            vs.append([x, y, z])
    vs = np.asarray(vs, dtype=np.float64)
    ts = []
    for i in range(n_lat - 1):
        a = i * n_lon
        b = (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            ts.append((a + j, b + j, a + jn))
            ts.append((b + j, b + jn, a + jn))
    cols = np.tile(np.array([[0.095, 0.090, 0.080, 1.0]]),
                   (len(vs), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.7, 1.25, (len(vs), 1)).astype(np.float32)
    return {"verts": vs, "tris": np.asarray(ts, dtype=np.int32),
            "colors": cols, "mat_keys": ["stone"]}


def _bark_flake_proto(index, seed):
    rng = np.random.default_rng(seed + index * 17)
    L = rng.uniform(0.035, 0.075)
    W = L * rng.uniform(0.35, 0.55)
    vs = [[0.0, 0.0, 0.0], [L, 0.0, 0.004],
          [L * 0.5, W * 0.5, 0.006], [L * 0.5, -W * 0.5, 0.005],
          [L * 0.22, W * 0.38, 0.004], [L * 0.78, -W * 0.35, 0.004]]
    ts = [(0, 2, 4), (0, 5, 3), (2, 1, 4), (2, 5, 1),
          (5, 3, 1), (0, 4, 2), (0, 3, 5)]
    vs = np.asarray(vs, dtype=np.float64)
    cols = np.tile(np.array([[0.085, 0.062, 0.042, 1.0]]),
                   (len(vs), 1)).astype(np.float32)
    cols[:, :3] *= rng.uniform(0.7, 1.2, (len(vs), 1)).astype(np.float32)
    return {"verts": vs, "tris": np.asarray(ts, dtype=np.int32),
            "colors": cols, "mat_keys": ["litter_twig"]}


def build_needle_clump_protos(seed=SEED + 151, n_protos=6):
    """6 needle clump prototypes: 40-60 needles each, ~12 cm wide."""
    protos = []
    for pi in range(n_protos):
        rng = np.random.default_rng(seed + pi * 19)
        n_needles = int(rng.integers(40, 61))
        vs, ts, cs = [], [], []
        for k in range(n_needles):
            L = rng.uniform(0.040, 0.062)
            rmax = max(0.006, 0.058 - 0.5 * L)
            r0 = math.sqrt(rng.random()) * rmax
            a0 = rng.uniform(0.0, 6.28)
            cx, cy = r0 * math.cos(a0), r0 * math.sin(a0)
            ang = a0 + rng.uniform(-0.55, 0.55)
            dx, dy = math.cos(ang), math.sin(ang)
            w = rng.uniform(0.0012, 0.0017)
            z0 = rng.uniform(0.002, 0.008)
            bend = rng.uniform(-0.006, 0.006)
            p0 = (cx - dx * 0.5 * L, cy - dy * 0.5 * L, z0)
            p1 = (cx + bend * dy, cy - bend * dx, z0 + rng.uniform(0.002, 0.006))
            p2 = (cx + dx * 0.5 * L, cy + dy * 0.5 * L, z0 + rng.uniform(0.001, 0.004))
            nx_, ny_ = -dy, dx
            base = len(vs)
            for (px, py, pz), f in ((p0, 0.25), (p1, 1.0), (p2, 0.20)):
                ww = w * f
                vs.append([px + nx_ * ww, py + ny_ * ww, pz])
                vs.append([px - nx_ * ww, py - ny_ * ww, pz])
            ts.extend([(base + 0, base + 2, base + 1),
                       (base + 1, base + 2, base + 3),
                       (base + 2, base + 4, base + 3),
                       (base + 3, base + 4, base + 5)])
            gg = rng.uniform(0.75, 1.15)
            cc = np.array([[0.112 * gg, 0.075 * gg, 0.042 * gg, 1.0]],
                          dtype=np.float32)
            cs.append(np.tile(cc, (6, 1)))
        vv = np.vstack([np.asarray(vs, dtype=np.float64)])
        protos.append({
            "verts": vv, "tris": np.asarray(ts, dtype=np.int32),
            "colors": np.vstack(cs), "mat_keys": ["litter_needle"],
            "n_needles": n_needles, "width": 0.12})
    return protos


def _sample_litter_positions(rng, n, near_frac=0.75, track_r=7.0,
                             far_r=25.0, non_moss_bias=0.0):
    """Vectorised positions near the camera track / farther out to 25 m."""
    pts, cum, tang, normals, L = _track_curve()
    n_near = int(round(n * near_frac))
    info = _moss_band_info()
    thr = info["threshold"]
    xs, ys = [], []
    tries = 0
    while len(xs) < n and tries < 40:
        tries += 1
        need = n - len(xs)
        b = max(2000, need * 4)
        bn = min(b, max(0, n_near - len(xs)))
        bf = b - bn
        if bn > 0:
            n_cap = int(0.42 * bn)
            n_strip = bn - n_cap
            sv = rng.uniform(0.0, L, n_strip)
            lat = rng.uniform(-track_r, track_r, n_strip)
            cx, cy, nx_, ny_ = _track_pos(sv)
            sx = cx + nx_ * lat
            sy = cy + ny_ * lat
            # dense cap around the end of the track (behind the log)
            endx, endy = float(pts[-1, 0]), float(pts[-1, 1])
            ang = rng.uniform(0.0, 6.28, n_cap)
            rr = np.sqrt(rng.random(n_cap)) * track_r
            cxp = endx + rr * np.cos(ang)
            cyp = endy + rr * np.sin(ang)
            xx = np.concatenate([sx, cxp])
            yy = np.concatenate([sy, cyp])
        else:
            xx = np.empty(0)
            yy = np.empty(0)
        if bf > 0:
            ang = rng.uniform(0.0, 6.28, bf)
            rr = rng.uniform(track_r, far_r, bf)
            fx = rr * np.cos(ang)
            fy = rr * np.sin(ang)
            fx = np.where(np.abs(fx) <= 25.0, fx, np.sign(fx) * 25.0)
            fy = np.where(np.abs(fy) <= 25.0, fy, np.sign(fy) * 25.0)
            xx = np.concatenate([xx, fx])
            yy = np.concatenate([yy, fy])
        if len(xx) == 0:
            break
        ok = ~_in_log_footprint_vec(xx, yy, 0.32)
        if non_moss_bias > 0.0:
            sc = _moss_score(xx, yy)
            is_moss = sc <= thr
            keep = (~is_moss) | (rng.random(len(xx)) >= non_moss_bias)
            ok &= keep
        for x, y in zip(xx[ok], yy[ok]):
            if len(xs) >= n:
                break
            xs.append(float(x))
            ys.append(float(y))
    if not xs:
        return []
    xx = np.asarray(xs)
    yy = np.asarray(ys)
    eps = 0.07
    hx = (floor_height(xx + eps, yy) - floor_height(xx - eps, yy)) \
        / (2 * eps)
    hy = (floor_height(xx, yy + eps) - floor_height(xx, yy - eps)) \
        / (2 * eps)
    gz = floor_height(xx, yy)
    nrm = np.column_stack([-hx, -hy, np.ones(len(xx))])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return [(float(xx[i]), float(yy[i]), float(gz[i]),
             float(nrm[i, 0]), float(nrm[i, 1]), float(nrm[i, 2]))
            for i in range(len(xx))]


def build_forest_litter(seed=SEED + 157):
    """Litter: needle clumps (60k+ needles), twigs, leaves/flakes, cones."""
    rng = np.random.default_rng(seed)
    needle_protos = build_needle_clump_protos(seed + 1)
    twig_protos = [_twig_proto(i, seed + 3) for i in range(6)]
    leaf_protos = [_dead_leaf_proto(i, seed + 5) for i in range(3)]
    bark_protos = [_bark_flake_proto(i, seed + 7) for i in range(3)]
    cone_protos = [_cone_proto(i, seed + 9) for i in range(2)]
    # ~12500 clumps * 40-60 needles = 500k+ needles (requirement 60k+)
    n_clump_near = 32000
    n_clump_far = 4500
    pos_near = _sample_litter_positions(rng, n_clump_near, near_frac=1.0,
                                         non_moss_bias=0.90)
    pos_far = _sample_litter_positions(rng, n_clump_far, near_frac=0.0)
    all_pos = pos_near + pos_far
    needle_inst = []
    total_needles = 0
    for (x, y, z, nx_, ny_, nz_) in all_pos:
        pi = int(rng.integers(0, len(needle_protos)))
        needle_inst.append({
            "proto": pi, "pos": (x, y, z + 0.002),
            "normal": (nx_, ny_, nz_),
            "yaw": float(rng.uniform(0, 6.28)),
            "scale": float(rng.uniform(0.95, 1.35))})
        total_needles += needle_protos[pi]["n_needles"]
    twig_inst = []
    for (x, y, z, nx_, ny_, nz_) in _sample_litter_positions(
            rng, 1445, near_frac=0.72):
        twig_inst.append({
            "proto": int(rng.integers(0, len(twig_protos))),
            "pos": (x, y, z + 0.004), "normal": (nx_, ny_, nz_),
            "yaw": float(rng.uniform(0, 6.28)),
            "scale": float(rng.uniform(0.80, 1.25))})
    leaf_inst, flake_inst = [], []
    for (x, y, z, nx_, ny_, nz_) in _sample_litter_positions(
            rng, 350, near_frac=0.72):
        leaf_inst.append({
            "proto": int(rng.integers(0, len(leaf_protos))),
            "pos": (x, y, z + 0.004), "normal": (nx_, ny_, nz_),
            "yaw": float(rng.uniform(0, 6.28)),
            "scale": float(rng.uniform(0.75, 1.25))})
    for (x, y, z, nx_, ny_, nz_) in _sample_litter_positions(
            rng, 250, near_frac=0.72):
        flake_inst.append({
            "proto": int(rng.integers(0, len(bark_protos))),
            "pos": (x, y, z + 0.004), "normal": (nx_, ny_, nz_),
            "yaw": float(rng.uniform(0, 6.28)),
            "scale": float(rng.uniform(0.75, 1.25))})
    cone_inst = []
    for (x, y, z, nx_, ny_, nz_) in _sample_litter_positions(
            rng, 150, near_frac=0.70):
        cone_inst.append({
            "proto": int(rng.integers(0, len(cone_protos))),
            "pos": (x, y, z + 0.006), "normal": (nx_, ny_, nz_),
            "yaw": float(rng.uniform(0, 6.28)),
            "scale": float(rng.uniform(0.8, 1.3))})
    # dense needles/twigs in the strip right in front of the log
    rng_f = np.random.default_rng(seed + 709)
    fpts = []
    n_fclump = 280
    for _ in range(n_fclump):
        x = float(rng_f.uniform(-2.8, 2.8))
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        depth = float(rng_f.uniform(0.015, 0.90))
        fpts.append((x, yc - (r + depth)))
    for _ in range(55):
        x = float(rng_f.uniform(-2.8, 2.8))
        r = float(log_radius(x))
        yc = float(log_diag_y(x))
        depth = float(rng_f.uniform(0.02, 0.85))
        fpts.append((x, yc - (r + depth)))
    if fpts:
        xx = np.asarray([p[0] for p in fpts])
        yy = np.asarray([p[1] for p in fpts])
        eps = 0.07
        hx = (floor_height(xx + eps, yy) - floor_height(xx - eps, yy)) \
            / (2 * eps)
        hy = (floor_height(xx, yy + eps) - floor_height(xx, yy - eps)) \
            / (2 * eps)
        gz = floor_height(xx, yy)
        nr = np.column_stack([-hx, -hy, np.ones(len(xx))])
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
        for i in range(n_fclump):
            pi = int(rng_f.integers(0, len(needle_protos)))
            needle_inst.append({
                "proto": pi,
                "pos": (float(xx[i]), float(yy[i]), float(gz[i] + 0.002)),
                "normal": (float(nr[i, 0]), float(nr[i, 1]),
                           float(nr[i, 2])),
                "yaw": float(rng_f.uniform(0, 6.28)),
                "scale": float(rng_f.uniform(0.95, 1.35))})
            total_needles += needle_protos[pi]["n_needles"]
        for i in range(n_fclump, len(fpts)):
            twig_inst.append({
                "proto": int(rng_f.integers(0, len(twig_protos))),
                "pos": (float(xx[i]), float(yy[i]), float(gz[i] + 0.004)),
                "normal": (float(nr[i, 0]), float(nr[i, 1]),
                           float(nr[i, 2])),
                "yaw": float(rng_f.uniform(0, 6.28)),
                "scale": float(rng_f.uniform(0.80, 1.25))})
    return {
        "protos": {"needle_clumps": needle_protos, "twigs": twig_protos,
                   "dead_leaves": leaf_protos, "bark_flakes": bark_protos,
                   "cones": cone_protos},
        "instances": {"needle_clumps": needle_inst, "twigs": twig_inst,
                      "dead_leaves": leaf_inst, "bark_flakes": flake_inst,
                      "cones": cone_inst},
        "counts": {
            "needle_clump_instances": len(needle_inst),
            "needles_total": total_needles,
            "twigs": len(twig_inst),
            "dead_leaves": len(leaf_inst),
            "bark_flakes": len(flake_inst),
            "cones": len(cone_inst)},
    }


def visible_ground_coverage(tile_specs, litter, frames=(380, 440, 500),
                            max_dist=7.0):
    """Share of visible ground within max_dist covered by tiles or litter."""
    centers = []
    radii = []
    for sp in tile_specs:
        centers.append(sp["pos"][:2])
        radii.append(0.045 * sp["scale"] * 0.95)
    for k, rfac in (("needle_clumps", 0.064), ("twigs", 0.055),
                    ("dead_leaves", 0.045), ("bark_flakes", 0.045),
                    ("cones", 0.035)):
        for inst in litter["instances"].get(k, []):
            centers.append(inst["pos"][:2])
            radii.append(rfac * inst.get("scale", 1.0))
    if not centers:
        return {f: 0.0 for f in frames}
    cen = np.asarray(centers, dtype=np.float64)
    rad = np.asarray(radii, dtype=np.float64)
    cell = 0.16
    grid = {}
    for i, (c, r) in enumerate(zip(cen, rad)):
        k = (int(math.floor(c[0] / cell)), int(math.floor(c[1] / cell)))
        grid.setdefault(k, []).append(i)
    out = {}
    xs = np.arange(20.0, 1280.0, 24.0)
    ys = np.arange(110.0, 720.0, 21.0)
    gx, gy = np.meshgrid(xs, ys)
    for fr in frames:
        st = camera_path.state(fr)
        pos = np.asarray(st.position, dtype=np.float64)
        aim = np.asarray(st.aim, dtype=np.float64)
        aim /= np.linalg.norm(aim)
        right = np.cross(aim, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, aim)
        f = float(st.focal_length)
        sw = float(camera_path.SENSOR_WIDTH_MM)
        sh = sw * 720.0 / 1280.0
        nx = gx.ravel() / 1280.0 * 2.0 - 1.0
        ny = -(gy.ravel() / 720.0 * 2.0 - 1.0)
        rd = (aim[None, :] * f
              + right[None, :] * (nx[:, None] * sw / 2.0)
              + up[None, :] * (ny[:, None] * sh / 2.0))
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-9)
        m = rd[:, 2] < -0.015
        rd = rd[m]
        if len(rd) == 0:
            out[fr] = 0.0
            continue
        t = (pos[2] + 0.55) / np.maximum(-rd[:, 2], 1e-4)
        for _ in range(5):
            hx = pos[0] + rd[:, 0] * t
            hy = pos[1] + rd[:, 1] * t
            gz = floor_height(hx, hy)
            t = (pos[2] - gz) / np.maximum(-rd[:, 2], 1e-4)
        hx = pos[0] + rd[:, 0] * t
        hy = pos[1] + rd[:, 1] * t
        dist = np.hypot(hx - pos[0], hy - pos[1])
        vis = (dist <= max_dist) & (t > 0) \
            & (~_in_log_footprint_vec(hx, hy, 0.32))
        hx, hy = hx[vis], hy[vis]
        tot = len(hx)
        hitc = 0
        for x, y in zip(hx, hy):
            kx, ky = int(math.floor(x / cell)), int(math.floor(y / cell))
            hit = False
            for ix in range(kx - 1, kx + 2):
                for iy in range(ky - 1, ky + 2):
                    for idx in grid.get((ix, iy), ()):
                        dx = cen[idx, 0] - x
                        dy = cen[idx, 1] - y
                        if dx * dx + dy * dy <= rad[idx] * rad[idx]:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                hitc += 1
        out[fr] = hitc / max(1, tot)
    return out


# ----------------------------------------------------------------------------
# Extra distant trunks / young trees (25..60 m) to close the horizon
# ----------------------------------------------------------------------------
def build_litter(seed=SEED + 31, n_needles=4200, n_twigs=320,
                 n_cones=160, n_dead=260, n_stones=16,
                 include_litter=True, include_stones=True):
    """Legacy litter helper (floor_render now uses build_forest_litter)."""
    rng = np.random.default_rng(seed)
    protos = {}
    inst = {}
    if include_litter:
        protos.update({
            "needles": [_needle_proto(i, seed) for i in range(4)],
            "twigs": [_twig_proto(i, seed) for i in range(3)],
            "cones": [_cone_proto(i, seed) for i in range(2)],
            "dead_leaves": [_dead_leaf_proto(i, seed) for i in range(3)],
        })
        inst.update({"needles": [], "twigs": [], "cones": [],
                     "dead_leaves": []})
        for i in range(n_needles):
            x, y = rng.uniform(-18, 18), rng.uniform(-18, 18)
            inst["needles"].append({"proto": int(rng.integers(0, 4)),
                                    "pos": (x, y, ground_z(x, y) + 0.004),
                                    "yaw": rng.uniform(0, 6.28),
                                    "scale": rng.uniform(0.8, 1.3)})
        for i in range(n_twigs):
            x, y = rng.uniform(-18, 18), rng.uniform(-18, 18)
            inst["twigs"].append({"proto": int(rng.integers(0, 3)),
                                  "pos": (x, y, ground_z(x, y) + 0.008),
                                  "yaw": rng.uniform(0, 6.28),
                                  "scale": rng.uniform(0.5, 1.2)})
        for i in range(n_cones):
            x, y = rng.uniform(-18, 18), rng.uniform(-18, 18)
            inst["cones"].append({"proto": int(rng.integers(0, 2)),
                                  "pos": (x, y, ground_z(x, y) + 0.012),
                                  "yaw": rng.uniform(0, 6.28),
                                  "scale": rng.uniform(0.8, 1.35)})
        for i in range(n_dead):
            x, y = rng.uniform(-18, 18), rng.uniform(-18, 18)
            inst["dead_leaves"].append({"proto": int(rng.integers(0, 3)),
                                        "pos": (x, y, ground_z(x, y) + 0.008),
                                        "yaw": rng.uniform(0, 6.28),
                                        "scale": rng.uniform(0.7, 1.25)})
    if include_stones:
        rng_s = np.random.default_rng(seed + 131)
        protos["stones"] = [_stone_proto(i, seed) for i in range(3)]
        inst["stones"] = []
        for i in range(n_stones):
            sc = rng_s.uniform(0.22, 0.60)
            x, y = float(rng_s.uniform(-12, 12)), float(rng_s.uniform(-12, 12))
            for _t in range(30):
                x = float(rng_s.uniform(-12, 12))
                y = float(rng_s.uniform(-12, 12))
                if abs(x) < 2.7 and abs(y) < 0.7:
                    continue
                if abs(y) > 0.7 or abs(x) > 2.7:
                    break
            inst["stones"].append({"proto": int(rng_s.integers(0, 3)),
                                   "pos": (x, y, ground_z(x, y) + sc * 0.22),
                                   "yaw": rng_s.uniform(0, 6.28),
                                   "scale": sc})
    return {"protos": protos, "instances": inst}


def build_roots(seed=SEED + 37):
    """Exposed roots running over the ground near the log / trees."""
    rng = np.random.default_rng(seed)
    parts = []
    centres = [(-2.2, 0.5), (2.3, -0.4), (-1.2, -0.8), (1.4, 0.9),
               (-3.0, -1.2), (3.2, 1.3), (-0.8, 2.4), (1.0, -2.6),
               (-4.5, 2.0), (4.8, -2.2), (-2.5, 3.5), (2.8, 3.1)]
    for (cx, cy) in centres:
        for _ in range(int(rng.integers(1, 3))):
            ang = rng.uniform(0, 2 * math.pi)
            L = rng.uniform(0.6, 1.8)
            us = np.linspace(0, 1, 7)
            bend = rng.uniform(-0.35, 0.35)
            pts = np.asarray([[cx + L * u * math.cos(ang + bend * u),
                               cy + L * u * math.sin(ang + bend * u),
                               ground_z(cx + L * u * math.cos(ang + bend * u),
                                        cy + L * u * math.sin(ang + bend * u))
                               + 0.035 * (1 - u * 0.7)]
                              for u in us])
            rad = 0.045 * (1 - 0.65 * us) + 0.012
            v, t, _ = ms._tube(pts, rad, sides=6, cap=True)
            parts.append((v, t))
    vs, ts, off = [], [], 0
    for v, t in parts:
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    vv = np.vstack(vs)
    cols = np.tile(np.array([[0.085, 0.060, 0.036, 1.0]]),
                   (len(vv), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.7, 1.15, (len(vv), 1)).astype(np.float32)
    return {"verts": vv, "tris": np.vstack(ts), "colors": cols,
            "mat_keys": ["litter_root"]}


def _leaflet_mesh(length, width, n_lobes=2):
    us = np.array([0.0, 0.28, 0.52, 0.76, 1.0])
    ws = np.array([0.10, 0.46, 0.24, 0.36, 0.0]) * width
    zs = np.array([0.0, 0.05, 0.02, 0.04, 0.0]) * length
    verts = [[0.0, 0.0, 0.0]]
    for i in range(1, len(us) - 1):
        verts.append([us[i] * length, 0.0, zs[i]])
    verts.append([length, 0.0, 0.0])
    nseg = len(us) - 1
    up_start = len(verts)
    for i in range(1, nseg):
        verts.append([us[i] * length, ws[i], zs[i]])
    dn_start = len(verts)
    for i in range(1, nseg):
        verts.append([us[i] * length, -ws[i], zs[i]])
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for side, start in ((1, up_start), (-1, dn_start)):
        tris.append((0, 1, start))
        for i in range(nseg - 2):
            m0, m1 = 1 + i, 2 + i
            e0, e1 = start + i, start + i + 1
            if side > 0:
                tris.extend([(m0, e0, m1), (m1, e0, e1)])
            else:
                tris.extend([(m0, m1, e0), (m1, e1, e0)])
        tip = nseg - 1
        m_last = 1 + (nseg - 2)
        e_last = start + (nseg - 2)
        if side > 0:
            tris.append((m_last, e_last, tip))
        else:
            tris.append((m_last, tip, e_last))
    return verts, np.asarray(tris, dtype=np.int32)


def _fern_frond(L, H, yaw, tilt, rng):
    n_st = 13
    ts = np.linspace(0.0, 1.0, n_st)
    ca, sa = math.cos(yaw), math.sin(yaw)
    ct, stl = math.cos(tilt), math.sin(tilt)
    pts = []
    for t in ts:
        reach = L * (0.08 + 0.92 * t)
        z = H * math.sin(math.pi * (0.08 + 0.72 * t)) + 0.02
        z -= 0.38 * H * max(0.0, t - 0.58) ** 1.35
        y2 = -z * stl * 0.15
        z2 = z * ct
        pts.append([reach * ca - y2 * sa, reach * sa + y2 * ca, z2])
    pts = np.asarray(pts)
    rad = 0.007 * (1.0 - 0.80 * ts) + 0.0022
    rachis_v, rachis_t, _ = ms._tube(pts, rad, sides=5, cap=True)
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    parts_v = [rachis_v]
    parts_t = [rachis_t]
    off = len(rachis_v)
    cols_list = [np.tile(np.array([[0.075, 0.145, 0.028, 1.0]]),
                         (len(rachis_v), 1)).astype(np.float32)]
    n_pairs = int(rng.integers(28, 37))
    llen_max = rng.uniform(0.072, 0.092)
    for k in range(n_pairs):
        t = 0.055 + 0.93 * (k + 0.5) / n_pairs
        idx = t * (n_st - 1)
        i0 = min(n_st - 2, int(idx))
        f = idx - i0
        p = pts[i0] * (1 - f) + pts[i0 + 1] * f
        tg = tang[i0] * (1 - f) + tang[i0 + 1] * f
        tg /= max(float(np.linalg.norm(tg)), 1e-9)
        side = np.cross(tg, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(side) < 1e-6:
            side = np.array([1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        up2 = np.cross(side, tg)
        up2 /= max(float(np.linalg.norm(up2)), 1e-9)
        profile = math.sin(math.pi * min(1.0, 0.08 + 0.86 * t)) ** 0.62
        profile *= max(0.06, 1.0 - 0.90 * t ** 1.45)
        llen = llen_max * profile + 0.004
        spacing = (L * 0.92) / max(n_pairs - 1, 1)
        lwid = spacing * 1.18
        for sgn in (-1.0, 1.0):
            ldir = (side * sgn * 0.93 + tg * 0.36
                    + up2 * rng.uniform(0.03, 0.10))
            ldir /= max(float(np.linalg.norm(ldir)), 1e-9)
            ln = (up2 + tg * rng.uniform(-0.12, 0.12)
                  + side * sgn * rng.uniform(-0.07, 0.07))
            ln -= ldir * float(np.dot(ln, ldir))
            ln /= max(float(np.linalg.norm(ln)), 1e-9)
            ly = np.cross(ln, ldir)
            ly /= max(float(np.linalg.norm(ly)), 1e-9)
            ln = np.cross(ldir, ly)
            ln /= max(float(np.linalg.norm(ln)), 1e-9)
            lv, lt = _leaflet_mesh(llen, lwid)
            basis = np.column_stack([ldir, ly, ln])
            wv = lv @ basis.T + p[None, :]
            parts_v.append(wv)
            parts_t.append(lt + off)
            off += len(wv)
            gg = rng.uniform(0.82, 1.20)
            cols_list.append(np.tile(
                np.array([[0.10 * gg, 0.22 * gg, 0.03 * gg, 1.0]],
                         dtype=np.float32), (len(wv), 1)))
    width = 2.0 * llen_max * 0.93
    return (np.vstack(parts_v), np.vstack(parts_t),
            np.vstack(cols_list), width, n_pairs)


def build_fern_protos(seed=SEED + 41, n_protos=8):
    protos = []
    for i in range(n_protos):
        rng = np.random.default_rng(seed + i * 23)
        n_fronds = int(rng.integers(7, 12))
        vs, ts, cs = [], [], []
        off = 0
        Lbase = rng.uniform(0.55, 0.86)
        Hbase = rng.uniform(0.44, 0.82)
        widths, pairs = [], []
        for k in range(n_fronds):
            yaw = 2.0 * math.pi * k / n_fronds + rng.uniform(-0.25, 0.25)
            tilt = rng.uniform(-0.18, 0.28)
            L = Lbase * rng.uniform(0.82, 1.08)
            H = Hbase * rng.uniform(0.85, 1.15)
            v, t, c, w, npair = _fern_frond(L, H, yaw, tilt, rng)
            widths.append(w)
            pairs.append(npair)
            vs.append(v)
            ts.append(t + off)
            cs.append(c)
            off += len(v)
        verts = np.vstack(vs)
        tris = np.vstack(ts)
        cols = np.vstack(cs)
        max_h = float(verts[:, 2].max() - verts[:, 2].min())
        max_r = float(np.max(np.hypot(verts[:, 0], verts[:, 1])))
        protos.append({
            "index": i, "verts": verts, "tris": tris, "colors": cols,
            "fronds": n_fronds, "height": max_h, "radius": max_r,
            "frond_width": (min(widths), max(widths)),
            "leaflet_pairs": (min(pairs), max(pairs)),
            "mean_color": tuple(float(v) for v in cols[:, :3].mean(axis=0)),
            "mat_keys": ["fern_leaf", "fern_stem"]})
    return protos


def place_ferns(protos, n_plants=84, seed=SEED + 43):
    """Ferns in groups 3-7: 20 in 1-8 m (10 each side), rest out to 25 m."""
    rng = np.random.default_rng(seed)
    cams = np.asarray([camera_path.state(f).position
                       for f in range(240, 881, 4)], dtype=np.float64)
    pp = cams[:, :2]
    samples = []
    for p in protos:
        v = p["verts"]
        step = max(1, len(v) // 30)
        samples.append(v[::step])
    placed, groups = [], []

    def try_one(cx, cy, spread, accept):
        for _attempt in range(24):
            rr = rng.uniform(0.15, spread)
            th = rng.uniform(0.0, 2.0 * math.pi)
            x, y = cx + rr * math.cos(th), cy + rr * math.sin(th)
            if not accept(x, y):
                continue
            pi = int(rng.integers(0, len(protos)))
            p = protos[pi]
            sc = float(rng.uniform(0.86, 1.15))
            h = p["height"] * sc
            if h < 0.40 or h > 0.90:
                sc = float(np.clip(0.55 / p["height"], 0.75, 1.2))
                h = p["height"] * sc
                if h < 0.40 or h > 0.90:
                    continue
            yaw = rng.uniform(0, 6.28)
            base = np.array([x, y, ground_z(x, y) - 0.02])
            ca, sa = math.cos(yaw), math.sin(yaw)
            R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            world = (samples[pi] * sc) @ R.T + base[None, :]
            if _min_dist_to_points(world, cams) < 0.30:
                continue
            M = np.eye(4)
            M[:3, :3] = R * sc
            M[:3, 3] = base
            return {"proto": pi, "pos": tuple(base), "yaw": yaw,
                    "scale": sc, "height": h, "matrix": M}
        return None

    def base_ok(x, y, min_path=0.55):
        if abs(x) > 24.5 or abs(y) > 24.5:
            return False
        if _in_log_footprint(x, y, 0.25):
            return False
        return float(np.hypot(pp[:, 0] - x, pp[:, 1] - y).min()) >= min_path

    if n_plants < 8:
        for _try_c in range(200):
            cx = rng.uniform(-5.0, 5.0)
            cy = rng.uniform(1.0, 6.0)
            if not base_ok(cx, cy, 0.8):
                continue
            members = []
            for _k in range(n_plants):
                m = try_one(cx, cy, 1.0, lambda x, y: base_ok(x, y, 0.55))
                if m is None:
                    break
                members.append(m)
            if len(members) == n_plants:
                for m in members:
                    m["group"] = 0
                    m["group_size"] = len(members)
                return members
        return []
    for side in (-1.0, 1.0):
        for _g in range(2):
            for _try_center in range(80):
                cx = side * rng.uniform(3.2, 6.2)
                cy = rng.uniform(-3.5, 4.0)
                if not (1.2 <= math.hypot(cx, cy) <= 7.2):
                    continue
                if _in_log_footprint(cx, cy, 0.5):
                    continue

                def acc_band(x, y, side=side):
                    r = math.hypot(x, y)
                    if not (1.05 <= r <= 7.9):
                        return False
                    if side < 0 and x > -0.8:
                        return False
                    if side > 0 and x < 0.8:
                        return False
                    return base_ok(x, y)

                members = []
                for _k in range(5):
                    m = try_one(cx, cy, 1.25, acc_band)
                    if m is None:
                        break
                    members.append(m)
                if len(members) == 5:
                    gid = len(groups)
                    for m in members:
                        m["group"] = gid
                        m["group_size"] = 5
                    placed.extend(members)
                    groups.append(5)
                    break
    tries = 0
    while len(placed) < n_plants and tries < 500:
        tries += 1
        n_grp = int(rng.integers(3, 8))
        if len(placed) + n_grp > 90:
            break
        if tries < 16:
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(19.0, 24.0)
        else:
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(8.5, 24.5)
        cx, cy = rad * math.cos(ang), rad * math.sin(ang)
        if not (8.2 <= math.hypot(cx, cy) <= 24.5):
            continue
        if _in_log_footprint(cx, cy, 0.6):
            continue
        if float(np.hypot(pp[:, 0] - cx, pp[:, 1] - cy).min()) < 0.9:
            continue

        def acc_outer(x, y):
            return math.hypot(x, y) > 8.2 and base_ok(x, y)

        members = []
        for _k in range(n_grp):
            m = try_one(cx, cy, 1.45, acc_outer)
            if m is not None:
                members.append(m)
        if len(members) < 3 or len(placed) + len(members) > 90:
            continue
        gid = len(groups)
        for m in members:
            m["group"] = gid
            m["group_size"] = len(members)
        placed.extend(members)
        groups.append(len(members))
    return placed


def _bush_proto(index, seed):
    rng = np.random.default_rng(seed + index * 29)
    parts = []
    H = rng.uniform(0.26, 0.42)
    for s in range(int(rng.integers(5, 9))):
        ang = rng.uniform(0, 6.28)
        lean = rng.uniform(0.35, 0.8)
        us = np.linspace(0, 1, 5)
        pts = np.column_stack([
            np.cos(ang) * lean * H * us ** 1.6,
            np.sin(ang) * lean * H * us ** 1.6,
            H * us * rng.uniform(0.7, 1.0)])
        rad = 0.006 * (1 - 0.7 * us) + 0.002
        v, t, ts = ms._tube(pts, rad, sides=4, cap=True)
        info = np.column_stack([np.full(len(ts), 0.5),
                                np.full(len(ts), 0.75),
                                np.zeros(len(ts)), np.ones(len(ts))])
        parts.append((v, t, info, 1))
        for k in range(int(rng.integers(12, 20))):
            f = rng.uniform(0.35, 1.0)
            idx = f * 4.0
            i0 = min(3, int(idx))
            ff = idx - i0
            p = pts[i0] * (1 - ff) + pts[i0 + 1] * ff
            la = rng.uniform(0, 6.28)
            ldir = np.array([math.cos(la), math.sin(la),
                             rng.uniform(0.0, 0.35)])
            ldir /= np.linalg.norm(ldir)
            ln = np.array([-ldir[1], ldir[0], 0.2])
            ln /= np.linalg.norm(ln)
            lside = np.cross(ln, ldir)
            ll = rng.uniform(0.016, 0.026)
            lw = ll * rng.uniform(0.5, 0.7)
            lv = np.array([p, p + ldir * (0.45 * ll) + lside * lw,
                           p + ldir * (0.45 * ll) - lside * lw,
                           p + ldir * ll])
            lt = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
            li = np.column_stack([np.full(4, rng.uniform(0.35, 0.65)),
                                  np.full(4, rng.uniform(0.0, 0.12)),
                                  np.full(4, 0.35), np.ones(4)])
            parts.append((lv, lt, li, 0))
    vs, ts_, ms_, infos = [], [], [], []
    off = 0
    for v, t, inf, mat in parts:
        vs.append(v)
        ts_.append(t + off)
        ms_.append(np.full(len(t), mat, dtype=np.int32))
        infos.append(inf)
        off += len(v)
    vv = np.vstack(vs)
    return {"index": index, "verts": vv, "tris": np.vstack(ts_),
            "mat_ids": np.concatenate(ms_), "info": np.vstack(infos),
            "mat_keys": ["leaf", "stem"],
            "height": float(vv[:, 2].max())}


def _seedling_proto(index, seed):
    rng = np.random.default_rng(seed + index * 31)
    H = rng.uniform(0.22, 0.44)
    us = np.linspace(0, 1, 6)
    pts = np.column_stack([0.02 * np.sin(us * 2), 0.015 * us, H * us])
    rad = 0.006 * (1 - 0.7 * us) + 0.0015
    sv, st, sts = ms._tube(pts, rad, sides=4, cap=True)
    sinfo = np.column_stack([np.full(len(sts), 0.5),
                             np.full(len(sts), 0.65),
                             np.zeros(len(sts)), np.ones(len(sts))])
    parts = [(sv, st, sinfo, 1)]
    whorls = int(rng.integers(4, 7))
    for w in range(whorls):
        f = 0.25 + 0.72 * (w + 0.5) / whorls
        idx = f * 5.0
        i0 = min(4, int(idx))
        base = pts[i0] * (1 - (idx - i0)) + pts[i0 + 1] * (idx - i0)
        n_br = int(rng.integers(5, 8))
        blen = (0.11 * (1.0 - 0.55 * f) + 0.03) * H / 0.30
        for b in range(n_br):
            ang = 2 * math.pi * b / n_br + rng.uniform(-0.3, 0.3)
            ldir = np.array([math.cos(ang), math.sin(ang), 0.12])
            ldir /= np.linalg.norm(ldir)
            for k in range(5):
                fk = (k + 0.5) / 5.0
                p = base + ldir * (blen * fk)
                for sgn in (-1.0, 1.0):
                    side = np.cross(ldir, np.array([0., 0., 1.]))
                    side /= max(np.linalg.norm(side), 1e-9)
                    ndir = (ldir * 0.4 + side * sgn * 0.7
                            + np.array([0., 0., 0.25]))
                    ndir /= np.linalg.norm(ndir)
                    nl = 0.022 * (1.0 - 0.3 * fk)
                    nw = 0.0035
                    nside = np.cross(ndir, np.array([0., 0., 1.]))
                    if np.linalg.norm(nside) < 1e-6:
                        nside = side
                    nside /= np.linalg.norm(nside)
                    nv = np.array([p, p + ndir * nl + nside * nw,
                                   p + ndir * nl - nside * nw])
                    parts.append((nv, np.array([[0, 1, 2]], dtype=np.int32),
                                  np.column_stack([
                                      np.full(3, rng.uniform(0.35, 0.65)),
                                      np.full(3, 0.0),
                                      np.full(3, 0.45), np.ones(3)]), 0))
    vs, ts_, ms_, infos = [], [], [], []
    off = 0
    for v, t, inf, mat in parts:
        vs.append(v)
        ts_.append(t + off)
        ms_.append(np.full(len(t), mat, dtype=np.int32))
        infos.append(inf)
        off += len(v)
    vv = np.vstack(vs)
    return {"index": index, "verts": vv, "tris": np.vstack(ts_),
            "mat_ids": np.concatenate(ms_), "info": np.vstack(infos),
            "mat_keys": ["leaf", "stem"],
            "height": float(vv[:, 2].max())}


def _dead_branch_proto(index, seed):
    rng = np.random.default_rng(seed + index * 37)
    L = rng.uniform(0.5, 1.3)
    pts = np.array([[0.0, 0.0, 0.0],
                    [L * 0.45, rng.uniform(-0.10, 0.10), 0.06],
                    [L, rng.uniform(-0.15, 0.15), 0.02]])
    v, t, ts = ms._tube(pts, np.array([0.022, 0.013, 0.006]),
                        sides=5, cap=True)
    cols = np.tile(np.array([[0.10, 0.075, 0.050, 1.0]]),
                   (len(v), 1)).astype(np.float32)
    cols[:, 0:3] *= rng.uniform(0.75, 1.15, (len(v), 1)).astype(np.float32)
    b0 = pts[1]
    b1 = b0 + np.array([L * 0.22, rng.uniform(-0.25, 0.25), 0.12])
    fv_, ft_, _ = ms._tube(np.array([b0, b1]),
                           np.array([0.011, 0.004]), sides=4, cap=True)
    base = len(v)
    v = np.vstack([v, fv_])
    t = np.vstack([t, ft_ + base])
    cols = np.vstack([
        cols, np.tile(np.array([[0.10, 0.075, 0.050, 1.0]]),
                      (len(fv_), 1)).astype(np.float32)])
    return {"verts": v, "tris": t, "colors": cols,
            "mat_keys": ["litter_twig"]}


def _grass_tuft_proto(index, seed):
    rng = np.random.default_rng(seed + index * 41)
    H = rng.uniform(0.10, 0.22)
    n_blades = int(rng.integers(7, 11))
    vs, ts, cs = [], [], []
    off = 0
    for b in range(n_blades):
        ang = rng.uniform(0, 6.28)
        lean = rng.uniform(0.15, 0.55)
        h = H * rng.uniform(0.7, 1.15)
        nseg = 4
        for k in range(nseg + 1):
            f = k / nseg
            w = 0.008 * (1.0 - 0.85 * f) + 0.0018
            cx = math.cos(ang) * lean * h * f ** 1.5
            cy = math.sin(ang) * lean * h * f ** 1.5
            z = h * f
            side = np.array([-math.sin(ang), math.cos(ang), 0.0])
            vs.extend([np.array([cx, cy, z]) - side * w,
                       np.array([cx, cy, z]) + side * w])
            if k > 0:
                a = off + (k - 1) * 2
                b2 = off + k * 2
                ts.extend([(a, b2, a + 1), (b2, b2 + 1, a + 1)])
            gg = rng.uniform(0.8, 1.2)
            cs.extend([[0.085 * gg, 0.195 * gg, 0.032 * gg, 1.0]] * 2)
        off += (nseg + 1) * 2
    return {"index": index, "verts": np.asarray(vs, dtype=np.float64),
            "tris": np.asarray(ts, dtype=np.int32),
            "colors": np.asarray(cs, dtype=np.float32),
            "mat_keys": ["fern_leaf"], "height": H,
            "max_radius": H * 0.6}


def build_low_plants(seed=SEED + 47, include_low=True, include_dead=True):
    rng_b = np.random.default_rng(seed + 311)
    cams = np.asarray([camera_path.state(f).position
                       for f in range(280, 881, 4)], dtype=np.float64)
    cams_xy = cams[:, :2]
    protos_out, instances = {}, {}
    band_counts = {"left": 0, "right": 0}
    if include_low:
        protos_out["wood_sorrel"] = [
            ms.build_wood_sorrel(i, seed + 100 + i) for i in range(2)]
        protos_out["bushes"] = [_bush_proto(i, seed) for i in range(4)]
        protos_out["seedlings"] = [_seedling_proto(i, seed) for i in range(3)]
        protos_out["grass"] = [_grass_tuft_proto(i, seed) for i in range(4)]
        instances.update({"wood_sorrel": [], "bushes": [],
                          "seedlings": [], "grass": []})
    if include_dead:
        protos_out["dead_branches"] = [
            _dead_branch_proto(i, seed) for i in range(3)]
        instances["dead_branches"] = []
        fb = build_fallen_branches(seed + 97)
        protos_out["fallen_branches"] = fb["protos"]
        instances["fallen_branches"] = fb["instances"]

    def ok_band(x, y, side, min_cam=0.35):
        r = math.hypot(x, y)
        if not (1.0 <= r <= 8.0):
            return False
        if side < 0 and x > -0.8:
            return False
        if side > 0 and x < 0.8:
            return False
        if _in_log_footprint(x, y, 0.20):
            return False
        return float(np.hypot(cams_xy[:, 0] - x,
                              cams_xy[:, 1] - y).min()) >= min_cam

    def place_band(kind, side, count, proto_n, smin, smax, min_cam, zoff):
        got, tries = 0, 0
        while got < count and tries < count * 120:
            tries += 1
            if kind == "wood_sorrel":
                if got % 14 == 0:
                    cx = side * rng_b.uniform(1.8, 6.4)
                    cy = rng_b.uniform(-4.5, 4.5)
                    if not ok_band(cx, cy, side, 0.45):
                        continue
                    rad = rng_b.uniform(0.35, 0.75)
                x = cx + rng_b.uniform(-rad, rad)
                y = cy + rng_b.uniform(-rad * 0.85, rad * 0.85)
            else:
                x = side * rng_b.uniform(1.1, 7.8)
                y = rng_b.uniform(-7.8, 7.8)
            if not ok_band(x, y, side, min_cam):
                continue
            sc = rng_b.uniform(smin, smax)
            instances[kind].append({
                "proto": int(rng_b.integers(0, proto_n)),
                "pos": (x, y, ground_z(x, y) + zoff),
                "yaw": rng_b.uniform(0, 6.28), "scale": sc})
            got += 1
            band_counts["left" if side < 0 else "right"] += 1
        return got

    if include_low:
        place_band("wood_sorrel", -1.0, 42, 2, 3.6, 5.8, 0.30, 0.002)
        place_band("wood_sorrel", 1.0, 42, 2, 3.6, 5.8, 0.30, 0.002)
        place_band("bushes", -1.0, 10, 4, 0.85, 1.25, 0.65, -0.01)
        place_band("bushes", 1.0, 10, 4, 0.85, 1.25, 0.65, -0.01)
        place_band("seedlings", -1.0, 16, 3, 0.85, 1.20, 0.75, -0.005)
        place_band("seedlings", 1.0, 16, 3, 0.85, 1.20, 0.75, -0.005)
        place_band("grass", -1.0, 28, 4, 0.85, 1.25, 0.28, 0.001)
        place_band("grass", 1.0, 28, 4, 0.85, 1.25, 0.28, 0.001)
        for kind, count, pn, smin, smax, min_cam, zoff in (
                ("wood_sorrel", 42, 2, 3.6, 5.8, 0.35, 0.002),
                ("bushes", 14, 4, 0.85, 1.25, 0.8, -0.01),
                ("seedlings", 18, 3, 0.85, 1.20, 0.8, -0.005),
                ("grass", 26, 4, 0.85, 1.25, 0.35, 0.001)):
            got, tries = 0, 0
            while got < count and tries < count * 80:
                tries += 1
                ang = rng_b.uniform(0, 6.28)
                rr = rng_b.uniform(8.2, 24.5)
                x, y = rr * math.cos(ang), rr * math.sin(ang)
                if _in_log_footprint(x, y, 0.25):
                    continue
                if float(np.hypot(cams_xy[:, 0] - x,
                                  cams_xy[:, 1] - y).min()) < min_cam:
                    continue
                instances[kind].append({
                    "proto": int(rng_b.integers(0, pn)),
                    "pos": (x, y, ground_z(x, y) + zoff),
                    "yaw": rng_b.uniform(0, 6.28),
                    "scale": rng_b.uniform(smin, smax)})
                got += 1
    if include_dead:
        rng_dead = np.random.default_rng(seed + 77)
        tries = 0
        while len(instances["dead_branches"]) < 14 and tries < 3000:
            tries += 1
            x, y = rng_dead.uniform(-15, 15), rng_dead.uniform(-15, 15)
            if _in_log_footprint(x, y, 0.3):
                continue
            if np.hypot(cams_xy[:, 0] - x, cams_xy[:, 1] - y).min() < 0.4:
                continue
            instances["dead_branches"].append({
                "proto": int(rng_dead.integers(0, 3)),
                "pos": (x, y, ground_z(x, y) + 0.05),
                "yaw": rng_dead.uniform(0,6.28),
                "scale": rng_dead.uniform(0.8,1.2)})
    return {"protos": protos_out, "instances": instances,
            "band_counts": band_counts}


def build_far_protos(seed=SEED + 79):
    rng = np.random.default_rng(seed)
    trunks = []
    for i in range(3):
        sides, rings = 8, 5
        bend = rng.uniform(-0.16, 0.16)
        vs = []
        for k in range(rings):
            f = k / (rings - 1)
            rad = 1.0 - 0.32 * f
            cx = bend * math.sin(math.pi * f * 0.8)
            for j in range(sides):
                a = 2.0 * math.pi * j / sides
                vs.append([cx + rad * math.cos(a),
                           bend * 0.6 * math.sin(math.pi * f * 0.7)
                           + rad * math.sin(a), f])
        ts = []
        for k in range(rings - 1):
            a = k * sides
            b = (k + 1) * sides
            for j in range(sides):
                jn = (j + 1) % sides
                ts.append((a + j, b + j, a + jn))
                ts.append((b + j, b + jn, a + jn))
        vs = np.asarray(vs, dtype=np.float64)
        cols = np.tile(np.array([[0.042, 0.034, 0.024, 1.0]]),
                       (len(vs), 1)).astype(np.float32)
        cols[:, :3] *= rng.uniform(0.7, 1.2, (len(vs), 1)).astype(np.float32)
        trunks.append({"verts": vs, "tris": np.asarray(ts, dtype=np.int32),
                       "colors": cols})
    young = []
    for i in range(3):
        H = 1.0
        parts_v, parts_t, parts_c = [], [], []
        off = 0
        stem = np.array([[0.0, 0.0, 0.0], [0.02, 0.01, 0.5],
                         [0.0, 0.0, 1.0]])
        sv, st, _ = ms._tube(stem, np.array([0.035, 0.022, 0.004]),
                             sides=5, cap=True)
        parts_v.append(sv)
        parts_t.append(st)
        parts_c.append(np.tile(np.array([[0.07, 0.052, 0.032, 1.0]]),
                               (len(sv), 1)).astype(np.float32))
        off += len(sv)
        tiers = 8
        for k in range(tiers):
            f = 0.16 + 0.74 * k / (tiers - 1)
            base = np.array([0.0, 0.0, f * H])
            n_br = 8
            blen = (0.34 * (1.0 - 0.78 * f) + 0.07)
            for b in range(n_br):
                ang = 2.0 * math.pi * b / n_br + rng.uniform(-0.3, 0.3)
                dirh = np.array([math.cos(ang), math.sin(ang), 0.0])
                tip = base + dirh * blen + np.array([0.0, 0.0, -0.06 * blen])
                mid = 0.5 * (base + tip) + np.array([0.0, 0.0, 0.035])
                side = np.cross(dirh, np.array([0.0, 0.0, 1.0]))
                side /= max(np.linalg.norm(side), 1e-9)
                for sgn in (-1.0, 1.0):
                    # flat needle ribbon along drooping twig
                    w0, w1 = 0.055, 0.010
                    p0 = base + side * sgn * 0.018
                    p1 = mid + side * sgn * (w0 * 0.65)
                    p2 = tip + side * sgn * w1
                    rib = np.array([p0, p1, p2])
                    tri = np.array([[0, 1, 2]], dtype=np.int32)
                    parts_v.append(rib)
                    parts_t.append(tri + off)
                    gg = rng.uniform(0.7, 1.15)
                    parts_c.append(np.tile(
                        np.array([[0.033 * gg, 0.070 * gg,
                                   0.024 * gg, 1.0]]),
                        (len(rib), 1)).astype(np.float32))
                    off += len(rib)
        vv = np.vstack(parts_v)
        young.append({"verts": vv, "tris": np.vstack(parts_t),
                      "colors": np.vstack(parts_c)})
    return {"trunks": trunks, "young": young}


def place_far_extra(existing_xy, seed=SEED + 83, n_trunks=90, n_young=60):
    """Place extra far trunks and young trees 25-60 m around the log."""
    rng = np.random.default_rng(seed)
    ex = np.asarray(existing_xy, dtype=np.float64)
    sun = np.asarray(fv.SUN_DIR, dtype=np.float64)
    sh = sun[:2] / max(float(np.linalg.norm(sun[:2])), 1e-9)
    placed = []
    out = {"trunks": [], "young": []}

    def too_close(x, y, rad):
        if len(ex):
            d = np.hypot(ex[:, 0] - x, ex[:, 1] - y)
            if float(d.min()) < 1.1 + rad:
                return True
        for (px, py, pr) in placed:
            if math.hypot(px - x, py - y) < pr + rad + 0.45:
                return True
        return False

    def in_sun_gap(x, y, rad, margin):
        proj = x * sh[0] + y * sh[1]
        perp = abs(x * sh[1] - y * sh[0])
        return proj > 0.0 and perp < margin + proj * 0.06 + rad

    tries = 0
    while len(out["trunks"]) < n_trunks and tries < n_trunks * 40:
        tries += 1
        r = rng.uniform(25.0, 60.0)
        th = rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(th), r * math.sin(th)
        rad = rng.uniform(0.13, 0.34)
        if too_close(x, y, rad):
            continue
        if in_sun_gap(x, y, rad, 0.55):
            continue
        h = rng.uniform(8.0, 21.0)
        placed.append((x, y, rad))
        out["trunks"].append({
            "proto": int(rng.integers(0, 3)),
            "pos": (x, y, ground_z(x, y) - 0.06),
            "yaw": rng.uniform(0, 6.28), "scale": h,
            "radius_scale": rad, "height": h})
    tries = 0
    while len(out["young"]) < n_young and tries < n_young * 50:
        tries += 1
        r = rng.uniform(25.0, 60.0)
        th = rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(th), r * math.sin(th)
        rad = rng.uniform(0.45, 0.9)
        if too_close(x, y, rad * 0.4):
            continue
        if in_sun_gap(x, y, rad * 0.4, 0.35):
            continue
        h = rng.uniform(2.6, 7.2)
        placed.append((x, y, rad * 0.4))
        out["young"].append({
            "proto": int(rng.integers(0, 6)),
            "pos": (x, y, ground_z(x, y) - 0.03),
            "yaw": rng.uniform(0, 6.28), "scale": h,
            "height": h})
    return out


# ----------------------------------------------------------------------------
# Local check
# ----------------------------------------------------------------------------
def main():
    import time
    t0 = time.time()
    ground = build_ground()
    log = build_log_mesh()
    lrep = log_report(log)
    tongues = build_moss_tongues()
    rpatch = build_rotten_patch()
    fpatches = build_ground_moss_patches(ground)
    lclump = log_clump_specs()
    gclump = ground_clump_specs(ground)
    litter = build_litter()
    moss_place = place_ground_moss(ground)
    tile_protos = build_moss_tile_protos()
    log_tiles = log_tile_specs()
    ground_tiles = place_ground_tiles(ground)
    roots = build_roots()
    ferns = build_fern_protos()
    fern_i = place_ferns(ferns)
    low = build_low_plants()
    dt = time.time() - t0
    print("floor_geo build %.2f s" % dt)
    print("ground verts=%d tris=%d moss_patches=%d" %
          (ground["stats"]["verts"], ground["stats"]["tris"],
           ground["stats"]["moss_patches"]))
    print("ground material: dark brown soil only (no green blotches)")
    print("log verts=%d tris=%d" % (len(log["verts"]), len(log["tris"])))
    print("moss tongues tris=%d; rotten patch area %.4f m2 at x=%.2f; "
          "log clumps=%d" % (len(tongues["tris"]), rpatch["area"],
                             rpatch["center"][0], len(lclump)))
    print("moss patch domes tris=%d; clumps log=%d ground=%d" %
          (len(fpatches["tris"]), len(lclump), len(gclump)))
    print("far smooth cushions=%d; tile protos=%d width %.3f..%.3f m height "
          "%.3f..%.3f m shoots=%d..%d max_tris=%d"
          % (len(moss_place["cushions"]), len(tile_protos),
             min(t["width"] for t in tile_protos),
             max(t["width"] for t in tile_protos),
             min(t["height"] for t in tile_protos),
             max(t["height"] for t in tile_protos),
             min(t["n_shoots"] for t in tile_protos),
             max(t["n_shoots"] for t in tile_protos),
             max(len(t["tris"]) for t in tile_protos)))
    print("tiles: log=%d ground=%d total=%d (log blue-noise; ground closed "
          "carpet on connected mounds, mask coverage %.1f%%); overlay tris=%d"
          % (len(log_tiles), len(ground_tiles["tiles"]),
             len(log_tiles) + len(ground_tiles["tiles"]),
             100.0 * ground_tiles.get("mask_coverage", 0.0),
             len(ground_tiles["overlay"]["tris"])))
    print("litter protos: needles=%d twigs=%d cones=%d leaves=%d stones=%d; "
          "instances: %s" %
          (len(litter["protos"]["needles"]), len(litter["protos"]["twigs"]),
           len(litter["protos"]["cones"]),
           len(litter["protos"]["dead_leaves"]),
           len(litter["protos"]["stones"]),
           {k: len(v) for k, v in litter["instances"].items()}))
    print("roots tris=%d" % len(roots["tris"]))
    print("ferns: protos=%d fronds=%s heights=%.2f..%.2f m placed=%d" %
          (len(ferns),
           [p["fronds"] for p in ferns],
           min(p["height"] for p in ferns),
           max(p["height"] for p in ferns), len(fern_i)))
    print("fern frond widths %.2f..%.2f m; leaflet pairs %d..%d; mean RGB %s"
          % (min(p["frond_width"][0] for p in ferns),
             max(p["frond_width"][1] for p in ferns),
             min(p["leaflet_pairs"][0] for p in ferns),
             max(p["leaflet_pairs"][1] for p in ferns),
             tuple(round(v, 3) for v in ferns[0]["mean_color"])))
    gsizes = sorted(set(f["group_size"] for f in fern_i))
    max_r = max(math.hypot(f["pos"][0], f["pos"][1]) for f in fern_i)
    print("fern groups=%d sizes=%s max radius %.1f m" %
          (len(set(f["group"] for f in fern_i)), gsizes, max_r))
    fband = [f for f in fern_i if 1.0 <= math.hypot(f["pos"][0], f["pos"][1]) <= 8.0]
    fbl = sum(1 for f in fband if f["pos"][0] < 0)
    fbr = sum(1 for f in fband if f["pos"][0] > 0)
    print("ferns 1-8 m band=%d left=%d right=%d" % (len(fband), fbl, fbr))
    print("low plants: %s band_counts=%s" %
          ({k: len(v) for k, v in low["instances"].items()},
           low.get("band_counts")))
    # checks
    issues = []
    if not (60 <= len(fern_i) <= 90):
        issues.append("ferns placed %d not 60..90" % len(fern_i))
    if any(f["group_size"] < 3 or f["group_size"] > 7 for f in fern_i):
        issues.append("fern group size outside 3..7")
    if max_r < 20.0:
        issues.append("ferns not out to 25 m (max r %.1f)" % max_r)
    if not (0.12 <= min(p["frond_width"][0] for p in ferns)
            and max(p["frond_width"][1] for p in ferns) <= 0.18):
        issues.append("fern frond width outside 12..18 cm")
    if min(p["leaflet_pairs"][0] for p in ferns) < 25 or \
            max(p["leaflet_pairs"][1] for p in ferns) > 40:
        issues.append("fern leaflet pairs outside 25..40")
    n_tiles_tot = len(log_tiles) + len(ground_tiles["tiles"])
    if max(len(t["tris"]) for t in tile_protos) > 25000:
        issues.append("tile triangles > 25000")
    if n_tiles_tot > 60000:
        issues.append("tile instances %d > 60000" % n_tiles_tot)
    if not (20000 <= len(ground_tiles["tiles"]) <= 40000):
        issues.append("ground tile count %d outside 20000..40000"
                      % len(ground_tiles["tiles"]))
    if len(log_tiles) == 0 or len(ground_tiles["tiles"]) == 0:
        issues.append("missing log/ground tile instances")
    if not (20 <= len(fband) <= 30 and fbl >= 8 and fbr >= 8):
        issues.append("ferns 1-8m band %d (L%d/R%d) not 20-30 both sides"
                      % (len(fband), fbl, fbr))
    bc = low.get("band_counts", {})
    if bc.get("left", 0) + bc.get("right", 0) < 150 or bc.get("left", 0) < 50 \
            or bc.get("right", 0) < 50:
        issues.append("low plants 1-8m band counts %s < 150 both sides" % bc)
    if lrep["flat_area"] > 0.05:
        issues.append("log flat area %.3f > 0.05" % lrep["flat_area"])
    if lrep["radius_min"] * 2 < 0.55 or lrep["radius_max"] * 2 > 0.70:
        issues.append("log thickness outside 0.55..0.70")
    hs = [f["height"] for f in fern_i]
    if hs and (min(hs) < 0.399 or max(hs) > 0.901):
        issues.append("fern heights %.2f..%.2f not 0.4..0.9"
                      % (min(hs), max(hs)))
    # terrain agrees at boundary 20 m and 40 m
    for x, y in ((20, 0), (-20, 3), (0, 20), (13, -20), (40, 0)):
        err = abs(floor_height(x, y) - fv.height(x, y))
        if err > 1e-9:
            issues.append("terrain mismatch at (%g,%g): %.4g" % (x, y, err))
    # log length/end/sink
    xmin, xmax = log["verts"][:, 0].min(), log["verts"][:, 0].max()
    zmin = log["verts"][:, 2].min()
    if xmax - xmin < 5.2:
        issues.append("log length %.2f" % (xmax - xmin))
    if zmin > -0.65:
        issues.append("log not sunk 6 cm (zmin %.3f)" % zmin)
    # camera clearance for ferns
    path3 = np.asarray([camera_path.state(f).position
                        for f in range(240, 701, 2)], dtype=np.float64)
    worst = 1e9
    for f in fern_i:
        p = ferns[f["proto"]]
        v = p["verts"][::max(1, len(p["verts"]) // 80)]
        w = (v * f["scale"]) @ f["matrix"][:3, :3].T + f["matrix"][:3, 3]
        d = float(np.sqrt(((w[:, None, :] - path3[None, :, :]) ** 2)
                          .sum(axis=2).min()))
        worst = min(worst, d)
    print("fern camera clearance min %.2f m (limit >=0.30)" % worst)
    if worst < 0.30:
        issues.append("fern clearance %.2f" % worst)
    if issues:
        print("ISSUES:")
        for i in issues:
            print("  - " + i)
        raise SystemExit(1)
    print("All floor_geo checks passed.")


if __name__ == "__main__":
    main()
