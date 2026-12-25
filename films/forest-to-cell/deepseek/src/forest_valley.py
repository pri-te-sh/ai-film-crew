"""Opening valley (900 m .. 45 m): terrain, forest placement, checks.

Pure numpy (no bpy, no scipy).  World frame matches path.py: metres, target at
origin, local ground path.ground_height(x,y).  Valley axis is aligned with the
camera's opening view direction (az=-12 deg) so b is lateral distance from the
camera ground track; near the track / origin height == path.ground_height.
"""
from __future__ import annotations

import math
import os
import pickle
import time

import numpy as np

import path as camera_path

# Valley axis: view direction of the opening shot (azimuth -12 deg from north)
_AZ = math.radians(-12.0)
AX, AY = math.sin(_AZ), math.cos(_AZ)      # along valley / view (-0.208, 0.978)
RX, RY = AY, -AX                          # lateral right/east (0.978, 0.208)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_TAG = "v8"
CACHE_PATH = os.path.join(HERE, "old", "valley_cache_%s.pkl" % CACHE_TAG)

SUN_ELEV_DEG = 10.0
SUN_AZ_DEG = -37.0                         # 25 deg left of the -12 deg view
_sel = math.radians(SUN_ELEV_DEG)
_saz = math.radians(SUN_AZ_DEG)
SUN_DIR = (math.sin(_saz) * math.cos(_sel),
           math.cos(_saz) * math.cos(_sel),
           math.sin(_sel))

def out(x):
    """Return a node's first enabled output socket; let sockets/numbers pass.

    Used in every link and node helper so a node can never be passed where a
    NodeSocket is expected.
    """
    outs = getattr(x, "outputs", None)
    if outs is not None:
        try:
            for o in outs:
                if getattr(o, "enabled", True):
                    return o
        except TypeError:
            pass
        return outs[0]
    return x


TERRAIN_BOUNDS = dict(xmin=-1800.0, xmax=6500.0, ymin=-1600.0, ymax=6500.0)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _hash2(ix, iy, seed):
    """Deterministic value-noise hash in [0,1)."""
    v = np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453123
    return v - np.floor(v)


def value_noise(x, y, seed=0.0):
    """Smooth 2-D value noise, ~[0,1]."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    v00 = _hash2(ix, iy, seed)
    v10 = _hash2(ix + 1, iy, seed)
    v01 = _hash2(ix, iy + 1, seed)
    v11 = _hash2(ix + 1, iy + 1, seed)
    return (v00 * (1.0 - ux) + v10 * ux) * (1.0 - uy) + \
           (v01 * (1.0 - ux) + v11 * ux) * uy


def fbm(x, y, seed=0.0, octaves=4, freq=1.0, gain=0.5):
    amp = 1.0
    tot = 0.0
    norm = 0.0
    for o in range(octaves):
        tot += amp * value_noise(x * freq, y * freq, seed + o * 17.3)
        norm += amp
        amp *= gain
        freq *= 2.03
    return tot / norm


def ab_to_xy(a, b):
    return a * AX + b * RX, a * AY + b * RY


def xy_to_ab(x, y):
    return x * AX + y * AY, x * RX + y * RY


def _stream_b(a):
    """Winding stream offset in lateral coordinate b (always >~45 m)."""
    return 120.0 + 50.0 * np.sin(a / 200.0 + 0.7) + 25.0 * np.sin(a / 90.0 + 1.9)


def _ridge_cross(a, b, a0, height, width, seed, curve):
    """A further ridge line across the valley at along-distance a0."""
    aw = a - a0 + curve * np.sin(b / 380.0 + seed) + 90.0 * (fbm(b / 260.0, seed * 3.1, seed, 2) - 0.5)
    prof = np.exp(-(aw / width) ** 2)
    lat = 0.72 + 0.28 * np.sin(b / 420.0 + seed * 2.0) + 0.16 * (fbm(b / 170.0, 3.1, seed + 2, 2) - 0.5)
    return height * prof * lat


def _relief_ab(a, b):
    """Valley relief in metres above path ground, zero on the camera track."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = np.abs(b)
    left = b < 0.0

    # --- side ridge distances / crest heights, slowly varying along a ---
    D_left = 485.0 + 55.0 * np.sin(a / 520.0 + 0.4) + 25.0 * np.sin(a / 240.0 + 1.7)
    D_right = 455.0 + 50.0 * np.sin(a / 470.0 + 2.0) + 22.0 * np.sin(a / 215.0 + 0.3)
    D = np.where(left, D_left, D_right)
    H_left = 175.0 + 38.0 * np.sin(a / 610.0 + 1.1) + 18.0 * np.sin(a / 285.0 + 2.4)
    H_right = 145.0 + 27.0 * np.sin(a / 560.0 + 2.5) + 14.0 * np.sin(a / 260.0 + 0.6)
    Hside = np.where(left, np.clip(H_left, 120.0, 220.0),
                     np.clip(H_right, 120.0, 180.0))
    # smooth rise from valley floor (|b|~70) to ridge crest at D; rolling beyond
    t_up = _smoothstep((ab - 70.0) / np.maximum(D - 70.0, 50.0))
    t_down = _smoothstep((ab - D) / 520.0)
    shape = t_up * (1.0 - 0.38 * t_down)
    # side spurs and gullies: uneven ribs running down the slopes
    rib = 0.68 + 0.32 * np.sin(a / 145.0 + 0.9 * np.sin(ab / 190.0)
                                + np.where(left, 0.4, 2.1))
    rib += 0.22 * (fbm(a / 210.0, ab / 240.0, 11.0, 3) - 0.5)
    gully_a = a + 0.42 * b + 70.0 * np.sin(b / 310.0 + np.where(left, 0.2, 1.7))
    gully_phase = np.where(left, 0.0, 2.3)
    gully = 0.5 + 0.5 * np.cos(gully_a / 190.0 * 2.0 * math.pi / 2.0 + gully_phase)
    gully_cut = 0.30 * (gully ** 2) * _smoothstep((ab - 120.0) / 260.0) * (1.0 - 0.45 * t_down)
    side = Hside * shape * rib * (1.0 - gully_cut)
    # gentle floor undulation away from the track
    floor = 1.8 * (fbm(a / 180.0, b / 160.0, 21.0, 3) - 0.5)
    # --- stream bed curving away ---
    sb = _stream_b(a)
    sw = 2.2 + 0.6 * np.sin(a / 160.0 + 0.5)
    stream_cut = -1.4 * np.exp(-((b - sb) / sw) ** 2)
    # --- three/four further ridge lines at 1.5, 2.5, 4, 6 km along view ---
    far = np.zeros_like(a)
    for a0, hh, ww, sd, cv in ((650.0, 105.0, 190.0, 1.2, 130.0),
                               (1650.0, 150.0, 260.0, 2.6, 170.0),
                               (3100.0, 205.0, 350.0, 3.8, 230.0),
                               (5100.0, 275.0, 470.0, 5.1, 310.0)):
        far += _ridge_cross(a, b, a0, hh, ww, sd, cv)
    relief = side + floor + stream_cut + far
    # corridor mask: exactly path.ground along the camera ground track / origin
    corridor = np.where(a < 0.0,
                        _smoothstep((ab - 35.0) / 95.0),
                        _smoothstep((np.hypot(a, b) - 55.0) / 120.0))
    return relief * corridor, stream_cut * corridor


def height(x, y):
    """Terrain height h(x,y): path.py ground + valley relief."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    a, b = xy_to_ab(x, y)
    rel, _ = _relief_ab(a, b)
    base = -0.60 + 0.10 * np.maximum(0.0, -y)
    return base + rel


def clearing_mask(x, y):
    """Only small natural gaps in the otherwise closed forest."""
    a, b = xy_to_ab(x, y)
    n = fbm(a / 300.0 + 2.3, b / 280.0 + 1.1, 41.0, 3)
    return (n > 0.775) & (np.abs(b) < 780.0)


def rock_mask(x, y, h=None):
    """A few small rock faces on steep slopes / ridge flanks."""
    if h is None:
        h = height(x, y)
    eps = 4.0
    dzdx = (height(x + eps, y) - height(x - eps, y)) / (2.0 * eps)
    dzdy = (height(x, y + eps) - height(x, y - eps)) / (2.0 * eps)
    slope = np.hypot(dzdx, dzdy)
    n = fbm(x / 130.0 + 5.0, y / 140.0 + 2.0, 53.0, 3)
    return (slope > 0.72) & (n > 0.62)


def stream_point(a):
    a = np.asarray(a, dtype=np.float64)
    b = _stream_b(a)
    x, y = ab_to_xy(a, b)
    return x, y, height(x, y)


def terrain_mesh():
    """Non-uniform rotated terrain grid in (a,b) -> world x,y,z + colours."""
    # fine around the camera track / origin, coarser on slopes and far ridges
    a_parts = [
        np.arange(-1500.0, -1000.0, 25.0),
        np.arange(-1000.0, -120.0, 8.0),
        np.arange(-120.0, 80.0, 2.5),
        np.arange(80.0, 260.0, 5.0),
        np.arange(260.0, 1200.0, 14.0),
        np.arange(1200.0, 2800.0, 32.0),
        np.arange(2800.0, 6300.0, 90.0),
    ]
    b_parts = [
        np.arange(-2600.0, -900.0, 110.0),
        np.arange(-900.0, -260.0, 38.0),
        np.arange(-260.0, -90.0, 12.0),
        np.arange(-90.0, 90.0, 3.5),
        np.arange(90.0, 260.0, 12.0),
        np.arange(260.0, 900.0, 38.0),
        np.arange(900.0, 2600.0, 110.0),
    ]
    av = np.concatenate(a_parts)
    bv = np.concatenate(b_parts)
    A, B = np.meshgrid(av, bv, indexing='ij')
    X, Y = ab_to_xy(A, B)
    Z = height(X, Y)
    # vertex colours (linear RGB): dark forest floor / moss / grass, pale
    # clearings, grey rock faces, dark grey-blue stream bed
    n1 = fbm(X / 65.0, Y / 65.0, 61.0, 3)
    n2 = fbm(X / 17.0, Y / 17.0, 71.0, 2)
    col = np.zeros((len(av), len(bv), 3), dtype=np.float32)
    col[:] = np.array([0.052, 0.070, 0.033])
    grass = np.array([0.085, 0.125, 0.045])
    earth = np.array([0.115, 0.098, 0.060])
    mixg = np.clip((n1 - 0.42) * 2.2 + 0.25 * (n2 - 0.5), 0.0, 1.0)
    col = col * (1.0 - mixg[:, :, None]) + grass[None, None, :] * mixg[:, :, None]
    clear = clearing_mask(X, Y)
    col[clear] = col[clear] * 0.55 + earth[None, :] * 0.45
    rock = rock_mask(X, Y, Z)
    rock_c = np.array([0.185, 0.175, 0.160])
    rn = 0.7 + 0.5 * n2
    col[rock] = rock_c[None, :] * rn[rock][:, None]
    sb = _stream_b(A)
    stream = np.abs(B - sb) < (2.3 + 0.6 * np.sin(A / 160.0 + 0.5))
    stream &= corridor_mask_ab(A, B) > 0.2
    col[stream] = np.array([0.075, 0.090, 0.100])
    # distant canopy colour on far ridges
    farz = A > 2400.0
    col[farz] = col[farz] * 0.88 + np.array([0.030, 0.052, 0.030]) * 0.12
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    C = col.reshape(-1, 3)
    na, nb = len(av), len(bv)
    ii, jj = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing='ij')
    i00 = (ii * nb + jj).ravel()
    i10 = ((ii + 1) * nb + jj).ravel()
    i01 = (ii * nb + jj + 1).ravel()
    i11 = ((ii + 1) * nb + jj + 1).ravel()
    T = np.concatenate([
        np.stack([i00, i10, i11], axis=1),
        np.stack([i00, i11, i01], axis=1),
    ], axis=0).astype(np.int32)
    return V.astype(np.float64), T, C


def corridor_mask_ab(a, b):
    ab = np.abs(b)
    return np.where(a < 0.0, _smoothstep((ab - 35.0) / 95.0),
                    _smoothstep((np.hypot(a, b) - 55.0) / 120.0))


def _path_points():
    pts = []
    for f in range(1, 331):
        st = camera_path.state(f)
        pts.append(st.position)
    return np.array(pts, dtype=np.float64)


_PATH_PTS = None


def path_points():
    global _PATH_PTS
    if _PATH_PTS is None:
        _PATH_PTS = _path_points()
    return _PATH_PTS


def _gen_forest_raw():
    """Jittered hex lattice points in (a,b), spacing 5-9 m, filtered."""
    rng = np.random.default_rng(202506)
    # main forest domain: valley floor, both side ridges and up to ~2.4 km
    a_lo, a_hi = -1040.0, 1320.0
    b_lo, b_hi = -900.0, 900.0
    pts_a = []
    pts_b = []
    a_row = a_lo
    row_i = 0
    # base spacing varies smoothly 7.0-8.9 m (blue-noise-like jittered hex)
    while a_row < a_hi:
        # local spacing along a from a slow noise (7.0..8.9)
        s = 7.8 + 0.9 * math.sin(a_row / 420.0 + 0.5)
        s = max(7.0, min(8.9, s))
        b_row = b_lo + (0.5 * s if (row_i % 2) else 0.0)
        while b_row < b_hi:
            # slightly wider spacing far north on the side ridges
            s_loc = s + 0.65 * _smoothstep((a_row - 900.0) / 1500.0)
            jx = rng.uniform(-0.08, 0.08) * s_loc
            jy = rng.uniform(-0.08, 0.08) * s_loc
            pts_a.append(a_row + jx)
            pts_b.append(b_row + jy)
            b_row += s_loc
        a_row += s * 0.866
        row_i += 1
    a = np.asarray(pts_a)
    b = np.asarray(pts_b)
    x, y = ab_to_xy(a, b)
    z = height(x, y)
    # exclude only small clearings/rock faces/out of domain; trees may overhang
    # the narrow winding stream so it is mostly hidden
    clear = clearing_mask(x, y)
    rock = rock_mask(x, y, z)
    keep = ~(clear | rock)
    keep &= rng.random(len(a)) > 0.016
    a, b, x, y, z = a[keep], b[keep], x[keep], y[keep], z[keep]
    # blue-noise spacing check: nearest-neighbour via coarse spatial hash
    return a, b, x, y, z


def _nn_stats(x, y, n_sample=2500, seed=1234):
    """Nearest-neighbour distances for a random sample against all trees."""
    cell = 12.0
    ix = np.floor(x / cell).astype(np.int64)
    iy = np.floor(y / cell).astype(np.int64)
    buckets = {}
    for k in range(len(x)):
        buckets.setdefault((ix[k], iy[k]), []).append(k)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(x), size=min(n_sample, len(x)), replace=False)
    dmin = np.empty(len(sample), dtype=np.float64)
    for si, k in enumerate(sample):
        cx, cy = ix[k], iy[k]
        best = 1e9
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                lst = buckets.get((cx + dx, cy + dy))
                if not lst:
                    continue
                j = np.asarray(lst)
                dd = np.hypot(x[j] - x[k], y[j] - y[k])
                dd = dd[dd > 1e-9]
                if len(dd) and float(dd.min()) < best:
                    best = float(dd.min())
        dmin[si] = best
    return dmin


def _classify_and_scale(a, b, x, y, z, rng):
    pp = path_points()
    N = len(x)
    mind = np.full(N, 1e9)
    near_frame = np.zeros(N, dtype=np.int32)
    # closest horizontal approach to camera path (frames 1..258)
    for f in range(len(pp)):
        d = np.hypot(x - pp[f, 0], y - pp[f, 1])
        mask = d < mind
        mind[mask] = d[mask]
        near_frame[mask] = f
    cls = np.zeros(N, dtype=np.int8)          # 0 far, 1 mid, 2 near
    cls[mind <= 150.0] = 1
    cls[mind <= 25.0] = 2
    individual = rng.integers(0, 6, N)
    yaw = rng.uniform(0.0, 360.0, N)
    scale = rng.uniform(0.70, 1.25, N)
    # smaller trees at edges (domain edges / clearings / stream / ridge crests)
    edge = np.zeros(N, dtype=bool)
    edge |= (a < -980.0) | (a > 2330.0) | (np.abs(b) > 820.0)
    edge |= clearing_mask(x, y)
    edge |= rock_mask(x, y, z)
    scale = np.where(edge, scale * rng.uniform(0.78, 0.92, N), scale)
    # cap height for trees close to the camera path so it clears treetops by
    # at least 8 m along the whole opening path (horizontal corridor 45 m)
    cap = np.full(N, 1e9)
    for f in range(len(pp)):
        d = np.hypot(x - pp[f, 0], y - pp[f, 1])
        for k in np.nonzero(d < 48.0)[0]:
            h_tree = 26.5  # overridden below by caller? use 30 upper bound
            # actual height applied after we know individual below; use max 38
    return cls, individual, yaw, scale, mind, near_frame


def build_forest(verbose=False, use_cache=True):
    """Generate and cache the valley forest instance arrays."""
    if use_cache and os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "rb") as f:
                data = pickle.load(f)
            if verbose:
                c = data["counts"]
                print("valley forest: %d instances (near %d, mid %d, far %d), "
                      "%.1fs (cache); NN spacing min/p10/med/p90/max = "
                      "%.2f/%.2f/%.2f/%.2f/%.2f m"
                      % (c["total"], c["near"], c["mid"], c["far"], data["build_s"],
                         data["nn_min"], data["nn_p10"], data["nn_med"],
                         data["nn_p90"], data["nn_max"]), flush=True)
            return data
        except Exception:
            pass
    t0 = time.time()
    a, b, x, y, z = _gen_forest_raw()
    rng = np.random.default_rng(20250602)
    pp = path_points()
    heights = np.array([camera_path.state(f).position[2] for f in range(1, 259)])
    pp_clear = pp[:258]
    N = len(x)
    # closest approach + class
    mind = np.full(N, 1e9)
    for f in range(len(pp)):
        d = np.hypot(x - pp[f, 0], y - pp[f, 1])
        mind = np.minimum(mind, d)
    cls = np.zeros(N, dtype=np.int8)
    cls[mind <= 150.0] = 1
    near_mask = mind <= 14.0
    near_idx = np.nonzero(near_mask)[0]
    if len(near_idx) > 244:
        order = near_idx[np.argsort(mind[near_idx])]
        near_idx = order[:244]
    cls[:] = 0
    cls[mind <= 150.0] = 1
    cls[near_idx] = 2
    individual = rng.integers(0, 6, N).astype(np.int8)
    yaw = rng.uniform(0.0, 360.0, N)
    scale = rng.uniform(0.70, 1.25, N)
    # smaller trees at edges / clearings / domain boundaries
    edge = (a < -980.0) | (a > 1260.0) | (np.abs(b) > 820.0)
    edge |= clearing_mask(x, y)
    edge |= rock_mask(x, y, z)
    scale = np.where(edge, scale * rng.uniform(0.78, 0.92, N), scale)
    # cap height near the path corridor (horizontal distance < 45 m) so the
    # camera clears every nearby treetop by >= 8 m until 45 m distance
    H_ind = np.array([24.5, 26.5, 30.0, 34.0, 36.0, 38.0])
    # map individuals -> heights consistent with forest_trees INDIVIDUALS
    import forest_trees as ft
    h_by_ind = np.array([float(d["height"]) for d in ft.INDIVIDUALS])
    th = h_by_ind[individual]
    # for each tree find the lowest camera above it along nearby frames
    min_cam_z = np.full(N, 1e9)
    for f in range(len(pp_clear)):
        d = np.hypot(x - pp_clear[f, 0], y - pp_clear[f, 1])
        m = d < 45.0
        min_cam_z[m] = np.minimum(min_cam_z[m], heights[f])
    cap = (min_cam_z - 8.25 - z) / th
    near_path = min_cam_z < 1e8
    scale = np.where(near_path, np.minimum(scale, cap), scale)
    scale = np.clip(scale, 0.70, 1.25)
    # remove trees whose even minimum scale 0.70 cannot clear the corridor
    bad = near_path & ((min_cam_z - 8.25 - z) / th < 0.70)
    if np.any(bad):
        keep = ~bad
        a, b, x, y, z = a[keep], b[keep], x[keep], y[keep], z[keep]
        mind, cls, individual, yaw = mind[keep], cls[keep], individual[keep], yaw[keep]
        scale = scale[keep]
        th = th[keep]
        N = len(x)
    # only free space: 5 m wide corridor on each side of the camera track
    # (frames 1..330) plus natural small gaps; camera path clear of twigs/trunks
    pp_all = path_points()
    min_path_d = np.full(len(x), 1e9)
    for fp in pp_all:
        min_path_d = np.minimum(min_path_d, np.hypot(x - fp[0], y - fp[1]))
    keep_corr = min_path_d >= 5.0
    if np.any(~keep_corr):
        x = x[keep_corr]; y = y[keep_corr]; z = z[keep_corr]
        cls = cls[keep_corr]; individual = individual[keep_corr]
        yaw = yaw[keep_corr]; scale = scale[keep_corr]; th = th[keep_corr]
        mind = mind[keep_corr]; min_path_d = min_path_d[keep_corr]
        N = len(x)
    # cap crown radius near the corridor so twigs stay >=0.5 m from camera
    near_corr = min_path_d < 14.0
    wr = np.array([30.0 * 0.20, 0.0, 0.0, 0.0, 0.0, 0.0])
    # use actual individual width ratios
    import forest_trees as _ftw
    wr_ind = np.array([d["width_ratio"] for d in _ftw.INDIVIDUALS])
    crown_r = 0.5 * wr_ind[individual] * th
    too_big = near_corr & (crown_r > 4.35) & (scale > 0.70)
    if np.any(too_big):
        cap_sc = np.maximum(0.70, scale * (4.35 / np.maximum(crown_r, 1e-6)))
        scale = np.where(too_big, cap_sc, scale)
        crown_r = 0.5 * wr_ind[individual] * (th * 0 / 1.0 + 0.0) if False else crown_r
        # recompute crown radius after scaling (th is unscaled tree height)
        crown_r = 0.5 * wr_ind[individual] * th * scale

    # ---- 14 taller trees in loose groups (2-4), 1.25-1.5x neighbours ----
    tall_info = []
    rng_t = np.random.default_rng(9917)
    group_specs = [(10, 2), (30, 3), (52, 2), (76, 3), (100, 2), (126, 2)]
    tall_x, tall_y, tall_z, tall_cls, tall_ind, tall_yaw, tall_scale, tall_h = [], [], [], [], [], [], [], []
    pp_all = path_points()
    for gi, (fp, gsize) in enumerate(group_specs):
        stp = camera_path.state(fp)
        cxp, cyp, czp = stp.position
        lat_c = (1.0 if gi % 2 == 0 else -1.0) * rng_t.uniform(18.0, 38.0)
        for j in range(gsize):
            lat = lat_c + rng_t.uniform(-7.0, 7.0)
            along = rng_t.uniform(-9.0, 9.0)
            tx = cxp + RX * lat + AX * along
            ty = cyp + RY * lat + AY * along
            tg = float(height(tx, ty))
            ind = int(rng_t.integers(0, 6))
            Ht = float(h_by_ind[ind])
            sc_t = float(rng_t.uniform(1.25, 1.50))
            tall_x.append(tx); tall_y.append(ty); tall_z.append(tg)
            tall_cls.append(1); tall_ind.append(ind)
            tall_yaw.append(float(rng_t.uniform(0.0, 360.0)))
            tall_scale.append(sc_t); tall_h.append(Ht)
            tall_info.append(dict(group=gi, frame=int(fp), x=float(tx),
                                  y=float(ty), ground=float(tg),
                                  scale=float(sc_t), height=float(Ht * sc_t)))
    if tall_x:
        tx_a = np.array(tall_x); ty_a = np.array(tall_y)
        keep_reg = np.ones(len(x), dtype=bool)
        for tx, ty in zip(tx_a, ty_a):
            keep_reg &= np.hypot(x - tx, y - ty) > 5.2
        x = x[keep_reg]; y = y[keep_reg]; z = z[keep_reg]
        cls = cls[keep_reg]; individual = individual[keep_reg]
        yaw = yaw[keep_reg]; scale = scale[keep_reg]; th = th[keep_reg]
        mind = mind[keep_reg]
        x = np.concatenate([x, np.array(tall_x)])
        y = np.concatenate([y, np.array(tall_y)])
        z = np.concatenate([z, np.array(tall_z)])
        cls = np.concatenate([cls, np.array(tall_cls, dtype=np.int8)])
        individual = np.concatenate([individual, np.array(tall_ind, dtype=np.int8)])
        yaw = np.concatenate([yaw, np.array(tall_yaw)])
        scale = np.concatenate([scale, np.array(tall_scale)])
        th = np.concatenate([th, np.array(tall_h)])
        mind = np.concatenate([mind, np.minimum(
            np.hypot(np.array(tall_x) - pp_all[0, 0], np.array(tall_y) - pp_all[0, 1]), 20.0)])
        N = len(x)
    # spacing stats (random sample against the full forest, cached in old/)
    nn = _nn_stats(x, y)
    data = dict(a=a, b=b, x=x, y=y, z=z, cls=cls, individual=individual,
                yaw=yaw, scale=scale, mind=mind, height=th,
                nn_min=float(np.min(nn)), nn_p10=float(np.percentile(nn, 10)),
                nn_med=float(np.median(nn)), nn_p90=float(np.percentile(nn, 90)),
                nn_max=float(np.max(nn)),
                counts=dict(total=int(N),
                            near=int(np.sum(cls == 2)),
                            mid=int(np.sum(cls == 1)),
                            far=int(np.sum(cls == 0))),
                tall_trees=tall_info,
                build_s=float(time.time() - t0))
    if use_cache:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        tmp = CACHE_PATH + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(data, f, protocol=4)
        os.replace(tmp, CACHE_PATH)
    if verbose:
        print("valley forest: %d instances (near %d, mid %d, far %d), %.1fs; "
              "NN spacing min/p10/med/p90/max = %.2f/%.2f/%.2f/%.2f/%.2f m"
              % (data["counts"]["total"], data["counts"]["near"],
                 data["counts"]["mid"], data["counts"]["far"],
                 data["build_s"], data["nn_min"], data["nn_p10"],
                 data["nn_med"], data["nn_p90"], data["nn_max"]))
    return data


def check_camera_clearance(forest, radius=45.0, clearance=8.0, verbose=False):
    """Camera clears all treetops within `radius` horizontally of its ground
    track by >= `clearance` metres until 45 m distance (frames 1..258)."""
    x = forest["x"]
    y = forest["y"]
    z = forest["z"]
    th = forest["height"] * forest["scale"]
    pp = path_points()
    worst = 1e9
    worst_frame = 0
    n_checked = 0
    for f in range(min(258, len(pp))):
        cx, cy, cz = pp[f, 0], pp[f, 1], pp[f, 2]
        d = np.hypot(x - cx, y - cy)
        m = d <= radius
        if np.any(m):
            cl = cz - (z[m] + th[m])
            j = int(np.argmin(cl))
            if cl[j] < worst:
                worst = float(cl[j])
                worst_frame = f + 1
            n_checked = max(n_checked, int(np.sum(m)))
    ok = worst >= clearance
    if verbose:
        print("camera treetop clearance (trees within %.0f m of path, frames "
              "1..258): min %.2f m at frame %d, max trees in corridor %d: %s"
              % (radius, worst, worst_frame, n_checked, "OK" if ok else "FAIL"))
    return dict(min_clearance_m=worst, frame=worst_frame,
                max_trees_in_corridor=n_checked, ok=bool(ok))


def forest_cover(forest, verbose=False):
    """Canopy cover over forest-eligible valley cells (85% target)."""
    x = forest["x"]
    y = forest["y"]
    z = forest["z"]
    cls = forest["cls"]
    scale = forest["scale"]
    th = forest["height"] * scale
    # crown radius from max crown width fraction (spruce ~0.25H, spire ~0.20H)
    import forest_trees as ft
    wr = np.array([ft.INDIVIDUALS[i]["width_ratio"]
                   for i in range(len(ft.INDIVIDUALS))])
    crown_r = 0.5 * wr[forest["individual"]] * th
    # sample 12 m grid inside main forest domain, skip clearings/rock/stream
    rng = np.random.default_rng(777)
    n = 6500
    aa = rng.uniform(-980.0, 1280.0, n)
    bb = rng.uniform(-830.0, 830.0, n)
    sx, sy = ab_to_xy(aa, bb)
    keep = ~(clearing_mask(sx, sy) | rock_mask(sx, sy)
             | (np.abs(bb - _stream_b(aa)) < 8.0))
    aa = aa[keep]; sx = sx[keep]; sy = sy[keep]
    covered = np.zeros(len(sx), dtype=bool)
    # bucket trees on 20 m grid for quick nearest checks
    cs = 20.0
    bx = np.floor(x / cs).astype(np.int64)
    by = np.floor(y / cs).astype(np.int64)
    buckets = {}
    for k in range(len(x)):
        buckets.setdefault((bx[k], by[k]), []).append(k)
    for i in range(len(sx)):
        gx = int(math.floor(sx[i] / cs))
        gy = int(math.floor(sy[i] / cs))
        ok = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                lst = buckets.get((gx + dx, gy + dy))
                if not lst:
                    continue
                j = np.asarray(lst)
                dd = np.hypot(x[j] - sx[i], y[j] - sy[i])
                if np.any(dd <= crown_r[j] * 1.15):
                    ok = True
                    break
            if ok:
                break
        covered[i] = ok
    pct = float(covered.mean() * 100.0) if len(covered) else 0.0
    if verbose:
        print("forest canopy cover over eligible valley cells: %.1f%% "
              "(target >85%%): %s" % (pct, "OK" if pct > 85.0 else "FAIL"))
    return pct


def sun_free_fraction(forest, tops_radius=100.0, blocker_radius=220.0):
    """Numpy-only: share of tree tops within tops_radius of target with a
    free line to the sun past the near shadow blockers (trees within
    blocker_radius of camera path or target + near terrain)."""
    import forest_trees as ft
    x = forest["x"]; y = forest["y"]; zg = forest["z"]
    H = forest["height"]; sc = forest["scale"]; ind = forest["individual"]
    wr_ind = np.array([d["width_ratio"] for d in ft.INDIVIDUALS])
    cs_ind = np.array([d["crown_start"] for d in ft.INDIVIDUALS])
    r_t = np.hypot(x, y)
    top_z = zg + H * sc
    tops = np.nonzero(r_t <= tops_radius)[0]
    near = (forest["mind"] <= blocker_radius) | (r_t <= blocker_radius)
    bx = x[near]; by = y[near]; bzg = zg[near]; bH = H[near] * sc[near]
    bwr = wr_ind[ind[near]]; bcs = cs_ind[ind[near]]
    # sun horizontal direction and elevation slope
    sx, sy, sz = SUN_DIR
    sh = math.hypot(sx, sy)
    ux, uy = sx / sh, sy / sh
    slope = sz / sh
    free = 0
    for ti in tops:
        px, py, pz = x[ti], y[ti], top_z[ti]
        # blockers ahead along the horizontal sun ray
        dx = bx - px; dy = by - py
        t = dx * ux + dy * uy
        perp = np.abs(dx * uy - dy * ux)
        ahead = (t > 1.5) & (t < blocker_radius + 160.0)
        if not np.any(ahead):
            free += 1
            continue
        # near terrain (within 220 m of path/target) blocking along sun ray
        ts = np.arange(2.0, 221.0, 4.0)
        rxs = px + ux * ts
        rys = py + uy * ts
        rzs = pz + slope * ts
        # only near terrain blockers (points within 220 m of path or target)
        npx = path_points()
        near_terr = (np.hypot(rxs, rys) <= 220.0)
        if np.any(near_terr):
            # path-distance test approximated by target disk + path points
            for fp in npx:
                near_terr |= np.hypot(rxs - fp[0], rys - fp[1]) <= 220.0
            th = height(rxs[near_terr], rys[near_terr])
            if np.any(rzs[near_terr] < th):
                free += 0  # blocked by near terrain
                terrain_blocked = True
                continue
        idxs = np.nonzero(ahead)[0]
        blocked = False
        for j in idxs:
            tt = float(t[j])
            rz = pz + slope * tt
            z0 = bzg[j]; Hj = bH[j]
            if rz < z0 or rz > z0 + Hj + 0.4:
                continue
            frac_bot = (rz - z0) / max(Hj, 1e-6)
            d_top = 1.0 - frac_bot          # fraction down from top
            # sparse spruce crown effective fill (solid cone overestimates)
            rel = _cone_rel_simple(d_top)
            rad = max(0.22, 0.25 * 0.5 * bwr[j] * Hj * rel)
            if perp[j] < rad:
                blocked = True
                break
        if not blocked:
            free += 1
    frac = float(free) / max(1, len(tops))
    return frac, int(len(tops)), int(near.sum())


_CONE_PTS = ((0.0, 0.0), (0.10, 0.12), (0.25, 0.30), (0.50, 0.56),
             (0.70, 0.86), (0.90, 1.00), (1.0, 1.04))


def _cone_rel_simple(d):
    if isinstance(d, np.ndarray):
        xp = [p[0] for p in _CONE_PTS]
        yp = [p[1] for p in _CONE_PTS]
        return np.interp(np.clip(d, 0.0, 1.0), xp, yp)
    d = min(max(float(d), 0.0), 1.0)
    for i in range(len(_CONE_PTS) - 1):
        d0, v0 = _CONE_PTS[i]; d1, v1 = _CONE_PTS[i + 1]
        if d <= d1:
            return v0 + (v1 - v0) * (d - d0) / max(d1 - d0, 1e-9)
    return 1.04


def view_crown_hits(forest, frames=(172, 186, 205, 222, 240, 258)):
    """Numpy-only 32x18 view-ray test: share of rays hitting a crown before
    the ground, using the trees' crown cones and terrain heights."""
    import forest_trees as ft
    x = forest["x"]; y = forest["y"]; zg = forest["z"]
    H = forest["height"]; sc = forest["scale"]; ind = forest["individual"]
    wr_ind = np.array([d["width_ratio"] for d in ft.INDIVIDUALS])
    cs_ind = np.array([d["crown_start"] for d in ft.INDIVIDUALS])
    # terrain / canopy grids around target/dive corridor
    xmin, xmax, ymin, ymax, cell = -600.0, 600.0, -900.0, 500.0, 3.0
    nx = int((xmax - xmin) / cell) + 1
    ny = int((ymax - ymin) / cell) + 1
    gx = xmin + (np.arange(nx) + 0.5) * cell - cell * 0.5
    gy = ymin + (np.arange(ny) + 0.5) * cell - cell * 0.5
    GX, GY = np.meshgrid(gx, gy, indexing='xy')
    ground = height(GX, GY)
    canopy = np.full_like(ground, -1e9)
    # rasterise trees inside the grid + margin
    maxR = 0.5 * wr_ind[ind] * H * sc * 1.04
    sel = (x > xmin - maxR) & (x < xmax + maxR) & (y > ymin - maxR) & (y < ymax + maxR)
    idxs = np.nonzero(sel)[0]
    for i in idxs:
        R = maxR[i]
        ix0 = max(0, int((x[i] - R - xmin) / cell))
        ix1 = min(nx - 1, int((x[i] + R - xmin) / cell) + 1)
        iy0 = max(0, int((y[i] - R - ymin) / cell))
        iy1 = min(ny - 1, int((y[i] + R - ymin) / cell) + 1)
        if ix1 < ix0 or iy1 < iy0:
            continue
        subX = GX[iy0:iy1 + 1, ix0:ix1 + 1] - x[i]
        subY = GY[iy0:iy1 + 1, ix0:ix1 + 1] - y[i]
        rr = np.hypot(subX, subY)
        inside = rr <= R
        if not np.any(inside):
            continue
        Ht = H[i] * sc[i]
        zbase = zg[i] + cs_ind[ind[i]] * Ht
        # crown top surface: zbase at outer edge -> zg+Ht at trunk
        zsurf = zbase + (zg[i] + Ht - zbase) * np.clip(1.0 - (rr / R) ** 1.6, 0.0, 1.0)
        cur = canopy[iy0:iy1 + 1, ix0:ix1 + 1]
        canopy[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(inside & (zsurf > cur), zsurf, cur)
    out = {}
    import path as camera_path
    for frame in frames:
        st = camera_path.state(frame)
        pos = np.array(st.position, dtype=np.float64)
        f = np.array(st.aim, dtype=np.float64); f /= np.linalg.norm(f)
        upw = np.array([0.0, 0.0, 1.0])
        right = np.cross(f, upw); right /= np.linalg.norm(right)
        up = np.cross(right, f)
        roll = math.radians(float(st.roll))
        cr, sr = math.cos(roll), math.sin(roll)
        r2 = right * cr + up * sr
        u2 = up * cr - right * sr
        focal = float(st.focal_length)
        tanx = 18.0 / focal
        tany = 10.125 / focal
        # 32 x 18 ray directions
        dirs = []
        for j in range(18):
            v = ((j + 0.5) / 18.0 * 2.0 - 1.0)
            for i in range(32):
                u = ((i + 0.5) / 32.0 * 2.0 - 1.0)
                d = f + r2 * (u * tanx) + u2 * (v * tany)
                d /= np.linalg.norm(d)
                dirs.append(d)
        dirs = np.array(dirs)
        n = len(dirs)
        active = np.ones(n, dtype=bool)
        hit_crown = np.zeros(n, dtype=bool)
        tmax = 1200.0
        dt = 1.2
        t = 1.0
        while t < tmax and np.any(active):
            pts = pos[None, :] + dirs * t
            px = pts[:, 0]; py = pts[:, 1]; pz = pts[:, 2]
            ix = np.floor((px - xmin) / cell).astype(np.int64)
            iy = np.floor((py - ymin) / cell).astype(np.int64)
            inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            gz = np.where(inb, ground[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], -1e9)
            cz = np.where(inb, canopy[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], -1e9)
            hitc = active & (pz <= cz) & (pz > gz)
            hitg = active & (pz <= gz)
            hit_crown |= hitc
            active &= ~(hitc | hitg)
            t += dt
        out[frame] = float(hit_crown.mean())
    return out


def camera_path_geometry_clearance(forest, twig_need=0.5, trunk_need=1.5):
    """Numpy-only check of camera path against conservative tree cones/trunks
    for frames 1..330: twigs >=0.5 m, trunks >=1.5 m."""
    import forest_trees as ft
    import path as camera_path
    x = forest["x"]; y = forest["y"]; zg = forest["z"]
    H = forest["height"]; sc = forest["scale"]; ind = forest["individual"]
    wr = np.array([d["width_ratio"] for d in ft.INDIVIDUALS])
    cs = np.array([d["crown_start"] for d in ft.INDIVIDUALS])
    chest = np.array([d["chest_dia"] for d in ft.INDIVIDUALS])
    min_twig = 1e9; min_trunk = 1e9
    min_twig_frame = 0; min_trunk_frame = 0
    for f in range(1, 331):
        st = camera_path.state(f)
        cx, cy, cz = st.position
        d = np.hypot(x - cx, y - cy)
        near = np.nonzero(d < 18.0)[0]
        for i in near:
            dist = float(d[i])
            Ht = H[i] * sc[i]
            zbase = zg[i]
            ztop = zbase + Ht
            zcrown0 = zbase + cs[ind[i]] * Ht
            R = 0.5 * wr[ind[i]] * Ht
            # trunk clearance (conservative trunk/root radius)
            tr = max(0.20, 0.5 * chest[ind[i]] * 1.5 * sc[i])
            ctr = dist - tr
            if ctr < min_trunk:
                min_trunk = ctr; min_trunk_frame = f
            if zcrown0 <= cz <= ztop:
                frac_bot = (cz - zbase) / max(Ht, 1e-6)
                rel = _cone_rel_simple(1.0 - frac_bot)
                rc = R * rel
                ctw = dist - rc
                if ctw < min_twig:
                    min_twig = ctw; min_twig_frame = f
            elif cz < zcrown0:
                # below crown: dead twigs near trunk (small)
                ctw = dist - (tr + 0.25)
                if ctw < min_twig:
                    min_twig = ctw; min_twig_frame = f
    return dict(min_twig_clearance=float(min_twig),
                min_twig_frame=int(min_twig_frame),
                min_trunk_clearance=float(min_trunk),
                min_trunk_frame=int(min_trunk_frame),
                ok=bool(min_twig >= twig_need and min_trunk >= trunk_need))


def dive_sun_blockers(forest, blocker_radius=30.0, floor_radius=40.0,
                      samples=1600, seed=42):
    """Pick the dive near-sun blocker set: only trees within blocker_radius
    of the target (a thin set vs the near 220 m group).  Compute with numpy
    the share of the floor within floor_radius of target that gets direct sun
    past those blockers (solid crown cones, no terrain blockers) and the
    share of trunks within floor_radius with a sunlit side."""
    import forest_trees as ft
    x = forest["x"]; y = forest["y"]; zg = forest["z"]
    H = forest["height"]; sc = forest["scale"]; ind = forest["individual"]
    r = np.hypot(x, y)
    cand = np.nonzero(r <= blocker_radius)[0]
    mask = np.zeros(len(x), dtype=bool)
    mask[cand] = True
    wr = np.array([d["width_ratio"] for d in ft.INDIVIDUALS])
    cs = np.array([d["crown_start"] for d in ft.INDIVIDUALS])
    sx, sy, sz = SUN_DIR
    sh = math.hypot(sx, sy)
    ux, uy = sx / sh, sy / sh
    slope = sz / sh
    rng = np.random.default_rng(seed)
    rr = floor_radius * np.sqrt(rng.random(samples))
    th = rng.uniform(0.0, 2.0 * math.pi, samples)
    fx = rr * np.cos(th); fy = rr * np.sin(th)
    fz = height(fx, fy) + 0.02
    cx = x[cand]; cy = y[cand]; czg = zg[cand]
    cH = H[cand] * sc[cand]; cwr = wr[ind[cand]] * cH * 0.5
    ccs = cs[ind[cand]]
    free = 0
    for i in range(samples):
        px, py, pz = fx[i], fy[i], fz[i]
        dx = cx - px; dy = cy - py
        t = dx * ux + dy * uy
        perp = np.abs(dx * uy - dy * ux)
        ok = (t > 0.4) & (t < blocker_radius + 55.0)
        blk = False
        for j in range(len(cand)):
            if not ok[j]:
                continue
            rz = pz + slope * t[j]
            z0 = czg[j]; Hj = cH[j]
            if rz < z0 - 0.1 or rz > z0 + Hj + 0.3:
                continue
            hfrac = (rz - z0) / max(Hj, 1e-6)
            rel = _cone_rel_simple(1.0 - hfrac)
            rad = max(0.25, cwr[j] * rel)
            if perp[j] < rad:
                blk = True
                break
        if not blk:
            free += 1
    floor_free = free / max(1, samples)
    # trunks within floor_radius: sunlit side test at 1.2 m on sunward side
    trunks = np.nonzero((r > 0.5) & (r <= floor_radius))[0]
    lit = 0
    bx = x[cand]; by = y[cand]; bzg = zg[cand]; bH = H[cand] * sc[cand]
    bwr = np.array([wr[ind[cand]][j] * bH[j] * 0.5 for j in range(len(cand))])
    for ti in trunks:
        # point on sunward side of trunk, 1.2 m up
        tx = x[ti] - ux * 0.55; ty = y[ti] - uy * 0.55
        tz = zg[ti] + 1.2
        dx = bx - tx; dy = by - ty
        t = dx * ux + dy * uy
        perp = np.abs(dx * uy - dy * ux)
        ok = (t > 0.5) & (t < blocker_radius + 70.0)
        blk = False
        for j in range(len(cand)):
            if not ok[j] or cand[j] == ti:
                continue
            rz = tz + slope * t[j]
            z0 = bzg[j]; Hj = bH[j]
            if rz < z0 - 0.1 or rz > z0 + Hj + 0.3:
                continue
            hfrac = (rz - z0) / max(Hj, 1e-6)
            rel = _cone_rel_simple(1.0 - hfrac)
            rad = max(0.25, bwr[j] * rel)
            if perp[j] < rad:
                blk = True
                break
        if not blk:
            lit += 1
    trunk_lit = lit / max(1, len(trunks))
    return {
        "mask": mask, "n_blockers": int(len(cand)),
        "floor_free": float(floor_free),
        "trunk_sun_side": float(trunk_lit),
        "n_floor_samples": int(samples), "n_trunks": int(len(trunks)),
    }


def unified_blocker_mask(forest, near_radius=30.0, floor_radius=40.0,
                          samples=300, seed=17):
    """Unified sun blockers: keep all trees within near_radius of target
    (same gaps as old near sun B) and all trees that do NOT intercept any
    clearing sample ray to the sun; outside trees on the sun corridor are
    removed from the blocker collection so clearing shafts stay open while
    every other tree still casts real neighbour shadows."""
    import forest_trees as ft
    x = forest["x"]; y = forest["y"]; zg = forest["z"]
    H = forest["height"]; sc = forest["scale"]; ind = forest["individual"]
    r = np.hypot(x, y)
    allowed = np.ones(len(x), dtype=bool)
    cand = np.nonzero((r > near_radius) & (r < 600.0))[0]
    wr = np.array([d["width_ratio"] for d in ft.INDIVIDUALS])
    sx, sy, sz = SUN_DIR
    sh = math.hypot(sx, sy)
    ux, uy = sx / sh, sy / sh
    slope = sz / sh
    rng = np.random.default_rng(seed)
    rr = floor_radius * np.sqrt(rng.random(samples))
    th = rng.uniform(0.0, 2.0 * math.pi, samples)
    fx = rr * np.cos(th); fy = rr * np.sin(th)
    fz = height(fx, fy) + 0.02
    cx = x[cand]; cy = y[cand]; cz = zg[cand]
    cH = H[cand] * sc[cand]
    cwr = 0.5 * wr[ind[cand]] * cH
    blocked_any = np.zeros(len(cand), dtype=bool)
    for i in range(samples):
        px, py, pz = fx[i], fy[i], fz[i]
        dx = cx - px; dy = cy - py
        t = dx * ux + dy * uy
        perp = np.abs(dx * uy - dy * ux)
        ok = (t > 0.4) & (t < 580.0)
        rz = pz + slope * t
        inside = ok & (rz >= cz) & (rz <= cz + cH + 0.3)
        if not np.any(inside):
            continue
        hfrac = (rz - cz) / np.maximum(cH, 1e-6)
        rel = _cone_rel_simple(1.0 - np.clip(hfrac, 0.0, 1.0))
        rad = np.maximum(0.25, cwr * rel)
        blocked_any |= inside & (perp < rad)
    excluded = cand[blocked_any]
    allowed[excluded] = False
    return allowed, int(len(excluded))


def audit_unified_sun(forest, elevation_deg=10.0, allowed_mask=None,
                       tops_radius=120.0, samples_t=100, crown_fill=0.25):
    """Arithmetic audit: cast rays from tops of trees within tops_radius of
    target toward the sun at given elevation (same azimuth as SUN_DIR);
    count tops whose first blocking is terrain vs tree vs free."""
    import forest_trees as ft
    x = forest["x"]; y = forest["y"]; zg = forest["z"]
    H = forest["height"]; sc = forest["scale"]; ind = forest["individual"]
    r = np.hypot(x, y)
    tops = np.nonzero(r <= tops_radius)[0]
    if allowed_mask is None:
        allowed_mask = np.ones(len(x), dtype=bool)
    wr = np.array([d["width_ratio"] for d in ft.INDIVIDUALS])
    cs = np.array([d["crown_start"] for d in ft.INDIVIDUALS])
    az = math.radians(-12.0 - 25.0)  # -37 deg
    el = math.radians(elevation_deg)
    sx = math.sin(az) * math.cos(el)
    sy = math.cos(az) * math.cos(el)
    sz = math.sin(el)
    sh = math.hypot(sx, sy)
    ux, uy = sx / sh, sy / sh
    slope = sz / sh
    blockers = np.nonzero(allowed_mask)[0]
    bx = x[blockers]; by = y[blockers]; bzg = zg[blockers]
    bH = H[blockers] * sc[blockers]
    bwr = 0.5 * wr[ind[blockers]] * bH
    bcs = cs[ind[blockers]]
    nt_terr = 0; nt_tree = 0; nt_free = 0
    ts = np.arange(3.0, 900.0, 900.0 / samples_t)
    for ti in tops:
        px, py = x[ti], y[ti]
        pz = zg[ti] + H[ti] * sc[ti]
        # terrain first along ray
        if nt_terr >= 0:
            rx = px + ux * ts
            ry = py + uy * ts
            rz = pz + slope * ts
            th = height(rx, ry)
            if np.any(rz < th):
                nt_terr += 1
                continue
        dx = bx - px; dy = by - py
        t = dx * ux + dy * uy
        perp = np.abs(dx * uy - dy * ux)
        ok = (t > 0.5) & (t < 900.0) & (blockers != ti)
        if not np.any(ok):
            nt_free += 1
            continue
        rz = pz + slope * t
        hfrac = (rz - bzg) / np.maximum(bH, 1e-6)
        inside = ok & (hfrac > 0.0) & (hfrac <= 1.02)
        if not np.any(inside):
            nt_free += 1
            continue
        rel = _cone_rel_simple(1.0 - np.clip(hfrac, 0.0, 1.0))
        rad = np.maximum(0.22, crown_fill * bwr * rel)
        hit = inside & (perp < rad)
        if np.any(hit):
            nt_tree += 1
        else:
            nt_free += 1
    n = len(tops)
    return {"elevation_deg": elevation_deg, "tops": int(n),
            "terrain_hits": int(nt_terr), "tree_hits": int(nt_tree),
            "free": int(nt_free),
            "terrain_pct": 100.0 * nt_terr / max(1, n),
            "tree_pct": 100.0 * nt_tree / max(1, n),
            "free_pct": 100.0 * nt_free / max(1, n)}


def _flakes_note_unused():
    return None


def _crown_bumps_xy(x, y):
    """Crown-sized jittered-cell bump field (spacing 6-9 m, up to 8 m high)
    for the distant hills beyond the FAR-tree limit.  Returns (h, tint)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    s = 7.4
    ix = np.floor(x / s).astype(np.int64)
    iy = np.floor(y / s).astype(np.int64)
    best = np.zeros(x.shape, dtype=np.float64)
    btint = np.full(x.shape, 0.5, dtype=np.float64)
    for ox in (-1, 0, 1):
        cx = ix + ox
        for oy in (-1, 0, 1):
            cy = iy + oy
            h1 = _hash2(cx, cy, 91.0)
            h2 = _hash2(cx, cy, 17.0)
            h3 = _hash2(cx, cy, 43.0)
            h4 = _hash2(cx, cy, 71.0)
            sx = (cx + 0.2 + 0.6 * h1) * s
            sy = (cy + 0.2 + 0.6 * h2) * s
            rad = s * (0.42 + 0.22 * h3)
            hc = 4.0 + 4.0 * h4
            d = np.hypot(x - sx, y - sy) / np.maximum(rad, 1e-6)
            prof = np.clip(1.0 - d * d, 0.0, 1.0)
            hh = hc * (prof ** 0.55)
            take = hh > best
            best = np.where(take, hh, best)
            btint = np.where(take, h1, btint)
    return best, btint


def far_canopy_mesh():
    """Displaced far-hill canopy surface beyond the FAR-tree limit (~2.2 km):
    three ridge strips with crown-sized 6-9 m bumps up to 8 m high, green
    forest colours; mesh resolution ~6 m for a jagged skyline."""
    step = 6.0
    bands = ((1260.0, 2350.0), (2500.0, 3850.0), (4300.0, 6150.0))
    b_vals = np.arange(-1600.0, 1600.0 + 1e-6, step)
    Vs = []
    Ts = []
    Cs = []
    off = 0
    for a0, a1 in bands:
        a_vals = np.arange(a0, a1 + 1e-6, step)
        A, B = np.meshgrid(a_vals, b_vals, indexing='ij')
        X, Y = ab_to_xy(A, B)
        Zt = height(X, Y)
        bump, tint = _crown_bumps_xy(X, Y)
        Z = Zt + bump
        # forest colours varied per crown cell
        n1 = fbm(X / 55.0, Y / 55.0, 81.0, 2)
        base_g = np.array([0.050, 0.078, 0.036])
        fresh = np.array([0.080, 0.115, 0.042])
        blue = np.array([0.038, 0.072, 0.050])
        yellow = np.array([0.095, 0.105, 0.040])
        dead = np.array([0.085, 0.078, 0.068])
        col = np.zeros((A.shape[0], A.shape[1], 3), dtype=np.float32)
        col[:] = base_g
        t = tint
        m_blue = (t > 0.37) & (t <= 0.59)
        m_fresh = (t > 0.59) & (t <= 0.89)
        m_yel = (t > 0.89) & (t <= 0.97)
        m_dead = t > 0.97
        col[m_blue] = blue
        col[m_fresh] = fresh
        col[m_yel] = yellow
        col[m_dead] = dead
        shade = 0.78 + 0.42 * n1[:, :, None]
        col = (col * shade).astype(np.float32)
        V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)
        C = col.reshape(-1, 3)
        na, nb = A.shape
        ii, jj = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing='ij')
        i00 = (ii * nb + jj).ravel() + off
        i10 = ((ii + 1) * nb + jj).ravel() + off
        i01 = (ii * nb + jj + 1).ravel() + off
        i11 = ((ii + 1) * nb + jj + 1).ravel() + off
        T = np.concatenate([
            np.stack([i00, i10, i11], axis=1),
            np.stack([i00, i11, i01], axis=1)], axis=0).astype(np.int32)
        Vs.append(V); Ts.append(T); Cs.append(C)
        off += na * nb
    return (np.concatenate(Vs, axis=0).astype(np.float64),
            np.concatenate(Ts, axis=0), np.concatenate(Cs, axis=0))


if __name__ == "__main__":
    t0 = time.time()
    F = build_forest(verbose=True)
    print("terrain height checks:")
    for x, y in [(0, 0), (180.7, -850.3), (1.17, -23.05), (-20, -100)]:
        print("  h(%.1f,%.1f)=%.4f path.ground=%.4f"
              % (x, y, float(height(x, y)), camera_path.ground_height(x, y)))
    print("sun dir", tuple(round(c, 4) for c in SUN_DIR))
    cl = check_camera_clearance(F, verbose=True)
    cov = forest_cover(F, verbose=True)
    print("valley local checks %.2fs" % (time.time() - t0))
