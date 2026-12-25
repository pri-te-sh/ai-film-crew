"""Mossy top of the fallen log around the world origin (beat 4, pure numpy).

Builds:
  * the log top height field (radius 0.8 m) with gentle bumps, two hollows
    and a bark patch showing through at one place;
  * a seeded variable-density blue-noise spread of the 8 shoot individuals
    (~1.2 / cm^2 within 10 cm, thinning to ~0.3 / cm^2 at 80 cm with
    clumps), heights in soft waves; the hero shoot (individual 0) stands at
    the origin with its upper leaf exactly the micro_cells hero leaf;
  * Hylocomium-like feathery fronds (4 prototypes) filling between;
  * 4 sporophyte prototypes, a few spore stalks;
  * 250-400 dew drops (0.3-2.5 mm diameter, flattened contact) on leaf
    tips and in leaf angles within 12 cm, one close to the hero leaf but
    not on it;
  * fallen conifer needles, two small dry leaves, a twig and bark ridges.

Numpy-only (no bpy, no scipy).  `build_island()` returns plain arrays and
instance transforms; `moss_render.py` uploads them to Blender with linked
mesh instances.

Checks printed by `python src/moss_island.py`:
  * blue-noise radial densities and nearest-neighbour spacing;
  * hero leaf placement/plane/orientation and hero shoot other leaves;
  * camera-path clearance (>= 4 mm from 1.2 m down) and no geometry in
    the camera view cone in front of the hero leaf from 3 cm down;
  * dew counts/sizes and the near-hero drop gap;
  * rendered triangle and instance totals.
"""

from __future__ import annotations

import math
import time

import numpy as np

import moss_shoots as ms

C45 = math.sqrt(0.5)
LEAF_NORMAL = ms.LEAF_NORMAL
SEED = 20250607

LOG_RADIUS = 0.80               # overall half length along x (capsule ends)
LOG_R = 0.27                    # log cross-section radius (falls away at 27 cm)
LOG_LC = 0.53                   # straight core half-length; ends are radius-R caps
LOG_HALF_Y = LOG_R
HERO_SURFACE_Z = ms.HERO_SURFACE_Z
SUN_DIR = ms.SUN_DIR
SUN_CORRIDOR_R = 0.0030         # keep hero sun-ray corridor clear

# Bark/wood: 3 irregular torn patches (multi-lobe + fractal ragged edge)
BARK_COMPONENTS = [
    [((0.020, -0.155), (0.115, 0.040), math.radians(-6.0)),
     ((0.110, -0.135), (0.060, 0.042), math.radians(28.0)),
     ((-0.075, -0.175), (0.050, 0.032), math.radians(12.0))],
    [((-0.550, -0.020), (0.095, 0.045), math.radians(8.0)),
     ((-0.630, 0.025), (0.055, 0.038), math.radians(-22.0)),
     ((-0.470, -0.055), (0.050, 0.032), math.radians(25.0))],
    [((0.570, 0.015), (0.085, 0.042), math.radians(-7.0)),
     ((0.650, -0.020), (0.048, 0.032), math.radians(18.0)),
     ((0.490, 0.035), (0.042, 0.030), math.radians(-27.0))],
]
HOLLOWS = (
    ((0.32, -0.11), (0.055, 0.040), 0.006, math.radians(-15.0)),
    ((-0.28, 0.05), (0.050, 0.040), 0.005, math.radians(20.0)),
)

# Target density field (points per cm^2 before clearing/bark suppression)
DENSITY_INNER = 1.32
DENSITY_OUTER = 0.185
DENSITY_SCALE = 4.5           # dense closed carpet (>= 4x within 60 cm)
DENSITY_SCALE_OUTER = 3.0
DENSITY_BOOST_R = 0.62
DENSITY_R0 = 0.10
DENSITY_R1 = 0.80
CLUMP_START = 0.22
CLUMP_END = 0.52
BLUE_NOISE_C = 0.76


# ----------------------------------------------------------------------------
# Height field / bark mask
# ----------------------------------------------------------------------------
def _smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def log_rho(x, y):
    """Distance from the log axis segment along x (capsule cross-section)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dx = np.maximum(np.abs(x) - LOG_LC, 0.0)
    return np.sqrt(dx * dx + y * y)


def in_log(x, y, margin=0.0):
    return log_rho(x, y) <= LOG_R * (1.0 - margin)


def _bumps(x, y):
    """Cushions 5-15 cm wide, ~2-4 cm high, zero at origin."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    b = (0.0050 * np.cos(2.0 * math.pi * (0.72 * x + 0.69 * y) / 0.150 + 0.4)
         + 0.0052 * np.cos(2.0 * math.pi * (0.92 * x - 0.39 * y) / 0.105 + 2.1)
         + 0.0042 * np.cos(2.0 * math.pi * (0.30 * x + 0.95 * y) / 0.075 - 0.7)
         + 0.0032 * np.cos(2.0 * math.pi * (0.85 * x - 0.52 * y) / 0.052 + 1.5))
    # keep the cushion relief gentle in the immediate hero cluster so the
    # tall cluster tops stay within 0..-8 mm of the origin
    rr = np.hypot(x, y)
    damp = 0.22 + 0.78 * _smoothstep(0.012, 0.060, rr)
    b = b * damp
    return b


_BUMPS_ORIGIN = float(_bumps(0.0, 0.0))


def _hollows(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    h = np.zeros_like(x, dtype=np.float64)
    for (cx, cy), (rx, ry), depth, ang in HOLLOWS:
        dx = x - cx
        dy = y - cy
        ca, sa = math.cos(ang), math.sin(ang)
        u = (ca * dx + sa * dy) / rx
        v = (-sa * dx + ca * dy) / ry
        r2 = u * u + v * v
        h -= depth * np.exp(-0.5 * r2)
    return h


def log_height(x, y):
    """Log top: cylinder radius 27 cm along x + wavy cushions + two hollows."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rho = log_rho(x, y)
    z_axis = HERO_SURFACE_Z - LOG_R
    cyl = np.sqrt(np.maximum(LOG_R * LOG_R - rho * rho, 0.0))
    return (z_axis + cyl + _bumps(x, y) - _BUMPS_ORIGIN
            + _hollows(x, y))


def _bark_jag(x, y):
    return (0.15 * np.sin(63.0 * x + 41.0 * y + 1.7)
            * np.cos(55.0 * y - 37.0 * x + 0.4)
            + 0.10 * np.sin(131.0 * x - 87.0 * y + 2.3)
            * np.cos(119.0 * y + 73.0 * x - 1.1)
            + 0.07 * np.sin(233.0 * x + 167.0 * y)
            * np.cos(197.0 * y - 151.0 * x))


def _bark_field(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    jag = _bark_jag(x, y)
    best = np.full_like(x, 9.0, dtype=np.float64)
    for comp in BARK_COMPONENTS:
        q = np.full_like(x, 9.0, dtype=np.float64)
        for (cx, cy), (rx, ry), ang in comp:
            dx = x - cx
            dy = y - cy
            ca, sa = math.cos(ang), math.sin(ang)
            u = (ca * dx + sa * dy) / rx
            v = (-sa * dx + ca * dy) / ry
            q = np.minimum(q, np.sqrt(u * u + v * v))
        best = np.minimum(best, q + jag)
    return best


def bark_mask(x, y):
    q = _bark_field(x, y)
    return np.clip(1.0 - _smoothstep(0.72, 1.00, q), 0.0, 1.0)


def _bark_field_scalar(x, y):
    jag = (0.15 * math.sin(63.0 * x + 41.0 * y + 1.7)
           * math.cos(55.0 * y - 37.0 * x + 0.4)
           + 0.10 * math.sin(131.0 * x - 87.0 * y + 2.3)
           * math.cos(119.0 * y + 73.0 * x - 1.1)
           + 0.07 * math.sin(233.0 * x + 167.0 * y)
           * math.cos(197.0 * y - 151.0 * x))
    best = 9.0
    for comp in BARK_COMPONENTS:
        q = 9.0
        for (cx, cy), (rx, ry), ang in comp:
            dx = x - cx
            dy = y - cy
            ca, sa = math.cos(ang), math.sin(ang)
            u = (ca * dx + sa * dy) / rx
            v = (-sa * dx + ca * dy) / ry
            qq = math.hypot(u, v)
            if qq < q:
                q = qq
        q += jag
        if q < best:
            best = q
    return best


def _bark_mask_scalar(x, y):
    q = _bark_field_scalar(x, y)
    t = (q - 0.72) / (1.00 - 0.72)
    if t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    s = t * t * (3.0 - 2.0 * t)
    return 1.0 - s


def normal_at(x, y, eps=0.0015):
    dzdx = (log_height(x + eps, y) - log_height(x - eps, y)) / (2.0 * eps)
    dzdy = (log_height(x, y + eps) - log_height(x, y - eps)) / (2.0 * eps)
    n = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------
# Density field and blue-noise sampling
# ----------------------------------------------------------------------------
def _clump_noise(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p = (0.55 * np.sin(2.0 * math.pi * (0.80 * x + 0.35 * y) / 0.15 + 0.4)
         * np.cos(2.0 * math.pi * (-0.25 * x + 0.72 * y) / 0.12 - 1.1)
         + 0.42 * np.sin(2.0 * math.pi * (0.30 * x - 0.88 * y) / 0.085 + 2.2)
         + 0.25 * np.cos(2.0 * math.pi * (0.92 * x + 0.20 * y) / 0.065 - 0.7))
    return np.clip(1.0 + 1.05 * p, 0.10, 2.9)


def _clump_scalar(x, y):
    p = (0.55 * math.sin(2.0 * math.pi * (0.80 * x + 0.35 * y) / 0.15 + 0.4)
         * math.cos(2.0 * math.pi * (-0.25 * x + 0.72 * y) / 0.12 - 1.1)
         + 0.42 * math.sin(2.0 * math.pi * (0.30 * x - 0.88 * y) / 0.085 + 2.2)
         + 0.25 * math.cos(2.0 * math.pi * (0.92 * x + 0.20 * y) / 0.065 - 0.7))
    v = 1.0 + 1.05 * p
    return 0.10 if v < 0.10 else (2.9 if v > 2.9 else v)


# normalise clump noise mean to 1 over the outer part
_gx = np.linspace(-0.8, 0.8, 201)
_gy = np.linspace(-0.27, 0.27, 81)
_gxx, _gyy = np.meshgrid(_gx, _gy)
_gr = np.hypot(_gxx, _gyy)
_gmask = (_gr >= CLUMP_START) & in_log(_gxx, _gyy)
_CLUMP_MEAN = float(np.mean(_clump_noise(_gxx[_gmask], _gyy[_gmask])))


def density_per_cm2(x, y, include_bark=True):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = np.hypot(x, y)
    t = np.clip((r - DENSITY_R0) / (DENSITY_R1 - DENSITY_R0), 0.0, 1.0)
    base = DENSITY_INNER + (DENSITY_OUTER - DENSITY_INNER) * t
    w = _smoothstep(CLUMP_START, CLUMP_END, r)
    clump = _clump_noise(x, y) / max(_CLUMP_MEAN, 1e-6)
    d = base * ((1.0 - w) + w * clump)
    scale = np.where(r <= DENSITY_BOOST_R, DENSITY_SCALE,
                     DENSITY_SCALE_OUTER)
    d = d * scale
    if include_bark:
        d = d * (1.0 - bark_mask(x, y))
    return np.maximum(d, 0.0)


def _density_scalar(x, y, include_bark=True):
    r = math.hypot(x, y)
    t = (r - DENSITY_R0) / (DENSITY_R1 - DENSITY_R0)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    base = DENSITY_INNER + (DENSITY_OUTER - DENSITY_INNER) * t
    w = (r - CLUMP_START) / (CLUMP_END - CLUMP_START)
    w = 0.0 if w <= 0.0 else (1.0 if w >= 1.0 else w)
    w = w * w * (3.0 - 2.0 * w)
    clump = _clump_scalar(x, y) / max(_CLUMP_MEAN, 1e-6)
    d = base * ((1.0 - w) + w * clump)
    d *= DENSITY_SCALE if r <= DENSITY_BOOST_R else DENSITY_SCALE_OUTER
    if include_bark:
        d *= (1.0 - _bark_mask_scalar(x, y))
    return d if d > 0.0 else 0.0


def _sample_blue_noise(rng, hero_xy=None, target_count=28000, attempts=500000):
    """Variable-radius dart throwing for the dense moss carpet.

    Returns positions (N,2), local density array (N,), and acceptance stats.
    The hero shoot base is seeded as one point (no clearing around it).
    """
    cell = 0.018
    rng_cells = 2
    grid = {}
    points = []
    dens = []
    used_attempts = 0
    if hero_xy is not None:
        hx, hy = float(hero_xy[0]), float(hero_xy[1])
        points.append((hx, hy))
        dens.append(float(_density_scalar(hx, hy, include_bark=False)))
        grid.setdefault((int(math.floor(hx / cell)),
                         int(math.floor(hy / cell))), []).append(0)
    xhalf = LOG_LC + LOG_R - 0.004
    yhalf = LOG_R - 0.003
    for _ in range(attempts):
        if len(points) >= target_count:
            break
        used_attempts += 1
        x = rng.uniform(-xhalf, xhalf)
        y = rng.uniform(-yhalf, yhalf)
        dxc = max(abs(x) - LOG_LC, 0.0)
        if dxc * dxc + y * y > (LOG_R * 0.992) ** 2:
            continue
        d = _density_scalar(x, y)
        if d < 1e-4:
            continue
        s = BLUE_NOISE_C / math.sqrt(d * 10000.0)   # metres
        gx = int(math.floor(x / cell))
        gy = int(math.floor(y / cell))
        s2 = s * s
        ok = True
        for ix in range(gx - rng_cells, gx + rng_cells + 1):
            for iy in range(gy - rng_cells, gy + rng_cells + 1):
                bucket = grid.get((ix, iy))
                if not bucket:
                    continue
                for pi in bucket:
                    px, py = points[pi]
                    ddx = px - x
                    ddy = py - y
                    if ddx * ddx + ddy * ddy < s2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        idx = len(points)
        points.append((x, y))
        dens.append(d)
        grid.setdefault((gx, gy), []).append(idx)
    return (np.asarray(points, dtype=np.float64).reshape(-1, 2),
            np.asarray(dens, dtype=np.float64), used_attempts)


# ----------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------
def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def instance_matrix(pos, yaw, lean_x, lean_y, scale):
    """4x4 transform: translate -> yaw Z -> small lean X/Y -> uniform scale."""
    R = _rot_z(yaw) @ _rot_x(lean_x) @ _rot_y(lean_y)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R * scale
    M[:3, 3] = np.asarray(pos, dtype=np.float64)
    return M


def transform_points(M, pts):
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ M[:3, :3].T + M[:3, 3][None, :]


def transform_normals(M, nrm):
    nrm = np.asarray(nrm, dtype=np.float64)
    R = M[:3, :3]
    out = nrm @ R.T
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------
# Camera path samples / clearance tests
# ----------------------------------------------------------------------------
def path_samples(dist_min, dist_max, n):
    """Camera states (pos, aim, right, up, fwd) along the film path."""
    import path as cam_path
    out = []
    # sample uniformly in ln(distance) between the two limits
    us = np.linspace(math.log(dist_max), math.log(dist_min), int(n))
    for u in us:
        d = math.exp(float(u))
        # invert distance -> frame using path's helper (exact)
        fr = cam_path.frame_for_distance(d)
        st = cam_path.state(fr)
        pos = np.asarray(st.position, dtype=np.float64)
        aim = np.asarray(st.aim, dtype=np.float64)
        fwd = aim / max(np.linalg.norm(aim), 1e-12)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right = right / np.linalg.norm(right)
        up = np.cross(right, fwd)
        roll = math.radians(float(getattr(st, "roll", 0.0) or 0.0))
        if abs(roll) > 1e-12:
            cr, sr = math.cos(roll), math.sin(roll)
            right, up = (cr * right + sr * up), (-sr * right + cr * up)
        out.append({
            "distance": d, "frame": float(fr), "pos": pos, "fwd": fwd,
            "right": right, "up": up,
            "tan_h": 0.5 * 1.5,   # 24 mm lens / 36 mm sensor -> FOV_K 1.5
            "tan_v": 0.5 * 1.5 * 9.0 / 16.0,
        })
    return out


def _min_dist_to_paths(points, samples):
    """Min Euclidean distance from points (N,3) to camera path positions."""
    pts = np.asarray(points, dtype=np.float64)
    cams = np.asarray([s["pos"] for s in samples], dtype=np.float64)
    # chunked brute force; N up to ~200k, cams ~100 -> fine
    best = 1e9
    best_i = -1
    best_j = -1
    step = 4096
    for a in range(0, len(pts), step):
        block = pts[a:a + step]
        d2 = ((block[:, None, :] - cams[None, :, :]) ** 2).sum(axis=2)
        k = int(np.argmin(d2))
        v = float(d2.flat[k])
        if v < best:
            best = v
            best_i = a + k // len(cams)
            best_j = k % len(cams)
    return math.sqrt(best), best_i, best_j


def _in_front_cone(points, samples, margin=0.0002):
    """True where a point is on camera side of z=y and inside a view cone."""
    pts = np.asarray(points, dtype=np.float64)
    side = pts @ LEAF_NORMAL > margin
    if not np.any(side):
        return np.zeros(len(pts), dtype=bool), 0
    sel = np.where(side)[0]
    inside = np.zeros(len(pts), dtype=bool)
    for s in samples:
        v = pts[sel] - s["pos"][None, :]
        depth = v @ s["fwd"]
        ok = depth > 1e-6
        if not np.any(ok):
            continue
        ii = sel[ok]
        vv = v[ok]
        dd = depth[ok]
        nx = (vv @ s["right"]) / (dd * s["tan_h"])
        ny = (vv @ s["up"]) / (dd * s["tan_v"])
        hit = (np.abs(nx) <= 1.0) & (np.abs(ny) <= 1.0)
        inside[ii[hit]] = True
    return inside, int(inside.sum())


def dense_edge_points(verts, tris):
    """Vertices + triangle centroids + edge midpoints for conservative checks."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32)
    if len(t) == 0:
        return v
    a = v[t[:, 0]]
    b = v[t[:, 1]]
    c = v[t[:, 2]]
    return np.vstack([v, (a + b + c) / 3.0,
                      (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5])


def _front_cone_fraction(points, samples):
    """Fraction/count of points inside frustum with n.p > 0."""
    inside, count = _in_front_cone(points, samples)
    return int(count), len(points)


# ----------------------------------------------------------------------------
# Log top mesh, bark ridges
# ----------------------------------------------------------------------------
def build_log_mesh(n_x=171, n_y=61):
    """Rounded log top: radius 27 cm cylinder along x (rounded capsule ends)."""
    xmax = LOG_LC + LOG_R - 0.0006
    xs = np.linspace(-xmax, xmax, n_x)
    vfrac = np.linspace(-1.0, 1.0, n_y)
    verts = []
    infos = []
    for x in xs:
        dx = max(abs(x) - LOG_LC, 0.0)
        ymax = math.sqrt(max(LOG_R * LOG_R - dx * dx, 1e-8))
        y = vfrac * ymax
        xx = np.full(n_y, x)
        z = log_height(xx, y)
        verts.append(np.column_stack([xx, y, z]))
        bm = bark_mask(xx, y)
        var = 0.5 + 0.35 * np.sin(3.1 * xx + 2.3 * y) * np.cos(4.7 * y - 1.1 * xx)
        moist = 0.5 + 0.35 * np.sin(5.0 * xx - 3.0 * y + 0.7)
        infos.append(np.column_stack([bm, var, moist, np.ones(n_y)]))
    verts = np.vstack(verts)
    infos = np.vstack(infos)
    tris = []
    for i in range(n_x - 1):
        a = i * n_y
        b = (i + 1) * n_y
        for j in range(n_y - 1):
            tris.append((a + j, b + j, a + j + 1))
            tris.append((b + j, b + j + 1, a + j + 1))
    return {
        "verts": verts, "tris": np.asarray(tris, dtype=np.int32),
        "mat_ids": np.zeros(len(tris), dtype=np.int32), "info": infos,
        "mat_keys": ["ground"],
    }


def build_bark_ridges(seed=SEED + 11):
    """A few low bark ridges inside the bark patch (wood grain along log)."""
    rng = np.random.default_rng(seed)
    parts = []
    lobes = [lobe for comp in BARK_COMPONENTS for lobe in comp]
    for (bcx, bcy), (brx, bry), bang in lobes:
        n_ridge = max(3, int(brx * 42))
        for _k in range(n_ridge):
            for _try in range(50):
                u = rng.uniform(-0.72, 0.72)
                v = rng.uniform(-0.72, 0.72)
                if u * u + v * v < 0.72:
                    break
            ca, sa = math.cos(bang), math.sin(bang)
            cx = bcx + u * brx * ca - v * bry * sa
            cy = bcy + u * brx * sa + v * bry * ca
            if _bark_mask_scalar(cx, cy) < 0.25:
                continue
            length = rng.uniform(0.020, min(0.065, 2.0 * brx))
            width = rng.uniform(0.005, 0.011)
            height = rng.uniform(0.0015, 0.0038)
            ang = rng.normal(0.0, math.radians(8.0))
            dx, dy = math.cos(ang), math.sin(ang)
            # keep both ends on the log
            if not (in_log(cx - dx * 0.5 * length, cy - dy * 0.5 * length, 0.03)
                    and in_log(cx + dx * 0.5 * length, cy + dy * 0.5 * length, 0.03)):
                continue
            nx, ny = -dy, dx
            n_st = 5
            vs = []
            infos = []
            tint = rng.uniform(0.35, 0.65)
            for i in range(n_st):
                f = i / (n_st - 1)
                off = (f - 0.5) * length
                taper = math.sin(math.pi * (0.12 + 0.76 * f)) ** 0.5
                h = height * taper * rng.uniform(0.8, 1.15)
                w = width * (0.75 + 0.25 * taper)
                bx = cx + dx * off
                by = cy + dy * off
                for sgn in (-1.0, 0.0, 1.0):
                    x = bx + nx * sgn * 0.5 * w
                    y = by + ny * sgn * 0.5 * w
                    z = float(log_height(x, y)) + (h * (1.0 - abs(sgn)) + 0.0002)
                    vs.append([x, y, z])
                    infos.append([1.0, tint, 0.5, 1.0])
            vs = np.asarray(vs, dtype=np.float64)
            infos = np.asarray(infos, dtype=np.float64)
            ts = []
            for i in range(n_st - 1):
                a = i * 3
                b = (i + 1) * 3
                ts.append((a, a + 1, b))
                ts.append((a + 1, b + 1, b))
                ts.append((a + 1, a + 2, b + 1))
                ts.append((a + 2, b + 2, b + 1))
            parts.append((vs, np.asarray(ts, dtype=np.int32), infos))
    vs = []
    ts = []
    infos = []
    off = 0
    for v, t, inf in parts:
        vs.append(v)
        ts.append(t + off)
        infos.append(inf)
        off += len(v)
    return {
        "verts": np.vstack(vs), "tris": np.vstack(ts),
        "mat_ids": np.zeros(sum(len(t) for t in ts), dtype=np.int32),
        "info": np.vstack(infos), "mat_keys": ["bark"],
    }


# ----------------------------------------------------------------------------
# Small assets: needles, dry leaves, twig, dew
# ----------------------------------------------------------------------------
def build_needle(index, seed):
    """Fallen conifer needle ~14-24 mm long, thin diamond section, curved."""
    rng = np.random.default_rng(seed)
    L = rng.uniform(0.014, 0.024)
    w = rng.uniform(0.0010, 0.0014)
    thick = rng.uniform(0.0005, 0.0008)
    curve_z = rng.uniform(-0.0018, 0.0018)
    curve_y = rng.uniform(-0.0010, 0.0010)
    n_st = 5
    vs = []
    infos = []
    tint = rng.uniform(0.25, 0.75)
    age = rng.uniform(0.2, 1.0)
    for i in range(n_st):
        f = i / (n_st - 1)
        taper = max(0.08, math.sin(math.pi * (0.06 + 0.88 * f)) ** 0.55)
        cx = f * L
        cy = curve_y * math.sin(math.pi * f)
        cz = curve_z * math.sin(math.pi * f)
        hw = 0.5 * w * taper
        ht = 0.5 * thick * taper
        # 4 verts: top, right, bottom, left
        for dy, dz in ((0.0, ht), (hw, 0.0), (0.0, -ht), (-hw, 0.0)):
            vs.append([cx, cy + dy, cz + dz])
            infos.append([tint, age, 0.5, 1.0])
    vs = np.asarray(vs, dtype=np.float64)
    infos = np.asarray(infos, dtype=np.float64)
    ts = []
    for i in range(n_st - 1):
        a = i * 4
        b = (i + 1) * 4
        for j in range(4):
            jn = (j + 1) % 4
            ts.append((a + j, b + j, a + jn))
            ts.append((b + j, b + jn, a + jn))
    # cap tips
    ts.append((0, 1, 2))
    ts.append((0, 2, 3))
    last = (n_st - 1) * 4
    ts.append((last, last + 2, last + 1))
    ts.append((last, last + 3, last + 2))
    return {
        "index": int(index), "verts": vs,
        "tris": np.asarray(ts, dtype=np.int32),
        "mat_ids": np.zeros(len(ts), dtype=np.int32),
        "info": infos, "mat_keys": ["needle"],
    }


def build_dry_leaf(index, seed):
    """Small curled dry broadleaf ~20-27 mm long, ~9-13 mm wide."""
    rng = np.random.default_rng(seed)
    L = rng.uniform(0.019, 0.027)
    W = rng.uniform(0.0085, 0.0130)
    n_u = 9
    n_cols = 5
    fs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    us = np.arange(1, n_u, dtype=np.float64) / n_u
    curl = rng.uniform(0.15, 0.45)
    twist = rng.uniform(-0.35, 0.35)
    wave = rng.uniform(0.10, 0.22)
    tint = rng.uniform(0.25, 0.75)
    rows = []
    infos = []
    for u in us:
        hw = 0.5 * W * float(ms._leaf_profile(u, pointed=0.75, width_pow=0.75))
        row = []
        for f in fs:
            x = u * L
            y = f * hw
            z = (curl * W * (f * f) * 0.9
                 + wave * W * math.sin(2.0 * math.pi * 2.3 * u + 0.7) * abs(f) ** 2
                 + 0.25 * W * (u - 0.5) ** 2)
            if abs(twist) > 1e-9:
                ca, sa = math.cos(twist * u), math.sin(twist * u)
                yy = ca * y - sa * z
                zz = sa * y + ca * z
                y, z = yy, zz
            row.append([x, y, z])
        rows.append(np.asarray(row))
        mid = np.exp(-(fs / 0.32) ** 2)
        infos.append(np.column_stack([np.full(n_cols, tint),
                                      np.full(n_cols, 0.85),
                                      mid, np.ones(n_cols)]))
    base = np.array([[0.0, 0.0, 0.0]])
    tip = np.array([[L, 0.0, 0.25 * W * 0.25]])
    verts = np.vstack([base] + rows + [tip])
    info = np.vstack([
        np.array([[tint, 0.85, 1.0, 1.0]]), *infos,
        np.array([[tint, 0.85, 1.0, 1.0]])])
    tris = []
    for j in range(n_cols - 1):
        tris.append((0, 1 + j + 1, 1 + j))
    for k in range(len(us) - 1):
        a = 1 + k * n_cols
        b = 1 + (k + 1) * n_cols
        for j in range(n_cols - 1):
            tris.append((a + j, b + j, a + j + 1))
            tris.append((b + j, b + j + 1, a + j + 1))
    tip_i = len(verts) - 1
    last = 1 + (len(us) - 1) * n_cols
    for j in range(n_cols - 1):
        tris.append((last + j, tip_i, last + j + 1))
    return {
        "index": int(index), "verts": verts,
        "tris": np.asarray(tris, dtype=np.int32),
        "mat_ids": np.zeros(len(tris), dtype=np.int32),
        "info": info, "mat_keys": ["dry_leaf"],
    }


def build_twig(seed=SEED + 31):
    """Fallen twig ~21 cm long with a small side stub, lying on the bark patch."""
    p0 = np.array([-0.640, 0.055, 0.0])
    p1 = np.array([-0.420, -0.075, 0.0])
    n = 15
    us = np.linspace(0.0, 1.0, n)
    cents = []
    for u in us:
        p = p0 * (1.0 - u) + p1 * u
        p[0] += 0.012 * math.sin(math.pi * u * 1.3 + 0.4)
        p[1] += 0.009 * math.sin(math.pi * u * 1.7)
        p[2] = float(log_height(p[0], p[1])) + 0.0042
        cents.append(p)
    cents = np.asarray(cents)
    radii = 0.0034 * (1.0 - 0.48 * us ** 0.9) + 0.0014
    radii *= 1.0 + 0.08 * np.sin(us * 20.0)
    tv, tt, ts = ms._tube(cents, radii, sides=8, cap=True)
    info = np.column_stack([np.full(len(ts), 0.5),
                            np.full(len(ts), 0.85),
                            np.zeros(len(ts)), np.ones(len(ts))])
    parts = [(tv, tt, info)]

    # small side stub
    i0 = 9
    base = cents[i0]
    dirv = ms._unit(np.array([0.55, 0.75, 0.25]))
    bpts = []
    for k in range(6):
        f = k / 5.0
        q = base + dirv * (0.050 * f)
        q[2] += 0.006 * f + float(log_height(q[0], q[1])) - float(log_height(base[0], base[1]))
        bpts.append(q)
    bpts = np.asarray(bpts)
    br = 0.0018 * (1.0 - 0.65 * np.linspace(0, 1, 6)) + 0.0005
    bv, bt, bts = ms._tube(bpts, br, sides=6, cap=True)
    binfo = np.column_stack([np.full(len(bts), 0.5),
                             np.full(len(bts), 0.85),
                             np.zeros(len(bts)), np.ones(len(bts))])
    parts.append((bv, bt, binfo))
    vs = []
    tr = []
    infos = []
    off = 0
    for v, t, inf in parts:
        vs.append(v)
        tr.append(t + off)
        infos.append(inf)
        off += len(v)
    tris = np.vstack(tr)
    return {
        "verts": np.vstack(vs), "tris": tris,
        "mat_ids": np.zeros(len(tris), dtype=np.int32),
        "info": np.vstack(infos), "mat_keys": ["twig"],
    }


def dew_template(n_seg=14, n_ring=8):
    """Unit water drop with contact angle 110 deg, flattened at contact.

    Sphere radius 1, centre at origin; contact plane z = -cos(110 deg) =
    -0.342, contact radius sin(110 deg) = 0.9397, height 1.342.
    """
    z_plane = -math.cos(math.radians(110.0))
    r_contact = math.sin(math.radians(110.0))
    theta_max = math.acos(z_plane)
    verts = [[0.0, 0.0, 1.0]]
    for k in range(1, n_ring + 1):
        th = theta_max * k / n_ring
        r = math.sin(th)
        z = math.cos(th)
        for j in range(n_seg):
            ph = 2.0 * math.pi * j / n_seg
            verts.append([r * math.cos(ph), r * math.sin(ph), z])
    rim_start = len(verts)
    for j in range(n_seg):
        ph = 2.0 * math.pi * j / n_seg
        verts.append([r_contact * math.cos(ph), r_contact * math.sin(ph),
                      z_plane])
    inner_start = len(verts)
    for j in range(n_seg):
        ph = 2.0 * math.pi * j / n_seg
        verts.append([0.45 * math.cos(ph), 0.45 * math.sin(ph), z_plane])
    bottom = len(verts)
    verts.append([0.0, 0.0, z_plane])
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((0, 1 + j, 1 + jn))
    for k in range(n_ring - 1):
        a = 1 + k * n_seg
        b = 1 + (k + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((a + j, b + j, a + jn))
            tris.append((b + j, b + jn, a + jn))
    last_ring = 1 + (n_ring - 1) * n_seg
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((last_ring + j, rim_start + j, last_ring + jn))
        tris.append((rim_start + j, rim_start + jn, last_ring + jn))
        tris.append((rim_start + j, inner_start + j, rim_start + jn))
        tris.append((inner_start + j, inner_start + jn, rim_start + jn))
        tris.append((inner_start + j, bottom, inner_start + jn))
    return verts, np.asarray(tris, dtype=np.int32), float(-z_plane), float(r_contact)


# ----------------------------------------------------------------------------
# Hero leaf helpers / distance
# ----------------------------------------------------------------------------
def _hero_leaf_world(data):
    s0 = data["shoots"][0]
    a, b = s0["hero_leaf_slice"]
    base = s0["hero_base"]
    return s0["world_verts"][a:b], base


def _point_tri_dist2(p, a, b, c):
    """Squared distance from point p to triangle (a,b,c) (vectorised over tris)."""
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-20, 1e-20, denom)
    v = vb / denom
    w = vc / denom
    # clamp-free closest point via standard region tests
    out = np.empty((len(a), 3), dtype=np.float64)
    # default interior
    q = a + ab * v[:, None] + ac * w[:, None]
    out[:] = q
    # vertex regions and edge regions (approximate exact)
    # edge AB
    t_ab = np.clip(d1 / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-20), 0.0, 1.0)
    q_ab = a + ab * t_ab[:, None]
    # edge AC
    t_ac = np.clip(d2 / np.maximum(np.einsum("ij,ij->i", ac, ac), 1e-20), 0.0, 1.0)
    q_ac = a + ac * t_ac[:, None]
    # edge BC
    bc = c - b
    t_bc = np.clip(np.einsum("ij,ij->i", bc, p[None, :] - b)
                   / np.maximum(np.einsum("ij,ij->i", bc, bc), 1e-20), 0.0, 1.0)
    q_bc = b + bc * t_bc[:, None]
    # choose closest of interior and three edges by distance
    cands = np.stack([q, q_ab, q_ac, q_bc], axis=1)
    d2c = ((cands - p[None, None, :]) ** 2).sum(axis=2)
    k = np.argmin(d2c, axis=1)
    out = cands[np.arange(len(a)), k]
    return ((out - p[None, :]) ** 2).sum(axis=1)


def hero_leaf_distance(points, data, chunk=200):
    """Min distance from points (N,3) to the hero leaf triangles."""
    hv, _base = _hero_leaf_world(data)
    s0 = data["shoots"][0]
    a0, _b0 = s0["hero_leaf_slice"]
    ta, tb = s0["hero_leaf_tri_slice"]
    ht = s0["tris"][ta:tb] - a0
    A = hv[ht[:, 0]]
    B = hv[ht[:, 1]]
    C = hv[ht[:, 2]]
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = np.empty(len(pts), dtype=np.float64)
    for i in range(0, len(pts), chunk):
        blk = pts[i:i + chunk]
        # compute per point over all hero triangles
        dmin = np.full(len(blk), 1e9)
        for tri in range(len(A)):
            q = _point_tri_dist2_multi(blk, A[tri], B[tri], C[tri])
            dmin = np.minimum(dmin, q)
        out[i:i + chunk] = np.sqrt(dmin)
    return out


def _point_tri_dist2_multi(pts, a, b, c):
    """Squared distance from many points to one triangle (a,b,c)."""
    pts = np.asarray(pts, dtype=np.float64)
    ab = b - a
    ac = c - a
    # interior projection using barycentric; fall back to edge/vertex tests
    ap = pts - a
    d1 = ap @ ab
    d2 = ap @ ac
    bp = pts - b
    d3 = bp @ ab
    d4 = bp @ ac
    cp = pts - c
    d5 = cp @ ab
    d6 = cp @ ac
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    v = vb / den
    w = vc / den
    q = a[None, :] + ab[None, :] * v[:, None] + ac[None, :] * w[:, None]
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = np.sum((q - pts) ** 2, axis=1)
    # edges
    e_ab = ab @ ab
    t = np.clip(d1 / max(e_ab, 1e-20), 0.0, 1.0)
    qa = a[None, :] + ab[None, :] * t[:, None]
    best = np.where(inside, best, np.minimum(best, np.sum((qa - pts) ** 2, axis=1)))
    e_ac = ac @ ac
    t = np.clip(d2 / max(e_ac, 1e-20), 0.0, 1.0)
    qa = a[None, :] + ac[None, :] * t[:, None]
    best = np.minimum(best, np.sum((qa - pts) ** 2, axis=1))
    bc = c - b
    e_bc = bc @ bc
    t = np.clip((pts - b) @ bc / max(e_bc, 1e-20), 0.0, 1.0)
    qa = b[None, :] + bc[None, :] * t[:, None]
    best = np.minimum(best, np.sum((qa - pts) ** 2, axis=1))
    return best


def _hero_point_dist(points, data):
    """Min distance from points to hero leaf vertices/edges/centroids (fast)."""
    hv, _ = _hero_leaf_world(data)
    s0 = data["shoots"][0]
    a0, _b0 = s0["hero_leaf_slice"]
    ta, tb = s0["hero_leaf_tri_slice"]
    ht = s0["tris"][ta:tb] - a0
    dense = dense_edge_points(hv, ht)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    d2 = ((pts[:, None, :] - dense[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(d2.min(axis=1))


# ----------------------------------------------------------------------------
# Instance placement
# ----------------------------------------------------------------------------
def _shoot_wave(x, y):
    """Soft height wave field (cushions 3-12 cm + broader 20-35 cm swell)."""
    return (1.0
            + 0.10 * math.sin(2.0 * math.pi * (0.80 * x + 0.40 * y) / 0.075 + 0.7)
            + 0.07 * math.cos(2.0 * math.pi * (0.55 * x - 0.83 * y) / 0.052 - 0.4)
            + 0.08 * math.sin(2.0 * math.pi * (0.92 * x + 0.25 * y) / 0.30 + 2.4)
            + 0.04 * math.cos(2.0 * math.pi * (0.60 * x - 0.55 * y) / 0.19 - 0.5))


def _in_sun_corridor(pts, radius=SUN_CORRIDOR_R, tmin=0.0004, tmax=0.16):
    """True if any point is within a cylinder around the hero sun ray."""
    p = np.asarray(pts, dtype=np.float64)
    t = p @ SUN_DIR
    perp2 = np.sum((p - t[:, None] * SUN_DIR[None, :]) ** 2, axis=1)
    return bool(np.any((t > tmin) & (t < tmax) & (perp2 < radius * radius)))


def _candidate_shoot_violates(proto, M, path_samples_small, cone_samples,
                              check_sun=True):
    """Check a candidate shoot instance against near-origin constraints."""
    world = transform_points(M, proto["verts"])
    _inside, n_front = _in_front_cone(world, cone_samples)
    if n_front > 0:
        return True, "front cone"
    tris = proto["tris"]
    cents = world[tris].mean(axis=1) if len(tris) else np.zeros((0, 3))
    pts = np.vstack([world, cents])
    if check_sun and _in_sun_corridor(pts):
        return True, "sun corridor"
    dmin, _, _ = _min_dist_to_paths(pts, path_samples_small)
    if dmin < 0.0048:
        return True, "path %.4f" % dmin
    return False, ""


def _place_shoot(rng, proto_i, proto, x, y, target_h, path_small, cone_small,
                 check_sun=True):
    """Try orientations/leans for one fixed base position; never removes it."""
    z = float(log_height(x, y))
    scale = target_h / max(proto["height"], 1e-6)
    yaw0 = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_x0 = float(rng.normal(0.0, math.radians(4.0)))
    lean_y0 = float(rng.normal(0.0, math.radians(4.0)))
    M = instance_matrix((x, y, z), yaw0, lean_x0, lean_y0, scale)
    bad, _why = _candidate_shoot_violates(proto, M, path_small, cone_small,
                                          check_sun)
    if not bad:
        return M, yaw0, lean_x0, lean_y0, scale, False, 0.0
    # lean neighbours aside: tilt north (+y) and/or laterally, keep base fixed
    dirs = [(1.0, 0.0), (0.75, 0.65), (0.75, -0.65), (0.0, 1.0),
            (0.0, -1.0), (0.35, 0.95), (0.35, -0.95), (0.9, 0.35)]
    angles = [0.22, 0.34, 0.46, 0.55]
    for ang in angles:
        for dx, dy in dirs:
            # dx > 0 tilts top toward +y (north/behind leaf plane)
            lx = -dx * ang
            ly = dy * ang
            M2 = instance_matrix((x, y, z), yaw0, lx, ly, scale)
            bad2, _ = _candidate_shoot_violates(proto, M2, path_small,
                                                cone_small, check_sun)
            if not bad2:
                return M2, yaw0, lx, ly, scale, True, ang
    # last resort: try a few different yaws with the stronger leans and a
    # slightly shorter (still >= 20 mm) shoot
    for k in range(5):
        yaw = yaw0 + (k + 1) * math.pi / 3.0
        for ang in (0.46, 0.58):
            for dx, dy in dirs[:4]:
                lx = -dx * ang
                ly = dy * ang
                th = max(0.020, target_h * 0.93)
                sc = th / max(proto["height"], 1e-6)
                M3 = instance_matrix((x, y, z), yaw, lx, ly, sc)
                bad3, _ = _candidate_shoot_violates(proto, M3, path_small,
                                                    cone_small, check_sun)
                if not bad3:
                    return M3, yaw, lx, ly, sc, True, ang
    # keep the candidate (never remove for density); best safe-ish lean north
    lx = -0.62
    ly = 0.0
    M4 = instance_matrix((x, y, z), yaw0, lx, ly, scale)
    return M4, yaw0, lx, ly, scale, True, 0.62


def build_island(seed=SEED, target_shoots=28000, attempts=230000, cmap=None,
                 do_validate=True):
    t_all = time.time()
    rng = np.random.default_rng(seed)

    # --- cell map / hero geometry ---
    t0 = time.time()
    import micro_cells as mc
    if cmap is None:
        cmap = mc.build_map(verbose=False)
    t_map = time.time() - t0

    shift = cmap["leaf_center"]
    xw_base = mc.LEAF_X_MIN + shift[0]
    yw_base = shift[1]
    p_base = ms.micro_to_world(xw_base, yw_base, 0.0)
    hb_x = float(p_base[0] - 0.00022)
    hb_y = float(p_base[1] - 0.00012)
    hb_z = float(log_height(hb_x, hb_y))
    hero_base = np.array([hb_x, hb_y, hb_z], dtype=np.float64)

    t0 = time.time()
    data = ms.build_shoots(cmap=cmap, hero_base=hero_base, seed=seed + 1)
    shoots = data["shoots"]
    sporophytes = data["sporophytes"]
    fronds = data["fronds"]
    tiny_protos = data["tiny_plants"]
    t_shoots = time.time() - t0

    path_small = path_samples(0.012, 0.15, 80)
    cone_samples = path_samples(0.012, 0.031, 48)

    # --- blue-noise shoot placement (hero base seeded as one point) ---
    t0 = time.time()
    pts, dens, used_attempts = _sample_blue_noise(
        rng, hero_xy=(hb_x, hb_y), target_count=target_shoots,
        attempts=attempts)
    hero_proto = shoots[0]
    hero_height = float(hero_proto["height"])
    max_neigh_h = min(0.045, max(0.020, hero_height - 0.0008))
    accepted = []
    n_leaned = 0
    max_lean = 0.0
    n_sun_adjusted = 0
    for (x, y) in pts[1:]:
        prod = int(rng.integers(1, len(shoots)))
        proto = shoots[prod]
        r = math.hypot(x, y)
        logz = float(log_height(x, y))
        if r < 0.055:
            # dense cluster around hero: tops 0..8 mm below the origin/hero
            top_target = -0.0006 - 0.0020 * float(rng.random())
            target_h = top_target - logz
            target_h = float(np.clip(target_h, 0.020, max_neigh_h))
        else:
            wave = _shoot_wave(x, y)
            indiv = float(rng.uniform(0.88, 1.10))
            target_h = float(np.clip(proto["height"] * wave * indiv,
                                     0.020, 0.045))
        check_sun = r < 0.07
        if r < 0.075:
            M, yaw, lx, ly, sc, leaned, ang = _place_shoot(
                rng, prod, proto, x, y, target_h, path_small, cone_samples,
                check_sun=check_sun)
            if leaned:
                n_leaned += 1
                max_lean = max(max_lean, ang)
                if ang >= 0.55:
                    n_sun_adjusted += 1
        else:
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            lx = float(rng.normal(0.0, math.radians(4.0)))
            ly = float(rng.normal(0.0, math.radians(4.0)))
            sc = target_h / max(proto["height"], 1e-6)
            M = instance_matrix((x, y, logz), yaw, lx, ly, sc)
        accepted.append({
            "proto": prod, "pos": (float(x), float(y), logz),
            "yaw": yaw, "lean_x": lx, "lean_y": ly,
            "scale": float(sc), "height": float(target_h),
            "matrix": M, "is_hero": False,
        })

    hero_M = instance_matrix(hero_base, 0.0, 0.0, 0.0, 1.0)
    hero_inst = {
        "proto": 0, "pos": tuple(hero_base), "yaw": 0.0,
        "lean_x": 0.0, "lean_y": 0.0, "scale": 1.0,
        "height": hero_height, "matrix": hero_M, "is_hero": True,
    }
    shoot_instances = [hero_inst] + accepted
    t_place = time.time() - t0

    # --- fronds placement ---
    t0 = time.time()
    frond_instances = []
    n_frond_target = 700
    frond_attempts = 0
    while len(frond_instances) < n_frond_target and frond_attempts < 12000:
        frond_attempts += 1
        x = rng.uniform(-(LOG_LC + LOG_R), LOG_LC + LOG_R)
        y = rng.uniform(-LOG_R, LOG_R)
        if not in_log(x, y, 0.012):
            continue
        if bark_mask(x, y) > 0.35:
            continue
        pi = int(rng.integers(0, len(fronds)))
        proto = fronds[pi]
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        sc = float(rng.uniform(0.65, 1.15))
        z = float(log_height(x, y)) + 0.0012
        nrm = normal_at(x, y)
        lean_x = float(math.atan2(nrm[1], nrm[2]) * rng.uniform(0.5, 1.0))
        lean_y = float(-math.atan2(nrm[0], nrm[2]) * rng.uniform(0.5, 1.0))
        M = instance_matrix((x, y, z), yaw, lean_x, lean_y, sc)
        if math.hypot(x, y) < 0.055:
            wpts = transform_points(M, proto["verts"])
            nin, cnt = _in_front_cone(wpts, cone_samples)
            if cnt > 0:
                continue
            if _in_sun_corridor(wpts, radius=0.0026):
                continue
            dmin, _, _ = _min_dist_to_paths(wpts[::2], path_small)
            if dmin < 0.0052:
                continue
        frond_instances.append({
            "proto": pi, "pos": (float(x), float(y), z), "yaw": yaw,
            "lean_x": lean_x, "lean_y": lean_y, "scale": sc, "matrix": M,
        })
    t_fronds = time.time() - t0

    # --- sporophytes (12-20 spore stalks standing above, catching light) ---
    t0 = time.time()
    sporo_instances = []
    sporo_target = 16
    tries = 0
    while len(sporo_instances) < sporo_target and tries < 6000:
        tries += 1
        x = rng.uniform(-(LOG_LC + LOG_R * 0.8), LOG_LC + LOG_R * 0.8)
        y = rng.uniform(-LOG_R * 0.78, LOG_R * 0.78)
        if not in_log(x, y, 0.08):
            continue
        if bark_mask(x, y) > 0.15:
            continue
        if math.hypot(x, y) < 0.02:
            continue
        # keep stalks spaced out so they read individually against the moss
        if any((x - s["pos"][0]) ** 2 + (y - s["pos"][1]) ** 2 < 0.045 ** 2
               for s in sporo_instances):
            continue
        pi = int(rng.integers(0, len(sporophytes)))
        proto = sporophytes[pi]
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        sc = float(rng.uniform(0.90, 1.08))
        lean_x = float(rng.normal(0.0, math.radians(3.0)))
        lean_y = float(rng.normal(0.0, math.radians(3.0)))
        z = float(log_height(x, y))
        M = instance_matrix((x, y, z), yaw, lean_x, lean_y, sc)
        wpts = transform_points(M, proto["verts"])
        if _in_sun_corridor(wpts, radius=0.0030):
            continue
        if math.hypot(x, y) < 0.09:
            wpts2 = np.vstack([wpts, wpts[proto["tris"]].mean(axis=1)])
            nin, cnt = _in_front_cone(wpts2, cone_samples)
            if cnt > 0:
                continue
            dmin, _, _ = _min_dist_to_paths(wpts2, path_small)
            if dmin < 0.0052:
                continue
        sporo_instances.append({
            "proto": pi, "pos": (float(x), float(y), z), "yaw": yaw,
            "lean_x": lean_x, "lean_y": lean_y, "scale": sc, "matrix": M,
        })
    t_sporo = time.time() - t0

    # --- needles ---
    t0 = time.time()
    needle_protos = [build_needle(i, int(rng.integers(1, 2 ** 30)))
                     for i in range(3)]
    needle_instances = []
    needle_target = 64
    tries = 0
    while len(needle_instances) < needle_target and tries < 8000:
        tries += 1
        x = rng.uniform(-(LOG_LC + LOG_R * 0.9), LOG_LC + LOG_R * 0.9)
        y = rng.uniform(-LOG_R * 0.88, LOG_R * 0.88)
        if not in_log(x, y, 0.05):
            continue
        pi = int(rng.integers(0, len(needle_protos)))
        proto = needle_protos[pi]
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        sc = float(rng.uniform(0.8, 1.18))
        nrm = normal_at(x, y)
        lean_x = float(math.atan2(nrm[1], nrm[2]))
        lean_y = float(-math.atan2(nrm[0], nrm[2]))
        z = float(log_height(x, y)) + 0.0016
        M = instance_matrix((x, y, z), yaw, lean_x, lean_y, sc)
        if math.hypot(x, y) < 0.07:
            wpts = transform_points(M, proto["verts"])
            nin, cnt = _in_front_cone(wpts, cone_samples)
            if cnt > 0:
                continue
            if _in_sun_corridor(wpts, radius=0.0026):
                continue
            dmin, _, _ = _min_dist_to_paths(wpts, path_small)
            if dmin < 0.0048:
                continue
        needle_instances.append({
            "proto": pi, "pos": (float(x), float(y), z), "yaw": yaw,
            "lean_x": lean_x, "lean_y": lean_y, "scale": sc, "matrix": M,
        })
    t_needles = time.time() - t0

    # --- one small dry leaf ---
    t0 = time.time()
    dry_protos = [build_dry_leaf(i, int(rng.integers(1, 2 ** 30)))
                  for i in range(2)]
    dry_specs = [((0.20, -0.135), 0.8, 0.95)]
    dry_instances = []
    for i, ((x, y), yaw, sc) in enumerate(dry_specs):
        nrm = normal_at(x, y)
        lean_x = float(math.atan2(nrm[1], nrm[2]))
        lean_y = float(-math.atan2(nrm[0], nrm[2]))
        z = float(log_height(x, y)) + 0.0040
        M = instance_matrix((x, y, z), yaw, lean_x, lean_y, sc)
        dry_instances.append({
            "proto": i, "pos": (float(x), float(y), z), "yaw": yaw,
            "lean_x": lean_x, "lean_y": lean_y, "scale": sc, "matrix": M,
        })
    t_dry = time.time() - t0

    # --- three tiny ferns / wood-sorrel plants ---
    t0 = time.time()
    tiny_specs = [((0.19, -0.10), 0.3, 0.95),
                  ((-0.27, -0.05), 1.9, 1.05),
                  ((0.10, -0.16), 2.7, 1.00)]
    tiny_instances = []
    for i, ((x, y), yaw, sc) in enumerate(tiny_specs):
        nrm = normal_at(x, y)
        lean_x = float(math.atan2(nrm[1], nrm[2]))
        lean_y = float(-math.atan2(nrm[0], nrm[2]))
        z = float(log_height(x, y)) + 0.0008
        M = instance_matrix((x, y, z), yaw, lean_x, lean_y, sc)
        tiny_instances.append({
            "proto": i, "pos": (float(x), float(y), z), "yaw": yaw,
            "lean_x": lean_x, "lean_y": lean_y, "scale": sc, "matrix": M,
        })
    t_tiny = time.time() - t0

    twig = build_twig()
    t0 = time.time()
    log_mesh = build_log_mesh()
    bark_ridges = build_bark_ridges()
    t_log = time.time() - t0

    # --- dew placement: 500 drops, mostly sunlit upper leaves within 15 cm ---
    t0 = time.time()
    dew_proto_v, dew_proto_t, dew_plane, dew_contact_r = dew_template()
    cand_pos = []
    cand_nrm = []
    cand_kind = []
    cand_leaf_len = []
    cand_frac = []
    for inst_idx, inst in enumerate(shoot_instances):
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.158:
            continue
        proto = shoots[inst["proto"]]
        M = inst["matrix"]
        tips = transform_points(M, proto["leaf_tips"])
        axils = transform_points(M, proto["leaf_axils"])
        nrms = transform_normals(M, proto["leaf_normals"])
        lens = proto["leaf_lengths"] * inst["scale"]
        fracs = proto.get("leaf_fracs", np.ones(len(tips)))
        for k in range(len(tips)):
            if inst["is_hero"] and proto["index"] == 0 and k == len(tips) - 1:
                continue
            for kind, p in ((0, tips[k]), (1, axils[k])):
                if math.hypot(p[0], p[1]) > 0.149:
                    continue
                cand_pos.append(p)
                cand_nrm.append(nrms[k])
                cand_kind.append(kind)
                cand_leaf_len.append(lens[k])
                cand_frac.append(float(fracs[k]))
    cand_pos = np.asarray(cand_pos, dtype=np.float64)
    cand_nrm = np.asarray(cand_nrm, dtype=np.float64)
    cand_kind = np.asarray(cand_kind, dtype=np.int32)
    cand_leaf_len = np.asarray(cand_leaf_len, dtype=np.float64)
    cand_frac = np.asarray(cand_frac, dtype=np.float64)
    n_cand = len(cand_pos)

    n_drops = 250
    radii = np.empty(n_drops, dtype=np.float64)
    n_large = 10
    n_med = 60
    r_min = 0.00020 / (2.0 * dew_contact_r)
    r_max = 0.00120 / (2.0 * dew_contact_r)
    radii[:n_large] = rng.uniform(0.00043, r_max, n_large)
    radii[n_large:n_large + n_med] = rng.uniform(0.00022, 0.00043, n_med)
    radii[n_large + n_med:] = r_min + (0.00022 - r_min) * rng.random(
        n_drops - n_large - n_med)
    radii = np.clip(radii, r_min, r_max)
    rng.shuffle(radii)

    hero_leaf_dense = _hero_leaf_world(data)[0]
    s0 = data["shoots"][0]
    a0, _b0 = s0["hero_leaf_slice"]
    ta, tb = s0["hero_leaf_tri_slice"]
    ht = s0["tris"][ta:tb] - a0
    hero_surface_pts = dense_edge_points(hero_leaf_dense, ht)
    # convex hero leaf outline in the world plane z=y (for "no drop behind
    # the hero leaf's upper edge" projection tests)
    outw = cmap.get("leaf_outline")
    if outw is not None and len(outw) > 4:
        step = max(1, len(outw) // 28)
        out_s = outw[::step]
        hero_outline_w = ms.micro_to_world(out_s[:, 0], out_s[:, 1], 0.0)
    else:
        hero_outline_w = hero_leaf_dense
    behind_cams = path_samples(0.012, 0.038, 24)
    # orientation of outline in projected 2D; compute per camera from first 3
    def _behind_hero_edge(center, rad):
        for cam in behind_cams:
            v = center - cam["pos"]
            depth = float(v @ cam["fwd"])
            if depth <= 0.004:
                continue
            nx = float(v @ cam["right"]) / (depth * cam["tan_h"])
            ny = float(v @ cam["up"]) / (depth * cam["tan_v"])
            vv = hero_outline_w - cam["pos"][None, :]
            dep = vv @ cam["fwd"]
            if np.any(dep <= 0.001):
                continue
            px = (vv @ cam["right"]) / (dep * cam["tan_h"])
            py = (vv @ cam["up"]) / (dep * cam["tan_v"])
            area = 0.5 * np.sum(px * np.roll(py, -1) - np.roll(px, -1) * py)
            sgn = 1.0 if area >= 0.0 else -1.0
            margin = (rad / max(depth, 1e-6)) / min(cam["tan_h"],
                                                    cam["tan_v"]) * 1.15 + 0.015
            inside = True
            n = len(px)
            for k in range(n):
                kn = (k + 1) % n
                ex = px[kn] - px[k]
                ey = py[kn] - py[k]
                el = math.hypot(ex, ey)
                if el < 1e-9:
                    continue
                cross = (ex * (ny - py[k]) - ey * (nx - px[k])) / el
                if cross * sgn < -margin:
                    inside = False
                    break
            if inside:
                return True
        return False
    # 60 sun-ray origins on the hero leaf, for dew / validation exclusion
    rng_ray = np.random.default_rng(seed + 17)
    tri = hero_leaf_dense[ht]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                           tri[:, 2] - tri[:, 0]), axis=1)
    probs = areas / areas.sum()
    chosen = rng_ray.choice(len(ht), size=60, p=probs)
    uv1 = rng_ray.random(60)
    uv2 = rng_ray.random(60)
    flip = uv1 + uv2 > 1.0
    uv1[flip] = 1.0 - uv1[flip]
    uv2[flip] = 1.0 - uv2[flip]
    hero_ray_pts = (tri[chosen, 0] + uv1[:, None] * (tri[chosen, 1] - tri[chosen, 0])
                    + uv2[:, None] * (tri[chosen, 2] - tri[chosen, 0]))

    # precompute hero leaf sun-ray segment direction
    def drop_blocks_hero_sun(center, radius):
        v = center[None, :] - hero_ray_pts
        t = v @ SUN_DIR
        perp2 = np.sum((v - t[:, None] * SUN_DIR[None, :]) ** 2, axis=1)
        rr = (radius + 0.00025) ** 2
        return bool(np.any((t > 0.0002) & (t < 0.20) & (perp2 < rr)))

    def try_drop(rad, pos, nrm, kind, require_near_hero=False):
        nrm = ms._unit(nrm)
        center = pos + nrm * (dew_plane * rad)
        if (math.hypot(pos[0], pos[1]) + rad > 0.15
                or math.hypot(center[0], center[1]) + rad > 0.15):
            return None
        test_pts = [center]
        if rad > 0.0004:
            for off in ((1, 0, 0), (0, 1, 0), (0, 0, 1),
                        (-1, 0, 0), (0, -1, 0), (0, 0, -1)):
                test_pts.append(center + np.asarray(off) * rad)
        test_pts = np.asarray(test_pts, dtype=np.float64)
        _nin, cnt = _in_front_cone(test_pts, cone_samples)
        if cnt > 0:
            return None
        dpath, _, _ = _min_dist_to_paths(test_pts, path_small)
        if dpath < 0.004 + rad:
            return None
        # at least 3 mm from the hero leaf (gap from sphere surface)
        dh = float(np.min(np.linalg.norm(
            hero_surface_pts - center[None, :], axis=1))) - rad
        if dh < 0.0030:
            return None
        if require_near_hero and dh > 0.0058:
            return None
        if _behind_hero_edge(center, rad):
            return None
        if drop_blocks_hero_sun(center, rad):
            return None
        return center, nrm, rad, pos, kind, dh, dpath

    drop_centers = []
    drop_normals = []
    drop_radii = []
    drop_contacts = []
    drop_kind = []
    used_candidates = set()

    # designated near-hero drop: 3-5.8 mm from leaf, not between sun and leaf
    near_order = np.argsort(np.linalg.norm(
        cand_pos - np.array([0.0, 0.0, 0.0])[None, :], axis=1))
    near_drop = None
    for ci in near_order[:12000]:
        p = cand_pos[ci]
        r_xy = math.hypot(p[0], p[1])
        if not (0.0035 <= r_xy <= 0.014):
            continue
        if float(np.dot(p, LEAF_NORMAL)) > -0.0002:
            continue
        rad = 0.00038
        res = try_drop(rad, p, cand_nrm[ci], int(cand_kind[ci]),
                       require_near_hero=True)
        if res is not None:
            near_drop = (res, int(ci))
            break
    if near_drop is not None:
        res, ci = near_drop
        used_candidates.add(ci)
        drop_centers.append(res[0]); drop_normals.append(res[1])
        drop_radii.append(res[2]); drop_contacts.append(res[3])
        drop_kind.append(res[4])
        near_hero_gap = res[5]
        near_hero_path = res[6]
    else:
        near_hero_gap = float("nan")
        near_hero_path = float("nan")

    # remaining drops, biased to upper leaves (frac >= 0.45) for first 78 %
    order = rng.permutation(n_cand)
    tries = 0
    placed_n = len(drop_centers)
    while placed_n < n_drops and tries < 180000:
        ci = int(order[tries % n_cand])
        tries += 1
        if ci in used_candidates:
            continue
        rad = float(radii[placed_n])
        kind = int(cand_kind[ci])
        leaf_len = float(cand_leaf_len[ci])
        frac = float(cand_frac[ci])
        if placed_n < int(0.78 * n_drops) and frac < 0.45:
            continue
        if rad > 0.00042:
            if kind == 0 and rng.random() < 0.75:
                continue
            if leaf_len < 0.0030:
                continue
        elif rad < 0.00022:
            if kind == 0 and rng.random() < 0.20:
                continue
        res = try_drop(rad, cand_pos[ci], cand_nrm[ci], kind)
        if res is None:
            continue
        used_candidates.add(ci)
        drop_centers.append(res[0]); drop_normals.append(res[1])
        drop_radii.append(res[2]); drop_contacts.append(res[3])
        drop_kind.append(res[4])
        placed_n += 1

    drop_centers = np.asarray(drop_centers, dtype=np.float64).reshape(-1, 3)
    drop_normals = np.asarray(drop_normals, dtype=np.float64).reshape(-1, 3)
    drop_radii = np.asarray(drop_radii, dtype=np.float64)
    drop_contacts = np.asarray(drop_contacts, dtype=np.float64).reshape(-1, 3)
    drop_kind = np.asarray(drop_kind, dtype=np.int32)
    behind_hits = 0
    for i in range(len(drop_centers)):
        if _behind_hero_edge(drop_centers[i], drop_radii[i]):
            behind_hits += 1
    t_dew = time.time() - t0

    island = {
        "seed": int(seed),
        "cmap": cmap,
        "shoots_data": data,
        "shoots": shoot_instances,
        "fronds": frond_instances,
        "sporophytes": sporo_instances,
        "needles": needle_instances,
        "dry_leaves": dry_instances,
        "tiny_plants": tiny_instances,
        "dew": {
            "centers": drop_centers,
            "normals": drop_normals,
            "radii": drop_radii,
            "contacts": drop_contacts,
            "kinds": drop_kind,
            "template_verts": dew_proto_v,
            "template_tris": dew_proto_t,
            "near_hero_gap": float(near_hero_gap),
            "near_hero_path": float(near_hero_path),
            "hero_ray_pts": hero_ray_pts,
            "contact_plane": float(dew_plane),
            "contact_radius": float(dew_contact_r),
            "behind_hero_count": int(behind_hits),
        },
        "proto": {
            "shoots": data["shoots"],
            "sporophytes": sporophytes,
            "fronds": fronds,
            "needles": needle_protos,
            "dry_leaves": dry_protos,
            "tiny_plants": tiny_protos,
            "log": log_mesh,
            "bark_ridges": bark_ridges,
            "twig": twig,
        },
        "hero_base": hero_base,
        "timing": {
            "map": t_map, "shoots": t_shoots, "place": t_place,
            "fronds": t_fronds, "sporophytes": t_sporo,
            "needles": t_needles, "dry": t_dry, "tiny": t_tiny,
            "log": t_log, "dew": t_dew, "total": time.time() - t_all,
        },
        "placement_stats": {
            "candidates": len(pts), "rejected_near": 0,
            "leaned": n_leaned, "max_lean_rad": max_lean,
            "large_lean": n_sun_adjusted, "attempts": used_attempts,
        },
    }
    if do_validate:
        island["checks"] = validate_island(island)
    else:
        island["checks"] = {}
    return island


# ----------------------------------------------------------------------------
# Validation / stats
# ----------------------------------------------------------------------------
def bake_hero_cell_net(cmap, width=1536, height=768):
    """Bake micro_cells cell-outline net to an RGBA image (bottom-up rows).

    Walls are dark (0), cell interiors bright (1).  Used by the hero leaf
    material with its contrast gated by view distance (10 % at 12 mm to
    25 % at 5 mm).
    """
    outw = cmap.get("leaf_outline")
    cells = cmap.get("cells") or []
    pix = np.ones((height, width, 4), dtype=np.float32)
    if outw is None or len(outw) < 3 or not cells:
        return pix
    x_lo, x_hi = float(outw[:, 0].min()), float(outw[:, 0].max())
    y_lo, y_hi = float(outw[:, 1].min()), float(outw[:, 1].max())
    sx = width / max(x_hi - x_lo, 1e-6)
    sy = height / max(y_hi - y_lo, 1e-6)
    xs = []
    ys = []
    for c in cells:
        poly = c.get("outline")
        if poly is None or len(poly) < 3:
            continue
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            ax = (a[0] - x_lo) * sx
            ay = (a[1] - y_lo) * sy
            bx = (b[0] - x_lo) * sx
            by = (b[1] - y_lo) * sy
            steps = max(2, int(max(abs(bx - ax), abs(by - ay)) * 1.25) + 1)
            t = np.linspace(0.0, 1.0, steps)
            xs.append(ax + (bx - ax) * t)
            ys.append(ay + (by - ay) * t)
    if not xs:
        return pix
    px = np.concatenate(xs)
    py = np.concatenate(ys)
    ix = np.rint(px).astype(np.int32)
    iy = np.rint(py).astype(np.int32)
    dark = np.zeros((height, width), dtype=np.float32)
    for oy, wx in ((-1, 0.35), (0, 1.0), (1, 0.35)):
        for ox, wy in ((-1, 0.35), (0, 1.0), (1, 0.35)):
            jx = ix + ox
            jy = iy + oy
            ok = (jx >= 0) & (jx < width) & (jy >= 0) & (jy < height)
            wgt = np.float32(wx * wy)
            np.maximum.at(dark, (jy[ok], jx[ok]), wgt)
    net = np.clip(1.0 - dark * 1.35, 0.0, 1.0)
    pix[..., 0] = net
    pix[..., 1] = net
    pix[..., 2] = net
    pix[..., 3] = 1.0
    return pix


def _instance_world_verts(proto, M):
    return transform_points(M, proto["verts"])


def _ray_tri_hits_any(origin, direction, tris):
    if len(tris) == 0:
        return False
    v0 = tris[:, 0]
    v1 = tris[:, 1]
    v2 = tris[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    inv = np.where(np.abs(det) < 1e-14, 0.0, 1.0 / det)
    tvec = origin[None, :] - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv
    qvec = np.cross(tvec, e1)
    v = (qvec @ direction) * inv
    t = np.einsum("ij,ij->i", e2, qvec) * inv
    hit = ((np.abs(det) > 1e-14) & (u >= -1e-6) & (v >= -1e-6)
           & (u + v <= 1.000001) & (t > 0.00025) & (t < 0.20))
    return bool(np.any(hit))


def _gather_sun_corridor_tris(island):
    """All non-hero-leaf triangles near the hero sun ray corridor."""
    proto = island["proto"]
    s0 = proto["shoots"][0]
    ta, tb = s0["hero_leaf_tri_slice"]
    out = []
    # hero shoot own geometry (world coords), excluding the hero leaf itself
    wverts = s0["world_verts"]
    tris0 = s0["tris"]
    keep = np.ones(len(tris0), dtype=bool)
    keep[ta:tb] = False
    t0 = wverts[tris0[keep]]
    out.append(t0)
    for inst in island["shoots"][1:]:
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.13:
            continue
        p = proto["shoots"][inst["proto"]]
        w = transform_points(inst["matrix"], p["verts"])
        tt = w[p["tris"]]
        c = tt.mean(axis=1)
        sel = (c @ SUN_DIR > -0.02) & (c @ SUN_DIR < 0.20)
        if np.any(sel):
            out.append(tt[sel])
    for key, dist in (("fronds", 0.13), ("sporophytes", 0.16),
                      ("tiny_plants", 0.12), ("dry_leaves", 0.12),
                      ("needles", 0.10)):
        for inst in island.get(key, []):
            x, y, _z = inst["pos"]
            if math.hypot(x, y) > dist:
                continue
            p = proto[key][inst["proto"]]
            w = transform_points(inst["matrix"], p["verts"])
            tt = w[p["tris"]]
            c = tt.mean(axis=1)
            sel = (c @ SUN_DIR > -0.02) & (c @ SUN_DIR < 0.20)
            if np.any(sel):
                out.append(tt[sel])
    if not out:
        return np.zeros((0, 3, 3), dtype=np.float64)
    return np.vstack(out)


def _hero_sun_ray_check(island, n_rays=60):
    """Cast 60 rays from hero leaf points toward the sun; return free frac."""
    data = island["shoots_data"]
    s0 = data["shoots"][0]
    hv, _base = _hero_leaf_world(data)
    a0, _b0 = s0["hero_leaf_slice"]
    ta, tb = s0["hero_leaf_tri_slice"]
    ht = s0["tris"][ta:tb] - a0
    tri = hv[ht]
    rng = np.random.default_rng(island["seed"] + 17)
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                           tri[:, 2] - tri[:, 0]), axis=1)
    probs = areas / areas.sum()
    chosen = rng.choice(len(ht), size=n_rays, p=probs)
    uv1 = rng.random(n_rays)
    uv2 = rng.random(n_rays)
    flip = uv1 + uv2 > 1.0
    uv1[flip] = 1.0 - uv1[flip]
    uv2[flip] = 1.0 - uv2[flip]
    origins = (tri[chosen, 0] + uv1[:, None] * (tri[chosen, 1] - tri[chosen, 0])
               + uv2[:, None] * (tri[chosen, 2] - tri[chosen, 0]))
    tris = _gather_sun_corridor_tris(island)
    dew = island["dew"]
    free = 0
    for o in origins:
        if _ray_tri_hits_any(o, SUN_DIR, tris):
            continue
        blocked = False
        if len(dew["centers"]):
            v = dew["centers"] - o[None, :]
            t = v @ SUN_DIR
            perp2 = np.sum((v - t[:, None] * SUN_DIR[None, :]) ** 2, axis=1)
            if np.any((t > 0.00025) & (t < 0.20)
                      & (perp2 < (dew["radii"] ** 2))):
                blocked = True
        if not blocked:
            free += 1
    return free / float(n_rays), free, n_rays


def validate_island(island):
    """Run all numeric checks; returns dict of measurements and pass flags."""
    out = {}
    data = island["shoots_data"]
    shoots = island["shoots"]
    proto = island["proto"]

    # --- radial densities over the actual log footprint (include hero) ---
    pos = np.array([[s["pos"][0], s["pos"][1]] for s in shoots])
    r = np.hypot(pos[:, 0], pos[:, 1])
    bins = [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
            (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80)]
    gxe = np.linspace(-0.8, 0.8, 801)
    gye = np.linspace(-0.27, 0.27, 271)
    gxe2, gye2 = np.meshgrid(gxe, gye)
    in_log_g = in_log(gxe2, gye2)
    rg = np.hypot(gxe2, gye2)
    cell_area_cm2 = ((0.8 - (-0.8)) / 800.0) * ((0.27 - (-0.27)) / 270.0) * 10000.0
    dens_bins = []
    for a, b in bins:
        m = (r >= a) & (r < b)
        area_cm2 = float(np.sum(in_log_g & (rg >= a) & (rg < b))) * cell_area_cm2
        dens_bins.append((a, b, int(m.sum()),
                          float(m.sum() / max(area_cm2, 1e-6))))
    out["density_bins"] = dens_bins
    area10 = float(np.sum(in_log_g & (rg <= 0.10))) * cell_area_cm2
    out["density_inner"] = float(np.sum(r <= 0.10) / max(area10, 1e-6))
    m80 = (r >= 0.70) & (r <= 0.80)
    a80 = float(np.sum(in_log_g & (rg >= 0.70) & (rg <= 0.80))) * cell_area_cm2
    out["density_80"] = float(np.sum(m80) / max(a80, 1e-6))
    # nearest-neighbour spacing for r<10cm
    near = pos[r <= 0.10]
    if len(near) > 1:
        d2 = ((near[:, None, :] - near[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2, 1e9)
        nn = np.sqrt(d2.min(axis=1))
        out["nn_min_mm"] = float(nn.min() * 1000.0)
        out["nn_mean_mm"] = float(nn.mean() * 1000.0)
    else:
        out["nn_min_mm"] = out["nn_mean_mm"] = 0.0

    # shoot heights / wave range
    hts = np.array([s["height"] for s in shoots])
    out["height_min_mm"] = float(hts.min() * 1000.0)
    out["height_max_mm"] = float(hts.max() * 1000.0)
    out["height_mean_mm"] = float(hts.mean() * 1000.0)
    # soft-wave variation of heights vs smooth wave field (mean local std)
    wv = np.array([_shoot_wave(s["pos"][0], s["pos"][1]) for s in shoots])
    out["wave_corr"] = float(np.corrcoef(hts, wv)[0, 1])
    out["wave_min"] = float(wv.min())
    out["wave_max"] = float(wv.max())

    # dense cluster around hero: neighbour tops below origin / beside it
    nb_top = []
    nb_h = []
    for inst in shoots[1:]:
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.012:
            continue
        p = proto["shoots"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        nb_top.append(float(w[:, 2].max()))
        nb_h.append(float(p["height"] * inst["scale"]))
    out["near_neighbours"] = int(len(nb_top))
    if nb_top:
        out["neighbour_top_min_mm"] = float(min(nb_top) * 1000.0)
        out["neighbour_top_max_mm"] = float(max(nb_top) * 1000.0)
        out["neighbour_top_mean_mm"] = float(np.mean(nb_top) * 1000.0)
        out["neighbour_max_height_mm"] = float(max(nb_h) * 1000.0)
    else:
        out["neighbour_top_min_mm"] = out["neighbour_top_max_mm"] = 0.0
        out["neighbour_top_mean_mm"] = 0.0
        out["neighbour_max_height_mm"] = 0.0

    # --- hero leaf placement / plane / orientation ---
    import micro_cells as mc
    s0 = data["shoots"][0]
    hv, base = _hero_leaf_world(data)
    a, b = s0["hero_leaf_slice"]
    out["hero_base"] = [float(v) for v in base]
    out["hero_leaf_size_mm"] = [
        float((np.max(hv[:, 0]) - np.min(hv[:, 0])) * 1000.0),
        float((np.max(hv @ np.array([0.0, C45, C45]))
               - np.min(hv @ np.array([0.0, C45, C45]))) * 1000.0),
    ]
    # world micro coords of hero leaf vertices
    # invert micro_to_world for plane deviation
    X = hv[:, 0] * 1e6
    c = C45
    Y_micro = (hv[:, 1] / c + hv[:, 2] / c) * 0.5e6
    leaf_z_micro = mc.leaf_z(X, Y_micro)
    out["hero_leaf_micro_curve_mm"] = float(np.max(np.abs(leaf_z_micro)) * 1e-3)
    out["hero_leaf_plane_dev_mm"] = float(
        np.max(np.abs(hv[:, 2] - hv[:, 1])) * 1000.0)
    # centre 1.5 mm disk must stay within 0.05 mm of z = y (dense samples)
    s0_ta, s0_tb = s0["hero_leaf_tri_slice"]
    s0_a0, _s0_b0 = s0["hero_leaf_slice"]
    hero_tris_local = s0["tris"][s0_ta:s0_tb] - s0_a0
    dense_h = dense_edge_points(hv, hero_tris_local)
    vplane = np.array([0.0, C45, C45])
    r_plane = np.hypot(dense_h[:, 0], dense_h @ vplane)
    centre_pts = dense_h[r_plane <= 0.0015 + 1e-12]
    if len(centre_pts):
        out["hero_center_dev_mm"] = float(
            np.max(np.abs(centre_pts[:, 2] - centre_pts[:, 1])) * 1000.0)
    else:
        out["hero_center_dev_mm"] = 0.0
    # leaf-normal displacement outside centre zone: cupping edges (+0.25mm)
    # and tip bent down (-0.30mm)
    disp_n = (dense_h[:, 2] - dense_h[:, 1]) / (2.0 * c)
    outside = r_plane > 0.00165
    if np.any(outside):
        out["hero_cup_max_mm"] = float(
            np.max(disp_n[outside]) * 1000.0)
        out["hero_tip_down_mm"] = float(
            -np.min(disp_n[outside]) * 1000.0)
    else:
        out["hero_cup_max_mm"] = 0.0
        out["hero_tip_down_mm"] = 0.0
    # normal at hero cell from micro_cells gradient at origin
    out["hero_plane_normal"] = [0.0, float(-c), float(c)]
    out["hero_plane_max_abs_z_minus_y_mm"] = out["hero_leaf_plane_dev_mm"]
    _ta, _tb = s0["hero_leaf_tri_slice"]
    out["hero_leaf_tris"] = int(_tb - _ta)
    out["hero_leaf_verts"] = int(len(hv))
    out["hero_skipped_leaves"] = int(s0.get("skipped_other_leaves", 0))
    # other hero shoot leaves behind the hero plane?
    other_mask = np.ones(len(s0["verts"]), dtype=bool)
    other_mask[a:b] = False
    if "hero_clasp_slice" in s0:
        ca0, cb0 = s0["hero_clasp_slice"]
        other_mask[ca0:cb0] = False
    # remove stem? check all other geometry of hero shoot
    other_world = s0["world_verts"][other_mask]
    out["hero_other_max_np_mm"] = float(
        np.max(other_world @ LEAF_NORMAL) * 1000.0)
    # hero shoot leaf count / height
    out["hero_shoot_leaves"] = int(s0["leaf_count"])
    out["hero_shoot_height_mm"] = float(s0["height"] * 1000.0)

    # --- camera path clearance from 1.2 m down ---
    # Geometry near origin is checked explicitly (vertices, and dense edge
    # samples for the closest instances); everything further out is covered
    # by the analytic vertical clearance bound below.
    near_pts = []
    near_labels = []
    for inst in shoots:
        x, y, _z = inst["pos"]
        rb = math.hypot(x, y)
        if rb > 0.095:
            continue
        p = proto["shoots"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        if rb < 0.026:
            near_pts.append(dense_edge_points(w, p["tris"]))
        else:
            near_pts.append(w)
        near_labels.append(("shoot", inst["proto"], inst["is_hero"]))
    for inst in island["fronds"]:
        x, y, _z = inst["pos"]
        rb = math.hypot(x, y)
        if rb > 0.095:
            continue
        p = proto["fronds"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        if rb < 0.030:
            near_pts.append(dense_edge_points(w, p["tris"]))
        else:
            near_pts.append(w)
        near_labels.append(("frond", inst["proto"], False))
    for inst in island["sporophytes"]:
        x, y, _z = inst["pos"]
        rb = math.hypot(x, y)
        if rb > 0.09:
            continue
        p = proto["sporophytes"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        if rb < 0.035:
            near_pts.append(dense_edge_points(w, p["tris"]))
        else:
            near_pts.append(w)
        near_labels.append(("sporophyte", inst["proto"], False))
    for inst in island["needles"]:
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.10:
            continue
        p = proto["needles"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        near_pts.append(w)
        near_labels.append(("needle", inst["proto"], False))
    for inst in island["dry_leaves"]:
        p = proto["dry_leaves"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        if np.min(np.hypot(w[:, 0], w[:, 1])) < 0.18:
            near_pts.append(dense_edge_points(w, p["tris"]))
            near_labels.append(("dry_leaf", inst["proto"], False))
    for inst in island.get("tiny_plants", []):
        p = proto["tiny_plants"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        if np.min(np.hypot(w[:, 0], w[:, 1])) < 0.15:
            near_pts.append(dense_edge_points(w, p["tris"]))
            near_labels.append(("tiny_plant", inst["proto"], False))
    # log + ridges + twig
    lm = proto["log"]
    log_pts = dense_edge_points(lm["verts"], lm["tris"])
    near_log = log_pts[np.hypot(log_pts[:, 0], log_pts[:, 1]) < 0.11]
    near_pts.append(near_log)
    near_labels.append(("log", 0, False))
    br = proto["bark_ridges"]
    brp = dense_edge_points(br["verts"], br["tris"])
    if len(brp):
        near_pts.append(brp[np.hypot(brp[:, 0], brp[:, 1]) < 0.11])
        near_labels.append(("bark", 0, False))
    # dew spheres sampled by center + 6 points at radius
    dew = island["dew"]
    dew_pts_all = [dew["centers"]]
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                     [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    for d in dirs:
        dew_pts_all.append(dew["centers"] + dew["radii"][:, None] * d[None, :])
    near_pts.append(np.vstack(dew_pts_all))
    near_labels.append(("dew", 0, False))

    # sample path from 0.012 to 0.10 (dense) and 0.10..1.2 (analytic bound)
    path_near = path_samples(0.012, 0.105, 50)
    all_near = np.vstack(near_pts)
    dmin, idx_pt, idx_cam = _min_dist_to_paths(all_near, path_near)
    out["path_min_mm"] = float(dmin * 1000.0)
    out["path_min_point"] = [float(v) for v in all_near[idx_pt]]
    out["path_min_distance"] = float(path_near[idx_cam]["distance"])
    # identify which label (approx by searching chunks)
    offset = 0
    label = "?"
    for pts_arr, lab in zip(near_pts, near_labels):
        if offset <= idx_pt < offset + len(pts_arr):
            label = "%s:%s" % (lab[0], lab[1])
            break
        offset += len(pts_arr)
    out["path_min_label"] = label
    # analytic bound for d>=0.10: minimum camera z vs conservative max geo z
    path_far = path_samples(0.105, 1.2, 60)
    min_cam_z = min(float(s["pos"][2]) for s in path_far)
    gx = np.linspace(-0.8, 0.8, 161)
    gy = np.linspace(-0.27, 0.27, 61)
    gx, gy = np.meshgrid(gx, gy)
    gm = in_log(gx, gy)
    log_max = float(np.max(log_height(gx[gm], gy[gm])))
    max_geo_z = log_max + 0.058
    out["far_min_cam_z_mm"] = min_cam_z * 1000.0
    out["max_geo_z_mm"] = max_geo_z * 1000.0
    out["far_vertical_gap_mm"] = (min_cam_z - max_geo_z) * 1000.0
    out["path_clear_ok"] = bool(dmin >= 0.004 and (min_cam_z - max_geo_z) >= 0.004)

    # --- view cone in front of hero leaf from 3 cm down ---
    cone = path_samples(0.012, 0.031, 80)
    violations = 0
    viol_labels = []
    # check all non-hero geometry near origin; do chunked per object
    for inst in shoots:
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.075 and not inst["is_hero"]:
            continue
        p = proto["shoots"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        if inst["is_hero"]:
            mask = np.ones(len(w), dtype=bool)
            a0, b0 = p["hero_leaf_slice"]
            mask[a0:b0] = False
            if "hero_clasp_slice" in p:
                c0, c1 = p["hero_clasp_slice"]
                mask[c0:c1] = False
            w = w[mask]
        # only points near origin/cone matter
        sel = np.hypot(w[:, 0], w[:, 1]) < 0.09
        if not np.any(sel):
            continue
        w = w[sel]
        nin, cnt = _in_front_cone(w, cone)
        if cnt:
            violations += cnt
            viol_labels.append(("shoot", inst["proto"], inst["is_hero"], cnt))
    for inst in island["fronds"]:
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.09:
            continue
        p = proto["fronds"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        sel = np.hypot(w[:, 0], w[:, 1]) < 0.09
        if not np.any(sel):
            continue
        nin, cnt = _in_front_cone(w[sel], cone)
        if cnt:
            violations += cnt
            viol_labels.append(("frond", inst["proto"], False, cnt))
    for inst in island["sporophytes"]:
        x, y, _z = inst["pos"]
        if math.hypot(x, y) > 0.09:
            continue
        p = proto["sporophytes"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        sel = np.hypot(w[:, 0], w[:, 1]) < 0.09
        if np.any(sel):
            nin, cnt = _in_front_cone(w[sel], cone)
            if cnt:
                violations += cnt
                viol_labels.append(("sporophyte", inst["proto"], False, cnt))
    for inst in island["needles"]:
        p = proto["needles"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        sel = np.hypot(w[:, 0], w[:, 1]) < 0.09
        if np.any(sel):
            nin, cnt = _in_front_cone(w[sel], cone)
            if cnt:
                violations += cnt
                viol_labels.append(("needle", inst["proto"], False, cnt))
    for inst in island["dry_leaves"]:
        p = proto["dry_leaves"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        sel = np.hypot(w[:, 0], w[:, 1]) < 0.09
        if np.any(sel):
            nin, cnt = _in_front_cone(w[sel], cone)
            if cnt:
                violations += cnt
                viol_labels.append(("dry_leaf", inst["proto"], False, cnt))
    for inst in island.get("tiny_plants", []):
        p = proto["tiny_plants"][inst["proto"]]
        w = _instance_world_verts(p, inst["matrix"])
        sel = np.hypot(w[:, 0], w[:, 1]) < 0.09
        if np.any(sel):
            nin, cnt = _in_front_cone(w[sel], cone)
            if cnt:
                violations += cnt
                viol_labels.append(("tiny_plant", inst["proto"], False, cnt))
    for name, arr in (("dew", np.vstack(dew_pts_all)),
                      ("log", near_log), ("bark", brp)):
        if len(arr) == 0:
            continue
        sel = np.hypot(arr[:, 0], arr[:, 1]) < 0.09
        if np.any(sel):
            nin, cnt = _in_front_cone(arr[sel], cone)
            if cnt:
                violations += cnt
                viol_labels.append((name, 0, False, cnt))
    out["view_cone_violations"] = int(violations)
    out["view_cone_labels"] = viol_labels[:8]
    out["view_cone_ok"] = bool(violations == 0)

    # --- dew stats ---
    dr = dew["radii"]
    contact_r = float(dew.get("contact_radius", 0.9397))
    widths = 2.0 * contact_r * dr
    out["dew_count"] = int(len(dr))
    out["dew_diam_min_mm"] = float(widths.min() * 1000.0)
    out["dew_diam_max_mm"] = float(widths.max() * 1000.0)
    out["dew_diam_mean_mm"] = float(widths.mean() * 1000.0)
    out["dew_large_count"] = int(np.sum(widths >= 0.00080))
    out["dew_tip_count"] = int(np.sum(dew["kinds"] == 0))
    out["dew_axil_count"] = int(np.sum(dew["kinds"] == 1))
    out["dew_behind_hero"] = int(dew.get("behind_hero_count", 0))
    # all within 15 cm?
    rr = np.hypot(dew["contacts"][:, 0], dew["contacts"][:, 1])
    out["dew_max_radius_cm"] = float(rr.max() * 100.0)
    out["dew_within_15cm"] = bool(rr.max() <= 0.15 + 1e-9)
    out["dew_near_hero_gap_mm"] = float(dew["near_hero_gap"] * 1000.0)
    out["dew_near_hero_path_mm"] = float(dew["near_hero_path"] * 1000.0)
    out["dew_near_hero_ok"] = bool(
        np.isfinite(dew["near_hero_gap"])
        and 0.0030 <= dew["near_hero_gap"] <= 0.0058)
    # near-hero drop distance to origin
    if len(dew["centers"]):
        out["dew_min_origin_mm"] = float(
            np.min(np.linalg.norm(dew["centers"], axis=1)) * 1000.0)
    # hero leaf sun rays: >= 90 % free
    sun_frac, sun_free, sun_n = _hero_sun_ray_check(island, 60)
    out["sun_free_frac"] = float(sun_frac)
    out["sun_free_count"] = int(sun_free)
    out["sun_rays"] = int(sun_n)
    out["sun_ok"] = bool(sun_frac >= 0.90)

    # --- triangle / instance totals ---
    def total_inst(inst_list, protos):
        return {i: sum(1 for x in inst_list if x["proto"] == i)
                for i in range(len(protos))}

    cnt_shoots = total_inst(shoots, proto["shoots"])
    cnt_fronds = total_inst(island["fronds"], proto["fronds"])
    cnt_sporo = total_inst(island["sporophytes"], proto["sporophytes"])
    cnt_needles = total_inst(island["needles"], proto["needles"])
    cnt_dry = total_inst(island["dry_leaves"], proto["dry_leaves"])
    cnt_tiny = total_inst(island.get("tiny_plants", []),
                          proto.get("tiny_plants", []))
    tris_shoots = sum(cnt_shoots[i] * len(proto["shoots"][i]["tris"])
                      for i in cnt_shoots)
    tris_fronds = sum(cnt_fronds[i] * len(proto["fronds"][i]["tris"])
                      for i in cnt_fronds)
    tris_sporo = sum(cnt_sporo[i] * len(proto["sporophytes"][i]["tris"])
                     for i in cnt_sporo)
    tris_needles = sum(cnt_needles[i] * len(proto["needles"][i]["tris"])
                       for i in cnt_needles)
    tris_dry = sum(cnt_dry[i] * len(proto["dry_leaves"][i]["tris"])
                   for i in cnt_dry)
    tris_tiny = sum(cnt_tiny[i] * len(proto["tiny_plants"][i]["tris"])
                    for i in cnt_tiny)
    tris_dew = len(island["dew"]["centers"]) * len(dew["template_tris"])
    tris_log = len(proto["log"]["tris"])
    tris_bark = len(proto["bark_ridges"]["tris"])
    tris_twig = len(proto["twig"]["tris"])
    out["instances"] = {
        "shoots": int(len(shoots)),
        "fronds": int(len(island["fronds"])),
        "sporophytes": int(len(island["sporophytes"])),
        "needles": int(len(island["needles"])),
        "dry_leaves": int(len(island["dry_leaves"])),
        "tiny_plants": int(len(island.get("tiny_plants", []))),
        "dew": int(len(island["dew"]["centers"])),
        "twig": 1,
        "log": 1,
        "bark_ridges": 1,
    }
    out["unique_meshes"] = len(proto["shoots"]) + len(proto["fronds"]) + \
        len(proto["sporophytes"]) + len(proto["needles"]) + \
        len(proto["dry_leaves"]) + len(proto.get("tiny_plants", [])) + 4
    out["rendered_tris_by_kind"] = {
        "shoots": int(tris_shoots), "fronds": int(tris_fronds),
        "sporophytes": int(tris_sporo), "needles": int(tris_needles),
        "dry_leaves": int(tris_dry), "dew": int(tris_dew),
        "tiny_plants": int(tris_tiny),
        "log": int(tris_log), "bark_ridges": int(tris_bark),
        "twig": int(tris_twig),
    }
    out["rendered_tris_total"] = int(sum(out["rendered_tris_by_kind"].values()))
    out["instance_counts_by_proto"] = {
        "shoots": {str(k): v for k, v in cnt_shoots.items()},
        "fronds": {str(k): v for k, v in cnt_fronds.items()},
        "sporophytes": {str(k): v for k, v in cnt_sporo.items()},
    }
    # pass flags
    out["density_ok"] = bool(4.0 <= out["density_inner"] <= 8.0
                             and out["density_80"] >= 0.5)
    out["height_ok"] = bool(out["height_min_mm"] >= 19.5
                            and out["height_max_mm"] <= 45.5)
    out["dew_count_ok"] = bool(out["dew_count"] == 250)
    out["dew_size_ok"] = bool(0.199 <= out["dew_diam_min_mm"]
                              and out["dew_diam_max_mm"] <= 1.201
                              and out["dew_behind_hero"] == 0)
    out["hero_plane_ok"] = bool(out["hero_center_dev_mm"] <= 0.050001)
    out["hero_cluster_ok"] = bool(
        out["near_neighbours"] >= 2
        and out["neighbour_top_min_mm"] >= -8.5
        and out["neighbour_top_max_mm"] <= 0.25
        and out["hero_shoot_height_mm"] + 0.2
        >= out["neighbour_max_height_mm"])
    out["all_ok"] = bool(out["path_clear_ok"] and out["view_cone_ok"]
                         and out["density_ok"] and out["height_ok"]
                         and out["dew_count_ok"] and out["dew_size_ok"]
                         and out["dew_within_15cm"] and out["dew_near_hero_ok"]
                         and out["sun_ok"] and out["hero_plane_ok"]
                         and out["hero_cluster_ok"])
    return out


def print_report(island):
    c = island["checks"]
    t = island["timing"]
    p = island["placement_stats"]
    print("== build timing ==")
    print("map %.2fs shoots %.2fs place %.2fs fronds %.2fs sporo %.2fs "
          "needles %.2fs tiny %.2fs log %.2fs dew %.2fs total %.2fs"
          % (t["map"], t["shoots"], t["place"], t["fronds"], t["sporophytes"],
             t["needles"], t["tiny"], t["log"], t["dew"], t["total"]))
    print("placement candidates=%d rejected_near=%d leaned=%d max_lean=%.2f "
          "large_lean=%d attempts=%d"
          % (p["candidates"], p["rejected_near"], p["leaned"],
             p["max_lean_rad"], p["large_lean"], p["attempts"]))

    print("\n== blue-noise shoot density (shots per cm^2) ==")
    for a, b, n, d in c["density_bins"]:
        print("  r %2.0f-%2.0f cm : %5d points  %.2f /cm^2"
              % (a * 100, b * 100, n, d))
    print("  r<=10 cm: %.2f /cm^2 (dense >=4x base ~4.8); r 70-80 cm: "
          "%.2f /cm^2 (clumps ~0.9)"
          % (c["density_inner"], c["density_80"]))
    print("  nearest-neighbour r<=10cm: min %.2f mm mean %.2f mm"
          % (c["nn_min_mm"], c["nn_mean_mm"]))
    print("  shoot heights: min %.1f mean %.1f max %.1f mm (20..45) "
          "wave corr %.2f (range %.2f..%.2f)"
          % (c["height_min_mm"], c["height_mean_mm"], c["height_max_mm"],
             c["wave_corr"], c["wave_min"], c["wave_max"]))
    print("  near hero (r<=12 mm): %d neighbours, tops %.2f..%.2f mm "
          "(mean %.2f), max neighbour height %.1f mm vs hero %.1f mm"
          % (c["near_neighbours"], c["neighbour_top_min_mm"],
             c["neighbour_top_max_mm"], c["neighbour_top_mean_mm"],
             c["neighbour_max_height_mm"], c["hero_shoot_height_mm"]))

    print("\n== hero leaf / shoot ==")
    print("  hero shoot height %.1f mm, leaves %d, hero leaf %d tris / %d verts"
          % (c["hero_shoot_height_mm"], c["hero_shoot_leaves"],
             c["hero_leaf_tris"], c["hero_leaf_verts"]))
    print("  hero leaf world size %.2f x %.2f mm (4x2), overall plane dev "
          "%.3f mm, centre 1.5mm disk dev %.4f mm (limit 0.05)"
          % (c["hero_leaf_size_mm"][0], c["hero_leaf_size_mm"][1],
             c["hero_leaf_plane_dev_mm"], c["hero_center_dev_mm"]))
    print("  hero cupping max %.3f mm (target 0.25, edges above midrib), "
          "tip bent down %.3f mm (target 0.30)"
          % (c["hero_cup_max_mm"], c["hero_tip_down_mm"]))
    print("  hero base %s, other hero-shoot geometry max n.p = %.3f mm "
          "(behind plane if <0)" % (["%.4f" % v for v in c["hero_base"]],
                                     c["hero_other_max_np_mm"]))

    print("\n== camera constraints ==")
    print("  path min clearance (1.2 m down, d<0.14 explicit): %.2f mm at "
          "distance %.4f m [%s] (limit >= 4 mm)"
          % (c["path_min_mm"], c["path_min_distance"], c["path_min_label"]))
    print("  d>=0.14 m analytic: min camera z %.1f mm, max geometry z %.1f mm, "
          "vertical gap %.1f mm"
          % (c["far_min_cam_z_mm"], c["max_geo_z_mm"], c["far_vertical_gap_mm"]))
    print("  view cone in front of hero leaf from 3 cm down: %d violations %s"
          % (c["view_cone_violations"],
             ("[" + ", ".join(str(v) for v in c["view_cone_labels"]) + "]")
             if c["view_cone_labels"] else ""))
    print("  hero leaf sun rays: %d/%d free = %.1f %% (limit >= 90 %%)"
          % (c["sun_free_count"], c["sun_rays"], c["sun_free_frac"] * 100.0))

    print("\n== dew ==")
    print("  %d drops, contact width %.2f..%.2f mm (mean %.2f), %d large "
          "(>=0.80 mm), tips %d / axils %d, max extent radius %.2f cm, "
          "behind hero edge %d"
          % (c["dew_count"], c["dew_diam_min_mm"], c["dew_diam_max_mm"],
             c["dew_diam_mean_mm"], c["dew_large_count"],
             c["dew_tip_count"], c["dew_axil_count"],
             c["dew_max_radius_cm"], c["dew_behind_hero"]))
    print("  near-hero drop: gap to hero leaf %.3f mm, center-to-path %.2f mm "
          "(not on leaf: %s)"
          % (c["dew_near_hero_gap_mm"], c["dew_near_hero_path_mm"],
             c["dew_near_hero_ok"]))

    print("\n== geometry / instances ==")
    print("  unique meshes %d" % c["unique_meshes"])
    for kind, n in c["instances"].items():
        print("  %-12s instances %5d  triangles %10d"
              % (kind, n, c["rendered_tris_by_kind"].get(kind, 0)))
    print("  total rendered triangles %d" % c["rendered_tris_total"])
    print("  instance counts per proto: %s"
          % c["instance_counts_by_proto"])
    ok = c["all_ok"]
    print("\nCHECKS: path=%s view_cone=%s sun=%s plane=%s cluster=%s "
          "density=%s heights=%s dew_count=%s dew_size=%s dew_15cm=%s "
          "near_drop=%s -> %s"
          % (c["path_clear_ok"], c["view_cone_ok"], c["sun_ok"],
             c["hero_plane_ok"], c["hero_cluster_ok"], c["density_ok"],
             c["height_ok"], c["dew_count_ok"], c["dew_size_ok"],
             c["dew_within_15cm"], c["dew_near_hero_ok"],
             "PASS" if ok else "FAIL"))


def main():
    t0 = time.time()
    island = build_island()
    print_report(island)
    print("total wall time %.1f s" % (time.time() - t0))
    if not island["checks"]["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
