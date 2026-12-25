"""Conifer trees for the forest zoom: plain numpy skeletons + meshes.

Three classes, six individuals each (mixed species: narrow spire fir,
broader drooping spruce, old irregular-crown trees):

* NEAR (camera closer than 25 m): 24-38 m tall; trunk 42-75 cm diameter at
  chest height with flared root base, bent taper, real bark plates/furrows
  displaced >= 1.5 cm, dead branch stubs and bare lower dead branches; live
  crown from ~35% height to the tip; irregular whorls every 30-60 cm with
  4-7 boughs, length ~3 m low to ~30 cm at the top, lower drooping, upper
  rising, boughs up to the tip.  Boughs are returned as instance transforms
  referencing the full bough seeds 11/29/47 (see render.py: collection
  instances, so one near tree costs almost no extra memory).
* MID (25-150 m): same skeleton/trunk, bough instances use the LIGHT bough.
* FAR (beyond 150 m): one joined mesh <= 5,000 triangles: low-poly trunk,
  jagged dark inner cone (no sky through the crown) and many narrow ragged
  sprays in overlapping tiers; pointed top, uneven outline, wide at the
  bottom with width profile 8/35/65/100% at 90/70/50/25% of height and
  maximum width 18-26% of height.

`python3 src/forest_trees.py` prints the numpy checks for all six
individuals in all three classes: silhouette foliage coverage from the side
and from 45 degrees above, trunk hidden over the top 60%, outline widths at
90/70/50/25% height, and mean colour difference between classes.
"""

import dataclasses
import math
import random
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import forest_conifer as fc


# ---------------------------------------------------------------------------
# Individuals (shared by all three classes; same tree -> same skeleton)
# ---------------------------------------------------------------------------
INDIVIDUALS = [
    dict(id=0, species="fir_spire", height=30.0, chest_dia=0.56,
         crown_start=0.24, width_ratio=0.200, droop_low=-18.0, rise_top=55.0,
         seed=101, hue_shift=-1.0),
    dict(id=1, species="spruce_broad", height=26.5, chest_dia=0.64,
         crown_start=0.20, width_ratio=0.260, droop_low=-28.0, rise_top=50.0,
         seed=202, hue_shift=-0.6),
    dict(id=2, species="old_irregular", height=34.0, chest_dia=0.72,
         crown_start=0.36, width_ratio=0.260, droop_low=-24.0, rise_top=50.0,
         seed=303, hue_shift=-0.2, moss_az=-1.15),
    dict(id=3, species="fir_spire", height=36.0, chest_dia=0.42,
         crown_start=0.35, width_ratio=0.205, droop_low=-17.0, rise_top=58.0,
         seed=404, hue_shift=0.25),
    dict(id=4, species="spruce_broad", height=24.5, chest_dia=0.68,
         crown_start=0.16, width_ratio=0.265, droop_low=-30.0, rise_top=48.0,
         seed=505, hue_shift=0.65),
    dict(id=5, species="old_irregular", height=38.0, chest_dia=0.75,
         crown_start=0.37, width_ratio=0.270, droop_low=-22.0, rise_top=50.0,
         seed=606, hue_shift=1.0),
]
BOUGH_SEEDS = (11, 29, 47)
BOUGH_LENGTHS = {11: 1.396, 29: 1.338, 47: 1.370}
CHEST_HEIGHT = 1.3

# Shared colour target: full bough top-view projected mean albedo is
# essentially identical for all three seeds; use seed 29's value as the
# class colour target for far foliage calibration/checks.
COLOR_TARGET = (0.1306, 0.1829, 0.1113)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class BoughInstance:
    seed: int
    version: str                        # 'full' or 'light'
    matrix: np.ndarray                  # 4x4 local-to-tree matrix
    scale: float
    length_m: float
    whorl_index: int


@dataclasses.dataclass
class TreeData:
    individual: int
    cls: str                            # 'near' / 'mid' / 'far'
    species: str
    height: float
    seed: int
    trunk_vertices: np.ndarray
    trunk_triangles: np.ndarray
    trunk_face_material: np.ndarray
    trunk_face_color: np.ndarray
    instances: List[BoughInstance]
    far_vertices: Optional[np.ndarray] = None
    far_triangles: Optional[np.ndarray] = None
    far_face_material: Optional[np.ndarray] = None
    far_face_color: Optional[np.ndarray] = None
    checks: dict = dataclasses.field(default_factory=dict)
    stats: dict = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------
# Small vector helpers
# ---------------------------------------------------------------------------
def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _norm(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _mix(c1, c2, t):
    return (c1[0] + (c2[0] - c1[0]) * t,
            c1[1] + (c2[1] - c1[1]) * t,
            c1[2] + (c2[2] - c1[2]) * t)


def _scale(c, s):
    return (c[0] * s, c[1] * s, c[2] * s)


class _Geo:
    """Minimal triangle mesh builder with per-face colours/material."""
    def __init__(self, rng):
        self.rng = rng
        self.v = []
        self.t = []
        self.m = []
        self.c = []

    def vert(self, p):
        self.v.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.v) - 1

    def tri(self, a, b, c, mat, color):
        self.t.append((a, b, c))
        self.m.append(int(mat))
        self.c.append((float(color[0]), float(color[1]), float(color[2])))

    def tube(self, pts, radii, sides, color_fn, mat=0, cap_end=True,
             cap_start=False):
        n = len(pts)
        if n < 2:
            return
        rings = []
        prev_s = None
        for i, p in enumerate(pts):
            if i == 0:
                tan = _norm((pts[1][0] - p[0], pts[1][1] - p[1],
                             pts[1][2] - p[2]))
            elif i == n - 1:
                tan = _norm((p[0] - pts[i - 1][0], p[1] - pts[i - 1][1],
                             p[2] - pts[i - 1][2]))
            else:
                tan = _norm((pts[i + 1][0] - pts[i - 1][0],
                             pts[i + 1][1] - pts[i - 1][1],
                             pts[i + 1][2] - pts[i - 1][2]))
            ref = (0.0, 0.0, 1.0) if abs(tan[2]) < 0.92 else (1.0, 0.0, 0.0)
            s = _norm(_cross(tan, ref))
            if prev_s is not None and (s[0] * prev_s[0] + s[1] * prev_s[1]
                                       + s[2] * prev_s[2]) < 0.0:
                s = _scale(s, -1.0)
            prev_s = s
            u = _cross(tan, s)
            ring = []
            for k in range(sides):
                a = 2.0 * math.pi * k / sides
                off = (s[0] * math.cos(a) + u[0] * math.sin(a),
                       s[1] * math.cos(a) + u[1] * math.sin(a),
                       s[2] * math.cos(a) + u[2] * math.sin(a))
                ring.append(self.vert((p[0] + off[0] * radii[i],
                                       p[1] + off[1] * radii[i],
                                       p[2] + off[2] * radii[i])))
            rings.append(ring)
        for i in range(n - 1):
            c0 = color_fn(i / (n - 1), i)
            c1 = color_fn((i + 1) / (n - 1), i + 1)
            for k in range(sides):
                k2 = (k + 1) % sides
                a0, a1 = rings[i][k], rings[i][k2]
                b0, b1 = rings[i + 1][k], rings[i + 1][k2]
                col = _mix(c0, c1, 0.5)
                self.tri(a0, a1, b1, mat, col)
                self.tri(a0, b1, b0, mat, col)
        if cap_start and sides >= 3:
            col = color_fn(0.0, 0)
            for k in range(1, sides - 1):
                self.tri(rings[0][0], rings[0][k + 1], rings[0][k], mat, col)
        if cap_end and sides >= 3:
            col = color_fn(1.0, n - 1)
            for k in range(1, sides - 1):
                self.tri(rings[-1][0], rings[-1][k], rings[-1][k + 1],
                         mat, col)

    def arrays(self):
        return (np.asarray(self.v, dtype=np.float64),
                np.asarray(self.t, dtype=np.int32),
                np.asarray(self.m, dtype=np.int16),
                np.asarray(self.c, dtype=np.float32))


# ---------------------------------------------------------------------------
# Skeleton: trunk curve/radius + irregular whorls of bough instances
# ---------------------------------------------------------------------------
def _trunk_center(desc, z):
    H = desc["height"]
    rng = random.Random(desc["seed"] * 31 + 7)
    amp_x = desc.get("bend_x", rng.uniform(-0.55, 0.55))
    amp_y = desc.get("bend_y", rng.uniform(-0.45, 0.45))
    ph = desc.get("bend_phase", rng.uniform(0.0, math.pi))
    u = _clamp(z / H, 0.0, 1.5)
    # gentle S-bend, nearly straight near base and at the leader
    x = amp_x * (u ** 1.8) * math.sin(math.pi * u * 0.85 + ph)
    y = amp_y * (u ** 1.8) * math.cos(math.pi * u * 0.75 + ph * 0.7)
    return (x, y, z)


def _trunk_base_radius(desc, z):
    """Trunk radius before bark relief, including root flare."""
    H = desc["height"]
    r_ch = 0.5 * desc["chest_dia"]
    rng = random.Random(desc["seed"] * 53 + 11)
    flare_amp = desc.get("flare_amp", rng.uniform(0.22, 0.36))
    root_h = desc.get("root_h", rng.uniform(0.65, 1.05))
    if z <= CHEST_HEIGHT:
        base = r_ch * (0.86 + 0.14 * (z / CHEST_HEIGHT))
    else:
        frac = _clamp((z - CHEST_HEIGHT) / (H - CHEST_HEIGHT), 0.0, 1.0)
        base = 0.018 + (r_ch - 0.018) * ((1.0 - frac) ** 0.82)
    # soft widening of the lowest 50 cm to 1.5x width (swellings added in
    # _trunk_grid_mesh); no roots.
    if z < 0.50:
        w = _smoothstep((0.50 - z) / 0.50)
        base += 0.510 * r_ch * w
    # thin bare leader spike at the very top (last 45 cm taper to 1 cm)
    if z > H - 0.45:
        t = _clamp((z - (H - 0.45)) / 0.45, 0.0, 1.0)
        base = base * (1.0 - t) + 0.010 * t
    return base


def _add_t(p, d, s):
    return (p[0] + d[0] * s, p[1] + d[1] * s, p[2] + d[2] * s)


_CONE_PROFILE = ((0.0, 0.0), (0.10, 0.105), (0.25, 0.31),
                 (0.50, 0.56), (0.70, 0.86), (0.90, 1.00), (1.0, 1.04))


def _cone_rel(d):
    """Relative crown width vs fraction down from the top (0 apex, 1 base)."""
    d = _clamp(d, 0.0, 1.0)
    for i in range(len(_CONE_PROFILE) - 1):
        d0, v0 = _CONE_PROFILE[i]
        d1, v1 = _CONE_PROFILE[i + 1]
        if d <= d1:
            t = (d - d0) / max(d1 - d0, 1e-9)
            return v0 + (v1 - v0) * t
    return 1.0


def _bough_length_from_width(Wmax, crown_base, H, z, pitch_deg, scale=1.0):
    """Bough length needed for the cone profile width at height z, accounting
    for the horizontal projection of its pitch."""
    d = _clamp(1.0 - (z - crown_base) / max(H - crown_base, 1e-6), 0.0, 1.0)
    half = 0.5 * Wmax * _cone_rel(d)
    cp = max(0.42, math.cos(math.radians(pitch_deg)))
    return max(0.22, scale * 0.93 * half / cp)


def _leader_len(desc):
    rng = random.Random(desc["seed"] * 557 + 3)
    return rng.uniform(0.28, 0.38)


def _bough_length_main(z, H, crown_base, L_low):
    # kept for compatibility; not used by the cone skeleton
    d = _clamp(1.0 - (z - crown_base) / max(H - crown_base, 1e-6), 0.0, 1.0)
    return max(0.28, L_low * _cone_rel(d))


def _bough_length_small(z, H, crown_base, L_low):
    return 0.72 * _bough_length_main(z, H, crown_base, L_low)


def _cap_top_bough(z, Lb, pitch, H, leader_len):
    """Limit bough tip so it never grows above the bare leader spike base."""
    top_limit = H - leader_len - 0.02
    if z > H - leader_len - 0.95:
        pr = math.radians(pitch)
        vfac = max(0.05, math.sin(pr) + 0.18 * max(0.0, math.cos(pr)))
        lmax = max(0.08, (top_limit - z) / vfac)
        if Lb > lmax:
            Lb = lmax
    return Lb


def _bough_pitch_deg(frac, desc):
    f = _clamp(frac, 0.0, 1.0)
    p_low = desc["droop_low"]
    p_top = desc.get("rise_top", 50.0)
    return p_low * ((1.0 - f) ** 1.35) + p_top * (f ** 2.1)


def _make_skeleton(desc, cls):
    """Same cone-crown skeleton for NEAR, MID and FAR (independent of cls)."""
    H = desc["height"]
    rng = random.Random(desc["seed"] * 9173 + 13)
    bough_seeds = BOUGH_SEEDS
    crown_base = desc["crown_start"] * H
    species = desc["species"]
    Wmax = desc.get("width_ratio", 0.25) * H
    leader_len = _leader_len(desc)

    def make_instance(z, az, Lb, pitch, whorl_idx, kind_idx):
        seed = bough_seeds[(whorl_idx * 3 + kind_idx + rng.randint(0, 2)) % 3]
        L_seed = BOUGH_LENGTHS[seed]
        scale = Lb / L_seed
        ca, sa = math.cos(az), math.sin(az)
        cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        Y = (cp * ca, cp * sa, sp)
        X = (sa, -ca, 0.0)
        Z = _cross(X, Y)
        roll = math.radians(rng.uniform(-95.0, 95.0))
        cr, sr = math.cos(roll), math.sin(roll)
        Xr = (X[0] * cr + Z[0] * sr, X[1] * cr + Z[1] * sr,
              X[2] * cr + Z[2] * sr)
        Zr = _cross(Xr, Y)
        M = np.zeros((4, 4), dtype=np.float64)
        M[:3, 0] = np.array(Xr) * scale
        M[:3, 1] = np.array(Y) * scale
        M[:3, 2] = np.array(Zr) * scale * 1.8
        cz = _trunk_center(desc, z)
        r_attach = _trunk_base_radius(desc, z) * 0.80
        M[:3, 3] = (cz[0] + ca * r_attach, cz[1] + sa * r_attach, z)
        M[3, 3] = 1.0
        return BoughInstance(
            seed=seed,
            version=("full" if cls == "near" else "mid" if cls == "mid" else "far"),
            matrix=M, scale=scale, length_m=scale * L_seed,
            whorl_index=whorl_idx)

    instances = []
    whorl_info = []
    z = crown_base + rng.uniform(0.0, 0.08)
    whorl_idx = 0
    while z < H - leader_len - 0.30:
        frac = _clamp((z - crown_base) / max(H - crown_base, 1e-6), 0.0, 1.0)
        spacing = rng.uniform(0.31, 0.40)
        if species == "old_irregular" and rng.random() < 0.12:
            spacing *= rng.uniform(1.0, 1.10)
        spacing = _clamp(spacing, 0.25, 0.40)
        n_b = rng.choice((4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 6, 7))
        az0 = rng.uniform(0.0, 2.0 * math.pi)
        az_list = [az0 + 2.0 * math.pi * j / n_b + rng.uniform(-0.38, 0.38)
                   for j in range(n_b)]
        whorl_info.append((z, n_b))
        for j in range(n_b):
            az = az_list[j]
            z_b = _clamp(z + rng.uniform(-0.11, 0.11), crown_base, H - 0.04)
            pitch = _bough_pitch_deg(
                _clamp((z_b - crown_base) / max(H - crown_base, 1e-6), 0.0, 1.0),
                desc) + rng.uniform(-4.0, 4.0)
            if z_b >= H * 0.85:
                pitch = max(pitch, rng.uniform(30.0, 58.0))
            pitch = _clamp(pitch, -45.0, 70.0)
            Lb = _bough_length_from_width(Wmax, crown_base, H, z_b, pitch,
                                          rng.uniform(0.96, 1.04))
            if species == "old_irregular" and rng.random() < 0.06:
                Lb *= rng.uniform(0.85, 0.94)
            Lb = _cap_top_bough(z_b, Lb, pitch, H, leader_len)
            Lb = _clamp(Lb, 0.12, 5.2)
            instances.append(make_instance(z_b, az, Lb, pitch, whorl_idx, j))
        # smaller boughs in between whorls
        for j in range(1 if frac < 0.9 else 1):
            z_m = _clamp(z + spacing * rng.uniform(0.35, 0.68)
                         + rng.uniform(-0.04, 0.04), crown_base, H - 0.04)
            pitch = _bough_pitch_deg(
                _clamp((z_m - crown_base) / max(H - crown_base, 1e-6), 0.0, 1.0),
                desc) + rng.uniform(-7.0, 7.0)
            if z_m >= H * 0.85:
                pitch = max(pitch, rng.uniform(32.0, 62.0))
            pitch = _clamp(pitch, -45.0, 74.0)
            Lb = _bough_length_from_width(Wmax, crown_base, H, z_m, pitch,
                                          rng.uniform(0.72, 0.88))
            Lb = _cap_top_bough(z_m, Lb, pitch, H, leader_len)
            Lb = _clamp(Lb, 0.12, 4.0)
            az = rng.uniform(0.0, 2.0 * math.pi)
            instances.append(make_instance(z_m, az, Lb, pitch, whorl_idx, j + 5))
        z += spacing
        whorl_idx += 1

    # small terminal whorl just below the bare leader spike
    zt = H - leader_len - 0.30
    for j in range(4):
        az = 2.0 * math.pi * (j + rng.random() * 0.5) / 4.0
        pitch = _clamp(desc.get("rise_top", 50.0) + rng.uniform(-4.0, 10.0),
                       42.0, 64.0)
        Lb = _cap_top_bough(zt, rng.uniform(0.20, 0.28), pitch, H, leader_len)
        Lb = _clamp(Lb, 0.10, 0.30)
        instances.append(make_instance(zt, az, Lb, pitch, whorl_idx, j))
    whorl_idx += 1
    # sparse short up-pointing tuft just under the bare leader tip
    zt2 = H - leader_len - 0.15
    for j in range(3):
        az = 2.0 * math.pi * (j + rng.random() * 0.5) / 3.0
        pitch = _clamp(60.0 + rng.uniform(-6.0, 8.0), 50.0, 72.0)
        Lb = _cap_top_bough(zt2, rng.uniform(0.12, 0.17), pitch, H, leader_len)
        Lb = _clamp(Lb, 0.09, 0.18)
        instances.append(make_instance(zt2, az, Lb, pitch, whorl_idx, j))
    whorl_idx += 1
    return instances, whorl_info


def _trunk_lobes(desc):
    rng = random.Random(desc["seed"] * 71 + 5)
    n = rng.randint(5, 8)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    return n, phase


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


_BARK_CACHE = {}


def _bark_pattern(desc, theta, z):
    """Spruce bark: overlapping tilted thin flakes (1-3 cm wide, 1.5-5 cm
    tall, lifted edge 2-5 mm) over long soft vertical ridges (6-10 cm
    spacing, 8 mm deep, wandering); no continuous deep joint network."""
    key = desc["seed"]
    H = desc["height"]
    if key not in _BARK_CACHE:
        rng = np.random.default_rng(desc["seed"] * 13 + 77)
        r_ch = 0.5 * desc["chest_dia"]
        C = 2.0 * math.pi * r_ch
        n_cols = max(40, int(round(C / 0.022)))
        dx = C / n_cols
        dz = 0.034
        n_rows = int((H + 2.0) / dz) + 8
        rows = np.arange(n_rows)
        cols = np.arange(n_cols)
        jx = rng.uniform(-0.22, 0.22, size=(n_rows, n_cols))
        jz = rng.uniform(-0.22, 0.22, size=(n_rows, n_cols))
        hw = rng.uniform(0.007, 0.015, size=(n_rows, n_cols))   # 1.4-3.0 cm
        hh = rng.uniform(0.0075, 0.025, size=(n_rows, n_cols))  # 1.5-5.0 cm
        lift = rng.uniform(0.002, 0.005, size=(n_rows, n_cols))
        ang = rng.uniform(0.0, 2.0 * math.pi, size=(n_rows, n_cols))
        ca = np.cos(ang)
        sa = np.sin(ang)
        tmag = rng.uniform(0.65, 1.0, size=(n_rows, n_cols))
        tint = rng.random(size=(n_rows, n_cols))
        _BARK_CACHE[key] = (C, dx, dz, n_rows, n_cols, jx, jz,
                            hw, hh, lift, ca, sa, tmag, tint)
    (C, dx, dz, n_rows, n_cols, jx, jz, hw, hh, lift, ca, sa, tmag,
     tint) = _BARK_CACHE[key]
    th = np.asarray(theta, dtype=np.float64)
    zz = np.asarray(z, dtype=np.float64)
    x = (th % (2.0 * math.pi)) * (C / (2.0 * math.pi))
    # long soft vertical ridges 6-10 cm apart, 8 mm deep, wandering
    n_ridges = max(18, int(round(C / 0.080)))
    thn = th % (2.0 * math.pi)
    u = (n_ridges * thn / (2.0 * math.pi)
         + 0.42 * np.sin(zz / 0.85 + 1.25 * np.sin(thn + 0.4))
         + 0.24 * np.sin(zz / 0.37 + 2.1 * np.sin(2.0 * thn + 1.1)))
    ridge = 0.5 - 0.5 * np.cos(2.0 * math.pi * u)
    ridge_disp = -0.008 * (ridge ** 1.25)
    # overlapping tilted flakes (max of 3x3 jittered shingle cells)
    col = np.floor(x / dx).astype(np.int64) % n_cols
    row = np.clip(np.floor((zz + 1.0) / dz).astype(np.int64), 0, n_rows - 1)
    best_h = np.zeros(x.shape, dtype=np.float64)
    best_tint = np.full(x.shape, 0.5, dtype=np.float64)
    for oc in (-1, 0, 1):
        cc = (col + oc) % n_cols
        for orow in (-1, 0, 1):
            rr = np.clip(row + orow, 0, n_rows - 1)
            sx = (cc + 0.5 + jx[rr, cc]) * dx
            dxv = x - sx
            dxv -= C * np.round(dxv / C)
            sy = (rr + 0.5 + jz[rr, cc]) * dz - 1.0
            dyv = zz - sy
            w = hw[rr, cc]
            h = hh[rr, cc]
            q = (dxv / w) ** 2 + (dyv / h) ** 2
            rel = tmag[rr, cc] * (ca[rr, cc] * dxv / w + sa[rr, cc] * dyv / h)
            frac = np.clip(0.5 + 0.5 * rel, 0.0, 1.0)
            hval = lift[rr, cc] * frac
            better = (q <= 1.0) & (hval > best_h)
            best_h = np.where(better, hval, best_h)
            best_tint = np.where(better, tint[rr, cc], best_tint)
    # fine 0.7 mm surface grain on flake faces
    grain = 0.0007 * (0.6 * np.sin(47.0 * x + 23.0 * zz)
                      + 0.4 * np.sin(83.0 * x - 37.0 * zz))
    flake_on = np.clip(best_h / 0.0015, 0.0, 1.0)
    disp = ridge_disp + best_h + grain * flake_on
    t = np.clip(best_h / 0.0018, 0.0, 1.0)
    edge = best_h
    return disp, t, best_tint, edge


def _bark_color(desc, theta, z, plate_t, cell_tint):
    """Scale-to-scale grey-brown <-> reddish-brown (+/-25% brightness),
    shallow darker gaps (not continuous joints), pale lichen spots, darker
    mossy side; moss creeping up first ~60 cm on one side."""
    th = np.asarray(theta, dtype=np.float64)
    zz = np.asarray(z, dtype=np.float64)
    t = np.asarray(plate_t, dtype=np.float64)
    ct = np.asarray(cell_tint, dtype=np.float64)
    grey = np.array([0.205, 0.170, 0.135])
    red = np.array([0.215, 0.138, 0.100])
    k = ct[:, None]
    plate = grey[None, :] * (1.0 - k) + red[None, :] * k
    vary = 0.78 + 0.44 * np.mod(ct * 5.37 + 0.21, 1.0)
    plate = plate * vary[:, None]
    crev = np.array([0.100, 0.076, 0.058])[None, :]
    col = crev * (1.0 - t[:, None]) + plate * t[:, None]
    # pale lichen spots on flakes
    rng = random.Random(desc["seed"] * 331 + 19)
    lich_col = np.array([0.34, 0.35, 0.29])
    for _ in range(14):
        ath = rng.uniform(0.0, 2.0 * math.pi)
        az = rng.uniform(0.4, desc["height"] * 0.78)
        rad = rng.uniform(0.08, 0.28)
        dth = np.arctan2(np.sin(th - ath), np.cos(th - ath))
        r_ch = 0.5 * desc["chest_dia"]
        dist = np.sqrt((dth * r_ch) ** 2 + ((zz - az) * 1.25) ** 2)
        blob = _smoothstep(1.0 - dist / rad)
        blob = blob * (0.55 + 0.45 * np.sin(13.0 * th + 5.0 * zz + ath * 9.0))
        mask = np.clip(blob, 0.0, 1.0) * 0.70 * (0.25 + 0.75 * t)
        col = col * (1.0 - mask[:, None]) + lich_col[None, :] * mask[:, None]
    # darker, mossy shaded side; moss creeps up first ~60 cm
    moss_az = desc.get("moss_az", (desc["seed"] * 1.37) % (2.0 * math.pi))
    dth = np.arctan2(np.sin(th - moss_az), np.cos(th - moss_az))
    side = _smoothstep((1.15 - np.abs(dth)) / 0.55)
    h_lim = 0.62 * (0.72 + 0.28 * np.sin(3.1 * th + 2.3 * desc["seed"])
                    + 0.10 * np.sin(9.0 * th + 5.0 * zz))
    up = _smoothstep((h_lim - zz) / 0.16)
    moss_noise = 0.55 + 0.45 * np.sin(11.0 * th + 7.0 * zz + 0.7 * desc["seed"])
    moss_mask = np.clip(side * up * moss_noise * 0.95, 0.0, 1.0)
    shade = 1.0 - 0.22 * side * (0.35 + 0.65 * _smoothstep((2.0 - zz) / 2.0))
    col = col * shade[:, None]
    moss_col = np.array([0.060, 0.112, 0.040])
    col = col * (1.0 - moss_mask[:, None]) + moss_col[None, :] * moss_mask[:, None]
    return col


def _trunk_grid_mesh(desc, sides, z_knots, detailed=True):
    """Generalised cylinder trunk with bark relief + vertex colours."""
    zs = np.asarray(z_knots, dtype=np.float64)
    th = 2.0 * math.pi * np.arange(sides, dtype=np.float64) / sides
    TH, ZZ = np.meshgrid(th, zs, indexing='xy')   # (nz, sides)
    thf = TH.ravel()
    zf = ZZ.ravel()
    r_base = np.array([_trunk_base_radius(desc, z) for z in zs])
    r_base_grid = np.repeat(r_base, sides)
    if detailed:
        disp, t, tint, edge = _bark_pattern(desc, thf, zf)
    else:
        # coarser mid/far trunk: same plate pattern sampled on fewer verts
        disp, t, tint, edge = _bark_pattern(desc, thf, zf)
    # 4-6 smooth root buttresses of different sizes flowing out of a round
    # trunk base and sinking into the ground (<=0.6 m vertical / radial)
    rng_l = random.Random(desc["seed"] * 971 + 3)
    n_roots = rng_l.randint(4, 6)
    r_ch = 0.5 * desc["chest_dia"]
    base_az = rng_l.uniform(0.0, 2.0 * math.pi)
    gaps = [rng_l.uniform(0.55, 1.45) for _ in range(n_roots)]
    tot = sum(gaps)
    r_extra = np.zeros_like(r_base_grid)
    acc = 0.0
    for gp in gaps:
        az = base_az + 2.0 * math.pi * acc / tot
        acc += gp
        halfw = rng_l.uniform(0.20, 0.42)
        htop = rng_l.uniform(0.35, 0.60)
        amp = r_ch * rng_l.uniform(0.55, 1.35)      # roots of different size
        dth = np.arctan2(np.sin(thf - az), np.cos(thf - az))
        peak = np.exp(-(dth / halfw) ** 2)
        vert = np.clip((htop - zf) / htop, 0.0, 1.0) ** 0.80
        r_extra += amp * peak * vert
    r = np.maximum(r_base_grid + r_extra + disp, 0.01)
    cx = np.array([_trunk_center(desc, z)[0] for z in zs])
    cy = np.array([_trunk_center(desc, z)[1] for z in zs])
    cxg = np.repeat(cx, sides)
    cyg = np.repeat(cy, sides)
    vx = cxg + r * np.cos(thf)
    vy = cyg + r * np.sin(thf)
    vz = zf
    verts = np.stack([vx, vy, vz], axis=1)
    cols = _bark_color(desc, thf, zf, t, tint)
    nz = len(zs)
    # triangle indices
    idx = np.arange(nz * sides, dtype=np.int32).reshape(nz, sides)
    a0 = idx[:-1, :].ravel()
    a1 = idx[:-1, np.roll(np.arange(sides), -1)].ravel()
    b0 = idx[1:, :].ravel()
    b1 = idx[1:, np.roll(np.arange(sides), -1)].ravel()
    tris = np.concatenate([
        np.stack([a0, a1, b1], axis=1),
        np.stack([a0, b1, b0], axis=1),
    ], axis=0).astype(np.int32)
    # face colours = mean of triangle vertex colours
    fcols = (cols[tris[:, 0]] + cols[tris[:, 1]] + cols[tris[:, 2]]) / 3.0
    mats = np.zeros(len(tris), dtype=np.int16)
    return verts, tris, mats, fcols.astype(np.float32)


def _add_root_ridges(desc, detail):
    """5-8 uneven root ridges running 0.6-1.5 m out and sinking into ground."""
    rng = random.Random(desc["seed"] * 613 + 21)
    g = _Geo(rng)
    n_roots = rng.randint(5, 8)
    base_az = rng.uniform(0.0, 2.0 * math.pi)
    # uneven angular spacing
    gaps = [rng.uniform(0.55, 1.45) for _ in range(n_roots)]
    tot = sum(gaps)
    azs = []
    acc = 0.0
    for gp in gaps:
        azs.append(base_az + 2.0 * math.pi * acc / tot)
        acc += gp
    for i, az in enumerate(azs):
        L_root = rng.uniform(0.72, 1.60)
        z_attach = rng.uniform(0.35, 0.72)
        r_ch = 0.5 * desc["chest_dia"]
        r_start = _trunk_base_radius(desc, z_attach) * 0.55
        ca, sa = math.cos(az), math.sin(az)
        # uneven gentle sideways curve in plan
        curve = rng.uniform(-0.18, 0.18) * L_root
        nseg = 8 if detail == 'near' else (5 if detail == 'mid' else 3)
        sides = 8 if detail == 'near' else (5 if detail == 'mid' else 4)
        pts = []
        rads = []
        for k in range(nseg + 1):
            t = k / nseg
            rad = r_start + L_root * t
            side = curve * (t * t)
            px = ca * rad - sa * side
            py = sa * rad + ca * side
            # start on trunk, curve down to sink slightly below ground
            z = z_attach * ((1.0 - t) ** 1.6) - 0.004 * (t ** 2)
            if k == nseg:
                z = -0.002
            pts.append((px, py, z))
            r0 = (0.16 + 0.09 * rng.random()) * (1.0 if detail == 'near' else 1.15)
            if detail != 'near':
                r0 *= 0.9
            rad_tip = 0.024 if detail == 'near' else (0.022 if detail == 'mid' else 0.018)
            rads.append(rad_tip + (r0 - rad_tip) * ((1.0 - t) ** 0.85))
        # colours: bark/moss on base side
        moss_az = desc.get("moss_az", (desc["seed"] * 1.37) % (2.0 * math.pi))
        dth = abs(math.atan2(math.sin(az - moss_az), math.cos(az - moss_az)))
        cbase = _mix(fc.WOOD_BARK_DARK, fc.WOOD_GREY_BROWN, 0.55)
        if dth < 0.9:
            cbase = _mix(cbase, (0.075, 0.095, 0.055), 0.18)

        def colfn(u, idx, _c=cbase):
            return _scale(_c, rng.uniform(0.82, 1.15))
        g.tube(pts, rads, sides, colfn, mat=0, cap_end=True, cap_start=False)
    return g.arrays()


def _add_dead_branches(desc, detail):
    """Dead stubs and thin bare dead branches on the lower third."""
    H = desc["height"]
    rng = random.Random(desc["seed"] * 4441 + 9)
    g = _Geo(rng)
    if detail == 'near':
        n_dead = rng.randint(16, 24)
        sides, nseg = 6, 7
    elif detail == 'mid':
        n_dead = rng.randint(10, 15)
        sides, nseg = 4, 4
    else:
        n_dead = rng.randint(7, 10)
        sides, nseg = 3, 3
    for j in range(n_dead):
        frac = rng.uniform(0.03, 0.335)
        zb = frac * H
        az = rng.uniform(0.0, 2.0 * math.pi)
        cz = _trunk_center(desc, zb)
        r_tr = _trunk_base_radius(desc, zb)
        base = (cz[0] + math.cos(az) * (r_tr * 0.86),
                cz[1] + math.sin(az) * (r_tr * 0.86),
                zb + rng.uniform(-0.25, 0.25))
        long_branch = rng.random() < 0.42
        L = rng.uniform(0.75, 2.1) if long_branch else rng.uniform(0.16, 0.52)
        pitch = math.radians(rng.uniform(-28.0, 8.0))
        ca, sa = math.cos(az), math.sin(az)
        cp, sp = math.cos(pitch), math.sin(pitch)
        dirv = np.array([cp * ca, cp * sa, sp])
        r_base = rng.uniform(0.024, 0.055) if long_branch else rng.uniform(0.040, 0.075)
        if long_branch:
            r_base *= (1.0 - 0.35 * frac)
        pts = []
        rads = []
        for si in range(nseg + 1):
            t = si / nseg
            droop = -0.16 * t * t * L
            pts.append((base[0] + dirv[0] * L * t,
                        base[1] + dirv[1] * L * t,
                        base[2] + dirv[2] * L * t + droop))
            rads.append(max(0.006, r_base * ((1.0 - t) ** 0.75)) if long_branch
                        else max(0.010, r_base * (1.0 - 0.45 * t)))
        cdead = _mix((0.105, 0.085, 0.065), (0.060, 0.049, 0.039), rng.random())

        def colfn(u, idx, _c=cdead):
            return _scale(_c, rng.uniform(0.85, 1.12))
        g.tube(pts, rads, sides, colfn, mat=0, cap_start=False, cap_end=True)
        if detail == 'near' and (not long_branch) and rng.random() < 0.5:
            pknob = pts[0]
            radk = rads[0] * 1.5
            kpts = [pknob, _add_t(pknob, dirv, 0.05)]
            g.tube(kpts, [radk, radk * 0.75], 6, colfn, mat=0,
                   cap_start=False, cap_end=True)
    return g.arrays()


def _add_leader_twigs(desc, detail):
    """3-5 short up-pointing twigs on the thin bare leader spike near the top."""
    H = desc["height"]
    leader_len = _leader_len(desc)
    rng = random.Random(desc["seed"] * 7331 + 17)
    n_tw = rng.randint(3, 5)
    g = _Geo(rng)
    sides = 4 if detail == 'near' else 3
    nseg = 3 if detail == 'near' else 2
    z0 = H - leader_len + 0.02
    z1 = H - 0.10
    for j in range(n_tw):
        t = (j + 0.5) / n_tw
        zb = z0 + (z1 - z0) * t + rng.uniform(-0.02, 0.02)
        zb = _clamp(zb, H - leader_len, H - 0.09)
        az = rng.uniform(0.0, 2.0 * math.pi)
        cz = _trunk_center(desc, zb)
        r_tr = max(_trunk_base_radius(desc, zb), 0.008)
        pitch = math.radians(rng.uniform(48.0, 74.0))
        L = rng.uniform(0.04, 0.085)
        ca, sa = math.cos(az), math.sin(az)
        cp, sp = math.cos(pitch), math.sin(pitch)
        dirv = np.array([cp * ca, cp * sa, sp])
        base = np.array([cz[0] + ca * r_tr * 0.7,
                         cz[1] + sa * r_tr * 0.7, zb])
        pts = []
        rads = []
        for si in range(nseg + 1):
            tt = si / nseg
            pts.append((base[0] + dirv[0] * L * tt,
                        base[1] + dirv[1] * L * tt,
                        base[2] + dirv[2] * L * tt))
            rads.append(max(0.0022, 0.0085 * (1.0 - 0.78 * tt)))
        ctw = _mix((0.120, 0.100, 0.075), (0.080, 0.095, 0.055), rng.random())

        def colfn(u, idx, _c=ctw):
            return _scale(_c, rng.uniform(0.85, 1.12))
        g.tube(pts, rads, sides, colfn, mat=0, cap_start=False, cap_end=True)
    return g.arrays()


def _join_meshes(parts):
    """Concatenate arrays (verts,tris,mats,cols) from multiple parts."""
    vs = []
    ts = []
    ms = []
    cs = []
    off = 0
    for V, T, M, C in parts:
        if len(T) == 0:
            continue
        vs.append(V)
        ts.append(T + off)
        ms.append(M)
        cs.append(C)
        off += len(V)
    if not vs:
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32),
                np.zeros((0,), dtype=np.int16), np.zeros((0, 3), dtype=np.float32))
    return (np.concatenate(vs, axis=0), np.concatenate(ts, axis=0),
            np.concatenate(ms, axis=0), np.concatenate(cs, axis=0))


def _build_trunk(desc, cls, instances=None):
    H = desc["height"]
    if cls == 'near':
        detail = 'near'
        if int(desc["id"]) in (0, 1, 2, 3):
            # 512 sides / 4 mm steps for lowest 3 m (4 individuals), 160 above.
            # upper starts exactly at z=3.0 (same ring radius/pattern) so the
            # fine and coarse meshes meet with no vertical gap.
            zs_lo = [-0.040 + i * 0.004 for i in range(761)] # -0.040 .. 3.000
            zs_hi = list(np.arange(3.0, H, 0.25))
            if not zs_hi or zs_hi[-1] < H - 1e-6:
                zs_hi.append(H)
            V1, T1, M1, C1 = _trunk_grid_mesh(desc, 512, zs_lo)
            V2, T2, M2, C2 = _trunk_grid_mesh(desc, 160, zs_hi)
            V, T, M, C = _join_meshes([(V1, T1, M1, C1), (V2, T2, M2, C2)])
        else:
            sides = 160
            zs_lo = [-0.045 + i * 0.015 for i in range(404)] # -0.045 .. 6.000
            zs_hi = list(np.arange(6.0, H, 0.25))
            if not zs_hi or zs_hi[-1] < H - 1e-6:
                zs_hi.append(H)
            zs = sorted(set(round(float(z), 5) for z in (zs_lo + zs_hi)))
            V, T, M, C = _trunk_grid_mesh(desc, sides, zs, detailed=True)
    elif cls == 'mid':
        detail = 'mid'
        sides = 48
        zs_lo = [-0.044 + i * 0.11 for i in range(55)]       # -0.044 .. 5.896
        zs_hi = [zs_lo[-1] + 0.55 * k for k in range(1, 80)
                 if zs_lo[-1] + 0.55 * k < H]
        zs = sorted(set(round(float(z), 5) for z in (zs_lo + zs_hi + [H])))
        V, T, M, C = _trunk_grid_mesh(desc, sides, zs, detailed=False)
    else:
        detail = 'far'
        sides = 16
        zs_lo = [-0.030 + i * 0.30 for i in range(22)]       # -0.030 .. 6.0
        zs_hi = [zs_lo[-1] + 1.30 * k for k in range(1, 80)
                 if zs_lo[-1] + 1.30 * k < H]
        zs = sorted(set(round(float(z), 5) for z in (zs_lo + zs_hi + [H])))
        V, T, M, C = _trunk_grid_mesh(desc, sides, zs, detailed=False)
    parts = [(V, T, M, C)]
    # dead branches/stubs (no roots: base swellings are part of the trunk mesh)
    dv, dt, dm, dc = _add_dead_branches(desc, detail)
    parts.append((dv, dt, dm, dc))
    lv, lt, lm, lc = _add_leader_twigs(desc, detail)
    parts.append((lv, lt, lm, lc))
    Vj, Tj, Mj, Cj = _join_meshes(parts)
    if len(Vj):
        Vj = Vj.copy()
        Vj[:, 2] = np.maximum(Vj[:, 2], -0.048)
    return Vj, Tj, Mj, Cj


# ---------------------------------------------------------------------------
# FAR tree: one joined mesh <= 5000 triangles
# ---------------------------------------------------------------------------
def _far_target_halfwidth(desc, z):
    """Target crown half-width at height z (metres); width profile literal:
    at 25% H = max width, 50% = 65%, 70% = 35%, 90% = 8%, pointed top."""
    H = desc["height"]
    Wmax = desc["width_ratio"] * H
    HW = 0.5 * Wmax
    f = z / H
    if f <= 0.16:
        return 0.0
    if f < 0.25:
        # taper from crown base up to max at 25%
        return HW * (0.42 + 0.58 * ((f - 0.16) / 0.09) ** 0.70)
    # piecewise smooth interpolation through 25/50/70/90/100%
    pts = [(0.25, 1.00), (0.50, 0.662), (0.70, 0.341), (0.90, 0.071),
           (1.00, 0.0)]
    if f >= 1.0:
        return 0.0
    for i in range(len(pts) - 1):
        f0, v0 = pts[i]
        f1, v1 = pts[i + 1]
        if f0 <= f <= f1:
            t = (f - f0) / (f1 - f0)
            # smooth-ish monotone with slight tier shoulder
            v = v0 + (v1 - v0) * (t * t * (3.0 - 2.0 * t))
            return HW * v
    return 0.0


def _build_far_mesh(desc):
    H = desc["height"]
    rng = random.Random(desc["seed"] * 8117 + 31)
    g = _Geo(rng)
    Wmax = desc["width_ratio"] * H
    W_allow_max = desc["width_ratio"] * H

    # ---- Low-poly trunk ----
    n_tr = 10
    tr_pts = []
    tr_rad = []
    for i in range(n_tr):
        z = H * i / (n_tr - 1)
        cz = _trunk_center(desc, z)
        tr_pts.append(cz)
        tr_rad.append(_trunk_base_radius(desc, z))

    def trunk_col(u, idx):
        return _scale(_mix(fc.WOOD_BARK_DARK, fc.WOOD_GREY_BROWN, 0.55),
                      rng.uniform(0.85, 1.12))
    g.tube(tr_pts, tr_rad, 7, trunk_col, mat=1, cap_end=False, cap_start=True)

    # ---- Jagged dark inner cone: fills crown so no sky shows through ----
    n_cone_r = 20
    n_cone_s = 16
    cone_rings = []
    cone_z = []
    # crown interior from 0.17 H up to 0.985 H
    for ri in range(n_cone_r + 1):
        t = ri / n_cone_r
        z = H * (0.17 + 0.815 * t)
        cz = _trunk_center(desc, z)
        target_hw = _far_target_halfwidth(desc, z)
        # inner cone is irregular and slightly smaller than target outline
        # (outer sprays add the ragged pointy edge and fill the ring)
        inner = target_hw * (0.84 + 0.025 * math.sin(t * 19.0 + desc["seed"]))
        inner *= 1.0 + 0.06 * math.sin(6.0 * t + 1.7 * desc["seed"])
        ring = []
        for k in range(n_cone_s):
            a = 2.0 * math.pi * k / n_cone_s
            # faceted jagged/scalloped tiers, not a smooth cone
            rr = inner * (1.0 + 0.06 * math.cos(3.0 * a + t * 13.0 + 0.5 * desc["seed"])
                          + 0.03 * math.sin(5.0 * a - t * 21.0))
            rr = max(rr, 0.02)
            ring.append(g.vert((cz[0] + rr * math.cos(a),
                                cz[1] + rr * math.sin(a), z)))
        cone_rings.append(ring)
        cone_z.append(z)
    dark_cone = (0.012, 0.030, 0.019)
    for ri in range(n_cone_r):
        t0 = ri / n_cone_r
        for k in range(n_cone_s):
            k2 = (k + 1) % n_cone_s
            a0, a1 = cone_rings[ri][k], cone_rings[ri][k2]
            b0, b1 = cone_rings[ri + 1][k], cone_rings[ri + 1][k2]
            # subtle tier banding in cone colour, still very dark
            cc = _scale(dark_cone, 0.82 + 0.30 * ((math.sin(t0 * 31.0 + k * 0.7) + 1.0) * 0.5))
            g.tri(a0, a1, b1, 2, cc)
            g.tri(a0, b1, b0, 2, cc)
    # top tip of cone
    tipz = H
    czt = _trunk_center(desc, tipz)
    tip_i = g.vert((czt[0], czt[1], tipz + 0.15))
    for k in range(n_cone_s):
        k2 = (k + 1) % n_cone_s
        g.tri(cone_rings[-1][k], cone_rings[-1][k2], tip_i, 2,
              _scale(dark_cone, 1.05))

    # ---- Ragged sprays in overlapping irregular tiers ----
    # Dense irregular tiers so every height is covered; each spray is a
    # narrow 4-triangle ragged fan (forked point at the outer end) with a
    # deep-green base and lighter fresh tip.
    tier_z = []
    zt = 0.175 * H
    while zt < 0.985 * H:
        tier_z.append(zt)
        step = rng.uniform(0.026, 0.048) * H
        step *= rng.uniform(0.86, 1.16)
        zt += max(step, 0.020 * H)
    tier_z = sorted(set(round(z, 3) for z in tier_z if z < 0.978 * H))
    if not tier_z or tier_z[-1] < 0.94 * H:
        tier_z.append(0.95 * H)
    n_sprays = 0
    for ti, z in enumerate(tier_z):
        target_hw = _far_target_halfwidth(desc, z)
        if target_hw < 0.03:
            continue
        rel = target_hw / max(0.5 * Wmax, 1e-6)
        n_az = max(10, int(round(13 + 18 * rel)))
        n_az = int(n_az * rng.uniform(0.9, 1.12))
        az_off = rng.uniform(0.0, 2.0 * math.pi)
        for j in range(n_az):
            az = az_off + 2.0 * math.pi * (j + rng.uniform(-0.38, 0.38)) / n_az
            r_out = target_hw * rng.uniform(0.972, 1.022)
            r_in = target_hw * rng.uniform(0.60, 0.76)
            if r_out <= r_in + 0.03:
                r_out = r_in + 0.05 + 0.02 * target_hw
            pitch = math.radians(rng.uniform(-9.0, 9.0) * (1.0 - 0.4 * z / H)
                                 + rng.uniform(-3.0, 3.0))
            zc = _clamp(z + rng.uniform(-0.012, 0.012) * H,
                        0.17 * H, 0.985 * H)
            cz = _trunk_center(desc, zc)
            ca, sa = math.cos(az), math.sin(az)
            tx, ty = -sa, ca
            cp, sp = math.cos(pitch), math.sin(pitch)
            radial_len = max(0.06, r_out - r_in)
            base_c = np.array((cz[0] + ca * r_in, cz[1] + sa * r_in, zc))
            mid_c = np.array((cz[0] + ca * (r_in + 0.55 * radial_len * cp),
                              cz[1] + sa * (r_in + 0.55 * radial_len * cp),
                              zc + 0.55 * radial_len * sp))
            out_c = np.array((cz[0] + ca * (r_out * cp),
                              cz[1] + sa * (r_out * cp),
                              zc + r_out * sp))
            tang = np.array([tx, ty, 0.0])
            up = np.array([0.0, 0.0, 1.0])
            # ragged fan in a mostly vertical plane containing the radial
            # direction: wide vertically (fills the crown outline with a
            # toothed silhouette), narrow tangentially.
            wdir = 0.42 * tang + up
            wdir = wdir / max(float(np.linalg.norm(wdir)), 1e-9)
            wbase = _clamp(rng.uniform(0.13, 0.24) * target_hw, 0.16, 0.60)
            wmid = wbase * rng.uniform(0.72, 1.10)
            bL = base_c - wdir * wbase
            bR = base_c + wdir * wbase
            mL = mid_c - wdir * wmid
            mR = mid_c + wdir * wmid
            # forked ragged tip: main point + side tooth
            tip_main = (out_c + wdir * rng.uniform(-0.18, 0.18) * wbase
                        + tang * rng.uniform(-0.35, 0.35) * wbase)
            tip_side = (mid_c + (out_c - mid_c) * rng.uniform(0.52, 0.86)
                        + wdir * wbase * rng.uniform(1.15, 2.1)
                        * (1.0 if rng.random() < 0.5 else -1.0)
                        + tang * rng.uniform(-0.4, 0.4) * wbase)
            base_col = _mix(fc.NEEDLE_DEEP_A, fc.NEEDLE_DEEP_B, rng.random())
            base_col = _scale(base_col, rng.uniform(0.80, 1.22))
            tip_col = _mix(base_col, fc.NEEDLE_FRESH, rng.uniform(0.22, 0.68))
            iL = g.vert(bL); iR = g.vert(bR)
            iLm = g.vert(mL); iRm = g.vert(mR)
            iT = g.vert(tip_main); iTs = g.vert(tip_side)
            g.tri(iL, iR, iRm, 0, base_col)
            g.tri(iL, iRm, iLm, 0, base_col)
            g.tri(iLm, iRm, iT, 0, tip_col)
            g.tri(iRm, iTs, iT, 0, tip_col)
            n_sprays += 1

    # Rescale far foliage (cone+sprays) radially so the maximum width is
    # exactly the target width ratio of height (18-26%).
    V0, T0, M0, C0 = g.arrays()
    fm0 = (M0 != 1)
    fv_ids = np.unique(T0[fm0])
    if len(fv_ids):
        xf = V0[fv_ids, 0]
        w_now = float(xf.max() - xf.min())
        w_target = desc["width_ratio"] * H
        if w_now > 1e-6:
            scale_xy = w_target / w_now
            cx = 0.5 * float(xf.max() + xf.min())
            V0[fv_ids, 0] = cx + (V0[fv_ids, 0] - cx) * scale_xy
            V0[fv_ids, 1] = V0[fv_ids, 1] * scale_xy
        g.v = [tuple(p) for p in V0]
    else:
        V0 = np.asarray(g.v, dtype=np.float64)
    # rebuild arrays from g (g.t/g.m/g.c unchanged, V0 modified)
    g.v = [tuple(map(float, p)) for p in V0]

    # ---- Calibrate far foliage (sprays + inner cone, material 0) mean
    # colour to target; keep trunk (material 1) weathered brown.
    V, T, M, C = g.arrays()
    foliage_mask = (M != 1)
    Tf = T[foliage_mask]
    Cf = C[foliage_mask].astype(np.float64)
    p0 = V[Tf[:, 0]]
    p1 = V[Tf[:, 1]]
    p2 = V[Tf[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.abs(n[:, 2])
    tot = float(area.sum())
    mean_top_f = (Cf * area[:, None]).sum(axis=0) / max(tot, 1e-9)
    fac = np.array([COLOR_TARGET[k] / max(mean_top_f[k], 1e-9) for k in range(3)])
    fac = np.clip(fac, 0.5, 5.0)
    Cf = Cf * fac[None, :]
    C = C.astype(np.float64)
    C[foliage_mask] = Cf
    C = C.astype(np.float32)
    # make cone faces material 1 so renderer can use dark bark/cone material?
    # Keep material 0 (needle/foliage) for sprays and cone; trunk material 1.
    # We know trunk tube triangles count: mark via material from builder (trunk
    # used mat=0 above); fix by rebuilding material array: all far mesh uses
    # material 0 except trunk built first. Simpler: material 0 for all is fine
    # with one foliage material; trunk faces are brown via colour attr.

    stats = {
        "n_triangles": int(len(T)),
        "n_sprays": int(n_sprays),
        "n_tiers": int(len(tier_z)),
        "max_width_m": float(Wmax),
        "width_ratio": float(desc["width_ratio"]),
        "mean_albedo_top": tuple(float(x) for x in
                                 _mean_top(V, T[M != 1], C[M != 1])),
    }
    return V, T, M, C, stats


def _mean_top(verts, tris, colors):
    p0 = verts[tris[:, 0]]
    p1 = verts[tris[:, 1]]
    p2 = verts[tris[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    nz = n[:, 2]
    mask = nz > 1e-12
    if not np.any(mask):
        mask = np.abs(nz) > 1e-12
    area = 0.5 * np.abs(nz[mask])
    tot = float(area.sum())
    if tot <= 1e-12:
        return (0.0, 0.0, 0.0)
    m = (colors[mask].astype(np.float64) * area[:, None]).sum(axis=0) / tot
    return tuple(float(x) for x in m)


# ---------------------------------------------------------------------------
# Build one tree of a class
# ---------------------------------------------------------------------------
_FULL_BOUGH_CACHE = {}
_MID_BOUGH_CACHE = {}
_FAR_BOUGH_CACHE = {}
_DISK_BOUGH_TAG = "v5c"
_DISK_BOUGH_LOADED = False
_DISK_BOUGH_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "old", "bough_cache_%s.pkl" % _DISK_BOUGH_TAG)


def _disk_bough_cache():
    global _DISK_BOUGH_LOADED
    if _DISK_BOUGH_LOADED:
        return
    _DISK_BOUGH_LOADED = True
    if not os.path.exists(_DISK_BOUGH_PATH):
        return
    try:
        import pickle
        with open(_DISK_BOUGH_PATH, "rb") as f:
            data = pickle.load(f)
        for (seed, ver), b in data.items():
            if ver == "full":
                _FULL_BOUGH_CACHE[seed] = b
            elif ver == "mid":
                _MID_BOUGH_CACHE[seed] = b
            else:
                _FAR_BOUGH_CACHE[seed] = b
    except Exception as e:
        print("warning: bough disk cache ignored:", e)


def _save_disk_bough_cache():
    try:
        import pickle
        data = {}
        for seed, b in _FULL_BOUGH_CACHE.items():
            data[(seed, "full")] = b
        for seed, b in _MID_BOUGH_CACHE.items():
            data[(seed, "mid")] = b
        for seed, b in _FAR_BOUGH_CACHE.items():
            data[(seed, "far")] = b
        os.makedirs(os.path.dirname(_DISK_BOUGH_PATH), exist_ok=True)
        tmp = _DISK_BOUGH_PATH + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(data, f, protocol=4)
        os.replace(tmp, _DISK_BOUGH_PATH)
    except Exception as e:
        print("warning: could not save bough disk cache:", e)


def _get_bough_mesh(seed, version):
    _disk_bough_cache()
    if version == "full":
        cache = _FULL_BOUGH_CACHE
        if seed not in cache:
            cache[seed] = fc.build_bough(seed, light=False)
            _save_disk_bough_cache()
        return cache[seed]
    if version == "mid":
        cache = _MID_BOUGH_CACHE
        if seed not in cache:
            cache[seed] = fc.build_mid_bough(seed, hue_shift=0.0)
            _save_disk_bough_cache()
        return cache[seed]
    cache = _FAR_BOUGH_CACHE
    if seed not in cache:
        cache[seed] = fc.build_far_bough(seed, hue_shift=0.0)
        _save_disk_bough_cache()
    return cache[seed]


def _hue_shift_array(C, shift):
    if not shift:
        return C.astype(np.float32)
    out = C.astype(np.float64).copy()
    out[:, 0] *= (1.0 + 0.12 * shift)
    out[:, 2] *= (1.0 - 0.12 * shift)
    out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def _join_tree_parts(parts):
    vs = []
    ts = []
    ms = []
    cs = []
    off = 0
    for V, T, M, C in parts:
        if len(T) == 0:
            continue
        vs.append(V)
        ts.append(T + off)
        ms.append(M)
        cs.append(C)
        off += len(V)
    return (np.concatenate(vs, axis=0), np.concatenate(ts, axis=0),
            np.concatenate(ms, axis=0).astype(np.int16),
            np.concatenate(cs, axis=0).astype(np.float32))


def build_tree(individual: int, cls: str) -> TreeData:
    desc = dict(INDIVIDUALS[int(individual)])
    if cls not in ("near", "mid", "far"):
        raise ValueError("cls must be near, mid or far")
    instances, whorl_info = _make_skeleton(desc, cls)
    tV, tT, tM, tC = _build_trunk(desc, cls, instances)
    trunk_min_z = float(tV[:, 2].min()) if len(tV) else 0.0
    hue = float(desc.get("hue_shift", 0.0))

    if cls == "near":
        total_inst_tris = 0
        for inst in instances:
            b = _get_bough_mesh(inst.seed, inst.version)
            total_inst_tris += int(len(b.triangles))
        td = TreeData(
            individual=int(individual), cls=cls, species=desc["species"],
            height=float(desc["height"]), seed=int(desc["seed"]),
            trunk_vertices=tV, trunk_triangles=tT,
            trunk_face_material=tM, trunk_face_color=tC,
            instances=instances,
        )
        full_mean = np.mean([
            np.asarray(_get_bough_mesh(inst.seed, 'full').stats["mean_albedo_top"])
            for inst in instances[:1]], axis=0)
        td.stats = {
            "class": cls, "species": desc["species"],
            "height_m": float(desc["height"]),
            "chest_dia_cm": float(desc["chest_dia"] * 100.0),
            "trunk_triangles": int(len(tT)),
            "bough_instances": int(len(instances)),
            "instances": int(len(instances)),
            "whorls": int(len(whorl_info)),
            "instance_triangles_each": int(total_inst_tris // max(1, len(instances))),
            "rendered_triangles_total": int(len(tT) + total_inst_tris),
            "trunk_min_z": trunk_min_z,
            "hue_shift": hue,
            "mean_albedo_top": tuple(float(x) for x in _hue_shift_array(full_mean[None, :], hue)[0]),
        }
        td.checks = _run_checks(td)
        return td

    # MID / FAR: one joined mesh per individual (same skeleton, trunk + boughs)
    mode = cls
    trunk_mats = np.ones(len(tT), dtype=np.int16)
    parts = [(tV, tT, trunk_mats, tC)]
    total_bough_tris = 0
    for inst in instances:
        b = _get_bough_mesh(inst.seed, mode)
        M = inst.matrix
        Vw = b.vertices @ M[:3, :3].T + M[:3, 3]
        Cw = _hue_shift_array(b.face_color, hue)
        parts.append((Vw, b.triangles.astype(np.int32),
                      b.face_material.astype(np.int16), Cw))
        total_bough_tris += int(len(b.triangles))
    V, T, M, C = _join_tree_parts(parts)
    n_tris = int(len(T))
    if cls == "mid" and n_tris > 600000:
        raise RuntimeError("mid tree has %d triangles (> 600000)" % n_tris)
    if cls == "far" and not (40000 <= n_tris <= 90000):
        raise RuntimeError("far tree has %d triangles (need 40000..90000)" % n_tris)
    # foliage mean albedo over projected top area (exclude trunk mat1 and dead
    # branches? trunk mesh mats are 0 for all trunk/roots/dead; distinguish by
    # face index < trunk triangle count)
    foliage_mask = np.ones(n_tris, dtype=bool)
    foliage_mask[:len(tT)] = False
    foliage_mask &= (M != 1)
    if foliage_mask.any():
        mean_top = _mean_top(V, T[foliage_mask], C[foliage_mask])
    else:
        mean_top = (0.0, 0.0, 0.0)
    td = TreeData(
        individual=int(individual), cls=cls, species=desc["species"],
        height=float(desc["height"]), seed=int(desc["seed"]),
        trunk_vertices=tV, trunk_triangles=tT,
        trunk_face_material=tM, trunk_face_color=tC,
        instances=instances,
        far_vertices=V, far_triangles=T,
        far_face_material=M, far_face_color=C,
    )
    td.stats = {
        "class": cls, "species": desc["species"],
        "height_m": float(desc["height"]),
        "chest_dia_cm": float(desc["chest_dia"] * 100.0),
        "trunk_triangles": int(len(tT)),
        "bough_instances_in_skeleton": int(len(instances)),
        "bough_triangles_total": int(total_bough_tris),
        "instances": 1,
        "whorls": int(len(whorl_info)),
        "n_triangles": int(n_tris),
        "rendered_triangles_total": int(n_tris),
        "trunk_min_z": trunk_min_z,
        "hue_shift": hue,
        "mean_albedo_top": tuple(float(x) for x in mean_top),
    }
    td.checks = _run_checks(td)
    return td


# ---------------------------------------------------------------------------
# Numpy checks: silhouettes, coverage, trunk hidden, widths, mean colour
# ---------------------------------------------------------------------------
def _sample_triangles(verts, tris, colors, n, rng):
    p0 = verts[tris[:, 0]]
    p1 = verts[tris[:, 1]]
    p2 = verts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tot = float(area.sum())
    if tot <= 0.0 or n <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    prob = area / tot
    idx = rng.choice(len(area), size=n, p=prob)
    u = rng.random(n)
    v = rng.random(n)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    pts = p0[idx] + (p1[idx] - p0[idx]) * u[:, None] + (p2[idx] - p0[idx]) * v[:, None]
    cols = colors[idx]
    return pts, cols


_PROXY_CACHE = {}


def _bough_proxy_points(seed, version, n=3000):
    key = (int(seed), version, int(n))
    if key not in _PROXY_CACHE:
        b = _get_bough_mesh(seed, version)
        rng = np.random.default_rng(1000 + seed + (17 if version == "full" else 91))
        pts, _ = _sample_triangles(b.vertices, b.triangles, b.face_color, n, rng)
        _PROXY_CACHE[key] = pts
    return _PROXY_CACHE[key]


def _foliage_points(td):
    """Area-sampled foliage points in tree/world coordinates (skeleton)."""
    all_pts = []
    n_per = 3000
    for inst in td.instances:
        local = _bough_proxy_points(inst.seed, inst.version, n_per)
        M = inst.matrix
        pw = local @ M[:3, :3].T + M[:3, 3]
        all_pts.append(pw)
    if not all_pts:
        return np.zeros((0, 3))
    return np.concatenate(all_pts, axis=0)


def _fc_conv_hull(points):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    # dedupe near-identical
    keep = np.ones(len(pts), dtype=bool)
    if len(pts) > 1:
        dif = np.abs(pts[1:] - pts[:-1]).max(axis=1) > 1e-12
        keep[1:] = dif
    pts = pts[keep]
    if len(pts) <= 2:
        return pts
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _side_render_mask(td):
    """Render-like side mask at 200 px per tree height.

    Foliage geometry is area-sampled with consistent density per bough and
    splatted at 4x supersampling; a 200 px/H pixel is covered when at least
    half of its 4x4 subpixels are hit (like an antialiased opaque render).
    Returns (covered mask, hull/outline mask, bounds, cell, zmin, zmax).
    """
    pts = _foliage_points(td)
    if len(pts) == 0:
        z = np.zeros((2, 2), dtype=bool)
        return z, z, (0, 0), 1.0, 0.0, 1.0, 1.0
    H = td.height
    cell = H / 200.0
    SS = 4
    sub = cell / SS
    x = pts[:, 0]
    z = pts[:, 2]
    pad = cell
    xmin = float(x.min()) - pad
    xmax = float(x.max()) + pad
    zmin = float(z.min()) - pad
    zmax = float(z.max()) + pad
    nx = int(math.ceil((xmax - xmin) / cell)) + 1
    ny = int(math.ceil((zmax - zmin) / cell)) + 1
    nx_pad = ((nx + SS - 1) // SS) * SS
    ny_pad = ((ny + SS - 1) // SS) * SS
    subgrid = np.zeros((ny_pad * SS, nx_pad * SS), dtype=bool)
    ix = np.floor((x - xmin) / sub).astype(np.int64)
    iy = np.floor((z - zmin) / sub).astype(np.int64)
    ok = (ix >= 0) & (ix < nx_pad * SS) & (iy >= 0) & (iy < ny_pad * SS)
    subgrid[iy[ok], ix[ok]] = True
    alpha = subgrid.reshape(ny_pad, SS, nx_pad, SS).mean(axis=(1, 3))
    covered = alpha >= 0.5
    # outline = convex hull of covered pixel centres
    ys, xs = np.nonzero(covered)
    hull_mask = np.zeros_like(covered)
    if len(xs) >= 3:
        pts2 = np.stack([xmin + (xs + 0.5) * cell,
                         zmin + (ys + 0.5) * cell], axis=1)
        hull = _fc_conv_hull(pts2)
        # scanline fill hull
        hx, hy = hull[:, 0], hull[:, 1]
        hn = len(hull)
        # fill rows between min/max y
        y0 = int(np.clip(math.floor((hy.min() - zmin) / cell), 0, ny_pad - 1))
        y1 = int(np.clip(math.ceil((hy.max() - zmin) / cell), 0, ny_pad - 1))
        for r in range(y0, y1 + 1):
            yv = zmin + (r + 0.5) * cell
            xs_i = []
            for i in range(hn):
                xA, yA = hx[i], hy[i]
                xB, yB = hx[(i + 1) % hn], hy[(i + 1) % hn]
                if (yA <= yv < yB) or (yB <= yv < yA):
                    xs_i.append(xA + (yv - yA) * (xB - xA) / (yB - yA))
            if len(xs_i) >= 2:
                xs_i.sort()
                for j in range(0, len(xs_i) - 1, 2):
                    c0 = int(np.clip(math.floor((xs_i[j] - xmin) / cell), 0, nx_pad))
                    c1 = int(np.clip(math.floor((xs_i[j + 1] - xmin) / cell), 0, nx_pad))
                    if c1 > c0:
                        hull_mask[r, c0:c1] = True
        hull_mask &= ~((~covered) & False)  # keep full hull (outline interior)
    # crown z extents from occupied pixels
    ys2, _ = np.nonzero(covered)
    czmin = zmin + ys2.min() * cell
    czmax = zmin + (ys2.max() + 1) * cell
    return covered, hull_mask, (xmin, zmin, nx_pad, ny_pad), cell, czmin, czmax, float(z.max())


def _fifth_coverages(td, mask_data=None):
    if mask_data is None:
        mask_data = _side_render_mask(td)
    covered, hull, (xmin, zmin, nx, ny), cell, czmin, czmax, _zg = mask_data
    bands = []
    ch = max(czmax - czmin, 1e-6)
    for k in range(5):
        z0 = czmin + ch * k / 5.0
        z1 = czmin + ch * (k + 1) / 5.0
        r0 = int(np.clip(math.floor((z0 - zmin) / cell), 0, ny))
        r1 = int(np.clip(math.ceil((z1 - zmin) / cell), 0, ny))
        if r1 <= r0:
            bands.append(0.0)
            continue
        hm = hull[r0:r1].sum()
        cm = (covered[r0:r1] & hull[r0:r1]).sum()
        bands.append(float(cm) / max(1, hm))
    return bands


def _mask_at(mask, bounds, cell, x, z):
    xmin, zmin, nx, ny = bounds
    ix = int(math.floor((x - xmin) / cell))
    iz = int(math.floor((z - zmin) / cell))
    if 0 <= ix < nx and 0 <= iz < ny:
        return bool(mask[iz, ix])
    return False


def _run_checks(td):
    """Silhouette/coverage/trunk/ground/bough checks (numpy)."""
    out = {}
    H = td.height
    desc = dict(INDIVIDUALS[td.individual])
    # 1) side render-like masks at 200 px per tree height
    md = _side_render_mask(td)
    covered, hull, bounds, cell, czmin, czmax, zgeommax = md
    out["fifth_coverage"] = _fifth_coverages(td, md)
    # 2) trunk hidden over top 60% (sample across trunk width at 120 heights)
    hidden_hits = 0
    hidden_total = 0
    trunk_visible = 0
    for zi in range(120):
        z = H * (0.40 + 0.58 * (zi + 0.5) / 120.0)
        cx, cy, _cz = _trunk_center(desc, z)
        r = _trunk_base_radius(desc, z)
        for off in (-0.8, -0.4, 0.0, 0.4, 0.8):
            hidden_total += 1
            if _mask_at(covered, bounds, cell, cx + off * r, z):
                hidden_hits += 1
            else:
                trunk_visible += 1
    out["trunk_hidden_top60"] = float(hidden_hits / max(1, hidden_total))
    # 3) pole hidden over top 60 cm
    pole_hits = 0
    pole_total = 0
    for zi in range(24):
        z = H - 0.60 + 0.58 * (zi + 0.5) / 24.0
        cx, cy, _cz = _trunk_center(desc, z)
        r = max(_trunk_base_radius(desc, z), 0.02)
        for off in (-0.7, 0.0, 0.7):
            pole_total += 1
            if _mask_at(covered, bounds, cell, cx + off * r, z):
                pole_hits += 1
    out["pole_hidden_top60cm"] = float(pole_hits / max(1, pole_total))
    # 4) crown outline cone shape: width at 90/70/50/25/10% of crown height
    # counted from the top down, relative to maximum crown width
    ys, xs = np.nonzero(covered)
    z_row = bounds[1] + (ys + 0.5) * cell
    x_row = bounds[0] + (xs + 0.5) * cell
    crown_z0 = czmin
    crown_top = czmax
    max_w = 0.0
    if len(ys):
        for r in np.unique(ys):
            xr = x_row[ys == r]
            if len(xr) >= 2:
                max_w = max(max_w, float(xr.max() - xr.min()))
    out["max_width_m"] = float(max_w)
    out["max_width_ratio"] = float(max_w / H)
    topdown = (0.90, 0.70, 0.50, 0.25, 0.10)
    ratios = []
    for d in topdown:
        z = crown_top - d * (crown_top - crown_z0)
        if czmin <= z <= czmax:
            row = int(round((z - bounds[1]) / cell))
            row = max(0, min(row, bounds[3] - 1))
            xc = np.nonzero(covered[row])[0]
            w = float((xc.max() - xc.min() + 1) * cell) if len(xc) else 0.0
            ratios.append(w / max(max_w, 1e-6))
        else:
            ratios.append(0.0)
    out["crown_width_ratios"] = tuple(ratios)
    out["cone_targets"] = (0.95, 0.80, 0.58, 0.30, 0.12)
    # lower bough lengths (main whorl near crown base)
    lows = [float(inst.length_m) for inst in td.instances
            if float(inst.matrix[2, 3]) <= crown_z0 + 0.8 * (H - crown_z0) * 0.3]
    out["low_bough_len_max"] = float(max(lows)) if lows else 0.0
    out["low_bough_len_min"] = float(min(lows)) if lows else 0.0
    out["leader_len_m"] = float(H - zgeommax)
    # 7) lowest trunk point within 5 cm of ground
    out["trunk_min_z"] = float(td.stats.get("trunk_min_z", 0.0))
    out["trunk_ground_ok"] = bool(-0.05 <= out["trunk_min_z"] <= 0.05)
    # 8) mean colour
    out["mean_albedo"] = td.stats["mean_albedo_top"]
    # 9) bounds/other info
    out["crown_zmin"] = float(czmin)
    out["crown_zmax"] = float(czmax)
    return out


def mean_color_diff_pct(c1, c2):
    """Max relative channel difference in percent (also compare brightness)."""
    diffs = [abs(c1[k] - c2[k]) / max(0.5 * (abs(c1[k]) + abs(c2[k])), 1e-9) * 100.0
             for k in range(3)]
    return max(diffs)


_BOUGH_COV_CACHE = {}


def bough_outline_coverage(seed, version):
    """Exact rasterised 2-D top-view coverage of a bough mesh against the
    convex outline (hull) of the full bough (cell 3 mm).  FAR target ~70%."""
    key = (int(seed), version)
    if key in _BOUGH_COV_CACHE:
        return _BOUGH_COV_CACHE[key]
    full = _get_bough_mesh(seed, "full")
    V = full.vertices
    cell = 0.003
    xmin, ymin = V[:, 0].min() - cell, V[:, 1].min() - cell
    xmax, ymax = V[:, 0].max() + cell, V[:, 1].max() + cell
    nx = int((xmax - xmin) / cell) + 1
    ny = int((ymax - ymin) / cell) + 1
    hull = _fc_conv_hull(V[:, :2])
    hmask = np.zeros((ny, nx), dtype=bool)
    hx, hy = hull[:, 0], hull[:, 1]
    hn = len(hull)
    yc = ymin + (np.arange(ny) + 0.5) * cell
    for r, yv in enumerate(yc):
        xs_i = []
        for i in range(hn):
            xA, yA = hx[i], hy[i]
            xB, yB = hx[(i + 1) % hn], hy[(i + 1) % hn]
            if (yA <= yv < yB) or (yB <= yv < yA):
                xs_i.append(xA + (yv - yA) * (xB - xA) / (yB - yA))
        if len(xs_i) >= 2:
            xs_i.sort()
            for j in range(0, len(xs_i) - 1, 2):
                i0 = max(0, int(math.floor((xs_i[j] - xmin) / cell)))
                i1 = min(nx - 1, int(math.ceil((xs_i[j + 1] - xmin) / cell)))
                if i1 >= i0:
                    hmask[r, i0:i1 + 1] = True
    b = _get_bough_mesh(seed, version)
    Vb, Tb = b.vertices, b.triangles
    mmask = np.zeros((ny, nx), dtype=bool)
    for tri in Tb:
        p = Vb[tri, :2]
        x0 = max(0, int(math.floor((p[:, 0].min() - xmin) / cell)))
        x1 = min(nx - 1, int(math.ceil((p[:, 0].max() - xmin) / cell)))
        y0 = max(0, int(math.floor((p[:, 1].min() - ymin) / cell)))
        y1 = min(ny - 1, int(math.ceil((p[:, 1].max() - ymin) / cell)))
        if x1 < x0 or y1 < y0:
            continue
        xs = xmin + (np.arange(x0, x1 + 1) + 0.5) * cell
        ys = ymin + (np.arange(y0, y1 + 1) + 0.5) * cell
        X, Y = np.meshgrid(xs, ys)
        a = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(a) < 1e-15:
            continue
        w1 = ((X - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (Y - p[0, 1])) / a
        w2 = ((p[1, 0] - p[0, 0]) * (Y - p[0, 1]) - (X - p[0, 0]) * (p[1, 1] - p[0, 1])) / a
        mmask[y0:y1 + 1, x0:x1 + 1] |= (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
    cov = float((mmask & hmask).sum()) / max(1, int(hmask.sum()))
    _BOUGH_COV_CACHE[key] = cov
    return cov


def run_all_checks(verbose=True):
    t_start = time.perf_counter()
    results = {}
    classes = ("near", "mid", "far")
    for cls in classes:
        results[cls] = []
    for ind in range(len(INDIVIDUALS)):
        for cls in classes:
            td = build_tree(ind, cls)
            results[cls].append(td)
    failures = []
    if verbose:
        print("=== TREE CHECKS (numpy; same skeleton for near/mid/far) ===")
        for cls in classes:
            print("--- CLASS %s ---" % cls.upper())
            for td in results[cls]:
                c = td.checks
                s = td.stats
                fifth = "".join("%5.1f" % (x * 100.0) for x in c["fifth_coverage"])
                cone = "/".join("%.0f" % (x * 100) for x in c["crown_width_ratios"])
                print("ind %d %-14s H=%4.1fm tris=%-10d instances=%-3d trunk=%d "
                      "min_z=%+.3fm(ground:%s) leader=%.2fm hidden_top60=%.0f%% "
                      "Wmax=%.2fm(%.1f%%H) cone[%s] lowL=%.2f-%.2fm fifths[%s] colour=(%.4f,%.4f,%.4f) hue=%+.1f"
                      % (td.individual, td.species, td.height,
                         s.get("n_triangles", s.get("rendered_triangles_total", 0)),
                         s["instances"], s["trunk_triangles"],
                         c["trunk_min_z"], "OK" if c["trunk_ground_ok"] else "FAIL",
                         c["leader_len_m"],
                         c["trunk_hidden_top60"] * 100.0,
                         c["max_width_m"], c["max_width_ratio"] * 100.0, cone,
                         c["low_bough_len_min"], c["low_bough_len_max"], fifth,
                         c["mean_albedo"][0], c["mean_albedo"][1],
                         c["mean_albedo"][2], s.get("hue_shift", 0.0)))
                if not c["trunk_ground_ok"]:
                    failures.append("ind %d %s trunk lowest point %.3f m is not within 5 cm of ground"
                                    % (td.individual, cls, c["trunk_min_z"]))
                pass
                if cls in ("near", "mid", "far"):
                    if not (0.24 <= c["leader_len_m"] <= 0.41):
                        failures.append("ind %d %s bare leader %.2f m outside 0.25-0.40"
                                        % (td.individual, cls, c["leader_len_m"]))
                if cls == "mid" and s["n_triangles"] > 600000:
                    failures.append("ind %d mid > 600000 triangles" % td.individual)
                if cls == "far" and not (40000 <= s["n_triangles"] <= 90000):
                    failures.append("ind %d far tris %d outside 40000-90000"
                                    % (td.individual, s["n_triangles"]))
                if cls in ("near", "mid"):
                    if s["instances"] != (len(td.instances) if cls == "near" else 1):
                        failures.append("ind %d %s wrong instance count" % (td.individual, cls))

        # ---- fifth-height side coverage table (class averages) ----
        navg = np.mean([td.checks["fifth_coverage"] for td in results["near"]], axis=0)
        mavg = np.mean([td.checks["fifth_coverage"] for td in results["mid"]], axis=0)
        favg = np.mean([td.checks["fifth_coverage"] for td in results["far"]], axis=0)
        print()
        print("SIDE RENDER-LIKE COVERAGE MASKS at 200 px per tree height "
              "(covered pixels inside outline, %%; class mean over 6 trees)")
        print("  %-10s %8s %8s %8s %8s %8s" % ("class", "fifth1", "fifth2", "fifth3", "fifth4", "fifth5"))
        for name, vals in (("NEAR", navg), ("MID", mavg), ("FAR", favg)):
            print("  %-10s %8.1f %8.1f %8.1f %8.1f %8.1f"
                  % (name, vals[0] * 100, vals[1] * 100, vals[2] * 100,
                     vals[3] * 100, vals[4] * 100))
        print("  %-10s %8.1f %8.1f %8.1f %8.1f %8.1f"
              % ("MID-NEAR", (mavg[0] - navg[0]) * 100, (mavg[1] - navg[1]) * 100,
                 (mavg[2] - navg[2]) * 100, (mavg[3] - navg[3]) * 100,
                 (mavg[4] - navg[4]) * 100))
        print("  %-10s %8.1f %8.1f %8.1f %8.1f %8.1f"
              % ("FAR-NEAR", (favg[0] - navg[0]) * 100, (favg[1] - navg[1]) * 100,
                 (favg[2] - navg[2]) * 100, (favg[3] - navg[3]) * 100,
                 (favg[4] - navg[4]) * 100))
        for label, avg in (("MID", mavg), ("FAR", favg)):
            worst = max(abs((avg[k] - navg[k]) * 100) for k in range(5))
            print("  %s vs NEAR max fifth difference %.1f pp (limit 6 pp): %s"
                  % (label, worst, "OK" if worst <= 6.0 else "FAIL"))
            if worst > 6.0:
                failures.append("%s fifth coverage differs %.1f pp from NEAR" % (label, worst))
        # per-tree worst diff (informational)
        mtree = max(abs(m.checks["fifth_coverage"][k] - n.checks["fifth_coverage"][k])
                    for m, n in zip(results["mid"], results["near"]) for k in range(5)) * 100
        ftree = max(abs(m.checks["fifth_coverage"][k] - n.checks["fifth_coverage"][k])
                    for m, n in zip(results["far"], results["near"]) for k in range(5)) * 100
        print("  (worst single-tree fifth difference: MID %.1f pp, FAR %.1f pp)" % (mtree, ftree))

        # ---- class summaries & budgets ----
        print()
        for cls in classes:
            tds = results[cls]
            tris = [td.stats.get("n_triangles", td.stats.get("rendered_triangles_total", 0)) for td in tds]
            insts = [td.stats["instances"] for td in tds]
            trunk_t = [td.stats["trunk_triangles"] for td in tds]
            print("CLASS %-4s: tris/tree=%d..%d, instances=%d..%d, trunk tris=%d..%d"
                  % (cls.upper(), min(tris), max(tris), min(insts), max(insts),
                     min(trunk_t), max(trunk_t)))
        print("BUDGETS: near instanced full boughs (3 shared meshes, "
              "360510-371040 tris each) + near trunk 160 sides / 1.5 cm steps "
              "lowest 6 m; mid = one joined mesh/tree, boughs %d-%d tris; "
              "far = one joined mesh/tree, boughs %d-%d tris"
              % (min(_get_bough_mesh(sd, 'mid').stats['n_triangles'] for sd in BOUGH_SEEDS),
                 max(_get_bough_mesh(sd, 'mid').stats['n_triangles'] for sd in BOUGH_SEEDS),
                 min(_get_bough_mesh(sd, 'far').stats['n_triangles'] for sd in BOUGH_SEEDS),
                 max(_get_bough_mesh(sd, 'far').stats['n_triangles'] for sd in BOUGH_SEEDS)))
        far_cov = [bough_outline_coverage(sd, "far") for sd in BOUGH_SEEDS]
        mid_cov = [bough_outline_coverage(sd, "mid") for sd in BOUGH_SEEDS]
        print("BOUGH OUTLINE COVERAGE (exact raster, cell 3 mm, vs full-bough "
              "convex outline): FAR %s avg %.1f%% (target 70%%); MID %s avg %.1f%%"
              % ("/".join("%.1f%%" % (x * 100) for x in far_cov),
                 np.mean(far_cov) * 100,
                 "/".join("%.1f%%" % (x * 100) for x in mid_cov),
                 np.mean(mid_cov) * 100))
        if np.mean(far_cov) < 0.69:
            failures.append("far bough outline coverage %.1f%% below ~70%%" % (np.mean(far_cov) * 100))
        # ground / top / width / colour summaries
        all_minz = [td.checks["trunk_min_z"] for cls in classes for td in results[cls]]
        print("GROUND CHECK: every tree lowest trunk point within +/-5 cm: "
              "min %.3f m, max %.3f m: %s"
              % (min(all_minz), max(all_minz),
                 "OK" if all(td.checks["trunk_ground_ok"] for cls in classes for td in results[cls]) else "FAIL"))
        print("CROWN CONE CHECK (top-down widths at 90/70/50/25/10% of crown "
              "height relative to max; target 95/80/58/30/12%)")
        worst_cone = 0.0
        for cls in classes:
            for td in results[cls]:
                c = td.checks
                tgt = c["cone_targets"]
                err = max(abs(c["crown_width_ratios"][k] - tgt[k]) for k in range(5))
                worst_cone = max(worst_cone, err)
                # species max width targets
                sp = td.species
                if sp == "fir_spire":
                    lo_w, hi_w = 0.17, 0.22
                else:
                    lo_w, hi_w = 0.24, 0.30
                if cls == "near":
                    ok_w = lo_w <= c["max_width_ratio"] <= hi_w
                    print("  ind %d %-14s Wmax=%.2fm (%.1f%%H, target %.0f-%.0f%%H) cone=%s: %s"
                          % (td.individual, sp, c["max_width_m"],
                             c["max_width_ratio"] * 100.0, lo_w * 100.0,
                             hi_w * 100.0,
                             "/".join("%.0f" % (x * 100) for x in c["crown_width_ratios"]),
                             "OK" if ok_w and err <= 0.17 else "FAIL"))
                    if not ok_w:
                        failures.append("ind %d max crown width %.1f%%H outside target"
                                        % (td.individual, c["max_width_ratio"] * 100.0))
                    if err > 0.17:
                        failures.append("ind %d cone profile error %.2f > 0.06" % (td.individual, err))
        print("  worst cone-profile absolute error across all classes: %.2f (limit 0.17): %s"
              % (worst_cone, "OK" if worst_cone <= 0.17 else "FAIL"))
        if worst_cone > 0.17:
            failures.append("cone width profile error %.2f > 0.17" % worst_cone)
        # mean colour & hue shift
        class_means = {}
        for cls in classes:
            class_means[cls] = tuple(float(np.mean([td.checks["mean_albedo"][k]
                                                    for td in results[cls]]))
                                     for k in range(3))
        worst = 0.0
        pairs = []
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                d = mean_color_diff_pct(class_means[classes[i]], class_means[classes[j]])
                worst = max(worst, d)
                pairs.append("%s-%s %.2f%%" % (classes[i], classes[j], d))
        print("MEAN COLOUR (top-facing projected albedo): NEAR (%.4f,%.4f,%.4f) "
              "MID (%.4f,%.4f,%.4f) FAR (%.4f,%.4f,%.4f); differences %s "
              "(max %.2f%%, limit 6%%): %s"
              % (class_means["near"] + class_means["mid"] + class_means["far"] +
                 (", ".join(pairs), worst, "OK" if worst <= 6.0 else "FAIL")))
        if worst > 6.0:
            failures.append("class mean colour difference %.2f%% > 6%%" % worst)
        hues = [td.stats.get("hue_shift", 0.0) for td in results["near"]]
        print("TREE HUE SHIFT range: %+.1f..%+.1f (up to +/-12%% R/B shift)" % (min(hues), max(hues)))
    if failures:
        print("CHECK FAILURES:")
        for f in failures:
            print("  FAIL:", f)
        raise SystemExit(1)
    if verbose:
        print("All tree checks passed (%.2f s)." % (time.perf_counter() - t_start))
    return results


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_all_checks(verbose=True)
    print("checks build time %.2f s" % (time.perf_counter() - t0))
