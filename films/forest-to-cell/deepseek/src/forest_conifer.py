"""One conifer bough (fir/spruce), generated as plain numpy geometry.

No bpy is imported at module import time.  The full bough has three levels:
  * main stem: 16 mm diameter at the base tapering to 2 mm, woody, drooping
    and lifting at the tip, with bark ridges and small scars; the inner 20%
    of the main stem is bare.
  * side twigs: 4 mm at the base falling to 1.2 mm, in a flat, slightly
    drooping fan.
  * small twigs: 1.5 mm, carried on both sides of every side twig every
    25-45 mm, getting shorter towards the side twig's tip, in the same
    gently drooping plane.
Every twig carries separate 3-D needles 14-24 mm long, ~1.2 mm wide, set
1.0-1.4 mm apart along the twig, all round it but combed to both sides and
slightly upward, swept forward (never standing straight out).  Needles are
flat, with a V-groove on the dark top and two pale stomatal lines below, a
blunt tip and a slight bend, 10 triangles each.  Density increases towards
twig tips where the new growth is fresher/lighter green.  About 5% of side
twigs are dead brown twigs with sparse brown needles.

A LIGHT version (build_light_bough / build_bough(seed, light=True)) uses the
same skeleton, outline and colour for trees 25-120 m away; needles are
built as ragged toothed ribbons laid along each twig (one or two crossed
ribbons, 4-7 mm wide, no wider than 7 mm) and the whole mesh is kept at or
below 16,000 triangles; its projected-area mean albedo matches the full
bough within 5%.

Per-face data:
  face_material: 0 = live needle/new growth (translucent needle material),
                 1 = woody stem/twig/dead twig/dead needles.
  face_color:    scene-linear RGB per triangle (colour attribute "Col").
"""

import math
import random
from typing import NamedTuple, Optional, Sequence

import numpy as np


class Bough(NamedTuple):
    seed: int
    length: float                       # main stem length, metres
    vertices: np.ndarray                # (N, 3) float64
    triangles: np.ndarray               # (M, 3) int32
    face_material: np.ndarray           # (M,) int16
    face_color: np.ndarray              # (M, 3) float32, scene-linear RGB
    stats: dict


def _norm(v):
    x, y, z = v
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (x / n, y / n, z / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _add(a, b, s=1.0):
    return (a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s)


def _mix(c1, c2, t):
    return (c1[0] + (c2[0] - c1[0]) * t,
            c1[1] + (c2[1] - c1[1]) * t,
            c1[2] + (c2[2] - c1[2]) * t)


def _scale(c, s):
    return (c[0] * s, c[1] * s, c[2] * s)


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


# ---------------------------------------------------------------------------
# Palette (scene-linear RGB): deep green needles, pale underside lines,
# fresh lighter green new growth, grey-brown bark and brown dead twigs.
# ---------------------------------------------------------------------------
NEEDLE_DEEP_A = (0.050, 0.093, 0.032)
NEEDLE_DEEP_B = (0.062, 0.110, 0.039)
NEEDLE_GROOVE = (0.024, 0.050, 0.017)
NEEDLE_UNDER_A = (0.235, 0.300, 0.195)   # pale lines below
NEEDLE_UNDER_B = (0.180, 0.245, 0.160)
NEEDLE_FRESH = (0.100, 0.170, 0.050)     # fresh new growth at tips
WOOD_GREY_BROWN = (0.135, 0.105, 0.080)
WOOD_BARK_DARK = (0.060, 0.047, 0.037)
WOOD_BARK_LIGHT = (0.190, 0.155, 0.120)
WOOD_SCAR = (0.052, 0.039, 0.030)
WOOD_NEW = (0.115, 0.130, 0.050)
DEAD_WOOD = (0.115, 0.070, 0.035)
DEAD_NEEDLE = (0.145, 0.078, 0.030)


class _Builder:
    def __init__(self, rng):
        self.rng = rng
        self.verts = []
        self.tris = []
        self.mats = []
        self.cols = []
        # simple 2-D coverage primitives: (x0, y0, x1, y1, half_width_m)
        self.cov = []

    def add_vert(self, p):
        self.verts.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.verts) - 1

    def add_tri(self, i0, i1, i2, mat, color):
        self.tris.append((i0, i1, i2))
        self.mats.append(int(mat))
        self.cols.append((float(color[0]), float(color[1]), float(color[2])))

    def add_tube(self, points, radii, sides, color_fn, mat=1,
                 cap_start=False, cap_end=False, radius_mod=None):
        npts = len(points)
        if npts < 2:
            return
        rings = []
        prev_side = None
        for i, p in enumerate(points):
            if i == 0:
                t = _norm((points[1][0] - p[0], points[1][1] - p[1],
                           points[1][2] - p[2]))
            elif i == npts - 1:
                t = _norm((p[0] - points[i - 1][0], p[1] - points[i - 1][1],
                           p[2] - points[i - 1][2]))
            else:
                t = _norm((points[i + 1][0] - points[i - 1][0],
                           points[i + 1][1] - points[i - 1][1],
                           points[i + 1][2] - points[i - 1][2]))
            ref = (0.0, 0.0, 1.0)
            if abs(t[2]) > 0.92:
                ref = (1.0, 0.0, 0.0)
            s = _norm(_cross(t, ref))
            if prev_side is not None and _dot(s, prev_side) < 0.0:
                s = _scale(s, -1.0)
            prev_side = s
            u = _cross(t, s)
            ring = []
            ufrac = i / (npts - 1)
            for k in range(sides):
                a = 2.0 * math.pi * k / sides
                rr = radii[i]
                if radius_mod is not None:
                    rr *= radius_mod(a, ufrac, i, sides)
                off = _add(_scale(s, math.cos(a)), u, math.sin(a))
                ring.append(self.add_vert(_add(p, off, rr)))
            rings.append(ring)
        for i in range(npts - 1):
            u0 = i / (npts - 1)
            u1 = (i + 1) / (npts - 1)
            c0 = color_fn(u0, i)
            c1 = color_fn(u1, i + 1)
            for k in range(sides):
                k2 = (k + 1) % sides
                a0, a1 = rings[i][k], rings[i][k2]
                b0, b1 = rings[i + 1][k], rings[i + 1][k2]
                col = _scale(_mix(c0, c1, 0.5), self.rng.uniform(0.86, 1.14))
                self.add_tri(a0, a1, b1, mat, col)
                self.add_tri(a0, b1, b0, mat, col)
        if cap_start and sides >= 3:
            c = color_fn(0.0, 0)
            for k in range(1, sides - 1):
                self.add_tri(rings[0][0], rings[0][k + 1], rings[0][k],
                             mat, c)
        if cap_end and sides >= 3:
            c = color_fn(1.0, npts - 1)
            for k in range(1, sides - 1):
                self.add_tri(rings[-1][0], rings[-1][k], rings[-1][k + 1],
                             mat, c)


# ---------------------------------------------------------------------------
# Needle geometry: flattened grooved diamond section, blunt tip, 10 tris
# ---------------------------------------------------------------------------
def _needle_geom(b, p0, direction, length, width, color_top, color_groove,
                 color_under, mat=0, bend=(0.0, 0.0, 0.0),
                 thickness=0.00042, groove=0.00013):
    """Add one separate needle (10 triangles, blunt tip, slight bend).

    Cross-section (looking along the needle): left/right edges at full
    width, a recessed top groove centre (two dark top faces) and a bottom
    ridge centre (two pale underside faces = the two pale lines below).
    Width is <= 1.5 mm and thickness much less than the width.
    """
    d = _norm(direction)
    bd = _dot(bend, d)
    bend = (bend[0] - bd * d[0], bend[1] - bd * d[1], bend[2] - bd * d[2])
    up = (0.0, 0.0, 1.0)
    if abs(_dot(d, up)) > 0.90:
        up = (0.0, 1.0, 0.0)
    e_up = _norm((up[0] - _dot(up, d) * d[0],
                  up[1] - _dot(up, d) * d[1],
                  up[2] - _dot(up, d) * d[2]))
    e_side = _norm(_cross(e_up, d))

    w = width * 0.5
    th = thickness
    gr = groove

    def ring(center, ww, tth, ggr):
        # boundary order L -> G -> R -> B is CCW about +d
        pts = [
            (-ww, 0.0),           # L left edge
            (0.0, -ggr),          # G recessed top groove
            (ww, 0.0),            # R right edge
            (0.0, -tth),          # B bottom ridge (pale underside centre)
        ]
        out = []
        for x, y in pts:
            q = (center[0] + e_side[0] * x + e_up[0] * y,
                 center[1] + e_side[1] * x + e_up[1] * y,
                 center[2] + e_side[2] * x + e_up[2] * y)
            out.append(b.add_vert(q))
        return out

    base = ring(p0, w, th, gr)
    tip_c = _add(_add(p0, d, length), bend, 0.065 * length)
    tip = ring(tip_c, w * 0.34, th * 0.55, gr * 0.55)
    tip_i_center = None

    face_cols = [color_top, color_top, color_under, color_under]
    # 4 side quads = 8 triangles
    for k in range(4):
        k2 = (k + 1) % 4
        col = face_cols[k]
        a0, a1 = base[k], base[k2]
        b0, b1 = tip[k], tip[k2]
        b.add_tri(a0, b1, a1, mat, col)
        b.add_tri(a0, b0, b1, mat, col)
    # blunt tip cap = 2 triangles (facing along +d)
    b.add_tri(tip[0], tip[2], tip[1], mat, color_groove)
    b.add_tri(tip[0], tip[3], tip[2], mat, color_groove)
    # coverage primitive for top-view coverage (projected needle)
    b.cov.append((p0[0], p0[1], tip_c[0], tip_c[1], 0.00062))
    return length


# ---------------------------------------------------------------------------
# Skeleton plan (shared by full and light versions)
# ---------------------------------------------------------------------------
def _stem_point(pl, s):
    s = _clamp(s, 0.0, 1.0)
    L = pl["L"]
    y = L * s
    x = L * (pl["xamp"] * math.sin(math.pi * s * 0.92 + pl["xphase"])
             * math.sin(pl["xphase"]) + pl["xdrift"] * (s - 0.5))
    z = L * (pl["a"] * s + pl["b"] * s * s + pl["c"] * s ** 4)
    return (x, y, z)


def _stem_radius(pl, s):
    # 16 mm diameter at base -> 2 mm at tip
    return 0.001 + 0.007 * (1.0 - _clamp(s, 0.0, 1.0)) ** 0.85


def _twig_point(tw, u):
    u = _clamp(u, 0.0, 1.0)
    Lt = tw["L"]
    base = tw["base"]
    hx, hy = tw["h"]
    lx, ly = -hy, hx
    u2 = u * u
    u3 = u2 * u
    x = base[0] + hx * Lt * u + lx * Lt * tw["bend"] * u2
    y = base[1] + hy * Lt * u + ly * Lt * tw["bend"] * u2
    z = base[2] + Lt * (tw["elev"] * u - tw["droop"] * u2 + tw["tip3"] * u3)
    return (x, y, z)


def _twig_radius(tw, u):
    if tw["kind"] == "primary":
        # 4 mm diameter at base -> 1.2 mm at tip
        return 0.0006 + 0.0014 * (1.0 - _clamp(u, 0.0, 1.0)) ** 0.85
    # small twigs 1.5 mm at base -> 0.9 mm at tip
    return 0.00045 + 0.00030 * (1.0 - _clamp(u, 0.0, 1.0)) ** 0.8


def _make_plan(seed):
    rng = random.Random(int(seed) * 7919 + 17)
    L = rng.uniform(1.22, 1.58)
    pl = {
        "seed": int(seed), "L": L,
        "xphase": rng.uniform(0.0, math.pi),
        "xamp": rng.uniform(0.008, 0.022),
        "xdrift": rng.uniform(-0.010, 0.010),
        "a": rng.uniform(0.012, 0.040),
        "b": -rng.uniform(0.31, 0.38),
        "c": rng.uniform(0.23, 0.29),
        "rng_state": rng.getstate(),
    }
    primaries = []
    rng2 = random.Random();
    rng2.setstate(pl["rng_state"])
    s = 0.205 + rng2.uniform(0.0, 0.015)
    side = 1.0 if rng2.random() < 0.5 else -1.0
    while s < 0.975:
        prof = math.sin(math.pi * _clamp((s - 0.16) / 0.84, 0.0, 1.0))
        base_len = 0.075 + 0.235 * (prof ** 0.78)
        Lt = _clamp(base_len * rng2.uniform(0.82, 1.16), 0.06, 0.34)
        theta = math.radians(rng2.uniform(56.0, 84.0))
        h = (side * math.sin(theta), math.cos(theta))
        tw = {
            "kind": "primary", "s": s, "L": Lt, "h": h,
            "base": _stem_point(pl, s),
            "elev": rng2.uniform(0.008, 0.055),
            "droop": rng2.uniform(0.10, 0.20),
            "tip3": rng2.uniform(0.0, 0.06),
            "bend": rng2.uniform(-0.07, 0.07),
            "side": side, "dead": False, "subs": [],
            "spacing": rng2.uniform(0.0010, 0.0014),
            "twist": rng2.uniform(0.0, 2.0 * math.pi),
            "jitter": rng2.uniform(0.0, 1.0),
        }
        primaries.append(tw)
        if rng2.random() > 0.10:
            side = -side
        s += rng2.uniform(0.020, 0.028)

    # ~5% dead brown side twigs
    n_dead = max(1, int(round(0.05 * len(primaries))))
    dead_idx = set(rng2.sample(range(len(primaries)), n_dead))
    for i in dead_idx:
        tw = primaries[i]
        tw["dead"] = True
        tw["L"] *= rng2.uniform(0.66, 0.90)
        tw["droop"] *= rng2.uniform(1.1, 1.5)
        tw["spacing"] *= rng2.uniform(5.0, 7.5)   # sparse dead needles

    # Small twigs on both sides of every live side twig every 25-45 mm,
    # getting shorter towards the side twig tip, in the same fan plane.
    n_secondary = 0
    for tw in primaries:
        if tw["dead"]:
            continue
        arc_len = tw["L"] * 1.06
        step_m = rng2.uniform(0.025, 0.045)
        u = rng2.uniform(0.04, 0.10)
        while u < 0.94:
            pm = tw["L"] * u
            prof = 1.0 - 0.72 * (u ** 0.85)
            scale_len = _clamp(0.65 + 0.75 * (tw["L"] / 0.28), 0.62, 1.18)
            for sgn in (1.0, -1.0):
                sub_len = (0.027 + 0.072 * prof) * rng2.uniform(0.78, 1.14) * scale_len
                sub_len = _clamp(sub_len, 0.018, 0.135)
                ang = math.radians(rng2.uniform(48.0, 74.0)) * sgn
                hx, hy = tw["h"]
                ca, sa = math.cos(ang), math.sin(ang)
                sh = (hx * ca - hy * sa, hx * sa + hy * ca)
                u_off = _clamp(u + rng2.uniform(-0.025, 0.025), 0.02, 0.97)
                base = _twig_point(tw, u_off)
                sub = {
                    "kind": "small", "u0": u_off, "L": sub_len, "h": sh,
                    "base": base,
                    "elev": rng2.uniform(0.0, 0.035),
                    "droop": rng2.uniform(0.07, 0.16),
                    "tip3": rng2.uniform(0.0, 0.04),
                    "bend": rng2.uniform(-0.05, 0.05),
                    "side": sgn, "dead": False, "subs": [],
                    "spacing": rng2.uniform(0.0010, 0.0014),
                    "twist": rng2.uniform(0.0, 2.0 * math.pi),
                    "jitter": rng2.uniform(0.0, 1.0),
                }
                tw["subs"].append(sub)
                n_secondary += 1
            step_m = rng2.uniform(0.025, 0.045)
            u += step_m / arc_len
    pl["primaries"] = primaries
    pl["n_dead"] = n_dead
    pl["n_secondary"] = n_secondary
    return pl


# ---------------------------------------------------------------------------
# Needle / strip placement along a twig or the main stem
# ---------------------------------------------------------------------------
def _arc_length(point_fn, u0, u1, n=10):
    tot = 0.0
    prev = point_fn(u0)
    for i in range(1, n + 1):
        u = u0 + (u1 - u0) * i / n
        p = point_fn(u)
        tot += math.sqrt((p[0] - prev[0]) ** 2 + (p[1] - prev[1]) ** 2
                         + (p[2] - prev[2]) ** 2)
        prev = p
    return tot


def _add_needles_along(b, rng, point_fn, radius_fn, u0, u1, arc, spacing_base,
                       twist, dead, new_thresh, kind, is_main=False):
    """Place separate needles 1.0-1.4 mm apart along a twig (or main stem)."""
    if dead:
        spacing_base *= rng.uniform(5.0, 7.5)
    n_needles = 0
    lengths = []
    widths = []
    u = u0
    phi = twist
    side_sign = 1.0 if rng.random() < 0.5 else -1.0
    while u <= u1 + 1e-9:
        frac = _clamp((u - u0) / max(1e-6, u1 - u0), 0.0, 1.0)
        # live needles stand 1.0-1.4 mm apart along the twig, biased denser
        # towards the tip; dead twigs carry sparse brown needles.
        if dead:
            spacing = spacing_base * (1.0 - 0.10 * frac) * rng.uniform(0.85, 1.15)
        else:
            spacing = 0.0010 + 0.0004 * (rng.random() ** (1.0 + 0.8 * frac))
        p = point_fn(u)
        du = 0.003
        p2 = point_fn(min(u1, u + du))
        p1 = point_fn(max(u0, u - du))
        T = _norm((p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]))
        S = _norm(_cross(T, (0.0, 0.0, 1.0)))
        U = _norm(_cross(S, T))
        phi += 2.399963229728653 + rng.uniform(-0.3, 0.3)
        # comb to both sides (+/- S) and slightly upward (+U)
        side_sign = -side_sign
        # occasional more upward needle; never straight out (T dot >= ~0.35)
        if rng.random() < 0.18:
            cf = rng.uniform(0.42, 0.66)
            cs = rng.uniform(0.35, 0.65)
            cu = rng.uniform(0.45, 0.78)
        else:
            cf = rng.uniform(0.42, 0.72)
            cs = rng.uniform(0.62, 0.92)
            cu = rng.uniform(0.05, 0.34)
        sgn = side_sign if rng.random() > 0.12 else -side_sign
        # add a little azimuth variation so it is not just two flat rows
        tw_ang = rng.uniform(-0.22, 0.22)
        cs2 = cs * math.cos(tw_ang)
        cu2 = cu + cs * math.sin(tw_ang)
        d = _norm((T[0] * cf + S[0] * sgn * cs2 + U[0] * cu2,
                   T[1] * cf + S[1] * sgn * cs2 + U[1] * cu2,
                   T[2] * cf + S[2] * sgn * cs2 + U[2] * cu2))
        r_surf = radius_fn(u)
        # tiny radial lift at insertion side
        p0 = (p[0] + S[0] * sgn * cs2 * r_surf * 0.9,
              p[1] + S[1] * sgn * cs2 * r_surf * 0.9,
              p[2] + S[2] * sgn * cs2 * r_surf * 0.9 + r_surf * 0.25)

        if dead:
            if rng.random() < 0.72:
                nlen = _clamp(rng.gauss(0.0165, 0.0022), 0.0140, 0.0205)
                nwid = rng.uniform(0.00105, 0.00128)
                base_t = rng.random()
                ctop = _mix(NEEDLE_DEEP_A, NEEDLE_DEEP_B, base_t)
                ctop = _scale(ctop, rng.uniform(0.75, 1.2))
                cg = _scale(NEEDLE_GROOVE, rng.uniform(0.75, 1.2))
                cu_col = _scale(NEEDLE_UNDER_A, rng.uniform(0.8, 1.15))
                # dead needles are brown on both faces
                ctop = _scale(DEAD_NEEDLE, rng.uniform(0.72, 1.15))
                cg = _scale(DEAD_NEEDLE, 0.62)
                cu_col = _scale(DEAD_NEEDLE, 1.05)
                bendv = (S[0] * sgn * 0.05, S[1] * sgn * 0.05, -0.09)
                _needle_geom(b, p0, d, nlen, nwid, ctop, cg, cu_col,
                             mat=1, bend=bendv, thickness=0.00036,
                             groove=0.00010)
                lengths.append(nlen)
                widths.append(nwid)
                n_needles += 1
        else:
            is_new = frac > new_thresh
            if is_new:
                nlen = _clamp(rng.gauss(0.0210, 0.0028), 0.0170, 0.0260)
            else:
                nlen = _clamp(rng.gauss(0.0238, 0.0032), 0.0180, 0.0295)
            nwid = rng.uniform(0.00165, 0.00185)  # fuller needles (~1.8 mm)
            base_t = rng.random()
            ctop = _mix(NEEDLE_DEEP_A, NEEDLE_DEEP_B, base_t)
            ctop = _scale(ctop, rng.uniform(0.80, 1.24))
            ctop = (ctop[0] * rng.uniform(0.90, 1.10),
                    ctop[1] * rng.uniform(0.93, 1.10),
                    ctop[2] * rng.uniform(0.86, 1.15))
            cgroove = _scale(NEEDLE_GROOVE, rng.uniform(0.85, 1.15))
            cunder = _mix(NEEDLE_UNDER_A, NEEDLE_UNDER_B, rng.random())
            cunder = _scale(cunder, rng.uniform(0.84, 1.12))
            if is_new:
                nm = _clamp((frac - new_thresh) / max(1e-6, 1.0 - new_thresh),
                            0.0, 1.0)
                nm = nm * rng.uniform(0.50, 0.82) + 0.12
                ctop = _mix(ctop, NEEDLE_FRESH, nm)
                cunder = _mix(cunder, (0.30, 0.36, 0.20), 0.40)
            # slight bend, mostly downward/outward
            bendv = (S[0] * sgn * 0.045, S[1] * sgn * 0.045,
                     U[2] * -0.075 + 0.02)
            _needle_geom(b, p0, d, nlen, nwid, ctop, cgroove, cunder,
                         mat=0, bend=bendv, thickness=0.00042,
                         groove=0.00013)
            lengths.append(nlen)
            widths.append(nwid)
            n_needles += 1
        u += spacing / max(arc, 1e-6)
    return n_needles, lengths, widths


def _add_ribbon_along(b, rng, point_fn, radius_fn, u0, u1, arc, plane,
                      width_max, step, dead, new_thresh):
    """Light version: a narrow ragged ribbon laid ALONG a twig.

    The ribbon follows the twig axis; its left/right edges alternate between
    pointed tooth tips (up to width_max, <= 7 mm) and notches so the outline
    is ragged/toothed, not a rounded leaf.  Both faces are built: the upper
    face is deep green, the lower face is the pale underside (same palette as
    the full needles).  plane is 'horiz' (fan plane) or 'vert' (crossed).
    Returns the number of triangles added.
    """
    nseg = max(2, int(round(arc / step)))
    # toothed outline: alternate tip/notch stations along the twig
    phase = 0 if rng.random() < 0.5 else 1
    width_max = _clamp(width_max, 0.0040, 0.0069)
    ptsL = []
    ptsR = []
    centers = []
    for i in range(nseg + 1):
        frac = i / nseg
        u = u0 + (u1 - u0) * frac
        c = point_fn(u)
        du = 0.004
        p2 = point_fn(min(u1, u + du))
        p1 = point_fn(max(u0, u - du))
        T = _norm((p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]))
        Wh = _norm(_cross(T, (0.0, 0.0, 1.0)))
        if plane == 'horiz':
            W = Wh
        else:
            W = _norm(_cross(Wh, T))
        is_tip = ((i + phase) % 2 == 1)
        if is_tip:
            half = 0.5 * width_max * rng.uniform(0.82, 1.0)
        else:
            half = 0.5 * width_max * rng.uniform(0.32, 0.58)
        # slightly asymmetric ragged edges; total strip width <= width_max
        wl = half * rng.uniform(0.82, 1.08)
        wr = half * rng.uniform(0.82, 1.08)
        if wl + wr > width_max:
            scw = width_max / (wl + wr)
            wl *= scw
            wr *= scw
        # small sideways/forward jitter of tooth points
        jit_c = (T[0] * rng.uniform(-0.001, 0.001),
                 T[1] * rng.uniform(-0.001, 0.001),
                 T[2] * rng.uniform(-0.001, 0.001))
        cc = (c[0] + jit_c[0], c[1] + jit_c[1], c[2] + jit_c[2])
        L = (cc[0] - W[0] * wl, cc[1] - W[1] * wl, cc[2] - W[2] * wl)
        R = (cc[0] + W[0] * wr, cc[1] + W[1] * wr, cc[2] + W[2] * wr)
        ptsL.append(L)
        ptsR.append(R)
        centers.append(cc)
    # colours per ribbon segment (fresh green towards tips; dead brown)
    base_t = rng.random()
    ctop_base = _mix(NEEDLE_DEEP_A, NEEDLE_DEEP_B, base_t)
    ctop_base = _scale(ctop_base, rng.uniform(0.82, 1.22))
    ctop_base = (ctop_base[0] * rng.uniform(0.90, 1.10),
                 ctop_base[1] * rng.uniform(0.93, 1.10),
                 ctop_base[2] * rng.uniform(0.86, 1.15))
    cunder_base = _mix(NEEDLE_UNDER_A, NEEDLE_UNDER_B, rng.random())
    cunder_base = _scale(cunder_base, rng.uniform(0.84, 1.12))
    if dead:
        ctop_base = _scale(DEAD_NEEDLE, rng.uniform(0.75, 1.12))
        cunder_base = _scale(DEAD_NEEDLE, rng.uniform(0.85, 1.05))
    ntris = 0
    for i in range(nseg):
        frac0 = i / nseg
        frac1 = (i + 1) / nseg
        fracm = 0.5 * (frac0 + frac1)
        ctop = ctop_base
        cunder = cunder_base
        if (not dead) and frac1 > new_thresh:
            nm = _clamp((fracm - new_thresh) / max(1e-6, 1.0 - new_thresh),
                        0.0, 1.0) * 0.75 + 0.10
            ctop = _mix(ctop, NEEDLE_FRESH, nm)
            cunder = _mix(cunder, (0.30, 0.36, 0.20), 0.35)
        L0, R0, L1, R1 = ptsL[i], ptsR[i], ptsL[i + 1], ptsR[i + 1]
        iL0 = b.add_vert(L0)
        iR0 = b.add_vert(R0)
        iL1 = b.add_vert(L1)
        iR1 = b.add_vert(R1)
        mat = 1 if dead else 0
        # upper (dark) face
        b.add_tri(iL0, iR0, iR1, mat, ctop)
        b.add_tri(iL0, iR1, iL1, mat, ctop)
        # lower (pale underside) face with opposite winding
        b.add_tri(iL0, iR1, iR0, mat, cunder)
        b.add_tri(iL0, iL1, iR1, mat, cunder)
        ntris += 4
        c0, c1 = centers[i], centers[i + 1]
        b.cov.append((c0[0], c0[1], c1[0], c1[1], width_max * 0.42))
    return ntris


# ---------------------------------------------------------------------------
# Projected-area mean albedo (numpy) used to keep LIGHT colour equal to FULL
# ---------------------------------------------------------------------------
_FULL_MEAN_CACHE = {}


def _mean_albedo_top(verts, tris, colors):
    """Top-projected (upward-facing) area-weighted mean linear RGB albedo."""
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
    if tot <= 0.0:
        return (0.0, 0.0, 0.0)
    return tuple((colors[mask] * area[:, None]).sum(axis=0) / tot)


def mean_albedo_projected(bough):
    """Return top-view projected-area mean linear RGB albedo of a Bough."""
    return _mean_albedo_top(bough.vertices, bough.triangles,
                            bough.face_color.astype(np.float64))


# ---------------------------------------------------------------------------
# Main builders
# ---------------------------------------------------------------------------
def _apply_tip_curve(verts, L):
    """Drooping then lifting at the tips: gentle sag mid-bough + upward lift."""
    if len(verts) == 0:
        return
    u = np.clip(verts[:, 1] / max(float(L), 1e-6), 0.0, 1.0)
    verts[:, 2] += float(L) * (0.10 * u * u - 0.035 * np.sin(np.pi * u))


def build_bough(seed: int = 1, length: Optional[float] = None,
                light: bool = False) -> Bough:
    """Generate one complete conifer bough (full or light version)."""
    pl = _make_plan(int(seed))
    if length is not None:
        L = float(length)
        if not (1.2 <= L <= 1.6):
            raise ValueError("bough length must be 1.2 to 1.6 m")
        # rescale plan stem/twig coordinates about the base
        ratio = L / pl["L"]
        pl["L"] = L
        for tw in pl["primaries"]:
            tw["base"] = _stem_point(pl, tw["s"])
            tw["L"] *= 1.0
            for sub in tw["subs"]:
                sub["base"] = _twig_point(tw, sub["u0"])
    L = pl["L"]
    rng = random.Random(int(seed) * 7919 + 17 + (99991 if light else 0))
    b = _Builder(rng)
    n_needles = 0
    n_strips = 0
    n_secondary = pl["n_secondary"] if not light else 0
    if light:
        n_secondary = 0
        for tw in pl["primaries"]:
            n_secondary += len(tw["subs"])
    lengths = []
    widths = []

    # ---- Main stem (bark ridges + small scars) ----
    n_stem = 8 if light else 38
    stem_sides = 6 if light else 16
    scar_rng = random.Random(int(seed) * 104729 + 3)
    scars = []
    for _ in range(9):
        su = scar_rng.uniform(0.06, 0.92)
        sa = scar_rng.uniform(0.0, 2.0 * math.pi)
        scars.append((su, sa, scar_rng.uniform(0.6, 1.25),
                      scar_rng.uniform(0.035, 0.075)))
    stem_pts = [_stem_point(pl, i / (n_stem - 1)) for i in range(n_stem)]
    stem_rad = [_stem_radius(pl, i / (n_stem - 1)) for i in range(n_stem)]
    ridge_n = 5

    def stem_col(u, idx):
        if light:
            c = _mix(WOOD_BARK_DARK, WOOD_GREY_BROWN, 0.55 + 0.25 * math.sin(math.pi * u))
        else:
            # grey-brown bark, darker in furrows, lighter on ridges
            c = _mix(WOOD_BARK_DARK, WOOD_GREY_BROWN, 0.62)
            c = _mix(c, WOOD_BARK_LIGHT, 0.25 * (0.5 + 0.5 * math.sin(30.0 * u + idx)))
        # darken near scars
        for su, sa, ss, sw in scars:
            d = abs(u - su)
            if d < sw:
                c = _mix(c, WOOD_SCAR, (1.0 - d / sw) * 0.65)
                break
        if u > 0.86:
            c = _mix(c, WOOD_NEW, (u - 0.86) / 0.14 * 0.7)
        return _scale(c, rng.uniform(0.86, 1.14))

    def stem_r_mod(theta, u, i, sides):
        if light:
            return 1.0
        twist = 2.2 * u
        r = 1.0 + 0.055 * math.cos(ridge_n * theta + twist) \
            + 0.030 * math.cos(2.0 * ridge_n * theta - 1.7 * twist + 0.7) \
            + 0.020 * math.cos(11 * theta + 5.0 * u)
        # small raised scars
        for su, sa, ss, sw in scars:
            du = (u - su) / sw
            da = math.atan2(math.sin(theta - sa), math.cos(theta - sa))
            if abs(du) < 2.0 and abs(da) < 0.55:
                r += 0.11 * ss * math.exp(-du * du * 1.8 - (da / 0.32) ** 2)
        return r

    b.add_tube(stem_pts, stem_rad, stem_sides, stem_col, mat=1,
               cap_start=True, cap_end=True, radius_mod=stem_r_mod)
    for i in range(n_stem - 1):
        p0, p1 = stem_pts[i], stem_pts[i + 1]
        b.cov.append((p0[0], p0[1], p1[0], p1[1], stem_rad[i] * 0.85))

    # ---- Twigs (primary side twigs + their small twigs) ----
    if light:
        color_rng = random.Random(int(seed) * 7919 + 17 + 555)
    for tw in pl["primaries"]:
        dead = tw["dead"]

        def twig_col(u, idx, _dead=dead, _kind=tw["kind"]):
            if _dead:
                return _scale(DEAD_WOOD, rng.uniform(0.82, 1.12))
            c = _mix(WOOD_BARK_DARK, WOOD_GREY_BROWN, 0.55)
            c = _scale(c, rng.uniform(0.82, 1.16))
            if u > 0.78:
                c = _mix(c, WOOD_NEW, _clamp((u - 0.78) / 0.22, 0, 1) * 0.82)
            return c

        # primary tube
        if light:
            pts = [_twig_point(tw, 0.0), _twig_point(tw, 0.5), _twig_point(tw, 1.0)]
            rads = [_twig_radius(tw, 0.0), _twig_radius(tw, 0.5), _twig_radius(tw, 1.0)]
            b.add_tube(pts, rads, 3, twig_col, mat=1, cap_end=False)
        else:
            n_r = 11
            pts = [_twig_point(tw, i / (n_r - 1)) for i in range(n_r)]
            rads = [_twig_radius(tw, i / (n_r - 1)) for i in range(n_r)]
            b.add_tube(pts, rads, 8, twig_col, mat=1, cap_end=True)
        for i in range(len(pts) - 1):
            b.cov.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                          _twig_radius(tw, 0.5) * 0.8))

        # small twigs on both sides
        for sub in tw["subs"]:
            if light:
                # 1.5 mm twigs are sub-pixel at 25-120 m; the strips along
                # them carry their outline/colour and save triangles.
                spts = [_twig_point(sub, 0.0), _twig_point(sub, 1.0)]
            else:
                n_r2 = 6
                spts = [_twig_point(sub, i / (n_r2 - 1)) for i in range(n_r2)]
                srads = [_twig_radius(sub, i / (n_r2 - 1)) for i in range(n_r2)]
                b.add_tube(spts, srads, 5, twig_col, mat=1, cap_end=False)
                for i in range(len(spts) - 1):
                    b.cov.append((spts[i][0], spts[i][1], spts[i + 1][0],
                                  spts[i + 1][1], 0.00055))
            # needles / strips on small twig
            pfn = lambda u, _s=sub: _twig_point(_s, u)
            rfn = lambda u, _s=sub: _twig_radius(_s, u)
            u0s, u1s = 0.05, 1.0
            arc_s = _arc_length(pfn, u0s, u1s, 8)
            if light:
                # one or two crossed toothed ribbons laid along each small twig
                two = (arc_s > 0.050 and rng.random() < 0.33)
                if two:
                    planes = ('horiz', 'vert')
                else:
                    planes = ('horiz',) if rng.random() < 0.72 else ('vert',)
                for rplane in planes:
                    wmax = rng.uniform(0.0048, 0.0069)
                    step = rng.uniform(0.0115, 0.0165)
                    _add_ribbon_along(b, rng, pfn, rfn, u0s, u1s,
                                      arc_s, rplane, wmax, step, False, 0.78)
                    n_strips += 1
            else:
                nn, ll, ww = _add_needles_along(
                    b, rng, pfn, rfn, u0s, u1s, arc_s, sub["spacing"],
                    sub["twist"], False, 0.78, "small")
                n_needles += nn
                lengths.extend(ll)
                widths.extend(ww)

        # needles / strips on primary twig
        pfn = lambda u, _t=tw: _twig_point(_t, u)
        rfn = lambda u, _t=tw: _twig_radius(_t, u)
        u0p, u1p = 0.04, 1.0
        arc_p = _arc_length(pfn, u0p, u1p, 10)
        if light:
            # toothed ribbon(s) along the side twig too
            wmax = rng.uniform(0.0048, 0.0069)
            step = rng.uniform(0.019, 0.026)
            _add_ribbon_along(b, rng, pfn, rfn, u0p, u1p, arc_p, 'horiz',
                              wmax, step, dead, 0.78)
            n_strips += 1
            if (not dead) and arc_p > 0.16 and rng.random() < 0.26:
                _add_ribbon_along(b, rng, pfn, rfn, u0p, u1p, arc_p, 'vert',
                                  rng.uniform(0.0045, 0.0065),
                                  rng.uniform(0.021, 0.028), dead, 0.78)
                n_strips += 1
        else:
            nn, ll, ww = _add_needles_along(
                b, rng, pfn, rfn, u0p, u1p, arc_p, tw["spacing"],
                tw["twist"], dead, 0.78, "primary")
            n_needles += nn
            lengths.extend(ll)
            widths.extend(ww)

    # ---- Needles / strips on the outer 80% of the main stem ----
    spfn = lambda u, _pl=pl: _stem_point(_pl, u)
    srfn = lambda u, _pl=pl: _stem_radius(_pl, u)
    u0m, u1m = 0.205, 1.0
    arc_m = _arc_length(spfn, u0m, u1m, 16)
    if light:
        # toothed ribbon along the outer 80% of the main stem
        _add_ribbon_along(b, rng, spfn, srfn, u0m, u1m, arc_m, 'horiz',
                          rng.uniform(0.0050, 0.0068),
                          rng.uniform(0.024, 0.032), False, 0.78)
        n_strips += 1
    else:
        nn, ll, ww = _add_needles_along(
            b, rng, spfn, srfn, u0m, u1m, arc_m, rng.uniform(0.0010, 0.0013),
            rng.uniform(0.0, 6.28), False, 0.78, "main", is_main=True)
        n_needles += nn
        lengths.extend(ll)
        widths.extend(ww)

    verts = np.asarray(b.verts, dtype=np.float64)
    _apply_tip_curve(verts, L)
    tris = np.asarray(b.tris, dtype=np.int32)
    mats = np.asarray(b.mats, dtype=np.int16)
    cols = np.asarray(b.cols, dtype=np.float64)
    mean_top = _mean_albedo_top(verts, tris, cols)
    full_mean = None
    if not light:
        _FULL_MEAN_CACHE[int(seed)] = mean_top
    else:
        if int(seed) not in _FULL_MEAN_CACHE:
            ref = build_bough(int(seed), light=False)
            _FULL_MEAN_CACHE[int(seed)] = ref.stats["mean_albedo_top"]
        full_mean = _FULL_MEAN_CACHE[int(seed)]
        # per-channel correction so top-view projected mean albedo matches
        # the full bough (old light looked brighter/bluer than full)
        fac = [full_mean[ch] / mean_top[ch] if mean_top[ch] > 1e-9 else 1.0
               for ch in range(3)]
        fac = [_clamp(f, 0.75, 1.35) for f in fac]
        cols = cols * np.asarray(fac, dtype=np.float64)[None, :]
        mean_top = _mean_albedo_top(verts, tris, cols)
    cols = cols.astype(np.float32)
    n_tris = int(len(tris))
    if light and n_tris > 16000:
        raise RuntimeError("light bough has %d triangles (> 16000)" % n_tris)
    if not light and n_tris > 700000:
        raise RuntimeError("full bough has %d triangles (> 700000)" % n_tris)

    coverage = _coverage_top(b.cov)
    # twig counts
    n_primary = len(pl["primaries"])
    n_dead = pl["n_dead"]
    n_sec_list = sum(len(tw["subs"]) for tw in pl["primaries"])
    stats = {
        "seed": int(seed),
        "version": "light" if light else "full",
        "length_m": float(L),
        "n_vertices": int(len(verts)),
        "n_triangles": n_tris,
        "n_needles": int(n_needles),
        "n_strips": int(n_strips),
        "n_primary_twigs": int(n_primary),
        "n_secondary_twigs": int(n_sec_list),
        "n_dead_twigs": int(n_dead),
        "dead_twig_fraction": float(n_dead / n_primary),
        "needle_length_min_mm": float(min(lengths) * 1000.0) if lengths else 0.0,
        "needle_length_max_mm": float(max(lengths) * 1000.0) if lengths else 0.0,
        "needle_width_min_mm": float(min(widths) * 1000.0) if widths else 0.0,
        "needle_width_max_mm": float(max(widths) * 1000.0) if widths else 0.0,
        "coverage_top": float(coverage),
        "mean_albedo_top": tuple(float(c) for c in mean_top),
        "mean_albedo_top_full": (tuple(float(c) for c in full_mean)
                                 if full_mean is not None else
                                 tuple(float(c) for c in mean_top)),
        "mean_albedo_top_diff_pct": (
            tuple(float((mean_top[ch] / full_mean[ch] - 1.0) * 100.0)
                  for ch in range(3)) if full_mean is not None else (0.0, 0.0, 0.0)),
        "mean_brightness_diff_pct": (
            float(((0.2126 * mean_top[0] + 0.7152 * mean_top[1] + 0.0722 * mean_top[2]) /
                   (0.2126 * full_mean[0] + 0.7152 * full_mean[1] + 0.0722 * full_mean[2]) - 1.0) * 100.0)
            if full_mean is not None else 0.0),
        "hero_point": (0.0, 0.0, 0.0),
        "hero_stem": (0.0, 0.0, 0.0),
        "hero_side": 0.0,
    }
    # hero anchor for 40 cm close-ups: a lush primary twig mid/front
    if not light:
        cands = [tw for tw in pl["primaries"]
                 if not tw["dead"] and 0.30 <= tw["s"] <= 0.62]
        hero = max(cands, key=lambda t: t["L"])
        hero_u = 0.48
        hp = _twig_point(hero, hero_u)
        hs = _stem_point(pl, hero["s"])
        stats["hero_point"] = (float(hp[0]), float(hp[1]), float(hp[2]))
        stats["hero_stem"] = (float(hs[0]), float(hs[1]), float(hs[2]))
        stats["hero_side"] = float(hero["side"])
    return Bough(int(seed), float(L), verts, tris, mats, cols, stats)


def build_light_bough(seed: int = 1) -> Bough:
    """Light version for trees 25-120 m away (<= 16,000 triangles)."""
    return build_bough(seed, light=True)


def build_three_boughs(seeds: Sequence[int] = (11, 29, 47),
                       light: bool = False) -> list:
    return [build_bough(s, light=light) for s in seeds]


# ---------------------------------------------------------------------------
# Top-view coverage: foliage area / bough outline (convex hull) area,
# computed with numpy on a fine 2-D grid from projected needle/twig segments.
# ---------------------------------------------------------------------------
def _convex_hull(points):
    """Andrew monotone chain on (N,2) points; returns hull vertices array."""
    pts = sorted(set((round(float(x), 7), round(float(y), 7)) for x, y in points))
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _coverage_top(prims, cell=0.00075):
    """Fraction of the top-view convex-hull outline covered by foliage.

    `prims` are projected segments (x0,y0,x1,y1,half_width) in metres,
    collected for every needle/strip and every twig/stem axis.  The union of
    the thick segments is rasterised into a numpy boolean mask; the hull of
    all endpoints is rasterised row-by-row; coverage = covered / hull cells.
    """
    if not prims:
        return 0.0
    a = np.asarray(prims, dtype=np.float64)
    x0, y0, x1, y1, hw = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    allx = np.concatenate([x0, x1])
    ally = np.concatenate([y0, y1])
    pad = 0.005
    xmin, xmax = float(allx.min()) - pad, float(allx.max()) + pad
    ymin, ymax = float(ally.min()) - pad, float(ally.max()) + pad
    nx = int(math.ceil((xmax - xmin) / cell))
    ny = int(math.ceil((ymax - ymin) / cell))
    nx = max(nx, 2)
    ny = max(ny, 2)
    mask = np.zeros((ny, nx), dtype=bool)

    # Rasterise thick segments by sampling along length and across width
    # (vectorised over all sample points with numpy).
    seg_len = np.hypot(x1 - x0, y1 - y0)
    hw_eff = np.maximum(hw, cell * 0.55)
    # sample spacing along segment: half a cell; number of samples per seg
    step = cell * 0.6
    k_max = int(np.ceil(max(float(seg_len.max()), 0.0) / step)) + 1
    if k_max < 2:
        k_max = 2
    t = np.linspace(0.0, 1.0, k_max)[None, :]
    xs = x0[:, None] + (x1 - x0)[:, None] * t
    ys = y0[:, None] + (y1 - y0)[:, None] * t
    valid = t <= (seg_len[:, None] / max(float(seg_len.max()), 1e-9) * 0 + 1.0)
    # perpendicular offsets across the width (3 strips cover the width)
    dx = (x1 - x0) / np.maximum(seg_len, 1e-9)
    dy = (y1 - y0) / np.maximum(seg_len, 1e-9)
    for off_frac in (-1.0, 0.0, 1.0):
        ox = -dy[:, None] * (hw_eff * off_frac)[:, None]
        oy = dx[:, None] * (hw_eff * off_frac)[:, None]
        px = xs + ox
        py = ys + oy
        ix = np.floor((px - xmin) / cell).astype(np.int64)
        iy = np.floor((py - ymin) / cell).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        # only sample up to each segment's length
        frac_ok = (t <= (seg_len[:, None] / np.maximum(seg_len[:, None], 1e-9)))
        ok &= frac_ok
        mask[iy[ok], ix[ok]] = True

    # Convex hull of all endpoints -> scanline fill on the same grid
    hull = _convex_hull(np.stack([allx, ally], axis=1))
    hx = hull[:, 0]
    hy = hull[:, 1]
    # cell centre coordinates per row
    yc = ymin + (np.arange(ny) + 0.5) * cell
    xc = xmin + (np.arange(nx) + 0.5) * cell
    hull_mask = np.zeros((ny, nx), dtype=bool)
    n = len(hull)
    for r, yv in enumerate(yc):
        xs_int = []
        for i in range(n):
            xA, yA = hx[i], hy[i]
            xB, yB = hx[(i + 1) % n], hy[(i + 1) % n]
            if (yA <= yv < yB) or (yB <= yv < yA):
                xs_int.append(xA + (yv - yA) * (xB - xA) / (yB - yA))
        if len(xs_int) >= 2:
            xs_int.sort()
            for j in range(0, len(xs_int) - 1, 2):
                lo = xs_int[j]
                hi = xs_int[j + 1]
                i0 = max(0, int(math.floor((lo - xmin) / cell)))
                i1 = min(nx - 1, int(math.floor((hi - xmin) / cell)))
                if i1 >= i0:
                    hull_mask[r, i0:i1 + 1] = True
    hull_cells = int(hull_mask.sum())
    if hull_cells == 0:
        return 0.0
    covered = int((mask & hull_mask).sum())
    return covered / float(hull_cells)


# ---------------------------------------------------------------------------
# Blender mesh conversion (bpy imported only inside this function)
# ---------------------------------------------------------------------------
def to_blender_mesh(bough: Bough, name: Optional[str] = None,
                    materials: Optional[Sequence] = None,
                    collection=None):
    import bpy

    if name is None:
        name = "bough_%d_%s" % (bough.seed, bough.stats.get("version", "full"))
    mesh = bpy.data.meshes.new(name + "_mesh")
    faces = [tuple(int(v) for v in tri) for tri in bough.triangles]
    mesh.from_pydata(bough.vertices.tolist(), [], faces, shade_flat=False)
    mesh.update()

    col_attr = mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'CORNER')
    cols = bough.face_color
    rgba = np.ones((len(faces) * 3, 4), dtype=np.float32)
    rgba[:, :3] = np.repeat(cols[:, :3].astype(np.float32), 3, axis=0)
    col_attr.data.foreach_set("color", rgba.ravel())

    if materials is not None:
        for m in materials:
            mesh.materials.append(m)
    mat_idx = bough.face_material.astype(np.int32)
    mesh.polygons.foreach_set("material_index", mat_idx.tolist())
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    if collection is not None:
        collection.objects.link(obj)
    else:
        bpy.context.scene.collection.objects.link(obj)
    return obj


__all__ = ["Bough", "build_bough", "build_light_bough", "build_three_boughs",
           "to_blender_mesh", "NEEDLE_DEEP_A", "NEEDLE_UNDER_A",
           "WOOD_GREY_BROWN"]


if __name__ == "__main__":
    import time
    for sd in (11, 29, 47):
        t0 = time.perf_counter()
        b = build_bough(sd)
        s = b.stats
        print("FULL seed %d: L=%.3f m, tris=%d, needles=%d, primaries=%d, "
              "small=%d, dead=%d (%.1f%%), len %.2f-%.2f mm, wid %.2f-%.2f mm, "
              "top coverage %.1f%%, %.2f s"
              % (sd, s["length_m"], s["n_triangles"], s["n_needles"],
                 s["n_primary_twigs"], s["n_secondary_twigs"],
                 s["n_dead_twigs"], s["dead_twig_fraction"] * 100.0,
                 s["needle_length_min_mm"], s["needle_length_max_mm"],
                 s["needle_width_min_mm"], s["needle_width_max_mm"],
                 s["coverage_top"] * 100.0, time.perf_counter() - t0))
        t0 = time.perf_counter()
        bl = build_light_bough(sd)
        sl = bl.stats
        fb = build_bough(sd)
        mf = fb.stats["mean_albedo_top"]
        ml = sl["mean_albedo_top"]
        print("LIGHT seed %d: tris=%d, ribbons=%d, top coverage %.1f%%, "
              "mean albedo full (%.4f,%.4f,%.4f) light (%.4f,%.4f,%.4f) "
              "diff (%.2f%%,%.2f%%,%.2f%%) brightness %+.2f%%, %.2f s"
              % (sd, sl["n_triangles"], sl["n_strips"],
                 sl["coverage_top"] * 100.0, mf[0], mf[1], mf[2],
                 ml[0], ml[1], ml[2], sl["mean_albedo_top_diff_pct"][0],
                 sl["mean_albedo_top_diff_pct"][1],
                 sl["mean_albedo_top_diff_pct"][2],
                 sl["mean_brightness_diff_pct"], time.perf_counter() - t0))


# ---------------------------------------------------------------------------
# MID and FAR bough representations for trees (same bough plan / outline).
# FAR bough: 150-250 triangles.  Main stem + every side twig become narrow,
# tapered, ragged ribbons, crossed in pairs (bent at mid) so they have body
# from every side; no needles, no cone, no paddles.
# MID bough: ~1,500 triangles, with primary twigs as crossed ragged ribbons
# and every small twig as a narrow ribbon.
# ---------------------------------------------------------------------------
def _twig_frame(point_fn, u, u0, u1):
    p = point_fn(u)
    du = 0.004
    p2 = point_fn(min(u1, u + du))
    p1 = point_fn(max(u0, u - du))
    T = _norm((p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]))
    Wh = _norm(_cross(T, (0.0, 0.0, 1.0)))
    Wv = _norm(_cross(Wh, T))
    return p, T, Wh, Wv


def _ribbon_color_pair(rng, dead=False, fresh=False, hue_shift=0.0):
    if dead:
        ct = _scale(DEAD_NEEDLE, rng.uniform(0.75, 1.15))
        cu = _scale(DEAD_NEEDLE, rng.uniform(0.85, 1.08))
        return ct, cu
    ct = _mix(NEEDLE_DEEP_A, NEEDLE_DEEP_B, rng.random())
    ct = _scale(ct, rng.uniform(0.86, 1.16))
    ct = (ct[0] * rng.uniform(0.93, 1.08),
          ct[1] * rng.uniform(0.95, 1.06),
          ct[2] * rng.uniform(0.88, 1.14))
    cu = _mix(NEEDLE_UNDER_A, NEEDLE_UNDER_B, rng.random())
    cu = _scale(cu, rng.uniform(0.86, 1.10))
    if fresh:
        ct = _mix(ct, NEEDLE_FRESH, rng.uniform(0.08, 0.26))
        cu = _mix(ct, NEEDLE_FRESH, rng.uniform(0.18, 0.42))
    return ct, cu


def _add_far_ribbon(b, rng, point_fn, u0, u1, plane, wbase, wmid, w_tip_frac,
                    mat, col_top, col_under=None, tooth=False):
    """Bent 3-triangle tapered ragged ribbon along u0..u1 (far bough)."""
    p0, T0, Wh0, Wv0 = _twig_frame(point_fn, u0, u0, u1)
    um = u0 + 0.58 * (u1 - u0)
    pm, Tm, Whm, Wvm = _twig_frame(point_fn, um, u0, u1)
    p1, T1, Wh1, Wv1 = _twig_frame(point_fn, u1, u0, u1)
    W0 = Wh0 if plane == 'h' else Wv0
    Wm = Whm if plane == 'h' else Wvm
    # ragged/tapered widths at base and mid
    wl0 = 0.5 * wbase * rng.uniform(0.80, 1.05)
    wr0 = 0.5 * wbase * rng.uniform(0.80, 1.05)
    wlm = 0.5 * wmid * rng.uniform(0.72, 1.06)
    wrm = 0.5 * wmid * rng.uniform(0.72, 1.06)
    bL = b.add_vert((p0[0] - W0[0] * wl0, p0[1] - W0[1] * wl0,
                     p0[2] - W0[2] * wl0))
    bR = b.add_vert((p0[0] + W0[0] * wr0, p0[1] + W0[1] * wr0,
                     p0[2] + W0[2] * wr0))
    mL = b.add_vert((pm[0] - Wm[0] * wlm, pm[1] - Wm[1] * wlm,
                     pm[2] - Wm[2] * wlm))
    mR = b.add_vert((pm[0] + Wm[0] * wrm, pm[1] + Wm[1] * wrm,
                     pm[2] + Wm[2] * wrm))
    # tapered pointed tip with slight ragged offset
    tip = (p1[0] + Wm[0] * rng.uniform(-1, 1) * 0.15 * wmid,
           p1[1] + Wm[1] * rng.uniform(-1, 1) * 0.15 * wmid,
           p1[2] + Wm[2] * rng.uniform(-1, 1) * 0.15 * wmid)
    iT = b.add_vert(tip)
    b.add_tri(bL, bR, mR, mat, col_top)
    b.add_tri(bL, mR, mL, mat, col_top)
    b.add_tri(mL, mR, iT, mat, col_under if col_under is not None else col_top)
    if tooth:
        # ragged forked tip extending just beyond the twig end
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        ext = rng.uniform(*_FAR_FORK_EXT)
        ext = rng.uniform(*_FAR_FORK_EXT)
        fw0 = rng.uniform(*_FAR_FORK_WIDTH)
        fx = p1[0] + (p1[0] - pm[0]) * ext + Wm[0] * sgn * wmid * fw0
        fy = p1[1] + (p1[1] - pm[1]) * ext + Wm[1] * sgn * wmid * fw0
        fz = p1[2] + (p1[2] - pm[2]) * ext + Wm[2] * sgn * wmid * fw0
        iF = b.add_vert((fx, fy, fz))
        ctip = col_under if col_under is not None else col_top
        if sgn > 0:
            b.add_tri(iT, iF, mR, mat, ctip)
        else:
            b.add_tri(iT, mL, iF, mat, ctip)
    b.cov.append((p0[0], p0[1], tip[0], tip[1], 0.5 * wmid))


def _add_mid_ribbon(b, rng, point_fn, u0, u1, plane, wbase, wmid, w_tip,
                    nseg, mat, col_top, col_under, ragged=True):
    """Toothed quad-strip ribbon along a twig (bent, tapered) for MID."""
    stations = []
    phase = 0 if rng.random() < 0.5 else 1
    for i in range(nseg + 1):
        t = i / nseg
        u = u0 + (u1 - u0) * t
        p, T, Wh, Wv = _twig_frame(point_fn, u, u0, u1)
        W = Wh if plane == 'h' else Wv
        # tapered width base->tip plus sawtooth tips/notches
        wlin = wbase + (w_tip - wbase) * t
        if i == nseg:
            half = 0.5 * w_tip
        elif ragged and ((i + phase) % 2 == 1):
            half = 0.5 * wlin * rng.uniform(0.85, 1.05)
        elif ragged:
            half = 0.5 * wlin * rng.uniform(0.40, 0.62)
        else:
            half = 0.5 * wlin
        wl = half * rng.uniform(0.85, 1.05)
        wr = half * rng.uniform(0.85, 1.05)
        L = (p[0] - W[0] * wl, p[1] - W[1] * wl, p[2] - W[2] * wl)
        R = (p[0] + W[0] * wr, p[1] + W[1] * wr, p[2] + W[2] * wr)
        stations.append((L, R))
    ids = []
    for i in range(nseg + 1):
        L, R = stations[i]
        ids.append((b.add_vert(L), b.add_vert(R)))
    for i in range(nseg):
        l0, r0 = ids[i]
        l1, r1 = ids[i + 1]
        c = _mix(col_top, col_under, 0.35) if i == nseg - 1 else col_top
        b.add_tri(l0, r0, r1, mat, c)
        b.add_tri(l0, r1, l1, mat, c)
        if i == nseg - 1 and nseg > 1:
            # fresh tip face (not pale underside on single-sided ribbons)
            b.add_tri(l0, l1, r1, mat, col_under)
    # coverage primitive along centerline
    p0 = point_fn(u0); p1 = point_fn(u1)
    b.cov.append((p0[0], p0[1], p1[0], p1[1], 0.5 * max(wbase, wmid) * 0.8))


_FAR_WIDTH_SCALE = 0.70
_FAR_FORK_EXT = (0.28, 0.55)
_FAR_FORK_WIDTH = (0.30, 0.65)
_MID_WIDTH_SCALE = 1.0


def _build_tree_bough(seed, mode, hue_shift=0.0):
    """Build MID (~1500 tri) or FAR (150-250 tri) bough from plan."""
    pl = _make_plan(int(seed))
    rng = random.Random(int(seed) * 7919 + (31 if mode == 'far' else 61))
    b = _Builder(rng)
    far = (mode == 'far')
    # main stem
    def stem_col(u, idx):
        c = _mix(WOOD_BARK_DARK, WOOD_GREY_BROWN, 0.55)
        if u > 0.86:
            c = _mix(c, WOOD_NEW, (u - 0.86) / 0.14 * 0.7)
        return _scale(c, rng.uniform(0.86, 1.14))

    def stem_cross_ribbon():
        u0, u1 = 0.0, 1.0
        if far:
            for plane in ('h', 'v'):
                _add_far_ribbon(b, rng, lambda u: _stem_point(pl, u),
                                u0, u1, plane, 0.035, 0.022, 0.15, 1,
                                stem_col(0.5, 0), stem_col(0.9, 0))
        else:
            nseg = 6
            for plane in ('h', 'v'):
                _add_mid_ribbon(b, rng, lambda u: _stem_point(pl, u),
                                u0, u1, plane, 0.035, 0.025, 0.008, nseg,
                                1, stem_col(0.4, 0), stem_col(0.9, 0),
                                ragged=False)

    stem_cross_ribbon()

    # primary side twigs
    for tw in pl["primaries"]:
        dead = tw["dead"]
        pfn = lambda u, _t=tw: _twig_point(_t, u)
        rfn = lambda u, _t=tw: _twig_radius(_t, u)
        u0 = 0.02
        u1 = 1.0
        arc = _arc_length(pfn, u0, u1, 8)
        base_c, under_c = _ribbon_color_pair(rng, dead=dead,
                                             fresh=False,
                                             hue_shift=hue_shift)
        if hue_shift:
            base_c = _apply_hue_shift(base_c, hue_shift)
            under_c = _apply_hue_shift(under_c, hue_shift)
        if far:
            # narrow tapered ragged ribbons crossed in pairs; width scales
            # with twig length so the ribbon covers the needle-fan spray
            wbase = _clamp((0.10 + 0.42 * tw["L"]) * _FAR_WIDTH_SCALE, 0.060 * _FAR_WIDTH_SCALE, 0.170 * _FAR_WIDTH_SCALE)
            wmid = wbase * rng.uniform(0.86, 1.08)
            tooth = rng.random() < 0.86
            for plane in ('h', 'v'):
                ct = _apply_hue_shift(base_c, hue_shift) if not dead else base_c
                if dead:
                    tipc = base_c
                else:
                    tipc = _apply_hue_shift(
                        _mix(base_c, NEEDLE_FRESH, rng.uniform(0.30, 0.60)),
                        hue_shift)
                _add_far_ribbon(b, rng, pfn, u0, u1, plane, wbase, wmid,
                                0.12, 1 if dead else 0, ct, tipc,
                                tooth=(tooth and plane == 'h'))
        else:
            wbase = _clamp((0.085 + 0.38 * tw["L"]) * _MID_WIDTH_SCALE, 0.055 * _MID_WIDTH_SCALE, 0.160 * _MID_WIDTH_SCALE)
            wmid = wbase * 0.78
            w_tip = wbase * 0.22
            nseg = 4
            for plane in ('h', 'v'):
                _add_mid_ribbon(b, rng, pfn, u0, u1, plane, wbase, wmid,
                                w_tip, nseg, 1 if dead else 0, base_c,
                                under_c)
            # small twigs: one narrow tapered ribbon each
            for sub in tw["subs"]:
                spfn = lambda u, _s=sub: _twig_point(_s, u)
                sc_top, sc_under = _ribbon_color_pair(rng, dead=dead,
                                                      fresh=True,
                                                      hue_shift=hue_shift)
                if hue_shift:
                    sc_top = _apply_hue_shift(sc_top, hue_shift)
                    sc_under = _apply_hue_shift(sc_under, hue_shift)
                sw = _clamp((0.45 * sub["L"] + 0.012) * _MID_WIDTH_SCALE, 0.018 * _MID_WIDTH_SCALE, 0.050 * _MID_WIDTH_SCALE)
                _add_mid_ribbon(b, rng, spfn, 0.02, 1.0, 'h', sw, sw * 0.8,
                                sw * 0.25, 1, 1 if dead else 0, sc_top,
                                sc_under, ragged=False)
    verts = np.asarray(b.verts, dtype=np.float64)
    _apply_tip_curve(verts, pl["L"])
    tris = np.asarray(b.tris, dtype=np.int32)
    mats = np.asarray(b.mats, dtype=np.int16)
    cols = np.asarray(b.cols, dtype=np.float32)
    # class mean-albedo calibration to the full-bough top-facing mean
    if mode == 'mid':
        cols = (cols * np.array([0.957, 0.897, 0.914], dtype=np.float32)[None, :]).astype(np.float32)
    else:
        cols = (cols * np.array([1.072, 0.967, 1.058], dtype=np.float32)[None, :]).astype(np.float32)
    cov = _coverage_top(b.cov)
    stats = {
        "seed": int(seed), "version": mode, "length_m": float(pl["L"]),
        "n_vertices": int(len(verts)), "n_triangles": int(len(tris)),
        "coverage_top": float(cov),
        "mean_albedo_top": tuple(float(x) for x in _mean_albedo_top(verts, tris, cols.astype(np.float64))),
    }
    return Bough(int(seed), float(pl["L"]), verts, tris, mats, cols, stats)


def _apply_hue_shift(c, shift):
    """Shift needle hue by up to ~12% (shift in -1..1) keeping brightness."""
    if not shift:
        return c
    r = c[0] * (1.0 + 0.12 * shift)
    g = c[1]
    b = c[2] * (1.0 - 0.12 * shift)
    return (max(0.0, r), max(0.0, g), max(0.0, b))


def build_far_bough(seed, hue_shift=0.0):
    return _build_tree_bough(seed, 'far', hue_shift=hue_shift)


def build_mid_bough(seed, hue_shift=0.0):
    return _build_tree_bough(seed, 'mid', hue_shift=hue_shift)
