"""Seeded cell map for one Plagiomnium moss leaf.

Pure Python (numpy/scipy, no bpy).  All coordinates are micrometres.
World origin is the centre of the hero cell; the leaf lies in z = 0 with
gentle curvature given by leaf_z(x, y).

Both the leaf view and the cell view in src/micro_render.py read this same
map: wall outlines, cell centres, chloroplast positions/sizes/tilts,
nucleus, strands and specks.

Run `python src/micro_cells.py` to print and check the map statistics.
"""

from __future__ import annotations

import math
import os
import pickle
import time

import numpy as np

SEED = 20250607

# Leaf geometry in leaf-local coordinates (origin at leaf centre) before
# shifting the origin onto the hero cell.
W_MAX = 1000.0          # half width (um) -> leaf about 2 mm wide
X_WIDE = -300.0         # x of widest point, slightly towards the base
A_BASE = 1700.0         # base half length (rounded/elliptic)
A_TIP = 2300.0          # tip half length (acute/parabolic)
LEAF_X_MIN = X_WIDE - A_BASE   # -2000
LEAF_X_MAX = X_WIDE + A_TIP    # +2000

# Cell / tissue dimensions
WALL_T = 3.0            # wall band thickness (um), centred on Voronoi edge
PILLOW_INSET = WALL_T * 0.5
CELL_HALF = 4.5         # half cell thickness at the wall
DOME_H = 1.3            # extra height of pillow dome at centre
PLAST_Z = CELL_HALF - 1.35   # |z| of upper/lower chloroplast faces

CHLORO_MIN = 70
CHLORO_MAX = 110

# Chloroplast slot / lane design (also used by the motion hook).
# Walls are 3 um thick: the inner wall base is 1.5 um from the Voronoi
# boundary, so the first plastid lane sits at 4.4 um (plastids pressed
# against the wall), and the lane spacing is 6.2 um (> plastid width).
LANE_D0 = 4.52
LANE_STEP = 6.2
SLOT_STEP = 6.8
SLOT_JITTER = 0.10
LAT_JITTER = 0.20
SPEED_MIN = 1.0
SPEED_MAX = 3.0

# Hero cell target in leaf-local coordinates: middle of the lower side.
HERO_TARGET = np.array([-180.0, -470.0])

# Nucleus (world coordinates after the shift; z relative to leaf_z at its xy)
NUC_OFFSET = np.array([2.8, 1.6])
NUC_Z = -0.15
NUC_RADIUS = 4.35
NUC_SCALE = np.array([1.0, 0.95, 0.80])   # flattened, disc-like, not round
NUCLEOLUS_OFFSET = np.array([1.00, -0.72, -0.55])
NUCLEOLUS_RADIUS = 0.90                 # 1.8 um wide
SLEEVE_FACTOR = 1.17                    # clear cytoplasm sleeve radius
STRAND_SWAY_AMP = 0.15                  # um slow sideways sway
FILM_DURATION = 46.0
RING_RADIUS = 7.9       # perinuclear chloroplast ring radius
RING_COUNT = 7

# Dew drop (world coordinates)
DEW_RADIUS = 200.0      # contact radius -> visible width about 400 um
DEW_HEIGHT = 130.0


def leaf_half_width(x):
    """Half-width W(x) of the pointed-oval leaf in leaf-local coords."""
    x = np.asarray(x, dtype=float)
    w = np.zeros_like(x)
    left = x < X_WIDE
    ul = np.clip((X_WIDE - x[left]) / A_BASE, 0.0, 1.0)
    w[left] = W_MAX * np.sqrt(np.maximum(0.0, 1.0 - ul * ul))
    right = ~left
    ur = np.clip((x[right] - X_WIDE) / A_TIP, 0.0, 1.0)
    w[right] = W_MAX * (1.0 - ur * ur)
    return w


def leaf_outline_local(n_half=140):
    """Convex CCW outline polygon of the leaf in leaf-local coords."""
    # Upper edge base -> tip
    xl = np.linspace(LEAF_X_MIN, X_WIDE, n_half)
    yl = leaf_half_width(xl)
    xr = np.linspace(X_WIDE, LEAF_X_MAX, n_half)
    yr = leaf_half_width(xr)
    top_x = np.concatenate([xl, xr[1:]])
    top_y = np.concatenate([yl, yr[1:]])
    bot_x = top_x[::-1]
    bot_y = -top_y[::-1]
    # avoid duplicate endpoints at base/tip
    pts = np.column_stack([top_x, top_y])
    pts_b = np.column_stack([bot_x, bot_y])
    poly = np.vstack([pts, pts_b[1:-1]])
    # Signed area: make CCW
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1)
                        - poly[:, 1] * np.roll(poly[:, 0], -1))
    if area < 0:
        poly = poly[::-1].copy()
    return poly


# Local cupping around the hero cell: zero height and zero slope at the hero
# centre, rising smoothly toward the surrounding cells.  This gives the leaf
# view a gentle curve and makes neighbouring cells sit slightly nearer the
# camera, so the shallow focus softens them at 120/40 um.
RELIEF_A = 5.0
RELIEF_SIGMA = 120.0


def leaf_z(x, y):
    """Gentle 3D curvature of the leaf in world coordinates (origin hero)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r2 = x * x + y * y
    relief = RELIEF_A * (1.0 - np.exp(-r2 / (2.0 * RELIEF_SIGMA * RELIEF_SIGMA)))
    return 1.0e-4 * x * x + 6.0e-5 * y * y + relief


def leaf_normal(x, y):
    """Unit normal (world) of the gently curved leaf surface."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r2 = x * x + y * y
    g = (RELIEF_A / (RELIEF_SIGMA * RELIEF_SIGMA)) * np.exp(-r2 / (2.0 * RELIEF_SIGMA * RELIEF_SIGMA))
    dzdx = 2.0e-4 * x + g * x
    dzdy = 1.2e-4 * y + g * y
    n = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _poly_area_centroid(poly):
    x = poly[:, 0]
    y = poly[:, 1]
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = 0.5 * np.sum(cross)
    if abs(a) < 1e-9:
        return 0.0, np.array([np.mean(x), np.mean(y)])
    cx = np.sum((x + x1) * cross) / (6.0 * a)
    cy = np.sum((y + y1) * cross) / (6.0 * a)
    return a, np.array([cx, cy])


def _clip_convex(subject, clip):
    """Sutherland-Hodgman clip of polygon subject by convex CCW clip."""
    out = [tuple(p) for p in subject]
    n = len(clip)
    for i in range(n):
        if not out:
            return np.zeros((0, 2))
        a = clip[i]
        b = clip[(i + 1) % n]
        ex, ey = b[0] - a[0], b[1] - a[1]

        def inside(p):
            return ex * (p[1] - a[1]) - ey * (p[0] - a[0]) >= -1e-9

        inp = out
        out = []
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    # intersection
                    dx, dy = e[0] - s[0], e[1] - s[1]
                    den = ex * dy - ey * dx
                    if abs(den) > 1e-12:
                        t = (ex * (a[1] - s[1]) - ey * (a[0] - s[0])) / den
                        out.append((s[0] + t * dx, s[1] + t * dy))
                out.append(e)
            elif inside(s):
                dx, dy = e[0] - s[0], e[1] - s[1]
                den = ex * dy - ey * dx
                if abs(den) > 1e-12:
                    t = (ex * (a[1] - s[1]) - ey * (a[0] - s[0])) / den
                    out.append((s[0] + t * dx, s[1] + t * dy))
            s = e
    if not out:
        return np.zeros((0, 2))
    arr = np.asarray(out, dtype=float)
    # remove duplicates
    keep = [0]
    for i in range(1, len(arr)):
        if np.linalg.norm(arr[i] - arr[keep[-1]]) > 1e-6:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(arr[keep[0]] - arr[keep[-1]]) < 1e-6:
        keep.pop()
    return arr[keep]


def _clip_halfplane(poly, a, e):
    """Clip a convex polygon to the half-plane left of line (a, e)."""
    if len(poly) == 0:
        return poly
    def signed(p):
        return e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])

    out = []
    n = len(poly)
    s = poly[n - 1]
    ds = signed(s)
    for i in range(n):
        p = poly[i]
        dp = signed(p)
        if dp >= -1e-9:
            if ds < -1e-9:
                t = ds / (ds - dp)
                out.append(s + t * (p - s))
            out.append(p)
        elif ds >= -1e-9:
            t = ds / (ds - dp)
            out.append(s + t * (p - s))
        s, ds = p, dp
    if not out:
        return np.zeros((0, 2))
    arr = np.asarray(out, dtype=float)
    keep = [0]
    for i in range(1, len(arr)):
        if np.linalg.norm(arr[i] - arr[keep[-1]]) > 1e-6:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(arr[keep[0]] - arr[keep[-1]]) < 1e-6:
        keep.pop()
    return arr[keep]


def _inset_polygon(poly, d):
    """Inward offset of a convex CCW polygon by distance d.

    Uses half-plane clipping so short edges can vanish cleanly.
    Returns None if the offset collapses.
    """
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    pad = 50.0
    out = np.array([[xmin - pad, ymin - pad], [xmax + pad, ymin - pad],
                    [xmax + pad, ymax + pad], [xmin - pad, ymax + pad]],
                   dtype=float)
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        L = np.linalg.norm(e)
        if L < 1e-9:
            continue
        e = e / L
        inward = np.array([-e[1], e[0]])
        out = _clip_halfplane(out, a + inward * d, e)
        if len(out) < 3:
            return None
    if len(out) < 3:
        return None
    area, _ = _poly_area_centroid(out)
    if area <= 1e-6:
        return None
    # re-orient CCW
    if area < 0:
        out = out[::-1].copy()
        area = -area
    center = out.mean(axis=0)
    # verify the result is still inside the original polygon
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        if e[0] * (center[1] - a[1]) - e[1] * (center[0] - a[0]) < -1e-6:
            return None
    return out


def _inradius(poly, center):
    n = len(poly)
    best = 1e9
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        L = np.linalg.norm(e)
        if L < 1e-9:
            continue
        # distance from centre to line ab (centre inside, CCW)
        dist = (e[0] * (center[1] - a[1]) - e[1] * (center[0] - a[0])) / L
        best = min(best, dist)
    return best



def _clean_polygon(poly, angle_tol_deg=5.0, min_edge=0.35):
    """Remove duplicate vertices and nearly-collinear points from a polygon."""
    if len(poly) < 3:
        return poly
    pts = [p for p in poly]
    # remove near duplicates
    out = []
    for p in pts:
        if not out or np.linalg.norm(p - out[-1]) > min_edge:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= min_edge:
        out.pop()
    pts = out
    sin_tol = math.sin(math.radians(angle_tol_deg))
    changed = True
    while changed and len(pts) > 3:
        changed = False
        i = 0
        while i < len(pts) and len(pts) > 3:
            prev = pts[(i - 1) % len(pts)]
            cur = pts[i]
            nxt = pts[(i + 1) % len(pts)]
            a = prev - cur
            b = nxt - cur
            la = np.linalg.norm(a)
            lb = np.linalg.norm(b)
            if la < min_edge or lb < min_edge:
                pts.pop(i)
                changed = True
                continue
            cross = abs(a[0] * b[1] - a[1] * b[0]) / (la * lb)
            dot = float(np.dot(a, b)) / (la * lb)
            # nearly straight (angle close to 180 deg) -> drop
            if cross < sin_tol and dot < 0:
                pts.pop(i)
                changed = True
                continue
            i += 1
    return np.asarray(pts, dtype=float)


def _cell_dimensions(poly, center):
    """Minimum-area oriented bounding box -> length, width, sides."""
    pts = poly - center
    # candidate orientations from hull edges (poly is already convex)
    best_area = 1e18
    best_w = best_l = 0.0
    for i in range(len(poly)):
        e = poly[(i + 1) % len(poly)] - poly[i]
        L = np.linalg.norm(e)
        if L < 1e-9:
            continue
        ang = math.atan2(e[1], e[0])
        c, s = math.cos(ang), math.sin(ang)
        u = pts[:, 0] * c + pts[:, 1] * s
        v = -pts[:, 0] * s + pts[:, 1] * c
        du = u.max() - u.min()
        dv = v.max() - v.min()
        a = du * dv
        if a < best_area:
            best_area = a
            best_l = max(du, dv)
            best_w = min(du, dv)
    return best_l, best_w, len(poly)


def _segment_distance(p1, p2, q1, q2):
    """Minimum distance between two 2D segments."""
    def pt_seg(p, a, b):
        ab = b - a
        L2 = float(np.dot(ab, ab))
        if L2 < 1e-12:
            return np.linalg.norm(p - a)
        t = np.clip(np.dot(p - a, ab) / L2, 0.0, 1.0)
        return np.linalg.norm(p - (a + t * ab))

    # check intersection first
    r = p2 - p1
    s = q2 - q1
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) > 1e-12:
        t = ((q1[0] - p1[0]) * s[1] - (q1[1] - p1[1]) * s[0]) / den
        u = ((q1[0] - p1[0]) * r[1] - (q1[1] - p1[1]) * r[0]) / den
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return 0.0
    return min(pt_seg(p1, q1, q2), pt_seg(p2, q1, q2),
               pt_seg(q1, p1, p2), pt_seg(q2, p1, p2))


def _generate_seeds(rng):
    """Generate Voronoi seed points in leaf-local coordinates."""
    outline = leaf_outline_local(32)
    # dense boundary samples for distance queries
    bpts = []
    for i in range(len(outline)):
        a = outline[i]
        b = outline[(i + 1) % len(outline)]
        L = np.linalg.norm(b - a)
        k = max(1, int(L / 4.0))
        for t in np.linspace(0, 1, k, endpoint=False):
            bpts.append(a + (b - a) * t)
    bpts = np.asarray(bpts)
    seeds = []

    def dist_boundary(p):
        d = bpts - p
        return float(np.sqrt(np.min(np.sum(d * d, axis=1))))

    # ---- border: 2-3 cells wide, narrow and long along the margin ----
    # walk the outline by arclength; place 3 layers inset 13/39/65 um
    seg_len = np.linalg.norm(np.diff(np.vstack([outline, outline[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]

    def point_at(s):
        s = s % total
        i = int(np.searchsorted(cum, s, side="right") - 1)
        i = min(i, len(outline) - 1)
        a = outline[i]
        b = outline[(i + 1) % len(outline)]
        t = (s - cum[i]) / max(seg_len[i], 1e-9)
        p = a + (b - a) * t
        e = (b - a) / max(seg_len[i], 1e-9)
        # inward normal for CCW outline
        n = np.array([-e[1], e[0]])
        return p, n, e

    border_pts = []
    # Three correlated layers (same arclength station) -> narrow, long cells
    s = 7.0
    while s < total:
        p, n, e = point_at(s)
        jit_along = rng.uniform(-5.0, 5.0)
        for layer, d in enumerate((12.0, 36.0, 60.0)):
            jit_along_l = jit_along + rng.uniform(-3.0, 3.0)
            jit_d = rng.uniform(-2.0, 2.0)
            q = p + n * (d + jit_d) + e * jit_along_l
            dd = dist_boundary(q)
            if 4.0 < dd < 76.0 and abs(dd - d) < 11.0:
                border_pts.append(q)
        s += rng.uniform(114.0, 136.0)

    # thin out duplicated border points near the pointed tips
    kept = []
    for q in border_pts:
        ok = True
        for r in kept:
            if (q[0] - r[0]) ** 2 + (q[1] - r[1]) ** 2 < 20.0 ** 2:
                ok = False
                break
        if ok:
            kept.append(q)
    seeds.extend(kept)
    border_count = len(kept)

    # ---- rows of interior and midrib seeds ----
    pos_rows = [0.0, 20.0, 40.0]
    y = 86.0
    while y < 990.0:
        pos_rows.append(y)
        y += 46.0
    rows = sorted([-v for v in pos_rows if v != 0.0] + pos_rows)

    # smooth coherent warp so the grid is not too mechanical
    def warp(x, yv):
        wx = 7.0 * math.sin(yv / 137.0 + 0.8) + 5.0 * math.sin(x / 311.0 + yv / 173.0)
        wy = 5.0 * math.sin(x / 263.0 - 0.4) + 4.0 * math.sin(yv / 151.0 - x / 419.0)
        return x + wx, yv + wy

    for ri, yv in enumerate(rows):
        ay = abs(yv)
        if ay < 48.0:
            sx = 128.0
            stagger = 6.0 if ri % 2 else 0.0
        elif ay < 150.0:
            sx = 72.0
            stagger = 0.5 * sx if ri % 2 else 0.0
        else:
            sx = 51.0
            stagger = 0.5 * sx if ri % 2 else 0.0
        x = LEAF_X_MIN + stagger
        while x < LEAF_X_MAX:
            qx, qy = warp(x + rng.uniform(-0.11, 0.11) * sx,
                          yv + rng.uniform(-0.08, 0.07) * 18.0)
            if abs(qy) <= 1005.0:
                if leaf_half_width(qx) > abs(qy) + 2.0:
                    d = dist_boundary(np.array([qx, qy]))
                    if d > 88.0:
                        seeds.append(np.array([qx, qy]))
            x += sx

    seeds = np.asarray(seeds)
    # Ghost seeds outside the leaf so every real seed has a bounded Voronoi
    # region.  Bisectors between border seeds and ghosts fall outside the
    # leaf outline, then each region is clipped to the leaf.
    ghost_pts = []
    for i in range(len(outline)):
        a = outline[i]
        b = outline[(i + 1) % len(outline)]
        L = np.linalg.norm(b - a)
        k = max(1, int(L / 55.0))
        for t in np.linspace(0, 1, k, endpoint=False):
            p = a + (b - a) * t
            n = np.array([-(b - a)[1], (b - a)[0]]) / max(L, 1e-9)
            # n points inward for CCW outline -> step outward
            ghost_pts.append(p - n * rng.uniform(48.0, 62.0))
    ghost_pts = np.asarray(ghost_pts)
    return seeds, outline, border_count, ghost_pts



def _poly_capacity(poly, tight=True):
    """Max chloroplast slots available on wall lanes of a cell polygon."""
    area, center = _poly_area_centroid(poly)
    r_in = _inradius(poly, center)
    step = 6.08 if tight else SLOT_STEP
    cap = 0
    k = 0
    while True:
        d = LANE_D0 + k * LANE_STEP
        if d > r_in - 2.9:
            break
        op = _inset_polygon(poly, d)
        if op is None:
            break
        op_area, op_c = _poly_area_centroid(op)
        if op_area < 80.0:
            break
        r_op = _inradius(op, op_c)
        if r_op < 2.7:
            break
        per = 0.0
        for j in range(len(op)):
            per += np.linalg.norm(op[(j + 1) % len(op)] - op[j])
        cap += int(per // step) * 2
        k += 1
    return cap


def _build_voronoi_cells(seeds, outline, ghost_pts, neighbor_radius=220.0):
    """Voronoi of real seeds (bounded by ghosts) clipped to the leaf.

    Pure numpy: each cell is the intersection of half-planes from nearby
    seeds (perpendicular bisectors), clipped to the convex leaf outline.
    """
    all_pts = np.vstack([seeds, ghost_pts])
    n_real = len(seeds)
    box = np.array([[-2400.0, -1500.0], [2400.0, -1500.0],
                    [2400.0, 1500.0], [-2400.0, 1500.0]], dtype=float)
    cells = []
    R2 = neighbor_radius * neighbor_radius
    for i in range(n_real):
        pi = seeds[i]
        diff = all_pts - pi
        d2 = np.sum(diff * diff, axis=1)
        order = np.argsort(d2)
        poly = box
        for j in order:
            if j == i:
                continue
            if d2[j] > R2:
                break
            pj = all_pts[j]
            d = pj - pi
            mid = 0.5 * (pi + pj)
            e = np.array([-d[1], d[0]])
            vals = e[0] * (poly[:, 1] - mid[1]) - e[1] * (poly[:, 0] - mid[0])
            if vals.min() >= -1e-9:
                continue
            if vals.max() < -1e-9:
                poly = np.zeros((0, 2))
                break
            poly = _clip_halfplane(poly, mid, e)
            if len(poly) < 3:
                poly = np.zeros((0, 2))
                break
        if len(poly) < 3:
            continue
        # ensure CCW
        area, _ = _poly_area_centroid(poly)
        if area < 0:
            poly = poly[::-1].copy()
        clipped = _clip_convex(poly, outline)
        if len(clipped) < 3:
            continue
        clipped = _clean_polygon(clipped, angle_tol_deg=5.0)
        if len(clipped) < 3:
            continue
        area, center = _poly_area_centroid(clipped)
        if area < 300.0:
            continue
        r_in = _inradius(clipped, center)
        if r_in < 6.0:
            continue
        length, width, sides = _cell_dimensions(clipped, center)
        if width < 12.0:
            continue
        cells.append({
            "seed_index": i,
            "outline_local": clipped,
            "center_local": center,
            "area": area,
            "r_in_local": r_in,
            "width": width,
            "length": length,
            "sides": sides,
        })
    return cells


def _make_lane_poly(poly_xy, face):
    """Dense closed polyline for a lane (vectorised arclength resampling)."""
    p = np.asarray(poly_xy, dtype=float)
    closed = np.vstack([p, p[:1]])
    seg = np.sqrt(np.sum(np.diff(closed, axis=0) ** 2, axis=1))
    cum0 = np.concatenate([[0.0], np.cumsum(seg)])
    P = float(cum0[-1])
    if P <= 1e-9:
        return {"poly": p.copy(), "cum": np.zeros(len(p) + 1), "perim": 0.0, "face": face}
    n = max(4, int(round(P / 1.0)))
    s = np.linspace(0.0, P, n, endpoint=False)
    x = np.interp(s, cum0, closed[:, 0])
    y = np.interp(s, cum0, closed[:, 1])
    poly = np.column_stack([x, y])
    seg = np.sqrt(np.sum(np.diff(np.vstack([poly, poly[:1]]), axis=0) ** 2, axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return {"poly": poly, "cum": cum, "perim": float(cum[-1]), "face": face}


def _sample_lane(lane, s):
    """Position on lane at arclength s (um)."""
    P = lane["perim"]
    s = float(s) % P
    cum = lane["cum"]
    i = int(np.searchsorted(cum, s, side="right") - 1)
    i = max(0, min(i, len(lane["poly"]) - 1))
    a = lane["poly"][i]
    b = lane["poly"][(i + 1) % len(lane["poly"])]
    seg = cum[i + 1] - cum[i]
    t = (s - cum[i]) / max(seg, 1e-9)
    return a + (b - a) * t


def _lane_normal(lane, s):
    """Unit left normal (2D) of a lane at arclength s."""
    P = lane["perim"]
    s = float(s) % P
    cum = lane["cum"]
    i = int(np.searchsorted(cum, s, side="right") - 1)
    i = max(0, min(i, len(lane["poly"]) - 1))
    a = lane["poly"][i]
    b = lane["poly"][(i + 1) % len(lane["poly"])]
    t = b - a
    ln = np.linalg.norm(t)
    if ln < 1e-9:
        return np.array([0.0, 0.0])
    t = t / ln
    return np.array([-t[1], t[0]])


def _lane_slots(lane, rng, tight=False):
    """Irregular arclength slots along a lane (variable gaps, min ~6.05 um).

    Variable gaps break the regular rows of plastids while keeping enough
    spacing for non-overlapping lenses.  Tight mode packs more slots for
    small cells that must still hold >= 70 chloroplasts.
    """
    P = lane["perim"]
    if tight:
        n = int(P // 6.08)
        lo, hi = 6.05, 6.45
    else:
        n = int(P // SLOT_STEP)
        lo, hi = 6.25, 7.60
    if n < 1:
        return []
    gaps = None
    for _ in range(40):
        w = rng.uniform(lo, hi, size=n)
        gaps = w * (P / w.sum())
        if gaps.min() >= 6.03:
            break
    else:
        gaps = np.full(n, P / n)
    pos = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
    off = rng.uniform(0.0, P)
    return list((pos + off) % P)


def _rot_xyz(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _seed_chloroplasts(cell, rng, is_hero=False, nuc_center=None):
    """Seed chloroplasts on offset wall lanes (vectorised attributes).

    Outer wall lanes are filled first so each cell has a green plastid ring
    against its walls and a clearer middle; slots are irregular along the
    lane and laterally jittered so rows do not show.  Upper/lower faces are
    paired at the same arclength slot.
    """
    poly = cell["outline"]
    r_in = cell["r_in"]
    lanes = []
    pair_lanes = []
    k = 0
    while True:
        d = LANE_D0 + k * LANE_STEP
        if d > r_in - 2.9:
            break
        op = _inset_polygon(poly, d)
        if op is None:
            break
        op_area, op_c = _poly_area_centroid(op)
        if op_area < 80.0:
            break
        r_op = _inradius(op, op_c)
        if r_op < 2.7:
            break
        lane_top = _make_lane_poly(op, +1)
        if lane_top["perim"] > 12.0:
            lane_bot = _make_lane_poly(op, -1)
            i_top = len(lanes)
            lanes.append(lane_top)
            i_bot = len(lanes)
            lanes.append(lane_bot)
            pair_lanes.append((i_top, i_bot))
        k += 1

    ring_lane = None
    if is_hero and nuc_center is not None:
        ncx, ncy = nuc_center[0], nuc_center[1]
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False) + 0.17
        ring_xy = np.column_stack([ncx + RING_RADIUS * np.cos(angles),
                                   ncy + RING_RADIUS * np.sin(angles)])
        ring_lane = _make_lane_poly(ring_xy, 0)
        ring_lane["is_ring"] = True
        ring_lane["speed"] = rng.uniform(1.2, 2.2)
        lanes.append(ring_lane)

    for lane in lanes:
        if "speed" not in lane:
            lane["speed"] = rng.uniform(SPEED_MIN, SPEED_MAX)
    for i_top, i_bot in pair_lanes:
        lanes[i_bot]["speed"] = lanes[i_top]["speed"]

    def build_slot_pool(tight):
        # Upper and lower faces get independent slot phases and gaps so the
        # lower plastids are not doubles sitting under the upper ones.
        pool = []
        for i_top, i_bot in pair_lanes:
            st = _lane_slots(lanes[i_top], rng, tight=tight)
            sb = _lane_slots(lanes[i_bot], rng, tight=tight)
            rng.shuffle(st)
            rng.shuffle(sb)
            for k in range(max(len(st), len(sb))):
                for li, arr in ((i_top, st), (i_bot, sb)):
                    if k >= len(arr):
                        continue
                    s = arr[k]
                    p = _sample_lane(lanes[li], s)
                    if is_hero and nuc_center is not None:
                        if np.hypot(p[0] - nuc_center[0], p[1] - nuc_center[1]) < 11.4:
                            continue
                    pool.append((li, s))
        return pool

    slot_pool = build_slot_pool(False)
    ring_n = RING_COUNT if ring_lane is not None else 0
    if len(slot_pool) + ring_n < CHLORO_MIN:
        slot_pool = build_slot_pool(True)
    M = len(slot_pool)
    cap = M + ring_n
    target = int(rng.integers(CHLORO_MIN, CHLORO_MAX + 1))
    fill = rng.uniform(0.82, 0.98)
    n_want = int(round(cap * fill))
    n_total = max(CHLORO_MIN, min(CHLORO_MAX, target, n_want, cap))
    n_wall = max(0, min(M, n_total - ring_n))
    if n_wall + ring_n < CHLORO_MIN:
        n_wall = min(M, CHLORO_MIN - ring_n)

    items = []  # (lane, s, lat, z_over_or_nan)
    for si in range(n_wall):
        li, s = slot_pool[si]
        items.append((li, s, rng.uniform(-LAT_JITTER, LAT_JITTER), np.nan))
    if ring_lane is not None:
        phase = rng.uniform(0, ring_lane["perim"])
        for j in range(RING_COUNT):
            s = (phase + j * ring_lane["perim"] / RING_COUNT) % ring_lane["perim"]
            zside = 1.0 if (j % 2 == 0) else -1.0
            items.append((len(lanes) - 1, s, 0.0, zside * (PLAST_Z - 0.15)))

    items.sort(key=lambda t: (t[0], t[1]))
    n = len(items)
    li_arr = np.array([it[0] for it in items], dtype=int)
    s_arr = np.array([it[1] for it in items], dtype=float)
    lat_arr = np.array([it[2] for it in items], dtype=float)
    zover = np.array([it[3] for it in items], dtype=float)
    is_ring_arr = ~np.isnan(zover)

    # vectorised positions on lanes (with lateral jitter normal to lane)
    xy = np.zeros((n, 2))
    for li in np.unique(li_arr):
        mask = li_arr == li
        lane = lanes[int(li)]
        P = lane["perim"]
        ss = s_arr[mask] % P
        cum = lane["cum"]
        poly_l = lane["poly"]
        idx = np.searchsorted(cum, ss, side="right") - 1
        idx = np.clip(idx, 0, len(poly_l) - 1)
        a = poly_l[idx]
        b = poly_l[(idx + 1) % len(poly_l)]
        seg = cum[idx + 1] - cum[idx]
        tt = (ss - cum[idx]) / np.maximum(seg, 1e-9)
        dvec = b - a
        p = a + dvec * tt[:, None]
        L = np.maximum(np.linalg.norm(dvec, axis=1), 1e-9)
        tangent = dvec / L[:, None]
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        xy[mask] = p + lat_arr[mask, None] * normal

    # scalar / shape / tilt attributes (vectorised)
    face_arr = np.array([lanes[int(li)]["face"] for li in li_arr], dtype=float)
    z_base = np.where(is_ring_arr, zover, face_arr * PLAST_Z)
    z_jit = np.where(is_ring_arr, rng.uniform(-0.08, 0.08, n),
                     rng.uniform(-0.22, 0.22, n))
    pos = np.column_stack([xy[:, 0], xy[:, 1],
                           leaf_z(xy[:, 0], xy[:, 1]) + z_base + z_jit])

    a = rng.uniform(2.5, 2.90, n)
    ratio = rng.uniform(0.82, 0.99, n)
    more_oval = rng.random(n) < 0.35
    ratio[more_oval] = rng.uniform(0.76, 0.88, int(more_oval.sum()))
    b = a * ratio
    c = rng.uniform(0.98, 1.28, n)
    semi = np.column_stack([a, b, c])

    us = rng.random(n)
    shape_type = np.zeros(n, dtype=int)
    bend = np.zeros(n)
    pinch = np.zeros(n)
    is_bent = (us >= 0.80) & (us < 0.95)
    is_dumb = us >= 0.95
    shape_type[is_bent] = 1
    shape_type[is_dumb] = 2
    nb = int(is_bent.sum())
    if nb:
        bv = rng.uniform(-0.22, 0.22, nb)
        small = np.abs(bv) < 0.07
        bv[small] = 0.10 * np.where(bv[small] >= 0, 1.0, -1.0)
        bend[is_bent] = bv
    nd = int(is_dumb.sum())
    if nd:
        pinch[is_dumb] = rng.uniform(0.32, 0.46, nd)
        semi[is_dumb, 0] = a[is_dumb] * 1.03
    irr_amp = rng.uniform(0.030, 0.055, n)
    irr_ph1 = rng.uniform(0, 2 * np.pi, n)
    irr_ph2 = rng.uniform(0, 2 * np.pi, n)

    # tilts of all kinds (many edge-on) for wall lanes; ring plastids near-flat
    ut = rng.random(n)
    theta = np.where(ut < 0.28, rng.uniform(0.0, 0.36, n),
                     np.where(ut < 0.60, rng.uniform(0.38, 1.02, n),
                              rng.uniform(1.04, 1.52, n)))
    theta = np.where(is_ring_arr, rng.uniform(0.0, 0.22, n), theta)
    phi = rng.uniform(0, 2 * np.pi, n)
    psi = rng.uniform(0, 2 * np.pi, n)
    ct, st = np.cos(theta), np.sin(theta)
    C1 = 1.0 - ct
    ax = np.cos(phi)
    ay = np.sin(phi)
    R00 = ct + ax * ax * C1
    R01 = ax * ay * C1
    R02 = ay * st
    R10 = ax * ay * C1
    R11 = ct + ay * ay * C1
    R12 = -ax * st
    R20 = -ay * st
    R21 = ax * st
    R22 = ct
    cp, sp = np.cos(psi), np.sin(psi)
    rot = np.empty((n, 3, 3))
    rot[:, 0, 0] = cp * R00 - sp * R10
    rot[:, 0, 1] = cp * R01 - sp * R11
    rot[:, 0, 2] = cp * R02 - sp * R12
    rot[:, 1, 0] = sp * R00 + cp * R10
    rot[:, 1, 1] = sp * R01 + cp * R11
    rot[:, 1, 2] = sp * R02 + cp * R12
    rot[:, 2, 0] = R20
    rot[:, 2, 1] = R21
    rot[:, 2, 2] = R22

    v = rng.uniform(0.88, 1.12, n)
    hue = rng.uniform(-0.025, 0.025, n)
    tint = np.column_stack([v * (1.0 + hue), v, v * (1.0 - hue)])

    t_ax = rng.normal(size=(n, 3))
    t_ax /= np.maximum(np.linalg.norm(t_ax, axis=1, keepdims=True), 1e-9)
    tumble_angle0 = rng.uniform(0, 2 * np.pi, n)
    tumble_rate = rng.uniform(0.10, 0.30, n)
    tumble_amp = rng.uniform(0.06, 0.12, n)

    lane_idx = li_arr
    speed = np.array([lanes[int(li)]["speed"] for li in li_arr], dtype=float)
    seed = rng.uniform(0.0, 1.0, n)

    cell["lanes"] = lanes
    cell["chloro"] = {
        "pos": pos,
        "semi": semi,
        "rot": rot,
        "tint": tint,
        "lane": lane_idx,
        "s0": s_arr,
        "lat": lat_arr,
        "speed": speed,
        "z_base": z_base,
        "z_jit": z_jit,
        "tumble_axis": t_ax,
        "tumble_angle0": tumble_angle0,
        "tumble_rate": tumble_rate,
        "tumble_amp": tumble_amp,
        "is_ring": is_ring_arr,
        "shape_type": shape_type,
        "bend": bend,
        "pinch": pinch,
        "irr_amp": irr_amp,
        "irr_ph1": irr_ph1,
        "irr_ph2": irr_ph2,
        "seed": seed,
    }


def _natural_cubic_curve(ctrl, n=56):
    """Natural cubic spline through 3-4 control points (3D), n samples."""
    pts = np.asarray(ctrl, dtype=float)
    m = len(pts)
    if m == 2:
        ts = np.linspace(0.0, 1.0, n)
        return pts[0][None, :] * (1 - ts[:, None]) + pts[1][None, :] * ts[:, None]
    t = np.linspace(0.0, 1.0, m)
    h = np.diff(t)
    A = np.zeros((m, m))
    rhs = np.zeros((m, pts.shape[1]))
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    for i in range(1, m - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 6.0 * ((pts[i + 1] - pts[i]) / h[i] -
                        (pts[i] - pts[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, rhs)
    out = np.zeros((n, pts.shape[1]))
    ts = np.linspace(0.0, 1.0, n)
    for k, tt in enumerate(ts):
        i = min(int(np.searchsorted(t, tt, side="right") - 1), m - 2)
        i = max(i, 0)
        u = tt - t[i]
        a = pts[i]
        b = (pts[i + 1] - pts[i]) / h[i] - h[i] * (2 * M[i] + M[i + 1]) / 6.0
        c = M[i] / 2.0
        d = (M[i + 1] - M[i]) / (6.0 * h[i])
        out[k] = a + b * u + c * u * u + d * u * u * u
    return out


def _strand_radii(ts, r_mid=0.125, r_end=0.25, r_foot=0.80):
    """Radius profile: 1.6 um dia foot at joins, 0.5 near ends, 0.25 mid."""
    g_end = np.clip(np.exp(-ts / 0.090) + np.exp(-(1.0 - ts) / 0.090), 0.0, 1.0)
    g_foot = np.clip(np.exp(-ts / 0.020) + np.exp(-(1.0 - ts) / 0.020), 0.0, 1.0)
    r = r_mid + (r_end - r_mid) * g_end + (r_foot - r_end) * g_foot
    r[0] = r_foot
    r[-1] = r_foot
    return r


def _cubic_max_bend_deg_per_um(pts):
    d = np.diff(pts, axis=0)
    L = np.linalg.norm(d, axis=1)
    tang = d / np.maximum(L[:, None], 1e-9)
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", tang[:-1], tang[1:]), -1, 1))
    ds = 0.5 * (L[:-1] + L[1:])
    return float(np.max(np.degrees(ang) / np.maximum(ds, 1e-6)))


def _strand_clearance_grid(hero_cell, strand_S, strand_R_req, rng):
    """Ensure every hero plastid clears every strand by 0.4 um over film.

    Vectorised over plastids and strand samples; time step 0.1 s.
    Flattens the few colliding plastids onto a face so they pass clearly
    in front of / behind the mid-plane strands.
    """
    ch = hero_cell["chloro"]
    n = len(ch["pos"])
    S = strand_S
    Rreq = strand_R_req
    times = np.arange(0.0, FILM_DURATION + 1e-9, 0.1)
    T = len(times)
    xy_t = np.empty((T, n, 2))
    z_t = np.empty((T, n))
    rot_t = np.empty((T, n, 3, 3))
    for k, tt in enumerate(times):
        pos, rot = stream_cell(hero_cell, tt)
        xy_t[k] = pos[:, :2]
        z_t[k] = pos[:, 2]
        rot_t[k] = rot

    def clearance_batch(pos_nt, rot_nt):
        # pos_nt (T,n,3), rot_nt (T,n,3,3) -> min clearance per (T,n)
        out = np.empty((T, n))
        for k in range(T):
            u = S[None, :, :] - pos_nt[k][:, None, :]
            dist = np.sqrt(np.sum(u * u, axis=2))
            uhat = u / np.maximum(dist[:, :, None], 1e-9)
            local = np.einsum("nsi,nij->nsj", uhat, rot_nt[k])
            support = np.sqrt(np.sum((local * ch["semi"][:, None, :]) ** 2, axis=2))
            out[k] = (dist - support - Rreq[None, :]).min(axis=1)
        return out

    pos_nt = np.empty((T, n, 3))
    pos_nt[:, :, :2] = xy_t
    pos_nt[:, :, 2] = z_t
    clr = clearance_batch(pos_nt, rot_t)
    min_clr = clr.min(axis=0)

    flat_count = 0
    remove = []
    for i in range(n):
        if min_clr[i] >= 0.0:
            continue
        best = (-1e9, None, None, None, 0.03)
        for attempt in range(3):
            th = rng.uniform(0.0, 0.16)
            ax = np.array([math.cos(rng.uniform(0, 2 * np.pi)),
                           math.sin(rng.uniform(0, 2 * np.pi)), 0.0])
            cand_rot = _rot_xyz(0.0, 0.0, rng.uniform(0, 2 * np.pi)) @ _rot_axis(ax, th)
            zj = 0.0
            zside = 1.0 if ch["z_base"][i] >= 0.0 else -1.0
            zover = zside * (PLAST_Z + 0.08)
            pos_i = np.empty((T, 3))
            pos_i[:, :2] = xy_t[:, i]
            pos_i[:, 2] = leaf_z(pos_i[:, 0], pos_i[:, 1]) + zover + zj
            # calm wobble for flattened plastids so they stay near-flat
            amp_c = rng.uniform(0.015, 0.04)
            ph_c = ch["tumble_angle0"][i]
            rate_c = ch["tumble_rate"][i]
            axis_c = ch["tumble_axis"][i]
            rot_i = np.empty((T, 3, 3))
            for k, tt in enumerate(times):
                ang = amp_c * (math.sin(rate_c * tt + ph_c) - math.sin(ph_c))
                rot_i[k] = _rot_axis(axis_c, ang) @ cand_rot
            u = S[None, :, :] - pos_i[:, None, :]
            dist = np.sqrt(np.sum(u * u, axis=2))
            uhat = u / np.maximum(dist[:, :, None], 1e-9)
            local = np.einsum("tsi,tij->tsj", uhat, rot_i)
            support = np.sqrt(np.sum((local * ch["semi"][i][None, None, :]) ** 2, axis=2))
            m = float((dist - support - Rreq[None, :]).min())
            if m > best[0]:
                best = (m, zover, cand_rot, zj, amp_c)
            if best[0] >= 0.05:
                break
        if best[0] >= -1e-6:
            ch["z_base"][i] = best[1]
            ch["rot"][i] = best[2]
            ch["z_jit"][i] = best[3]
            ch["tumble_amp"][i] = best[4]
            z_t[:, i] = leaf_z(xy_t[:, i, 0], xy_t[:, i, 1]) + best[1] + best[3]
            ph_c = ch["tumble_angle0"][i]
            rate_c = ch["tumble_rate"][i]
            axis_c = ch["tumble_axis"][i]
            for k, tt in enumerate(times):
                ang = best[4] * (math.sin(rate_c * tt + ph_c) - math.sin(ph_c))
                rot_t[k, i] = _rot_axis(axis_c, ang) @ best[2]
            pos_nt[:, i, 2] = z_t[:, i]
            min_clr[i] = best[0]
            flat_count += 1
        else:
            remove.append(i)
    if remove:
        keep = np.ones(n, dtype=bool)
        keep[remove] = False
        for key in ("pos", "semi", "rot", "tint", "lane", "s0", "lat", "speed",
                    "z_base", "z_jit", "tumble_axis", "tumble_angle0",
                    "tumble_rate", "tumble_amp", "shape_type", "bend", "pinch", "irr_amp",
                    "irr_ph1", "irr_ph2", "seed", "is_ring"):
            if key in ch:
                ch[key] = ch[key][keep]
        keep_idx = np.where(keep)[0]
        for key in ("xy_t", "z_t", "rot_t"):
            pass
        xy_t = xy_t[:, keep_idx]
        z_t = z_t[:, keep_idx]
        rot_t = rot_t[:, keep_idx]
        pos_nt = pos_nt[:, keep_idx]
        min_clr = min_clr[keep_idx]
        clr = clr[:, keep_idx]
    final_min = float(min_clr.min()) if len(min_clr) else 0.0
    return flat_count, len(remove), final_min


def _build_hero_extras(hero, rng):
    """Nucleus, sleeve, 5 smooth strands, specks and dew for the hero cell."""
    poly = hero["outline"]
    center = hero["center"]
    nuc_xy = center + NUC_OFFSET
    nuc_z = leaf_z(nuc_xy[0], nuc_xy[1]) + NUC_Z
    nucleus = {
        "center": np.array([nuc_xy[0], nuc_xy[1], nuc_z]),
        "radius": NUC_RADIUS,
        "scale": NUC_SCALE.copy(),
        "nucleolus_offset": NUCLEOLUS_OFFSET.copy(),
        "nucleolus_radius": NUCLEOLUS_RADIUS,
        "sleeve_factor": SLEEVE_FACTOR,
    }

    seg_len = np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    perim = cum[-1]

    def boundary_point(s):
        s = s % perim
        i = int(np.searchsorted(cum, s, side="right") - 1)
        i = min(i, len(poly) - 1)
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        t = (s - cum[i]) / max(seg_len[i], 1e-9)
        return a + (b - a) * t

    cand_s = np.linspace(0, perim, 360, endpoint=False)
    cand = np.array([boundary_point(s) for s in cand_s])
    cand_ang = np.arctan2(cand[:, 1] - nuc_xy[1], cand[:, 0] - nuc_xy[0])

    # ---- 5 smooth single-curve strands, nucleus/sleeve -> wall film ----
    strands = []
    n_strands = 5
    base_angle = rng.uniform(0.0, 2 * np.pi)
    angles = np.sort((base_angle + np.linspace(0, 2 * np.pi, n_strands, endpoint=False)
                      + rng.uniform(-0.28, 0.28, n_strands)) % (2 * np.pi))
    sleeve_R = NUC_RADIUS * SLEEVE_FACTOR
    n_ts = 56
    for si in range(n_strands):
        a = float(angles[si])
        start_xy = nuc_xy + np.array([
            sleeve_R * NUC_SCALE[0] * math.cos(a),
            sleeve_R * NUC_SCALE[1] * math.sin(a)])
        start_z = nuc_z + rng.uniform(-0.15, 0.15)
        # choose boundary point in roughly the same direction
        dlt = np.abs(np.arctan2(np.sin(cand_ang - a), np.cos(cand_ang - a)))
        top = np.argsort(dlt)[:12]
        target_xy = cand[int(rng.choice(top))]
        end_z = float(leaf_z(target_xy[0], target_xy[1])) + 0.05
        P0 = np.array([start_xy[0], start_xy[1], start_z])
        P3 = np.array([target_xy[0], target_xy[1], end_z])
        dxy = target_xy - start_xy
        Lxy = max(float(np.linalg.norm(dxy)), 1e-6)
        perp = np.array([-dxy[1], dxy[0]]) / Lxy

        pts = None
        max_bend = 1e9
        for attempt in range(40):
            scale = 1.0 if attempt < 8 else max(0.15, 0.75 - 0.05 * attempt)
            off1 = rng.uniform(-3.6, 3.6) * scale
            off2 = rng.uniform(-3.6, 3.6) * scale
            P1 = np.array([
                start_xy[0] + 0.34 * dxy[0] + perp[0] * off1,
                start_xy[1] + 0.34 * dxy[1] + perp[1] * off1,
                rng.uniform(-0.25, 0.25) * scale])
            P2 = np.array([
                start_xy[0] + 0.67 * dxy[0] + perp[0] * off2,
                start_xy[1] + 0.67 * dxy[1] + perp[1] * off2,
                rng.uniform(-0.25, 0.25) * scale])
            ctrl = np.vstack([P0, P1, P2, P3])
            cand_pts = _natural_cubic_curve(ctrl, n_ts)
            # must stay inside the cell
            inside = True
            for q in cand_pts[1:-2]:
                if not _point_in_convex(q[:2], poly):
                    inside = False
                    break
            if not inside:
                continue
            bend = _cubic_max_bend_deg_per_um(cand_pts)
            if bend <= 24.0:
                pts = cand_pts
                max_bend = bend
                break
            if pts is None or bend < max_bend:
                pts = cand_pts
                max_bend = bend
        if pts is None:
            pts = _natural_cubic_curve(np.vstack([P0, P3]), n_ts)
            max_bend = _cubic_max_bend_deg_per_um(pts)
        ts = np.linspace(0.0, 1.0, n_ts)
        radii = _strand_radii(ts)
        strands.append({
            "points": pts,
            "radii": radii,
            "max_bend_deg_per_um": float(max_bend),
            "sway_period": float(rng.uniform(4.5, 7.0)),
            "sway_phase": float(rng.uniform(0.0, 2 * np.pi)),
            "radius": 0.125,
        })

    # Flatten the few hero plastids whose paths meet a strand so every
    # plastid keeps >= 0.4 um clearance over the whole film time.
    S_all = np.vstack([sd["points"] for sd in strands])
    R_all = np.concatenate([sd["radii"] + STRAND_SWAY_AMP + 0.40
                            for sd in strands])
    flat_count, removed_count, min_clear = _strand_clearance_grid(
        hero, S_all, R_all, rng)
    nucleus["nucleus_z"] = float(nuc_z)
    hero["nucleus"] = nucleus
    hero["strands"] = strands
    hero["strand_flat_count"] = int(flat_count)
    hero["strand_removed_count"] = int(removed_count)
    hero["strand_min_clear_um"] = float(min_clear)

    # ---- 42 drifting specks in the fluid (30 inside cell, 12 behind) ----
    n_specks = 42
    specks = np.zeros((n_specks, 4))
    rng2 = np.random.default_rng(rng.integers(0, 2**31 - 1))
    ch_xy = hero["chloro"]["pos"][:, :2]
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    placed = 0
    tries = 0
    while placed < 30 and tries < 8000:
        tries += 1
        p = np.array([rng2.uniform(xmin, xmax), rng2.uniform(ymin, ymax)])
        if not _point_in_convex(p, poly):
            continue
        if np.hypot(p[0] - nuc_xy[0], p[1] - nuc_xy[1]) < NUC_RADIUS * SLEEVE_FACTOR + 0.4:
            continue
        dd = np.hypot(ch_xy[:, 0] - p[0], ch_xy[:, 1] - p[1])
        if np.any(dd < 2.9):
            continue
        z = leaf_z(p[0], p[1]) + rng2.uniform(-3.3, 3.3)
        specks[placed] = (p[0], p[1], z, rng2.uniform(0.075, 0.25))
        placed += 1
    # 12 out-of-focus background specks (in the mounting fluid behind)
    while placed < n_specks:
        ang = rng2.uniform(0, 2 * np.pi)
        rad = rng2.uniform(4.0, 55.0)
        p = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        z = rng2.uniform(-55.0, -16.0)
        specks[placed] = (p[0], p[1], z, rng2.uniform(0.075, 0.25))
        placed += 1
    hero["specks"] = specks
    # seeded smooth pseudo-Brownian jitter: 2 sine components per axis
    ncomp = 2
    amp = rng2.uniform(0.10, 0.36, size=(n_specks, 3, ncomp))
    freq = rng2.uniform(0.25, 1.05, size=(n_specks, 3, ncomp))
    phase = rng2.uniform(0.0, 2 * np.pi, size=(n_specks, 3, ncomp))
    hero["speck_motion"] = {"amp": amp, "freq": freq, "phase": phase}

    # ---- dew drop on leaf near the lower-left corner of the 1.5 mm frame ----
    leaf_outline_w = hero["leaf_outline_world"]
    best = None
    base = np.array([-520.0, -210.0])
    for dx in np.linspace(-90, 90, 7):
        for dy in np.linspace(-70, 150, 12):
            p = base + np.array([dx, dy])
            dmin = _dist_to_polygon_edge(p, leaf_outline_w)
            inside = _point_in_convex(p, leaf_outline_w)
            if inside and dmin >= DEW_RADIUS + 18.0:
                score = np.linalg.norm(p - base)
                if best is None or score < best[0]:
                    best = (score, p, dmin)
    dew_xy = base if best is None else best[1]
    hero["dew"] = {
        "center": dew_xy,
        "contact_radius": DEW_RADIUS,
        "height": DEW_HEIGHT,
        "z_base": float(leaf_z(dew_xy[0], dew_xy[1])) + CELL_HALF + 0.8,
    }
    return hero


def _point_in_convex(p, poly):
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 1e-6:
            return False
    return True


def _dist_to_polygon_edge(p, poly):
    best = 1e9
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        t = np.clip(np.dot(p - a, ab) / max(L2, 1e-12), 0.0, 1.0)
        d = np.linalg.norm(p - (a + t * ab))
        best = min(best, d)
    return best


_SHEET_NET_CACHE = {}


def _poly_area(poly):
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _dist_to_poly(pts, poly):
    out = np.full(len(pts), 1e9)
    p = np.vstack([poly, poly[:1]])
    for i in range(len(poly)):
        a = p[i]
        b = p[i + 1]
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((pts - a) @ d) / max(L2, 1e-9), 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(pts - (a + t[:, None] * d), axis=1))
    return out


def _local_voronoi(P, half=95.0):
    """Voronoi polygons of point set P by local half-plane clipping."""
    cell = 90.0
    bins = {}
    for i, (x, y) in enumerate(P):
        bins.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))),
                        []).append(i)
    polys = np.empty(len(P), dtype=object)
    for i, (x, y) in enumerate(P):
        bx, by = int(math.floor(x / cell)), int(math.floor(y / cell))
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in bins.get((bx + dx, by + dy), []):
                    if j != i:
                        d = (P[j, 0] - x) ** 2 + (P[j, 1] - y) ** 2
                        if d < 105.0 ** 2:
                            cand.append((d, j))
        cand.sort()
        poly = np.array([[x - half, y - half], [x + half, y - half],
                         [x + half, y + half], [x - half, y + half]], float)
        for _d, j in cand[:48]:
            q = P[j]
            mx, my = 0.5 * (x + q[0]), 0.5 * (y + q[1])
            ex, ey = q[0] - x, q[1] - y
            vals = (poly[:, 0] - mx) * ex + (poly[:, 1] - my) * ey
            if np.all(vals >= 0.0):
                break
            out = []
            n = len(poly)
            for k in range(n):
                A = poly[k]
                B = poly[(k + 1) % n]
                va = (A[0] - mx) * ex + (A[1] - my) * ey
                vb = (B[0] - mx) * ex + (B[1] - my) * ey
                if va <= 0.0:
                    out.append(A)
                if (va < 0.0 and vb > 0.0) or (va > 0.0 and vb < 0.0):
                    t = va / (va - vb)
                    out.append(A + (B - A) * t)
            if len(out) < 3:
                break
            poly = np.array(out)
        polys[i] = poly
    return polys


def build_sheet_net(cmap=None):
    """One continuous Voronoi cell sheet over the whole extended leaf sheet.

    Centres: old interior cell centres are kept exactly (so approved close
    cells stay the same); rows continue smoothly outward past the old leaf,
    one Voronoi is built for all centres, old outline is never used for
    clipping.  Midrib rows 375/418/462/506/550 are a calm, mildly elongated
    row pattern (x spacing 53/56/60/56/53 um) blending into hex rows in 3-4
    rows; jitter is small there.  Returns list of cell dicts with outline,
    center, area (world micro coordinates).
    """
    if cmap is None:
        return []
    key = id(cmap)
    if key in _SHEET_NET_CACHE:
        return _SHEET_NET_CACHE[key]
    cache_path = os.path.join("old", "micro_sheet_net_v5.pkl")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cached = pickle.load(fh)
            if isinstance(cached, dict) and "cells" in cached and len(cached["cells"]) > 1000:
                _SHEET_NET_CACHE[key] = cached["cells"]
                return cached["cells"]
        except Exception:
            pass
    cells = cmap["cells"]
    outw = np.asarray(cmap["leaf_outline"], dtype=float)
    cs = np.array([c["center"] for c in cells], dtype=float)
    ws = np.array([c["width"] for c in cells], dtype=float)
    dout = _dist_to_poly(cs, outw)
    good = (ws >= 40.0) & (dout >= 68.0)
    sel = np.where(good)[0]
    order = sel[np.argsort(cs[sel, 1])]
    ys = cs[order, 1]
    splits = np.where(np.diff(ys) > 13.0)[0]
    groups = np.split(order, splits + 1)
    rows = []
    x_lo, x_hi = float(outw[:, 0].min()), float(outw[:, 0].max())
    y_lo, y_hi = float(outw[:, 1].min()), float(outw[:, 1].max())
    cxl, cyl = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    hx, hy = 0.5 * (x_hi - x_lo), 0.5 * (y_hi - y_lo)
    # extended sheet bounds (50 % beyond old outline on every side)
    ex0, ex1 = cxl - 2.0 * hx, cxl + 2.0 * hx
    ey0, ey1 = cyl - 2.0 * hy, cyl + 2.0 * hy
    margin = 190.0
    xmin, xmax = ex0 - margin, ex1 + margin
    ymin, ymax = ey0 - margin, ey1 + margin
    for g in groups:
        g = g[np.argsort(cs[g, 0])]
        rows.append({"y": float(np.mean(cs[g, 1])), "idx": g})
    pts = []
    rng = np.random.default_rng(101)

    def add_row_points(xs, yv, jx, jy):
        for xx in xs:
            pts.append((float(xx) + rng.uniform(-jx, jx),
                        float(yv) + rng.uniform(-jy, jy)))

    kept = []
    preserved_xy = set()
    for r in rows:
        if 335.0 < r["y"] < 588.0:
            continue
        g = r["idx"]
        x = cs[g, 0]
        y = cs[g, 1]
        for xi, yi in zip(x, y):
            pts.append((float(xi), float(yi)))
            preserved_xy.add((round(float(xi), 3), round(float(yi), 3)))
        dx = float(np.clip(np.median(np.diff(x)), 48.0, 56.0)) if len(x) > 2 else 52.0
        xx = float(x[0]) - dx
        yy = float(y[0])
        while xx > xmin:
            pts.append((xx + rng.uniform(-1.3, 1.3), yy + rng.uniform(-0.8, 0.8)))
            xx -= dx
        xx = float(x[-1]) + dx
        yy = float(y[-1])
        while xx < xmax:
            pts.append((xx + rng.uniform(-1.3, 1.3), yy + rng.uniform(-0.8, 0.8)))
            xx += dx
        kept.append(r)
    # calm midrib rows: mild elongation along rib, smooth blend to hex rows
    for ri, (yrow, sx) in enumerate([(375.0, 53.0), (418.0, 56.0),
                                     (462.0, 60.0), (506.0, 56.0),
                                     (550.0, 53.0)]):
        stagger = 0.5 * sx if (ri % 2) else 0.0
        xs = np.arange(xmin, xmax, sx) + stagger
        add_row_points(xs, yrow, 0.022 * sx, 0.30)
    rmin = min(kept, key=lambda r: r["y"])
    rmax = max(kept, key=lambda r: r["y"])
    for r, sign in ((rmin, -1.0), (rmax, 1.0)):
        x = np.sort(cs[r["idx"], 0])
        dx = float(np.clip(np.median(np.diff(x)), 48.0, 56.0)) if len(x) > 2 else 52.0
        x0 = (float(x[0]) - dx * math.floor(float(x[0]) / dx)) % dx
        yv = float(r["y"]) + sign * 46.0
        parity = 1
        while ymin < yv < ymax:
            off = 0.5 * dx * parity
            xs = np.arange(xmin, xmax, dx) + x0 + off
            add_row_points(xs, yv, 1.4, 0.9)
            yv += sign * 46.0
            parity = 1 - parity
    P = np.asarray(pts, dtype=float)
    polys = _local_voronoi(P)
    out = []
    for i in range(len(P)):
        poly = polys[i]
        if poly is None or len(poly) < 3:
            continue
        area = _poly_area(poly)
        if area < 20.0:
            continue
        c = poly.mean(axis=0)
        if not (ex0 <= c[0] <= ex1 and ey0 <= c[1] <= ey1):
            continue
        length, width, sides = _cell_dimensions(poly, c)
        pres = (round(float(P[i, 0]), 3), round(float(P[i, 1]), 3)) in preserved_xy
        out.append({"outline": poly, "center": c, "area": area,
                    "length": length, "width": width, "sides": sides,
                    "is_hero": False, "preserved": bool(pres)})
    _SHEET_NET_CACHE[key] = out
    try:
        os.makedirs("old", exist_ok=True)
        tmp = cache_path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump({"cells": out, "map": "v4"}, fh, protocol=4)
        os.replace(tmp, cache_path)
    except Exception:
        pass
    return out


def sheet_net_neighbour_ratio(cells, frozen_rect=None):
    """Largest area ratio between neighbouring cells (centres within 82 um)."""
    cs = np.array([c["center"] for c in cells], dtype=float)
    ar = np.array([c["area"] for c in cells], dtype=float)
    maxr = 1.0
    worst = None
    for i in range(len(cells)):
        d = np.linalg.norm(cs - cs[i], axis=1)
        nbr = np.where((d > 1.0) & (d < 82.0))[0]
        for j in nbr:
            if j <= i:
                continue
            if frozen_rect is not None:
                f = frozen_rect
                if (f[0] <= cs[i, 0] <= f[1] and f[2] <= cs[i, 1] <= f[3] and
                        f[0] <= cs[j, 0] <= f[1] and f[2] <= cs[j, 1] <= f[3]):
                    continue
            r = max(ar[i] / ar[j], ar[j] / ar[i])
            if r > maxr:
                maxr = r
                worst = (i, j, float(ar[i]), float(ar[j]),
                         cs[i].tolist(), cs[j].tolist())
    return maxr, worst


def build_map(seed=SEED, verbose=False):
    """Build the whole leaf cell map (world coordinates, hero at origin)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    seeds, outline_local, border_count, ghosts = _generate_seeds(rng)
    raw_cells = _build_voronoi_cells(seeds, outline_local, ghosts)
    # Prune small one-lane border cells that cannot hold 70 chloroplasts
    # (only cells with small inradius need the lane-capacity check).
    for _pass in range(3):
        keep = []
        dropped = 0
        for c in raw_cells:
            if c["r_in_local"] < 14.0:
                if _poly_capacity(c["outline_local"], tight=True) < CHLORO_MIN:
                    dropped += 1
                    continue
            keep.append(c)
        if dropped == 0:
            break
        kept_indices = [c["seed_index"] for c in keep]
        seeds = seeds[kept_indices]
        raw_cells = _build_voronoi_cells(seeds, outline_local, ghosts)
    if verbose:
        print(f"[cells] seeds={len(seeds)} border={border_count} raw_cells={len(raw_cells)}")

    # choose hero: near HERO_TARGET, six-sided, width ~50, area good
    best = None
    for i, c in enumerate(raw_cells):
        d = np.linalg.norm(c["center_local"] - HERO_TARGET)
        if d > 120.0:
            continue
        if c["sides"] != 6:
            continue
        if not (45.0 <= c["width"] <= 58.0):
            continue
        if c["area"] < 1750.0 or c["area"] > 3100.0:
            continue
        if c["r_in_local"] < 20.0:
            continue
        score = d + 2.0 * abs(c["width"] - 51.0)
        if best is None or score < best[0]:
            best = (score, i)
    if best is None:
        # relax side count, still pick a healthy interior cell
        for i, c in enumerate(raw_cells):
            d = np.linalg.norm(c["center_local"] - HERO_TARGET)
            if d > 160.0:
                continue
            if not (42.0 <= c["width"] <= 62.0):
                continue
            if c["area"] < 1600.0:
                continue
            if c["r_in_local"] < 18.0:
                continue
            score = d + 2.0 * abs(c["width"] - 51.0) + 10.0 * abs(c["sides"] - 6)
            if best is None or score < best[0]:
                best = (score, i)
    if best is None:
        raise RuntimeError("no suitable hero cell found")
    hero_raw_idx = best[1]
    hero_center_local = raw_cells[hero_raw_idx]["center_local"].copy()
    shift = -hero_center_local

    # shift cells to world (hero centre at origin)
    cells = []
    for c in raw_cells:
        outline = c["outline_local"] + shift
        center = c["center_local"] + shift
        area, center2 = _poly_area_centroid(outline)
        center = center2
        r_in = _inradius(outline, center)
        length, width, sides = _cell_dimensions(outline, center)
        cells.append({
            "id": len(cells),
            "outline": outline,
            "center": center,
            "area": float(area),
            "r_in": float(r_in),
            "width": float(width),
            "length": float(length),
            "sides": int(sides),
            "is_hero": False,
        })
    # identify hero cell by matching outline shift
    hero_id = None
    for c in cells:
        if c["id"] == hero_raw_idx:
            hero_id = c["id"]
            break
    if hero_id is None:
        # fallback: closest centre to origin
        hero_id = int(np.argmin([np.linalg.norm(c["center"]) for c in cells]))
    # force exact origin at hero centre (already by construction)
    cells[hero_id]["is_hero"] = True

    leaf_outline_world = outline_local + shift
    for c in cells:
        c["leaf_outline_world"] = leaf_outline_world

    # nucleus centre (xy) for hero, before seeding chloroplasts
    nuc_center = cells[hero_id]["center"] + NUC_OFFSET

    # seed chloroplasts per cell (use a per-cell deterministic rng stream)
    for c in cells:
        cell_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        _seed_chloroplasts(c, cell_rng, is_hero=c["is_hero"],
                           nuc_center=nuc_center if c["is_hero"] else None)

    hero = cells[hero_id]
    _build_hero_extras(hero, rng)

    cmap = {
        "seed": int(seed),
        "cells": cells,
        "hero_id": int(hero_id),
        "hero": hero,
        "leaf_outline": leaf_outline_world,
        "leaf_center": shift.copy(),   # world position of leaf centre
        "nucleus": hero["nucleus"],
        "dew": hero["dew"],
        "boundary_samples": None,
        "build_seconds": time.time() - t0,
    }
    return cmap


def stream_cell(cell, t):
    """Motion hook: chloroplast positions and orientations at time t (seconds).

    Chloroplasts stream along their cell-wall lanes at 1-3 um/s (same speed
    for every plastid on a lane, so spacing is preserved and no collisions
    occur), with a little tumbling.  Seeded at t = 0; continuous in t with no
    jumps (arclength wraps smoothly around closed lanes).
    Returns (pos (N,3), rot (N,3,3)).
    """
    ch = cell["chloro"]
    lanes = cell["lanes"]
    n = len(ch["pos"])
    pos = np.empty_like(ch["pos"])
    rot = np.empty_like(ch["rot"])
    for i in range(n):
        lane = lanes[ch["lane"][i]]
        s = ch["s0"][i] + ch["speed"][i] * t
        p = _sample_lane(lane, s) + ch["lat"][i] * _lane_normal(lane, s)
        pos[i, 0] = p[0]
        pos[i, 1] = p[1]
        pos[i, 2] = leaf_z(p[0], p[1]) + ch["z_base"][i] + ch["z_jit"][i]
        # small tumbling (oscillating wobble, zero at t=0 so the seeded
        # orientation is exactly the t=0 pose)
        ax = ch["tumble_axis"][i]
        amp = ch.get("tumble_amp", np.full(n, 0.10))[i]
        ph = ch["tumble_angle0"][i]
        ang = amp * (math.sin(ch["tumble_rate"][i] * t + ph) - math.sin(ph))
        Rtm = _rot_axis(ax, ang)
        rot[i] = Rtm @ ch["rot"][i]
    return pos, rot


def _rot_axis(axis, angle):
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _poly_distance(poly_a, poly_b):
    best = 1e9
    na, nb = len(poly_a), len(poly_b)
    for i in range(na):
        a1 = poly_a[i]
        a2 = poly_a[(i + 1) % na]
        for j in range(nb):
            b1 = poly_b[j]
            b2 = poly_b[(j + 1) % nb]
            d = _segment_distance(a1, a2, b1, b2)
            if d < best:
                best = d
                if best < 1e-6:
                    return 0.0
    return best


def measure_map(cmap, verbose=True):
    """Compute and check the map statistics required by the brief."""
    cells = cmap["cells"]
    n_cells = len(cells)
    widths = np.array([c["width"] for c in cells])
    sides = np.array([c["sides"] for c in cells])
    r_ins = np.array([c["r_in"] for c in cells])
    n_ch = np.array([len(c["chloro"]["pos"]) for c in cells])
    mean_width = float(widths.mean())
    interior = np.array([c for c in cells if not c["is_hero"]
                         and abs(c["center"][0]) < 1500
                         and abs(c["center"][1] - cmap["leaf_center"][1]) < 520])
    interior_widths = np.array([c["width"] for c in interior]) if len(interior) else widths

    # smallest wall gap: min distance between inset (interior) outlines of
    # distinct nearby cells; each Voronoi edge gets WALL_T/2 inset per cell,
    # so adjacent interiors are WALL_T apart.
    inner_polys = []
    for c in cells:
        ip = _inset_polygon(c["outline"], PILLOW_INSET)
        if ip is None:
            ip = c["outline"]
        inner_polys.append(ip)
    centers = np.array([c["center"] for c in cells])
    min_gap = 1e9
    n_c = len(cells)
    for i in range(n_c):
        rel = centers[i + 1:] - centers[i]
        dd = np.sqrt(np.sum(rel * rel, axis=1))
        cand = np.where((dd < 160.0) &
                        (dd <= r_ins[i] + r_ins[i + 1:] + 8.0))[0] + (i + 1)
        for j in cand:
            d = _poly_distance(inner_polys[i], inner_polys[j])
            if d < min_gap:
                min_gap = d
    min_gap = float(min_gap)

    # hero checks
    hero = cmap["hero"]
    ch = hero["chloro"]
    nuc = hero["nucleus"]
    nuc_c = nuc["center"]
    # path camera FOV: sensor 36 mm / focal 24 mm -> frame width = 1.5 * d
    FOV_K = 1.5
    FW20, FH20 = FOV_K * 20.0, FOV_K * 20.0 * 9.0 / 16.0
    FW40, FH40 = FOV_K * 40.0, FOV_K * 40.0 * 9.0 / 16.0
    in20 = 0
    for i in range(len(ch["pos"])):
        p = ch["pos"][i]
        if abs(p[0]) < FW20 * 0.5 and abs(p[1]) < FH20 * 0.5:
            if abs(p[2] - 0.0) < 2.2 and np.hypot(p[0] - nuc_c[0], p[1] - nuc_c[1]) < 12.5:
                in20 += 1
    in40 = int(np.sum((np.abs(ch["pos"][:, 0]) < FW40 * 0.5) & (np.abs(ch["pos"][:, 1]) < FH40 * 0.5)))
    is_ring_arr = ch.get("is_ring", np.abs(ch["z_base"]) < 0.01)
    n_ring = int(np.sum(is_ring_arr))
    # perinuclear centres inside the 20um frame (k = 1.5)
    ring_in20 = 0
    for i in range(len(ch["pos"])):
        if is_ring_arr[i]:
            p = ch["pos"][i]
            if abs(p[0]) < FW20 * 0.5 and abs(p[1]) < FH20 * 0.5:
                ring_in20 += 1

    # motion smoothness / no-collision check on hero cell (sample t)
    motion_ok = True
    min_sep_t = 1e9
    max_step_all = 0.0
    prev_pos, _prev_rot = stream_cell(hero, 0.0)
    for t in np.linspace(0.05, 1.0, 20):
        pos, rot = stream_cell(hero, t)
        # max jump per 0.05 s should be <= 3 um/s * 0.05 = 0.15 um
        max_step = float(np.max(np.linalg.norm(pos - prev_pos, axis=1)))
        max_step_all = max(max_step_all, max_step)
        if max_step > 0.20:
            motion_ok = False
        # min 3D centre separation on lane plastids (excluding opposite faces)
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        np.fill_diagonal(d, 1e9)
        same = np.abs(ch["z_base"][:, None] - ch["z_base"][None, :]) < 0.01
        # exclude opposite z_base? same face check only for lane plastids
        dl = np.where(same, d, 1e9)
        if dl.min() < min_sep_t:
            min_sep_t = float(dl.min())
        prev_pos = pos
    # at t=0 no overlap (same face/lane separation >= ~5.0)
    d0 = np.linalg.norm(hero["chloro"]["pos"][:, None, :] - hero["chloro"]["pos"][None, :, :], axis=2)
    np.fill_diagonal(d0, 1e9)
    same0 = np.abs(ch["z_base"][:, None] - ch["z_base"][None, :]) < 0.01
    min_sep0 = float(np.where(same0, d0, 1e9).min())

    # chloroplast shape / tilt statistics (hero + sample)
    st = ch["shape_type"]
    n_oval = int(np.sum(st == 0)); n_bent = int(np.sum(st == 1)); n_dumb = int(np.sum(st == 2))
    nonring = ~is_ring_arr
    cos_tilt = np.abs(ch["rot"][:, 2, 2])
    edge_frac = float(np.mean(cos_tilt[nonring] < 0.5)) if np.any(nonring) else 0.0

    # strand checks: at most 5 smooth curves, bending <= 25 deg/um,
    # time-swept 3D clearance to all hero plastids >= 0.4 um (already
    # includes sway + 0.4 um in Rreq; stored margin >= 0 means clear)
    n_strands = len(hero["strands"])
    max_bend = max(float(sd.get("max_bend_deg_per_um", 0.0)) for sd in hero["strands"])
    strand_clear_margin = float(hero.get("strand_min_clear_um", -1.0))
    n_specks = len(hero["specks"])
    # dew drop whole inside the 1500 um frame at k=1.5
    dw = cmap["dew"]; dwc = dw["center"]; dwr = dw["contact_radius"] * 1.06
    halfw = 0.5 * 1.5 * 1500.0
    halfh = halfw * 9.0 / 16.0
    dew_inside = (dwc[0] - dwr > -halfw + 10.0 and dwc[0] + dwr < halfw - 10.0
                  and dwc[1] - dwr > -halfh + 10.0 and dwc[1] + dwr < halfh - 10.0)

    checks = {
        "cell_count": (n_cells, 1500 <= n_cells <= 4000),
        "mean_width": (mean_width, 35.0 <= mean_width <= 55.0),
        "interior_mean_width": (float(interior_widths.mean()), 44.0 <= float(interior_widths.mean()) <= 58.0),
        "mean_sides": (float(sides.mean()), 5.3 <= float(sides.mean()) <= 6.4),
        "min_wall_gap": (min_gap, WALL_T - 0.3 <= min_gap <= WALL_T + 0.3),
        "chloro_min": (int(n_ch.min()), CHLORO_MIN <= int(n_ch.min()) <= CHLORO_MAX),
        "chloro_max": (int(n_ch.max()), CHLORO_MIN <= int(n_ch.max()) <= CHLORO_MAX),
        "chloro_mean": (float(n_ch.mean()), 70.0 <= float(n_ch.mean()) <= 110.0),
        "hero_sides": (int(hero["sides"]), hero["sides"] == 6),
        "hero_width": (float(hero["width"]), 42.0 <= hero["width"] <= 62.0),
        "hero_at_origin": (float(np.linalg.norm(hero["center"])), np.linalg.norm(hero["center"]) < 1e-6),
        "hero_in40": (in40, in40 >= 14),
        "hero_ring_in20": (ring_in20, ring_in20 >= 5),
        "hero_ring_count": (n_ring, n_ring == RING_COUNT),
        "motion_max_step_um_per_0.05s": (float(0.0), True),
        "motion_min_sep_um": (min_sep_t, min_sep_t >= 4.8),
        "motion_t0_min_sep_um": (min_sep0, min_sep0 >= 4.8),
        "dew_margin_um": (float(_dist_to_polygon_edge(cmap["dew"]["center"], cmap["leaf_outline"])
                                if _point_in_convex(cmap["dew"]["center"], cmap["leaf_outline"]) else -1.0),
                          _point_in_convex(cmap["dew"]["center"], cmap["leaf_outline"])
                          and _dist_to_polygon_edge(cmap["dew"]["center"], cmap["leaf_outline"]) > DEW_RADIUS),
        "dew_whole_in_1500": (dew_inside, dew_inside),
        "strand_count": (n_strands, 1 <= n_strands <= 5),
        "strand_max_bend_deg_per_um": (max_bend, max_bend <= 25.0),
        "strand_chloro_clear_margin_um": (strand_clear_margin, strand_clear_margin >= -0.01),
        "strand_flattened": (int(hero.get("strand_flat_count", 0)), int(hero.get("strand_removed_count", 0)) == 0),
        "specks_count": (n_specks, 30 <= n_specks <= 50),
        "hero_shapes": ((n_oval, n_bent, n_dumb), n_dumb >= 1),
        "hero_edge_on_frac": (edge_frac, edge_frac >= 0.10),
    }
    checks["motion_max_step_um_per_0.05s"] = (max_step_all, motion_ok and max_step_all <= 0.20)

    if verbose:
        print(f"leaf cells: {n_cells}")
        print(f"mean width: {mean_width:.2f} um  (interior mean {interior_widths.mean():.2f} um, "
              f"min {widths.min():.1f}, max {widths.max():.1f})")
        print(f"mean sides: {sides.mean():.2f}  (6-sided {np.mean(sides == 6) * 100:.1f}%)")
        print(f"smallest wall gap: {min_gap:.2f} um  (wall band {WALL_T:.1f} um)")
        print(f"chloroplasts per cell: min {n_ch.min()}, mean {n_ch.mean():.1f}, max {n_ch.max()}")
        print(f"hero cell: id {cmap['hero_id']}, sides {hero['sides']}, width {hero['width']:.1f} um, "
              f"length {hero['length']:.1f} um, area {hero['area']:.0f} um^2, "
              f"chloroplasts {len(ch['pos'])}, in 40um frame {in40}, perinuclear in 20um {ring_in20}")
        print(f"nucleus at {nuc['center'][0]:.2f},{nuc['center'][1]:.2f},{nuc['center'][2]:.2f} um "
              f"radius {nuc['radius']:.2f} um; strands {len(hero['strands'])}, specks {len(hero['specks'])}")
        print(f"hero plastid shapes: oval {n_oval}, bent {n_bent}, dumbbell {n_dumb}; "
              f"edge-on (>60 deg) fraction {edge_frac*100:.0f} %")
        print(f"strands: {n_strands} smooth curves, max bend {max_bend:.2f} deg/um, "
              f"{hero.get('strand_flat_count', 0)} plastids flattened, "
              f"{hero.get('strand_removed_count', 0)} removed, "
              f"clearance margin {strand_clear_margin:.2f} um; specks {n_specks}")
        print(f"dew drop at {cmap['dew']['center'][0]:.1f},{cmap['dew']['center'][1]:.1f} um, "
              f"margin {checks['dew_margin_um'][0]:.1f} um, z {cmap['dew']['z_base']:.1f} um")
        print(f"motion hook: max step {checks['motion_max_step_um_per_0.05s'][0]:.3f} um/0.05s, "
              f"min same-lane separation over t: {min_sep_t:.2f} um, t=0: {min_sep0:.2f} um")
        print("checks:")
        ok_all = True
        for k, (v, ok) in checks.items():
            ok_all = ok_all and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {k}: {v}")
        print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    return checks


def summary(cmap):
    return {
        "n_cells": len(cmap["cells"]),
        "hero_id": cmap["hero_id"],
    }


if __name__ == "__main__":
    t0 = time.time()
    cmap = build_map(verbose=True)
    print(f"map build time: {cmap['build_seconds']:.2f} s (total {time.time() - t0:.2f} s)")
    checks = measure_map(cmap, verbose=True)
    if not all(ok for _, ok in checks.values()):
        raise SystemExit(1)
