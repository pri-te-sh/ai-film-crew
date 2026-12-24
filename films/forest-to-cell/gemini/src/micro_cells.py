"""Seeded botanical cell map and chloroplast motion model for ONE Plagiomnium moss leaf.

Pure Python (standard library only, no bpy). Both Beat 5 (src/micro_leaf.py) and
Beat 6 (src/micro_cell.py) import this exact map so cell walls, curvature, and
chloroplast positions line up identically at handover.

Coordinate systems (all lengths in micrometres, um):
  - Leaf-local 2D: (u, v)
      u in [-2000, +2000] um : base (-2000) to pointed apex (+2000)
      v in [-1000, +1000] um : transverse across blade (midrib along v ~= 0)
  - Leaf-local 3D: (u, v, z)
      z = leaf_surface_z(u, v) + local_z  (gentle natural arch, keel & wave)
  - Hero-centered local 3D: hero_frame(u, v, local_z)
      Hero cell center sits at (0, 0, 0) with leaf normal along +Z and the leaf
      rotated in-plane by LEAF_INPLANE_ROT_DEG so the 1.5 mm 16:9 frame shows
      the midrib on the lower-left, hero lamina at center, elongated border &
      leaf edge on the right, and the 600 um dew drop near the right edge.

Run directly (`python3 src/micro_cells.py`) to build the map and print validation
metrics: cell count, mean width, smallest wall gap, chloroplasts per cell, and
chloroplast streaming motion collision/smoothness verification.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]

# =============================================================================
# Leaf Dimensions & Master Framing Constants (micrometres)
# =============================================================================

DEFAULT_SEED: int = 4205
LEAF_LENGTH_UM: float = 4000.0        # 4.0 mm base-to-tip
LEAF_HALF_LEN_UM: float = 2000.0
LEAF_MAX_HALF_WIDTH_UM: float = 1000.0  # 2.0 mm widest blade
LEAF_CELL_THICKNESS_UM: float = 25.0    # single-cell lamina lumen thickness (22-30 um in Plagiomnium)

# Target hero cell position in leaf-local (u, v) um: near middle of -v side
HERO_TARGET_UV: Vec2 = (140.0, -420.0)

# Dew drop (~400 um wide) sitting further into the lower-right corner near the -v edge,
# cleanly inside the 1.5 mm frame and well clear of the 400 um central cell field.
DEW_DROP_UV: Vec2 = (-360.0, -755.0)
DEW_DROP_RADIUS_UM: float = 200.0     # 400 um equatorial diameter

# In-plane leaf rotation (deg) around hero cell normal so 1.5 mm 16:9 frame
# captures midrib (lower-left), hero cell (center), border + edge + dew drop (right).
LEAF_INPLANE_ROT_DEG: float = 128.0


# =============================================================================
# Analytic Leaf Silhouette, Midrib, Border & Gentle 3D Surface Curvature
# =============================================================================

def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 == e0:
        return 0.0 if x < e0 else 1.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _raw_leaf_profile(t: float) -> float:
    """Unnormalized Plagiomnium ovate-elliptic blade profile for t in [0, 1]."""
    if t <= 0.0 or t >= 1.0:
        return 0.0
    # Rounded-cuneate base (t^0.54) tapering cleanly to a pointed acuminate apex ((1-t)^0.90)
    base_curve = (t ** 0.54) * ((1.0 - t) ** 0.90) * (1.0 + 0.34 * math.sin(math.pi * t))
    # Subtle apiculate tip draw-out near t -> 1
    tip_taper = 1.0 - 0.14 * _smoothstep(0.84, 0.99, t)
    return base_curve * tip_taper


# Precompute exact peak of _raw_leaf_profile so max half-width is exactly 1000 um
_PROFILE_PEAK: float = max(_raw_leaf_profile(i / 2000.0) for i in range(1, 2000))


def midrib_center_v(u: float) -> float:
    """Gentle natural S-curve of the midrib centerline along u in [-2000, 2000]."""
    t = _clamp((u + LEAF_HALF_LEN_UM) / LEAF_LENGTH_UM, 0.0, 1.0)
    return 18.0 * math.sin(math.pi * t * 1.12) - 5.0 * math.sin(2.0 * math.pi * t)


def leaf_half_width(u: float) -> float:
    """Half-width of leaf blade (um) at longitudinal position u in [-2000, +2000]."""
    t = (u + LEAF_HALF_LEN_UM) / LEAF_LENGTH_UM
    if t <= 0.0 or t >= 1.0:
        return 0.0
    base = LEAF_MAX_HALF_WIDTH_UM * (_raw_leaf_profile(t) / _PROFILE_PEAK)
    # Very gentle natural marginal waviness (+-8 um) vanishing at base and pointed tip
    env = math.sin(math.pi * t)
    wave = 8.0 * math.sin(u * 0.0062 + 0.4) * env
    return max(0.0, base + wave)


def midrib_half_width(u: float) -> float:
    """Half-width of Plagiomnium costa/midrib (um): ~72 um at base tapering to pointed tip."""
    t = _clamp((u + LEAF_HALF_LEN_UM) / LEAF_LENGTH_UM, 0.0, 1.0)
    hw_leaf = leaf_half_width(u)
    w = 72.0 * ((1.0 - 0.80 * t) ** 0.95)
    # Taper into the very tip cleanly
    w *= 1.0 - _smoothstep(0.95, 1.0, t)
    return min(w, hw_leaf * 0.45)


def border_width(u: float) -> float:
    """Width of the 2-3 cell wide differentiated Plagiomnium border (limbidium), um."""
    t = _clamp((u + LEAF_HALF_LEN_UM) / LEAF_LENGTH_UM, 0.0, 1.0)
    # 3 narrow cells (~48 um) over the main blade, tapering to 2 cells (~30 um) near base/tip
    bw = 30.0 + 18.0 * _smoothstep(0.08, 0.22, t) * (1.0 - _smoothstep(0.78, 0.94, t))
    hw_leaf = leaf_half_width(u)
    m_hw = midrib_half_width(u)
    avail = max(0.0, hw_leaf - m_hw)
    return min(bw, avail * 0.55)


def leaf_surface_z(u: float, v: float) -> float:
    """Gentle natural 3D curvature z(u, v) in um (longitudinal arch + shallow keel + soft wave)."""
    v_rel = v - midrib_center_v(u)
    un = u / LEAF_HALF_LEN_UM
    vn = v_rel / LEAF_MAX_HALF_WIDTH_UM

    # Gentle longitudinal droop along the 4 mm leaf (~175 um at ends)
    arch = -175.0 * (un * un)
    # Soft midrib channel + gently convex blades turning slightly down toward margin
    keel = 34.0 * (abs(vn) ** 1.35) - 62.0 * (vn * vn)
    # Subtle natural Plagiomnium transverse undulation
    wave = (
        22.0 * math.sin(u * 0.0031 + 0.65) * min(1.0, abs(vn) * 1.15)
        + 12.0 * math.cos(u * 0.0053 - v * 0.0024)
    )
    return arch + keel + wave


def leaf_surface_frame(u: float, v: float, eps: float = 2.0) -> Tuple[Vec3, Vec3, Vec3]:
    """Return right-handed orthonormal frame (tangent_u, tangent_v, normal) on leaf at (u, v)."""
    dz_du = (leaf_surface_z(u + eps, v) - leaf_surface_z(u - eps, v)) / (2.0 * eps)
    dz_dv = (leaf_surface_z(u, v + eps) - leaf_surface_z(u, v - eps)) / (2.0 * eps)

    tu = _v3_norm((1.0, 0.0, dz_du))
    tv_raw = (0.0, 1.0, dz_dv)
    n = _v3_norm(_v3_cross(tu, tv_raw))
    tv = _v3_norm(_v3_cross(n, tu))
    return tu, tv, n


# =============================================================================
# Vector & 2D Polygon Geometry Helpers
# =============================================================================

def _v3_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v3_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v3_mul(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v3_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v3_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v3_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v3_norm(a: Vec3) -> Vec3:
    m = _v3_len(a)
    if m <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / m, a[1] / m, a[2] / m)


def _poly_area_and_centroid(poly: Sequence[Vec2]) -> Tuple[float, Vec2]:
    """Signed area (>0 for CCW) and centroid of a simple 2D polygon."""
    n = len(poly)
    if n < 3:
        if n == 0:
            return 0.0, (0.0, 0.0)
        return 0.0, (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    a2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        a2 += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    area = 0.5 * a2
    if abs(area) < 1e-9:
        return 0.0, (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    inv = 1.0 / (6.0 * area)
    return area, (cx * inv, cy * inv)


def _ensure_ccw(poly: List[Vec2]) -> List[Vec2]:
    area, _ = _poly_area_and_centroid(poly)
    if area < 0.0:
        return list(reversed(poly))
    return poly


def _clip_poly_halfplane(poly: Sequence[Vec2], nx: float, ny: float, c: float) -> List[Vec2]:
    """Clip 2D polygon to half-plane nx*x + ny*y <= c (Sutherland-Hodgman)."""
    if not poly:
        return []
    out: List[Vec2] = []
    n = len(poly)
    p0 = poly[-1]
    d0 = nx * p0[0] + ny * p0[1] - c
    in0 = d0 <= 1e-9
    for i in range(n):
        p1 = poly[i]
        d1 = nx * p1[0] + ny * p1[1] - c
        in1 = d1 <= 1e-9
        if in1:
            if not in0:
                denom = d0 - d1
                t = d0 / denom if abs(denom) > 1e-12 else 0.5
                out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
            out.append(p1)
        elif in0:
            denom = d0 - d1
            t = d0 / denom if abs(denom) > 1e-12 else 0.5
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
        p0, d0, in0 = p1, d1, in1
    return out


def _oriented_width_length(poly: Sequence[Vec2]) -> Tuple[float, float]:
    """Compute true oriented (minor_width, major_length) of a 2D polygon via principal axes."""
    n = len(poly)
    if n < 3:
        return (0.0, 0.0)
    cx = sum(p[0] for p in poly) / n
    cy = sum(p[1] for p in poly) / n
    sxx = sum((p[0] - cx) ** 2 for p in poly)
    syy = sum((p[1] - cy) ** 2 for p in poly)
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in poly)
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ca, sa = math.cos(ang), math.sin(ang)
    xs = [(p[0] - cx) * ca + (p[1] - cy) * sa for p in poly]
    ys = [-(p[0] - cx) * sa + (p[1] - cy) * ca for p in poly]
    w1 = max(xs) - min(xs)
    w2 = max(ys) - min(ys)
    return (min(w1, w2), max(w1, w2))


def _weld_close_vertices_globally(
    raw_cells: List[Tuple[str, int, List[Vec2], float]],
    weld_dist: float = 2.0,
) -> List[Tuple[str, int, List[Vec2], float]]:
    """Collapse near-coincident Voronoi vertices globally across all cells so adjacent
    polygons stay 100% watertight while eliminating tiny sub-2 um sliver edges.
    """
    # Collect unique vertices via spatial buckets and merge clusters within weld_dist
    inv = 1.0 / weld_dist
    clusters: List[List[float]] = []  # [sum_x, sum_y, count]
    buckets: Dict[Tuple[int, int], List[int]] = {}
    wd2 = weld_dist * weld_dist

    def get_cluster(x: float, y: float) -> int:
        gx = int(math.floor(x * inv))
        gy = int(math.floor(y * inv))
        best_id = -1
        best_d2 = wd2
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cid in buckets.get((gx + dx, gy + dy), ()):
                    cl = clusters[cid]
                    cx = cl[0] / cl[2]
                    cy = cl[1] / cl[2]
                    d2 = (x - cx) ** 2 + (y - cy) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_id = cid
        if best_id >= 0:
            cl = clusters[best_id]
            cl[0] += x
            cl[1] += y
            cl[2] += 1.0
            return best_id
        cid = len(clusters)
        clusters.append([x, y, 1.0])
        buckets.setdefault((gx, gy), []).append(cid)
        return cid

    poly_cids: List[List[int]] = []
    for _, _, poly, _ in raw_cells:
        cids = [get_cluster(p[0], p[1]) for p in poly]
        poly_cids.append(cids)

    centers = [(cl[0] / cl[2], cl[1] / cl[2]) for cl in clusters]
    out: List[Tuple[str, int, List[Vec2], float]] = []
    for (region, side, _, wht), cids in zip(raw_cells, poly_cids):
        new_poly: List[Vec2] = []
        last_cid = -1
        for cid in cids:
            if cid != last_cid:
                new_poly.append(centers[cid])
                last_cid = cid
        if len(new_poly) > 1 and cids[0] == cids[-1]:
            new_poly.pop()
        if len(new_poly) >= 3:
            out.append((region, side, new_poly, wht))
    return out


def _dedup_poly(poly: Sequence[Vec2], tol: float = 0.05) -> List[Vec2]:
    """Remove near-duplicate consecutive vertices."""
    if not poly:
        return []
    tol2 = tol * tol
    out: List[Vec2] = []
    for p in poly:
        if not out:
            out.append(p)
        else:
            dx = p[0] - out[-1][0]
            dy = p[1] - out[-1][1]
            if dx * dx + dy * dy > tol2:
                out.append(p)
    if len(out) > 1:
        dx = out[0][0] - out[-1][0]
        dy = out[0][1] - out[-1][1]
        if dx * dx + dy * dy <= tol2:
            out.pop()
    return out


def _inset_convex_poly(poly: Sequence[Vec2], inset: float) -> List[Vec2]:
    """Inset a CCW convex polygon inward by `inset` via exact edge half-plane shifting."""
    n = len(poly)
    if n < 3:
        return list(poly)
    cur = list(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        ex, ey = x1 - x0, y1 - y0
        elen = math.hypot(ex, ey)
        if elen < 1e-9:
            continue
        # Outward normal for CCW polygon is (ey, -ex) / elen
        nx = ey / elen
        ny = -ex / elen
        c = nx * x0 + ny * y0 - inset
        cur = _clip_poly_halfplane(cur, nx, ny, c)
        if len(cur) < 3:
            break
    cur = _dedup_poly(cur, tol=0.05)
    if len(cur) < 3:
        # Fallback: shrink toward centroid so tiny tip cells never vanish
        _, (cx, cy) = _poly_area_and_centroid(poly)
        return [(cx + 0.65 * (p[0] - cx), cy + 0.65 * (p[1] - cy)) for p in poly]
    return cur


def _round_polygon_corners(poly: Sequence[Vec2], corner_radius: float, steps: int = 2) -> List[Vec2]:
    """Softly round sharp inner cell-wall corners to mimic thickened pectin corners."""
    n = len(poly)
    if n < 3 or corner_radius <= 0.0:
        return list(poly)
    out: List[Vec2] = []
    for i in range(n):
        p_prev = poly[(i - 1) % n]
        p_cur = poly[i]
        p_next = poly[(i + 1) % n]
        v1x, v1y = p_prev[0] - p_cur[0], p_prev[1] - p_cur[1]
        v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            out.append(p_cur)
            continue
        d = min(corner_radius, l1 * 0.34, l2 * 0.34)
        a = (p_cur[0] + v1x * (d / l1), p_cur[1] + v1y * (d / l1))
        b = (p_cur[0] + v2x * (d / l2), p_cur[1] + v2y * (d / l2))
        for k in range(steps + 1):
            t = k / steps
            omt = 1.0 - t
            # Quadratic Bezier from a -> p_cur -> b
            qx = omt * omt * a[0] + 2.0 * omt * t * p_cur[0] + t * t * b[0]
            qy = omt * omt * a[1] + 2.0 * omt * t * p_cur[1] + t * t * b[1]
            out.append((qx, qy))
    return _dedup_poly(out, tol=0.15)


def _poly_perimeter(poly: Sequence[Vec2]) -> float:
    n = len(poly)
    if n < 2:
        return 0.0
    return sum(
        math.hypot(poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1])
        for i in range(n)
    )


def _sample_closed_polyline(poly: Sequence[Vec2], s: float) -> Tuple[Vec2, Vec2, Vec2]:
    """Sample closed CCW polyline at arc length s (wraps modulo perimeter).

    Returns (point, unit_tangent, unit_inward_normal).
    """
    n = len(poly)
    seg_lens = [
        math.hypot(poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1])
        for i in range(n)
    ]
    perim = sum(seg_lens)
    if perim < 1e-9:
        return poly[0], (1.0, 0.0), (0.0, 1.0)
    s_mod = s % perim
    acc = 0.0
    for i, sl in enumerate(seg_lens):
        if acc + sl >= s_mod or i == n - 1:
            t = (s_mod - acc) / max(1e-9, sl)
            p0 = poly[i]
            p1 = poly[(i + 1) % n]
            px = p0[0] + t * (p1[0] - p0[0])
            py = p0[1] + t * (p1[1] - p0[1])
            tx = (p1[0] - p0[0]) / max(1e-9, sl)
            ty = (p1[1] - p0[1]) / max(1e-9, sl)
            # Inward normal for CCW polygon is (-ty, tx)
            return (px, py), (tx, ty), (-ty, tx)
        acc += sl
    return poly[0], (1.0, 0.0), (0.0, 1.0)


def _point_in_convex_poly(pt: Vec2, poly: Sequence[Vec2]) -> bool:
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (x1 - x0) * (pt[1] - y0) - (y1 - y0) * (pt[0] - x0) < -1e-6:
            return False
    return True


# =============================================================================
# Spatial-Grid Exact Clipped Voronoi Builder (Pure Python)
# =============================================================================

def _build_voronoi_cells(
    sites: List[Vec2],
    bounds: Tuple[float, float, float, float],
    grid_step: float = 80.0,
    max_search_rings: int = 3,
) -> List[List[Vec2]]:
    """Compute exact 2D Voronoi polygons clipped to `bounds` (xmin, xmax, ymin, ymax)."""
    xmin, xmax, ymin, ymax = bounds
    inv_g = 1.0 / grid_step
    grid: Dict[Tuple[int, int], List[int]] = {}
    for idx, (x, y) in enumerate(sites):
        gx = int(math.floor(x * inv_g))
        gy = int(math.floor(y * inv_g))
        grid.setdefault((gx, gy), []).append(idx)

    polys: List[List[Vec2]] = []
    for idx, (sx, sy) in enumerate(sites):
        gx = int(math.floor(sx * inv_g))
        gy = int(math.floor(sy * inv_g))
        # Local bounding box around site to keep clipping super fast
        r_box = grid_step * max_search_rings
        bx0 = max(xmin, sx - r_box)
        bx1 = min(xmax, sx + r_box)
        by0 = max(ymin, sy - r_box)
        by1 = min(ymax, sy + r_box)
        poly: List[Vec2] = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]

        # Gather candidate neighbors sorted by squared distance for early tightening
        cands: List[Tuple[float, float, float]] = []
        for dx in range(-max_search_rings, max_search_rings + 1):
            for dy in range(-max_search_rings, max_search_rings + 1):
                bucket = grid.get((gx + dx, gy + dy))
                if not bucket:
                    continue
                for j in bucket:
                    if j == idx:
                        continue
                    ox, oy = sites[j]
                    d2 = (ox - sx) ** 2 + (oy - sy) ** 2
                    if d2 > 1e-9:
                        cands.append((d2, ox, oy))
        cands.sort(key=lambda item: item[0])

        max_r2 = 2.0 * r_box * r_box
        for d2, ox, oy in cands:
            # If neighbor is farther than 2 * current max vertex radius, its bisector cannot clip
            if d2 > 4.0 * max_r2 + 1e-6:
                break
            nx = ox - sx
            ny = oy - sy
            mx = 0.5 * (sx + ox)
            my = 0.5 * (sy + oy)
            c = nx * mx + ny * my
            poly = _clip_poly_halfplane(poly, nx, ny, c)
            if len(poly) < 3:
                break
            max_r2 = max((p[0] - sx) ** 2 + (p[1] - sy) ** 2 for p in poly)

        polys.append(_dedup_poly(poly, tol=0.05))
    return polys


def _clip_to_lamina_band(poly: Sequence[Vec2], side: int) -> List[Vec2]:
    """Clip a lamina Voronoi polygon cleanly against the midrib and inner border curves."""
    if len(poly) < 3:
        return []
    _, (cx, cy) = _poly_area_and_centroid(poly)
    u_min = min(p[0] for p in poly)
    u_max = max(p[0] for p in poly)
    u_mid = 0.5 * (u_min + u_max)

    cur = list(poly)
    # Clip against 3 local tangent planes along the inner border and midrib across [u_min, u_max]
    for u_s in (u_min, u_mid, u_max):
        u_c = _clamp(u_s, -LEAF_HALF_LEN_UM + 20.0, LEAF_HALF_LEN_UM - 20.0)
        eps = 8.0
        u0 = max(-LEAF_HALF_LEN_UM + 10.0, u_c - eps)
        u1 = min(LEAF_HALF_LEN_UM - 10.0, u_c + eps)

        # Midrib edge on this side: v = midrib_center(u) + side * midrib_hw(u)
        vm0 = midrib_center_v(u0) + side * midrib_half_width(u0)
        vm1 = midrib_center_v(u1) + side * midrib_half_width(u1)
        # Inner border edge on this side: v = midrib_center(u) + side * (leaf_hw(u) - border_w(u))
        vb0 = midrib_center_v(u0) + side * max(midrib_half_width(u0) + 5.0, leaf_half_width(u0) - border_width(u0))
        vb1 = midrib_center_v(u1) + side * max(midrib_half_width(u1) + 5.0, leaf_half_width(u1) - border_width(u1))

        # Tangent from (u0, v0) to (u1, v1)
        du = u1 - u0
        if du < 1e-6:
            continue

        # Keep side * (v - vm(u)) >= 0  <=>  -side * (v - vm(u)) <= 0
        dv_m = (vm1 - vm0) / du
        # Line: v - vm_c - dv_m * (u - u_c) = 0; outward normal from lamina is (side*dv_m, -side)
        vm_c = 0.5 * (vm0 + vm1)
        nx_m = side * dv_m
        ny_m = -side
        c_m = nx_m * u_c + ny_m * vm_c
        cur = _clip_poly_halfplane(cur, nx_m, ny_m, c_m)
        if len(cur) < 3:
            return []

        # Keep side * (v - vb(u)) <= 0
        dv_b = (vb1 - vb0) / du
        vb_c = 0.5 * (vb0 + vb1)
        nx_b = -side * dv_b
        ny_b = side
        c_b = nx_b * u_c + ny_b * vb_c
        cur = _clip_poly_halfplane(cur, nx_b, ny_b, c_b)
        if len(cur) < 3:
            return []

    return _dedup_poly(cur, tol=0.05)


# =============================================================================
# Data Structures: Chloroplasts, Cells & Leaf Cell Map
# =============================================================================

@dataclass(frozen=True)
class ChloroplastTrackItem:
    """Seeded parameters for ONE chloroplast on a smooth closed cytoplasmic track.

    When `local_loop_uv` is set (used for the hero cell's perinuclear & mid-lumen
    focal-plane chloroplasts), the chloroplast drifts smoothly along a gentle closed
    elliptical/cortical pocket in the hero cell so the 40 um and 20 um hero views
    remain richly composed at every time t (both stills at t=0 and film end t=40s).
    """
    chloro_id: int
    track_idx: int            # 0,1,6=walls; 2,3=outer periclinal; 4,5=inner; 7=hero focal pocket
    s0_um: float              # initial arc-length along track at t=0 (or phase rad for pocket)
    track_len_um: float       # total perimeter of this track
    speed_um_s: float         # signed streaming speed along track (0.8..2.4 um/s)
    osc_amp_um: float         # tiny bounded arc-length oscillation (guaranteed non-overtaking)
    osc_omega: float          # rad/s
    osc_phase: float          # rad
    radial_offset_um: float   # inward offset from rounded inner lumen polygon
    z_base_um: float          # base local Z offset inside cell lumen
    z_amp_um: float           # gentle smooth Z undulation amplitude
    z_omega: float
    z_phase: float
    radius_u_um: float        # major semi-axis (~2.50..3.05 um -> width ~5.0..6.1 um)
    radius_v_um: float        # minor semi-axis (~2.25..2.85 um)
    half_thick_um: float      # lens half-thickness (~1.00..1.25 um -> thick ~2.0..2.5 um)
    tilt_wall_rad: float      # base tilt relative to wall/floor (varied face-on to edge-on)
    tumble_amps: Vec3         # smooth tumble amplitudes (rad)
    tumble_omegas: Vec3       # smooth tumble angular frequencies (rad/s)
    tumble_phases: Vec3       # seeded tumble phases (rad)
    variant: int              # 0..5 prototype index
    color_seed: float         # [0, 1) subtle hue/value seed
    # Optional smooth local drift pocket for hero focal-plane plastids (in leaf-local uv):
    pocket_center_uv: Optional[Vec2] = None
    pocket_rx_um: float = 0.0
    pocket_ry_um: float = 0.0
    pocket_angle_rad: float = 0.0
    base_yaw_rad: float = 0.0
    base_roll_rad: float = 0.0


@dataclass(frozen=True)
class ChloroplastPose:
    """Evaluated 3D pose of ONE chloroplast at time t (in leaf-local u,v,local_z um)."""
    chloro_id: int
    uv: Vec2                  # (u, v) in leaf-local um
    local_z_um: float         # offset along leaf surface normal from leaf_surface_z(u, v)
    tangent_2d: Vec2          # unit streaming direction in (u, v)
    inward_2d: Vec2           # unit inward normal from nearest wall in (u, v)
    euler_local: Vec3         # (rx, ry, rz) gentle tumbling rotation in local tangent frame
    radius_u_um: float
    radius_v_um: float
    half_thick_um: float
    variant: int
    color_seed: float


@dataclass
class MossCell:
    """One botanical cell in the Plagiomnium moss leaf."""
    cell_id: int
    region: str               # "lamina", "juxtacostal", "border", "midrib"
    side: int                 # -1, 0 (midrib), +1
    is_hero: bool
    center_uv: Vec2
    outer_poly: List[Vec2]    # shared Voronoi wall centerline (CCW)
    inner_poly: List[Vec2]    # rounded inner lumen outline (CCW)
    wall_half_thick_um: float # ~1.0 um (total shared wall ~2.0 um)
    dome_height_um: float     # subtle clear pillow dome rise (~2.5..3.5 um)
    area_um2: float
    width_um: float           # minor / characteristic width across cell
    length_um: float          # major / longitudinal span
    min_edge_um: float        # shortest outer wall edge
    stream_dir: int           # +1 CCW or -1 CW cytoplasmic streaming direction
    chloroplast_items: List[ChloroplastTrackItem]
    nucleus_local_uv: Optional[Vec2] = None   # set for hero cell (offset from center_uv)
    nucleus_local_z: float = -0.6
    nucleus_radius_um: float = 4.0            # 8.0 um wide
    _track_polys: Dict[int, List[Vec2]] = field(default_factory=dict, repr=False)

    def chloroplast_poses(self, t: float = 0.0, seed: int = 0) -> List[ChloroplastPose]:
        """Return smooth, collision-free chloroplast poses at time t (seconds)."""
        return move_chloroplasts(self, t=t, seed=seed)


class LeafCellMap:
    """Complete seeded cell map for ONE Plagiomnium moss leaf."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = seed
        self.cells: List[MossCell] = []
        self.hero_cell_id: int = -1
        self._build()
        self._init_hero_transform()

    @property
    def hero_cell(self) -> MossCell:
        return self.cells[self.hero_cell_id]

    def get_cell(self, cell_id: int) -> MossCell:
        return self.cells[cell_id]

    def get_cell_data(self, cell_id: int, t: float = 0.0) -> dict:
        """Convenience accessor: wall outline, centre, and seeded chloroplast positions."""
        c = self.cells[cell_id]
        poses = c.chloroplast_poses(t=t)
        return {
            "cell_id": c.cell_id,
            "region": c.region,
            "is_hero": c.is_hero,
            "center_uv": c.center_uv,
            "outer_wall": c.outer_poly,
            "inner_wall": c.inner_poly,
            "chloroplasts": poses,
        }

    # -------------------------------------------------------------------------
    # Hero-Centered 3D Coordinate Transform (shared by micro_leaf & micro_cell)
    # -------------------------------------------------------------------------

    def _init_hero_transform(self) -> None:
        hu, hv = self.hero_cell.center_uv
        hz = leaf_surface_z(hu, hv)
        tu, tv, n = leaf_surface_frame(hu, hv)
        # Rotate (tu, tv) in-plane by LEAF_INPLANE_ROT_DEG around n
        ang = math.radians(LEAF_INPLANE_ROT_DEG)
        ca, sa = math.cos(ang), math.sin(ang)
        ex = _v3_norm(_v3_add(_v3_mul(tu, ca), _v3_mul(tv, -sa)))
        ey = _v3_norm(_v3_add(_v3_mul(tu, sa), _v3_mul(tv, ca)))
        ez = n
        self._hero_origin_leaf: Vec3 = (hu, hv, hz)
        self._hero_ex: Vec3 = ex
        self._hero_ey: Vec3 = ey
        self._hero_ez: Vec3 = ez

    def leaf_to_hero_3d(self, u: float, v: float, local_z: float = 0.0) -> Vec3:
        """Map leaf-local (u, v, local_z) into hero-centered 3D micrometre space.

        Hero cell center (hu, hv, 0) maps to (0, 0, 0), and the leaf normal at
        the hero cell maps to (0, 0, +1).
        """
        z_surf = leaf_surface_z(u, v)
        if abs(local_z) > 1e-9:
            _, _, n = leaf_surface_frame(u, v)
            p_leaf = (u + n[0] * local_z, v + n[1] * local_z, z_surf + n[2] * local_z)
        else:
            p_leaf = (u, v, z_surf)
        d = _v3_sub(p_leaf, self._hero_origin_leaf)
        return (
            _v3_dot(d, self._hero_ex),
            _v3_dot(d, self._hero_ey),
            _v3_dot(d, self._hero_ez),
        )

    def leaf_vec_to_hero_3d(self, vec_leaf: Vec3) -> Vec3:
        """Rotate a direction vector from leaf-local 3D to hero-centered 3D."""
        return (
            _v3_dot(vec_leaf, self._hero_ex),
            _v3_dot(vec_leaf, self._hero_ey),
            _v3_dot(vec_leaf, self._hero_ez),
        )

    def leaf_frame_in_hero_3d(self, u: float, v: float) -> Tuple[Vec3, Vec3, Vec3]:
        """Return leaf surface tangent frame (tu, tv, n) expressed in hero-centered 3D."""
        tu, tv, n = leaf_surface_frame(u, v)
        return (
            self.leaf_vec_to_hero_3d(tu),
            self.leaf_vec_to_hero_3d(tv),
            self.leaf_vec_to_hero_3d(n),
        )

    def neighbors_within(self, radius_um: float, center_uv: Optional[Vec2] = None) -> List[MossCell]:
        """Return all cells whose center is within `radius_um` of hero cell (or center_uv)."""
        cu, cv = center_uv if center_uv is not None else self.hero_cell.center_uv
        r2 = radius_um * radius_um
        return [
            c for c in self.cells
            if (c.center_uv[0] - cu) ** 2 + (c.center_uv[1] - cv) ** 2 <= r2
        ]

    # -------------------------------------------------------------------------
    # Build Lamina (Relaxed Voronoi), Elongated Border (2-3 rows), & Midrib
    # -------------------------------------------------------------------------

    def _build(self) -> None:
        rng = random.Random(self.seed)
        raw_cells: List[Tuple[str, int, List[Vec2], float]] = []  # (region, side, outer_poly, wall_half_thick)

        # 1. Lamina on both sides (-1 and +1) via relaxed Voronoi
        for side in (-1, 1):
            raw_cells.extend(self._build_lamina_side(side, rng))

        # 2. Differentiated 2-3 cell wide narrow elongated border (limbidium) on both sides
        for side in (-1, 1):
            raw_cells.extend(self._build_border_side(side, rng))

        # 3. Midrib (costa) elongated cells
        raw_cells.extend(self._build_midrib(rng))

        # Globally weld near-coincident vertices (<2.2 um) across all polygons so shared
        # edges remain 100% watertight with zero tiny sliver edges.
        raw_cells = _weld_close_vertices_globally(raw_cells, weld_dist=2.2)

        # Convert to MossCell objects (filtering any degenerate sub-slivers near extreme apex)
        for region, side, outer_poly, wall_ht in raw_cells:
            outer_poly = _ensure_ccw(_dedup_poly(outer_poly, tol=0.15))
            if len(outer_poly) < 3:
                continue
            area, center = _poly_area_and_centroid(outer_poly)
            if area < 95.0:
                continue
            minor_w, major_l = _oriented_width_length(outer_poly)
            if minor_w < 6.0:
                continue
            width_um = minor_w if region in ("border", "midrib", "juxtacostal") else (2.0 * math.sqrt(area / math.pi))
            length_um = major_l

            inset_raw = _inset_convex_poly(outer_poly, wall_ht)
            corner_r = 3.6 if region in ("lamina", "juxtacostal") else 1.6
            inner_poly = _round_polygon_corners(inset_raw, corner_radius=corner_r, steps=2)
            edges = [
                math.hypot(
                    outer_poly[(i + 1) % len(outer_poly)][0] - outer_poly[i][0],
                    outer_poly[(i + 1) % len(outer_poly)][1] - outer_poly[i][1],
                )
                for i in range(len(outer_poly))
            ]
            min_edge = min(edges) if edges else 0.0

            dome_h = (
                rng.uniform(2.6, 3.6) if region in ("lamina", "juxtacostal")
                else (rng.uniform(1.6, 2.3) if region == "border" else rng.uniform(1.4, 2.0))
            )
            stream_dir = rng.choice((-1, 1))
            cell = MossCell(
                cell_id=len(self.cells),
                region=region,
                side=side,
                is_hero=False,
                center_uv=center,
                outer_poly=outer_poly,
                inner_poly=inner_poly,
                wall_half_thick_um=wall_ht,
                dome_height_um=dome_h,
                area_um2=area,
                width_um=width_um,
                length_um=length_um,
                min_edge_um=min_edge,
                stream_dir=stream_dir,
                chloroplast_items=[],
            )
            self.cells.append(cell)

        # Pick the ONE hero cell near HERO_TARGET_UV (prefer 6-sided lamina cell ~48-56 um wide)
        best_id = -1
        best_score = 1e18
        tu, tv = HERO_TARGET_UV
        for c in self.cells:
            if c.region != "lamina":
                continue
            d = math.hypot(c.center_uv[0] - tu, c.center_uv[1] - tv)
            if d > 160.0:
                continue
            side_pen = 0.0 if len(c.outer_poly) == 6 else 45.0
            size_pen = abs(c.width_um - 51.0) * 6.0
            score = d + side_pen + size_pen
            if score < best_score:
                best_score = score
                best_id = c.cell_id

        if best_id < 0:
            # Fallback to nearest lamina cell
            best_id = min(
                (c.cell_id for c in self.cells if c.region == "lamina"),
                key=lambda cid: math.hypot(
                    self.cells[cid].center_uv[0] - tu,
                    self.cells[cid].center_uv[1] - tv,
                ),
            )

        self.hero_cell_id = best_id
        hero = self.cells[best_id]
        hero.is_hero = True
        # Off-centre hero nucleus: hero-3D target (-3.4, -0.8, -0.4) um so at 20 um rest
        # the nucleus sits cleanly left-of-centre with large sharp chloroplasts framing it!
        # Inverse of LEAF_INPLANE_ROT_DEG (128 deg):
        ang_r = math.radians(LEAF_INPLANE_ROT_DEG)
        ca, sa = math.cos(ang_r), math.sin(ang_r)
        tx_h, ty_h = -3.4, -0.8
        hero.nucleus_local_uv = (tx_h * ca + ty_h * sa, -tx_h * sa + ty_h * ca)
        hero.nucleus_local_z = -0.4
        hero.nucleus_radius_um = 4.50  # 9.0 um soft translucent spherical nucleus

        # Seed deterministic chloroplasts for EVERY cell in the leaf
        for c in self.cells:
            c.chloroplast_items = self._seed_chloroplasts_for_cell(c)

    def _build_lamina_side(self, side: int, rng: random.Random) -> List[Tuple[str, int, List[Vec2], float]]:
        """Generate irregular 6-sided relaxed-Voronoi lamina cells, longer beside the midrib."""
        sites: List[Vec2] = []

        # Walk outward in slightly staggered organic columns from the midrib to inner border
        d_col = 18.0
        col_idx = 0
        while d_col < LEAF_MAX_HALF_WIDTH_UM - 26.0:
            # Mid-lamina: ~50 um across (area ~1950 um^2 -> dv ~43.5, du ~44.5).
            # Beside midrib (d_col < 210 um): narrower (~33 um) and longer (~76 um)!
            juxta_f = math.exp(-((d_col - 16.0) / 145.0) ** 2)
            dv = 43.2 - 10.2 * juxta_f
            du = 44.8 + 32.0 * juxta_f

            u_start = -LEAF_HALF_LEN_UM + 45.0 + (0.5 * du if (col_idx % 2 == 1) else 0.0)
            u_cur = u_start
            while u_cur < LEAF_HALF_LEN_UM - 55.0:
                m_hw = midrib_half_width(u_cur)
                l_hw = leaf_half_width(u_cur)
                b_w = border_width(u_cur)
                avail = l_hw - b_w - m_hw
                if avail > 20.0 and d_col < avail - 9.0:
                    ju = rng.uniform(-0.32 * du, 0.32 * du)
                    jv = rng.uniform(-0.32 * dv, 0.32 * dv)
                    su = _clamp(u_cur + ju, -LEAF_HALF_LEN_UM + 35.0, LEAF_HALF_LEN_UM - 45.0)
                    sd = _clamp(d_col + jv, 13.0, max(14.0, avail - 10.0))
                    sv = midrib_center_v(su) + side * (midrib_half_width(su) + sd)
                    sites.append((su, sv))
                u_cur += du * rng.uniform(0.92, 1.08)

            d_col += dv
            col_idx += 1

        bounds = (
            -LEAF_HALF_LEN_UM,
            LEAF_HALF_LEN_UM,
            -LEAF_MAX_HALF_WIDTH_UM - 40.0,
            LEAF_MAX_HALF_WIDTH_UM + 40.0,
        )

        # 3 iterations of damped Lloyd relaxation -> organic 5/6/7-sided polygons,
        # preserving longitudinal elongation beside the midrib without honeycomb regularity.
        for it in range(3):
            polys = _build_voronoi_cells(sites, bounds, grid_step=80.0, max_search_rings=3)
            new_sites: List[Vec2] = []
            for (sx, sy), poly in zip(sites, polys):
                cpoly = _clip_to_lamina_band(poly, side)
                if len(cpoly) < 3:
                    new_sites.append((sx, sy))
                    continue
                _, (cx, cy) = _poly_area_and_centroid(cpoly)
                d_mid = abs(sy - midrib_center_v(sx)) - midrib_half_width(sx)
                juxta_f = math.exp(-(max(0.0, d_mid) / 145.0) ** 2)
                # Gentler u-relaxation beside midrib keeps juxtacostal cells elongated
                alpha_u = (0.48 - 0.30 * juxta_f) if it < 2 else (0.34 - 0.22 * juxta_f)
                alpha_v = 0.56 if it < 2 else 0.42
                nx = sx + alpha_u * (cx - sx)
                ny = sy + alpha_v * (cy - sy)
                # Keep site safely inside lamina band
                m_hw = midrib_half_width(nx)
                l_hw = leaf_half_width(nx)
                b_w = border_width(nx)
                mc = midrib_center_v(nx)
                d_new = (ny - mc) * side - m_hw
                avail = max(16.0, l_hw - b_w - m_hw)
                d_new = _clamp(d_new, 12.0, max(13.0, avail - 9.0))
                new_sites.append((nx, mc + side * (m_hw + d_new)))
            sites = new_sites

        # Final clipped Voronoi polygons
        final_polys = _build_voronoi_cells(sites, bounds, grid_step=85.0, max_search_rings=3)
        out: List[Tuple[str, int, List[Vec2], float]] = []
        for (sx, sy), poly in zip(sites, final_polys):
            cpoly = _clip_to_lamina_band(poly, side)
            if len(cpoly) < 3:
                continue
            _, (cx, cy) = _poly_area_and_centroid(cpoly)
            d_mid = abs(cy - midrib_center_v(cx)) - midrib_half_width(cx)
            region = "juxtacostal" if d_mid < 165.0 else "lamina"
            out.append((region, side, cpoly, 1.0))  # 1.0 um half-wall -> ~2.0 um shared wall
        return out

    def _build_border_side(self, side: int, rng: random.Random) -> List[Tuple[str, int, List[Vec2], float]]:
        """Build 2-3 cell wide narrow, long differentiated border (limbidium) along one margin."""
        # Sample margin centerline as a polyline parameterized by arc-length s
        n_samp = 240
        u_vals = [-LEAF_HALF_LEN_UM + 20.0 + (LEAF_LENGTH_UM - 35.0) * (i / (n_samp - 1)) for i in range(n_samp)]
        inner_pts: List[Vec2] = []
        outer_pts: List[Vec2] = []
        s_vals: List[float] = [0.0]

        for u in u_vals:
            mc = midrib_center_v(u)
            l_hw = leaf_half_width(u)
            b_w = border_width(u)
            m_hw = midrib_half_width(u)
            v_out = mc + side * l_hw
            v_in = mc + side * max(m_hw + 4.0, l_hw - b_w)
            inner_pts.append((u, v_in))
            outer_pts.append((u, v_out))

        for i in range(1, n_samp):
            mx0 = 0.5 * (inner_pts[i - 1][0] + outer_pts[i - 1][0])
            my0 = 0.5 * (inner_pts[i - 1][1] + outer_pts[i - 1][1])
            mx1 = 0.5 * (inner_pts[i][0] + outer_pts[i][0])
            my1 = 0.5 * (inner_pts[i][1] + outer_pts[i][1])
            s_vals.append(s_vals[-1] + math.hypot(mx1 - mx0, my1 - my0))
        s_total = s_vals[-1]

        def map_sw_to_uv(s_val: float, w_val: float) -> Vec2:
            """Map strip coordinates (s in [0, s_total], w in [0, 1]) to leaf (u, v)."""
            s_c = _clamp(s_val, 0.0, s_total)
            w_c = _clamp(w_val, 0.0, 1.0)
            # Binary search s_vals
            lo, hi = 0, n_samp - 1
            while hi - lo > 1:
                mid = (lo + hi) >> 1
                if s_vals[mid] <= s_c:
                    lo = mid
                else:
                    hi = mid
            denom = max(1e-9, s_vals[hi] - s_vals[lo])
            a = (s_c - s_vals[lo]) / denom
            iu = inner_pts[lo][0] + a * (inner_pts[hi][0] - inner_pts[lo][0])
            iv = inner_pts[lo][1] + a * (inner_pts[hi][1] - inner_pts[lo][1])
            ou = outer_pts[lo][0] + a * (outer_pts[hi][0] - outer_pts[lo][0])
            ov = outer_pts[lo][1] + a * (outer_pts[hi][1] - outer_pts[lo][1])
            return (iu + w_c * (ou - iu), iv + w_c * (ov - iv))

        # Work in anisotropic strip coordinates (s, y_strip) where y_strip in [0, Y_STRIP]
        # so isotropic Voronoi cells become narrow (~15-17 um) and long (~105-125 um) in (u, v)!
        Y_STRIP = 330.0  # 3 rows -> row height 110 in strip space, ~110 um along s
        sites_sw: List[Vec2] = []
        s_cur = 35.0
        while s_cur < s_total - 35.0:
            frac = s_cur / s_total
            n_rows = 3 if (0.12 < frac < 0.86) else 2
            ds = rng.uniform(98.0, 128.0)
            for r in range(n_rows):
                w_nom = (r + 0.5) / n_rows
                s_stag = s_cur + (0.48 * ds if (r % 2 == 1) else 0.0)
                if s_stag >= s_total - 15.0:
                    continue
                sy = _clamp((w_nom + rng.uniform(-0.10, 0.10) / n_rows) * Y_STRIP, 18.0, Y_STRIP - 18.0)
                sx = _clamp(s_stag + rng.uniform(-0.22 * ds, 0.22 * ds), 12.0, s_total - 12.0)
                sites_sw.append((sx, sy))
            s_cur += ds

        strip_bounds = (0.0, s_total, 0.0, Y_STRIP)
        # 2 gentle Lloyd passes in strip space for clean irregular elongated hexagons
        for _ in range(2):
            polys_sw = _build_voronoi_cells(sites_sw, strip_bounds, grid_step=130.0, max_search_rings=3)
            nxt: List[Vec2] = []
            for (sx, sy), p in zip(sites_sw, polys_sw):
                if len(p) < 3:
                    nxt.append((sx, sy))
                    continue
                _, (cx, cy) = _poly_area_and_centroid(p)
                nxt.append((sx + 0.45 * (cx - sx), sy + 0.45 * (cy - sy)))
            sites_sw = nxt

        final_sw = _build_voronoi_cells(sites_sw, strip_bounds, grid_step=130.0, max_search_rings=3)
        out: List[Tuple[str, int, List[Vec2], float]] = []
        for p in final_sw:
            if len(p) < 3:
                continue
            uv_poly = [map_sw_to_uv(px, py / Y_STRIP) for (px, py) in p]
            out.append(("border", side, uv_poly, 1.15))  # slightly thicker limbidium walls
        return out

    def _build_midrib(self, rng: random.Random) -> List[Tuple[str, int, List[Vec2], float]]:
        """Build narrow elongated midrib (costa) vascular cells along v ~= midrib_center_v(u)."""
        u_min = -LEAF_HALF_LEN_UM + 25.0
        u_max = LEAF_HALF_LEN_UM - 45.0
        u_span = u_max - u_min
        Y_STRIP = 420.0  # 4 rows across costa -> narrow ~18-24 um x long ~130-170 um

        sites_m: List[Vec2] = []
        u_cur = u_min + 45.0
        while u_cur < u_max - 45.0:
            t = (u_cur + LEAF_HALF_LEN_UM) / LEAF_LENGTH_UM
            n_rows = 4 if t < 0.65 else (3 if t < 0.85 else 2)
            du = rng.uniform(125.0, 165.0)
            for r in range(n_rows):
                w_nom = (r + 0.5) / n_rows
                u_stag = u_cur + (0.48 * du if (r % 2 == 1) else 0.0)
                if u_stag >= u_max - 20.0:
                    continue
                sy = _clamp((w_nom + rng.uniform(-0.09, 0.09) / n_rows) * Y_STRIP, 16.0, Y_STRIP - 16.0)
                sx = _clamp(u_stag + rng.uniform(-0.18 * du, 0.18 * du), u_min + 12.0, u_max - 12.0)
                sites_m.append((sx, sy))
            u_cur += du

        bounds_m = (u_min, u_max, 0.0, Y_STRIP)
        for _ in range(2):
            polys_m = _build_voronoi_cells(sites_m, bounds_m, grid_step=160.0, max_search_rings=3)
            nxt: List[Vec2] = []
            for (sx, sy), p in zip(sites_m, polys_m):
                if len(p) < 3:
                    nxt.append((sx, sy))
                    continue
                _, (cx, cy) = _poly_area_and_centroid(p)
                nxt.append((sx + 0.45 * (cx - sx), sy + 0.45 * (cy - sy)))
            sites_m = nxt

        final_m = _build_voronoi_cells(sites_m, bounds_m, grid_step=160.0, max_search_rings=3)
        out: List[Tuple[str, int, List[Vec2], float]] = []
        for p in final_m:
            if len(p) < 3:
                continue
            uv_poly: List[Vec2] = []
            for px, py in p:
                w = (py / Y_STRIP) * 2.0 - 1.0  # [-1, +1] across midrib
                mc = midrib_center_v(px)
                m_hw = midrib_half_width(px)
                uv_poly.append((px, mc + w * m_hw))
            out.append(("midrib", 0, uv_poly, 1.2))
        return out

    # -------------------------------------------------------------------------
    # Seeded Chloroplast Track Assignment (70..110 per lamina cell, 5..7 um wide)
    # -------------------------------------------------------------------------

    def _seed_chloroplasts_for_cell(self, cell: MossCell) -> List[ChloroplastTrackItem]:
        """Assign 70-110 lush chloroplasts (5-7 um wide) covering side walls plus upper
        and lower periclinal faces, with organic clear gaps and collision-free streaming.
        """
        rng = random.Random(self.seed * 100003 + cell.cell_id * 7919 + 17)
        inner = cell.inner_poly
        perim = _poly_perimeter(inner)
        if perim < 18.0:
            return []

        # Living Plagiomnium cells are crowded: 70..110 chloroplasts per lamina cell!
        # Border and midrib cells stay naturally sparser (~14..26).
        if cell.region in ("lamina", "juxtacostal"):
            size_ratio = _clamp(cell.area_um2 / 1960.0, 0.74, 1.34)
            base_n = int(round(90.0 * size_ratio + rng.uniform(-10.0, 10.0)))
            target_n = int(_clamp(base_n, 70, 110))
            if cell.is_hero:
                target_n = 86  # lush crowded hero cell with clean window for the 8 um nucleus
        elif cell.region == "border":
            target_n = int(_clamp(round(cell.area_um2 / 100.0) + rng.randint(-3, 3), 12, 26))
        else:
            target_n = int(_clamp(round(cell.area_um2 / 150.0) + rng.randint(-3, 3), 10, 22))

        # Stacked/concentric closed streaming lanes across side walls + upper & lower faces:
        #   Track 0: upper anticlinal wall   (r_in=2.7, z=+4.6)
        #   Track 1: lower anticlinal wall   (r_in=2.7, z=-4.6)
        #   Track 2: lower outer periclinal  (r_in=8.2, z=-8.6)
        #   Track 3: upper outer periclinal  (r_in=8.2, z=+8.6)
        #   Track 4: lower inner periclinal  (r_in=13.8, z=-9.6)
        #   Track 5: upper inner periclinal  (r_in=13.8, z=+9.6) -- omitted in hero cell so
        #            the 40 um camera looks cleanly onto the 8 um nucleus while near upper
        #            outer chloroplasts (Track 3) frame the edges in soft bokeh!
        #   Track 6: equatorial mid-wall     (r_in=2.4, z=0.0)  -- extra wall crowding
        if cell.region in ("border", "midrib"):
            tracks_spec = [
                (0, 2.0, +4.8, 0.36, 0.45),
                (1, 2.0, -4.8, 0.36, -0.45),
                (2, 5.4, -8.4, 0.14, -0.10),
                (3, 5.4, +8.4, 0.14, +0.10),
            ]
        elif cell.is_hero:
            # Hero cell uses wall + outer periclinal tracks PLUS 18 dedicated focal-plane
            # perinuclear & mid-lumen chloroplasts (Track 7) arranged for the 40 um and
            # 20 um finale compositions while remaining 100% continuous from 1500 -> 20 um!
            target_n = 72  # + 18 focal-plane hero plastids below -> 90 total (matches neighbors!)
            tracks_spec = [
                (0, 2.6, +5.4, 0.28, 0.42),
                (1, 2.6, -5.4, 0.28, -0.42),
                (6, 2.4,  0.0, 0.16, 0.18),
                (2, 8.2, -9.2, 0.16, -0.10),
                (3, 8.2, +9.2, 0.12, +0.10),
            ]
        else:
            tracks_spec = [
                (0, 2.6, +5.1, 0.21, 0.35),
                (1, 2.6, -5.1, 0.21, -0.35),
                (6, 2.4,  0.0, 0.14, 0.08),
                (2, 8.2, -8.1, 0.16, -0.08),
                (3, 8.2, +8.1, 0.16, +0.08),
                (4, 13.4, -10.9, 0.06, -0.04),
                (5, 13.4, +10.9, 0.06, +0.04),
            ]

        items: List[ChloroplastTrackItem] = []
        base_speed = rng.uniform(1.30, 2.40) * cell.stream_dir  # 1.3..2.4 um/s
        cid = 0

        # Compute actual track perimeters & capacities (chloroplasts 5.0..7.0 um wide -> mean ~5.8 um)
        track_lens: List[float] = []
        track_caps: List[int] = []

        for track_idx, r_in, _, _, _ in tracks_spec:
            t_poly = _inset_convex_poly(cell.outer_poly, cell.wall_half_thick_um + r_in)
            cr = 6.5 if track_idx in (4, 5) else 3.2
            t_poly = _round_polygon_corners(t_poly, corner_radius=cr, steps=3 if track_idx in (4, 5) else 2)
            t_len = _poly_perimeter(t_poly)
            pitch_t = 10.5 if track_idx in (4, 5) else 6.85
            cap = int(t_len // pitch_t) if t_len >= 18.0 else 0
            track_lens.append(t_len)
            track_caps.append(cap)

        # Distribute target_n across tracks proportionally to weights, clamped to capacities
        counts = [0] * len(tracks_spec)
        rem = target_n
        for ti, (_, _, _, wt, _) in enumerate(tracks_spec):
            want = int(round(target_n * wt))
            take = min(want, track_caps[ti], rem)
            counts[ti] = take
            rem -= take

        # Fill any remainder into tracks with spare capacity
        for ti in range(len(tracks_spec)):
            if rem <= 0:
                break
            spare = max(0, track_caps[ti] - counts[ti])
            add = min(spare, rem)
            counts[ti] += add
            rem -= add

        # If a smaller lamina cell is still slightly below 70, pack up to 5.0 um pitch cleanly
        if cell.region in ("lamina", "juxtacostal") and sum(counts) < 70:
            for ti in (0, 1, 2, 3, 6):
                if ti >= len(tracks_spec) or sum(counts) >= 70:
                    break
                if track_lens[ti] >= 12.0:
                    extra_cap = int(track_lens[ti] // 5.05) - counts[ti]
                    if extra_cap > 0:
                        add = min(extra_cap, 70 - sum(counts))
                        counts[ti] += add

        # Place chloroplasts organically along each track (many nearly touching + occasional clear gaps!)
        for ti, (track_idx, r_in, z_base, _, base_tilt) in enumerate(tracks_spec):
            n_k = counts[ti]
            t_len = track_lens[ti]
            if n_k <= 0 or t_len < 6.0:
                continue

            # Plump lens chloroplasts: 5.0 to 7.0 um wide (radii 2.50..3.35 um), 2.0..2.3 um thick
            radii_u = [rng.uniform(2.50, 3.35) for _ in range(n_k)]
            radii_v = [ru * rng.uniform(0.84, 0.94) for ru in radii_u]
            half_th = [rng.uniform(0.95, 1.12) for _ in range(n_k)]

            min_sep_each = 1.15 if track_idx in (4, 5) else 0.85
            sum_diam = sum(2.0 * ru for ru in radii_u)
            if sum_diam + n_k * min_sep_each > t_len * 0.99:
                # Shrink slightly so sum(2*ru + min_sep_each) <= t_len strictly (zero wrap collision!)
                avail_diam = max(0.25 * t_len, t_len * 0.98 - n_k * min_sep_each)
                shrink = min(1.0, avail_diam / max(1e-6, sum_diam))
                radii_u = [ru * shrink for ru in radii_u]
                radii_v = [rv * shrink for rv in radii_v]
                sum_diam = sum(2.0 * ru for ru in radii_u)

            need_total = sum_diam + n_k * min_sep_each
            slack_total = max(0.0, t_len - need_total)
            # Clumpy organic gap distribution: most adjacent plastids nearly touching, with a few
            # natural clear gaps letting sunlit gold/green shine through!
            raw_w = [
                (rng.uniform(2.2, 4.8) if rng.random() < 0.18 else rng.uniform(0.10, 0.65))
                for _ in range(n_k)
            ]
            sum_w = sum(raw_w)
            gaps = [min_sep_each + slack_total * (w / sum_w) for w in raw_w]
            min_gap = min(gaps)

            # Bounded oscillation amplitude < 12% of slack -> impossible to ever overtake!
            max_osc = min(0.28, max(0.0, (min_gap - min_sep_each) * 0.12))

            s_offset = rng.uniform(0.0, t_len)
            s_acc = s_offset
            speed_factor = {0: 1.00, 1: 0.92, 6: 0.96, 2: 0.80, 3: 0.82, 4: 0.68, 5: 0.70}.get(track_idx, 0.85)
            v_track = base_speed * speed_factor

            for k in range(n_k):
                ru = radii_u[k]
                rv = radii_v[k]
                ht = half_th[k]
                if k > 0:
                    s_acc += radii_u[k - 1] + gaps[k - 1] + ru

                z_b = z_base + rng.uniform(-0.18, 0.18)
                if cell.is_hero and track_idx == 4:
                    # Cleanly below hero nucleus bottom (-0.5 - 4.0 = -4.5 -> z ~= -10.9 is >5 um clear!)
                    z_b = -10.9 + rng.uniform(-0.12, 0.12)

                items.append(
                    ChloroplastTrackItem(
                        chloro_id=cid,
                        track_idx=track_idx,
                        s0_um=s_acc % t_len,
                        track_len_um=t_len,
                        speed_um_s=v_track,
                        osc_amp_um=rng.uniform(0.0, max_osc),
                        osc_omega=rng.uniform(0.25, 0.65),
                        osc_phase=rng.uniform(0.0, 2.0 * math.pi),
                        radial_offset_um=r_in + rng.uniform(-0.20, 0.20),
                        z_base_um=z_b,
                        z_amp_um=rng.uniform(0.16, 0.42),
                        z_omega=rng.uniform(0.18, 0.45),
                        z_phase=rng.uniform(0.0, 2.0 * math.pi),
                        radius_u_um=ru,
                        radius_v_um=rv,
                        half_thick_um=ht,
                        tilt_wall_rad=base_tilt + rng.uniform(-0.20, 0.20),
                        tumble_amps=(
                            rng.uniform(0.08, 0.24),
                            rng.uniform(0.10, 0.26),
                            rng.uniform(0.08, 0.20),
                        ),
                        tumble_omegas=(
                            rng.uniform(0.18, 0.42),
                            rng.uniform(0.15, 0.38),
                            rng.uniform(0.20, 0.45),
                        ),
                        tumble_phases=(
                            rng.uniform(0.0, 2.0 * math.pi),
                            rng.uniform(0.0, 2.0 * math.pi),
                            rng.uniform(0.0, 2.0 * math.pi),
                        ),
                        variant=rng.randint(0, 5),
                        color_seed=rng.random(),
                    )
                )
                cid += 1

        # Hero cell focal-plane & perinuclear showcase cluster (Track 7: 18 plump 5-6 um lenses
        # grouped naturally around the off-centre nucleus and across the 40 um / 20 um fields,
        # varied from face-on to edge-on tilt, drifting gently in smooth local closed orbits so
        # every time t (t=0 stills AND t=33..45s film end) holds >=5 sharp at 20 um and >=14 at 40 um!)
        if cell.is_hero:
            ang_r = math.radians(LEAF_INPLANE_ROT_DEG)
            ca, sa = math.cos(ang_r), math.sin(ang_r)
            cu, cv = cell.center_uv

            def hero_xy_to_uv(hx: float, hy: float) -> Vec2:
                return (cu + hx * ca + hy * sa, cv - hx * sa + hy * ca)

            # Carefully choreographed natural focal-plane & depth-layered hero plastids:
            # (hero_x, hero_y, z_um, ru, rv, ht, tilt_x_deg, tilt_y_deg, yaw_deg, rx_drift, ry_drift)
            # Nucleus sits at hero (-3.4, -0.8, -0.4), radius 4.50 um (9.0 um diameter).
            # Calm, visible cytoplasmic drift over the 7 s stay inside the cell (t=39..46 s);
            # every plastid stays >= 0.55 um clear of the nucleus and collision-free across t=0..46 s!
            hero_showcase = [
                # --- 20 um finale stars (sharp around off-centre 9 um nucleus, varied face-on to edge-on!) ---
                (+4.4, +3.0, +1.2, 2.75, 2.46, 1.16,  14.0,  -8.0,  25.0, 0.55, 0.45),  # face-on, upper-right of nucleus
                (+4.4, -3.4, -1.0, 2.75, 2.44, 1.15,  52.0,  18.0, -35.0, 0.55, 0.45),  # oblique, lower-right of nucleus
                (+9.4, +0.0, +0.4, 2.75, 2.46, 1.18,  76.0, -14.0,  62.0, 0.55, 0.45),  # edge-on plump lens, right!
                (+1.2, +6.0, -1.9, 2.65, 2.38, 1.12,  28.0,  22.0, 110.0, 0.50, 0.40),  # tilted upper-center (in 20um!)
                (-10.1, +3.2, +2.3, 2.68, 2.40, 1.14,  66.0,  10.0, -70.0, 0.50, 0.40), # edge-on framing left of nucleus
                (-9.5, -7.2, -2.0, 2.70, 2.38, 1.12,  22.0, -25.0,  45.0, 0.60, 0.45),  # lower-left framing nucleus
                (+2.0, -6.0, +2.6, 2.68, 2.40, 1.14,  58.0, -12.0, 145.0, 0.50, 0.40),  # lower-center companion (in 20um!)
                (+9.2, +5.8, -2.2, 2.75, 2.44, 1.15,  18.0,  32.0, -15.0, 0.55, 0.45),  # upper-right overlapping 20 um corner
                # --- 40 um mid-field sharp & slightly-soft depth companions ---
                (+14.4, +4.4, +2.6, 2.80, 2.48, 1.16,  34.0, -20.0,  80.0, 0.65, 0.45),
                (+14.2, -5.8, -2.2, 2.80, 2.46, 1.15,  78.0,  12.0,  15.0, 0.65, 0.45), # edge-on lens mid-right
                (-12.1, -0.8, -2.2, 2.70, 2.38, 1.12,  20.0,  15.0, -50.0, 0.50, 0.35), # face-on mid-left (cleanly clear!)
                (-12.0, +9.6, -2.6, 2.75, 2.42, 1.14,  58.0, -18.0, 125.0, 0.65, 0.45),
                (-8.8, -10.6, +2.2, 2.75, 2.42, 1.14,  42.0,  26.0, -95.0, 0.50, 0.35),
                (+5.6, +11.6, +2.2, 2.80, 2.48, 1.16,  68.0,  -8.0,  40.0, 0.65, 0.45),
                (-4.8, +12.6, -2.8, 2.75, 2.44, 1.14,  24.0,  18.0, 160.0, 0.60, 0.45),
                (+5.4, -12.6, -2.8, 2.80, 2.46, 1.15,  52.0, -22.0, -30.0, 0.60, 0.45),
                # --- Soft deeper background plastids behind nucleus/right for rich layered depth ---
                (+2.4, +0.6, -10.4, 2.85, 2.50, 1.16,  16.0,  14.0,  55.0, 0.85, 0.60),
                (-5.4, +3.6, -10.8, 2.80, 2.48, 1.15,  38.0, -16.0, -40.0, 0.85, 0.60),
            ]
            for idx_h, (hx, hy, hz, ru, rv, ht, tx_d, ty_d, yaw_d, drx, dry) in enumerate(hero_showcase):
                p_uv = hero_xy_to_uv(hx, hy)
                # Calm, visible cytoplasmic drift (~0.38..0.60 um/s, ~10-14 s smooth period)
                perim_p = math.pi * (3.0 * (drx + dry) - math.sqrt((3.0 * drx + dry) * (drx + 3.0 * dry)))
                spd = rng.uniform(0.38, 0.60) * (1.0 if (idx_h % 2 == 0) else -1.0)
                items.append(
                    ChloroplastTrackItem(
                        chloro_id=cid,
                        track_idx=7,
                        s0_um=rng.uniform(0.0, 2.0 * math.pi),
                        track_len_um=max(2.5, perim_p),
                        speed_um_s=spd,
                        osc_amp_um=0.0,
                        osc_omega=0.0,
                        osc_phase=0.0,
                        radial_offset_um=0.0,
                        z_base_um=hz,
                        z_amp_um=rng.uniform(0.16, 0.30),
                        z_omega=rng.uniform(0.18, 0.36),
                        z_phase=rng.uniform(0.0, 2.0 * math.pi),
                        radius_u_um=ru,
                        radius_v_um=rv,
                        half_thick_um=ht,
                        tilt_wall_rad=math.radians(tx_d),
                        tumble_amps=(
                            rng.uniform(0.08, 0.16),
                            rng.uniform(0.08, 0.16),
                            rng.uniform(0.06, 0.14),
                        ),
                        tumble_omegas=(
                            rng.uniform(0.16, 0.34),
                            rng.uniform(0.14, 0.30),
                            rng.uniform(0.18, 0.36),
                        ),
                        tumble_phases=(
                            rng.uniform(0.0, 2.0 * math.pi),
                            rng.uniform(0.0, 2.0 * math.pi),
                            rng.uniform(0.0, 2.0 * math.pi),
                        ),
                        variant=idx_h % 6,
                        color_seed=rng.random(),
                        pocket_center_uv=p_uv,
                        pocket_rx_um=drx,
                        pocket_ry_um=dry,
                        pocket_angle_rad=rng.uniform(0.0, math.pi),
                        base_yaw_rad=math.radians(yaw_d),
                        base_roll_rad=math.radians(ty_d),
                    )
                )
                cid += 1

        return items


# =============================================================================
# Motion Hook: Smooth, Collision-Free Cytoplasmic Streaming Along Cell Walls
# =============================================================================

def _get_track_polygon(cell: MossCell, track_idx: int) -> List[Vec2]:
    """Per-instance cached smooth rounded closed track polygon inside `cell` for `track_idx`.

    Stored directly on each MossCell instance (never a module-level id(cell) dict) so
    rebuilding LeafCellMap in the same process can never hit a recycled memory address.
    """
    cached = cell._track_polys.get(track_idx)
    if cached is not None:
        return cached
    if cell.region in ("border", "midrib"):
        r_in = 2.0 if track_idx in (0, 1) else 5.4
    else:
        r_map = {0: 2.6, 1: 2.6, 6: 2.4, 2: 8.2, 3: 8.2, 4: 13.4, 5: 13.4}
        r_in = r_map.get(track_idx, 2.6)
    cr = 6.5 if track_idx in (4, 5) else 3.2
    poly = _inset_convex_poly(cell.outer_poly, cell.wall_half_thick_um + r_in)
    poly = _round_polygon_corners(poly, corner_radius=cr, steps=3 if track_idx in (4, 5) else 2)
    cell._track_polys[track_idx] = poly
    return poly


def move_chloroplasts(cell: MossCell, t: float, seed: int = 0) -> List[ChloroplastPose]:
    """Evaluate smooth, collision-free streaming poses for all chloroplasts in `cell`.

    Chloroplasts stream slowly along the cell walls (~1.1 to 2.7 um/s) in the
    cell's seeded cyclosis direction with gentle, continuous 3-axis tumbling.
    Deterministic from (cell, seed, t), C-infinity smooth in t, zero jumps, and
    guaranteed non-overtaking along each closed track.
    """
    seed_phase = (seed * 1.61803398875) % (2.0 * math.pi)
    poses: List[ChloroplastPose] = []

    for it in cell.chloroplast_items:
        ax, ay, az = it.tumble_amps
        ox, oy, oz = it.tumble_omegas
        px, py, pz = it.tumble_phases

        # Gentle smooth Z undulation (zero offset at t=0)
        dz = it.z_amp_um * (
            math.sin(it.z_omega * t + it.z_phase + seed_phase)
            - math.sin(it.z_phase + seed_phase)
        )
        local_z = it.z_base_um + dz

        if it.pocket_center_uv is not None:
            # Smooth closed local orbital drift around the hero perinuclear / focal pocket
            omega_p = (2.0 * math.pi * it.speed_um_s) / max(4.0, it.track_len_um)
            phi = it.s0_um + omega_p * t
            lx = it.pocket_rx_um * (math.cos(phi) - math.cos(it.s0_um))
            ly = it.pocket_ry_um * (math.sin(phi) - math.sin(it.s0_um))
            cp, sp = math.cos(it.pocket_angle_rad), math.sin(it.pocket_angle_rad)
            uv = (
                it.pocket_center_uv[0] + lx * cp - ly * sp,
                it.pocket_center_uv[1] + lx * sp + ly * cp,
            )
            # Fixed oriented tangent (base_yaw_rad) so each plastid keeps its distinct tilt + gentle tumble
            tang = (math.cos(it.base_yaw_rad), math.sin(it.base_yaw_rad))
            inward = (-tang[1], tang[0])
            rx = it.tilt_wall_rad + ax * math.sin(ox * t + px + seed_phase)
            ry = it.base_roll_rad + ay * math.sin(oy * t + py + seed_phase * 0.7)
            rz = az * math.sin(oz * t + pz + seed_phase * 1.3)
        else:
            track_poly = _get_track_polygon(cell, it.track_idx)
            osc = it.osc_amp_um * math.sin(it.osc_omega * t + it.osc_phase + seed_phase)
            osc0 = it.osc_amp_um * math.sin(it.osc_phase + seed_phase)
            s = (it.s0_um + it.speed_um_s * t + (osc - osc0)) % max(1e-6, it.track_len_um)

            pt, tang, inward = _sample_closed_polyline(track_poly, s)
            r_breath = 0.08 * (
                math.sin(it.z_omega * 0.85 * t + it.z_phase + seed_phase)
                - math.sin(it.z_phase + seed_phase)
            )
            uv = (pt[0] + inward[0] * r_breath, pt[1] + inward[1] * r_breath)
            rx = it.tilt_wall_rad + ax * math.sin(ox * t + px + seed_phase)
            ry = ay * math.sin(oy * t + py + seed_phase * 0.7)
            rz = az * math.sin(oz * t + pz + seed_phase * 1.3)

        poses.append(
            ChloroplastPose(
                chloro_id=it.chloro_id,
                uv=uv,
                local_z_um=local_z,
                tangent_2d=tang,
                inward_2d=inward,
                euler_local=(rx, ry, rz),
                radius_u_um=it.radius_u_um,
                radius_v_um=it.radius_v_um,
                half_thick_um=it.half_thick_um,
                variant=it.variant,
                color_seed=it.color_seed,
            )
        )

    return poses


def drifting_specks_at_time(
    cell: MossCell,
    t: float = 0.0,
    count: int = 38,
    seed: int = DEFAULT_SEED,
) -> List[Tuple[Vec2, float, float, float]]:
    """Return seeded small drifting specks inside `cell`: (uv, local_z_um, radius_um, shade_seed).

    Few, tiny (0.3 to 0.8 um diameter -> 0.15 to 0.40 um radius), drifting smoothly.
    """
    rng = random.Random(seed * 31337 + cell.cell_id * 997 + 101)
    inner = _inset_convex_poly(cell.outer_poly, cell.wall_half_thick_um + 2.2)
    us = [p[0] for p in inner]
    vs = [p[1] for p in inner]
    u0, u1 = min(us), max(us)
    v0, v1 = min(vs), max(vs)

    nuc_u = cell.center_uv[0] + (cell.nucleus_local_uv[0] if cell.nucleus_local_uv else 0.0)
    nuc_v = cell.center_uv[1] + (cell.nucleus_local_uv[1] if cell.nucleus_local_uv else 0.0)
    nuc_z = cell.nucleus_local_z
    nuc_r = cell.nucleus_radius_um + 0.8

    specks: List[Tuple[Vec2, float, float, float]] = []
    attempts = 0
    while len(specks) < count and attempts < count * 16:
        attempts += 1
        pu = rng.uniform(u0, u1)
        pv = rng.uniform(v0, v1)
        if not _point_in_convex_poly((pu, pv), inner):
            continue
        pz = rng.uniform(-7.5, 7.5)
        if cell.is_hero:
            dn = math.sqrt((pu - nuc_u) ** 2 + (pv - nuc_v) ** 2 + (pz - nuc_z) ** 2)
            if dn < nuc_r:
                continue
        rad = rng.uniform(0.15, 0.40)  # 0.30 to 0.80 um diameter!
        amp_u = rng.uniform(0.3, 1.1)
        amp_v = rng.uniform(0.3, 1.1)
        amp_z = rng.uniform(0.2, 0.7)
        om = rng.uniform(0.15, 0.55)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        du = amp_u * (math.sin(om * t + ph) - math.sin(ph))
        dv = amp_v * (math.cos(om * 0.87 * t + ph * 1.3) - math.cos(ph * 1.3))
        dz = amp_z * (math.sin(om * 0.73 * t + ph * 0.7) - math.sin(ph * 0.7))
        specks.append(((pu + du, pv + dv), pz + dz, rad, rng.random()))
    return specks


# =============================================================================
# Standalone Validation & Metrics Report (`python3 src/micro_cells.py`)
# =============================================================================

def verify_leaf_map(seed: int = DEFAULT_SEED) -> dict:
    import time
    t0 = time.perf_counter()
    leaf = LeafCellMap(seed=seed)
    dt = time.perf_counter() - t0

    by_reg: Dict[str, List[MossCell]] = {}
    for c in leaf.cells:
        by_reg.setdefault(c.region, []).append(c)

    lam = by_reg.get("lamina", [])
    jux = by_reg.get("juxtacostal", [])
    brd = by_reg.get("border", [])
    mid = by_reg.get("midrib", [])
    lam_all = lam + jux

    mean_w_all = sum(c.width_um for c in leaf.cells) / len(leaf.cells)
    mean_w_lam = sum(c.width_um for c in lam) / max(1, len(lam))
    mean_w_jux = sum(c.width_um for c in jux) / max(1, len(jux))
    mean_l_jux = sum(c.length_um for c in jux) / max(1, len(jux))
    mean_w_brd = sum(c.width_um for c in brd) / max(1, len(brd))
    mean_l_brd = sum(c.length_um for c in brd) / max(1, len(brd))

    # Wall thickness & smallest wall gap (minimum inner lumen span & minimum shared wall thickness)
    smallest_wall_thick = min(2.0 * c.wall_half_thick_um for c in leaf.cells)
    smallest_lumen_span = min(
        min(
            max(p[0] for p in c.inner_poly) - min(p[0] for p in c.inner_poly),
            max(p[1] for p in c.inner_poly) - min(p[1] for p in c.inner_poly),
        )
        for c in leaf.cells
    )
    smallest_edge = min(c.min_edge_um for c in lam_all)

    # Chloroplasts per cell (lamina/juxtacostal and overall)
    ch_lam = [len(c.chloroplast_items) for c in lam_all]
    ch_all = [len(c.chloroplast_items) for c in leaf.cells]
    total_chloroplasts = sum(ch_all)

    hero = leaf.hero_cell
    hero_sides = len(hero.outer_poly)

    # Test motion hook on hero cell across t = 0..20 s (dt = 0.25 s)
    min_pair_sep = 1e9
    max_step_dist = 0.0
    speeds = [abs(it.speed_um_s) for it in hero.chloroplast_items]
    prev_poses: Optional[List[ChloroplastPose]] = None
    min_nuc_clear = 999.0
    cu_h, cv_h = hero.center_uv
    nuc_3d = leaf.leaf_to_hero_3d(
        cu_h + (hero.nucleus_local_uv[0] if hero.nucleus_local_uv else 0.0),
        cv_h + (hero.nucleus_local_uv[1] if hero.nucleus_local_uv else 0.0),
        hero.nucleus_local_z,
    )
    for step in range(185):  # t = 0.00 .. 46.00 s in 0.25 s steps (full 46 s film!)
        t_cur = step * 0.25
        poses = move_chloroplasts(hero, t=t_cur, seed=seed)
        # Pairwise 3D surface-to-surface clearance (ellipsoid-approximated using avg radius)
        for i in range(len(poses)):
            pi = poses[i]
            p3 = leaf.leaf_to_hero_3d(pi.uv[0], pi.uv[1], pi.local_z_um)
            dn = math.dist(p3, nuc_3d) - hero.nucleus_radius_um - 0.5 * (pi.radius_u_um + pi.radius_v_um)
            if dn < min_nuc_clear:
                min_nuc_clear = dn
            for j in range(i + 1, len(poses)):
                pj = poses[j]
                du = pi.uv[0] - pj.uv[0]
                dv = pi.uv[1] - pj.uv[1]
                dz = pi.local_z_um - pj.local_z_um
                # Normalized ellipsoid distance: < 1 means overlap
                r_xy = 0.5 * (pi.radius_u_um + pi.radius_v_um) + 0.5 * (pj.radius_u_um + pj.radius_v_um)
                r_z = pi.half_thick_um + pj.half_thick_um
                d_norm = math.sqrt((du * du + dv * dv) / (r_xy * r_xy) + (dz * dz) / (r_z * r_z))
                if d_norm < min_pair_sep:
                    min_pair_sep = d_norm
        if prev_poses is not None:
            for p0, p1 in zip(prev_poses, poses):
                d_step = math.sqrt(
                    (p1.uv[0] - p0.uv[0]) ** 2
                    + (p1.uv[1] - p0.uv[1]) ** 2
                    + (p1.local_z_um - p0.local_z_um) ** 2
                )
                if d_step > max_step_dist:
                    max_step_dist = d_step
        prev_poses = poses

    # Hero-frame framing check for 1.5 mm (1543 x 868 um)
    dew_hero = leaf.leaf_to_hero_3d(DEW_DROP_UV[0], DEW_DROP_UV[1], 0.0)
    mid_near = leaf.leaf_to_hero_3d(hero.center_uv[0], midrib_center_v(hero.center_uv[0]), 0.0)
    edge_near = leaf.leaf_to_hero_3d(
        hero.center_uv[0],
        midrib_center_v(hero.center_uv[0]) - leaf_half_width(hero.center_uv[0]),
        0.0,
    )

    print("=" * 76)
    print(f"PLAGIOMNIUM MOSS LEAF CELL MAP (seed={seed}, built in {dt:.2f}s)")
    print("=" * 76)
    print(f"Total cell count        : {len(leaf.cells):,} "
          f"(lamina={len(lam)}, juxtacostal={len(jux)}, border={len(brd)}, midrib={len(mid)})")
    print(f"Mean cell width         : lamina={mean_w_lam:.2f} um | juxtacostal={mean_w_jux:.2f} um "
          f"(len={mean_l_jux:.1f} um, aspect={mean_l_jux/max(1.0,mean_w_jux):.2f})")
    print(f"Border cells (2-3 rows) : width={mean_w_brd:.2f} um, length={mean_l_brd:.1f} um "
          f"(aspect={mean_l_brd/max(1.0,mean_w_brd):.2f}) | overall mean width={mean_w_all:.2f} um")
    print(f"Smallest wall gap       : wall thickness={smallest_wall_thick:.2f} um | "
          f"min lumen span={smallest_lumen_span:.2f} um | min lamina wall edge={smallest_edge:.2f} um")
    print(f"Chloroplasts per cell   : lamina min={min(ch_lam)}, mean={sum(ch_lam)/len(ch_lam):.1f}, "
          f"max={max(ch_lam)} | total leaf chloroplasts={total_chloroplasts:,}")
    print(f"Hero cell               : id={hero.cell_id}, sides={hero_sides}, "
          f"center_uv=({hero.center_uv[0]:.1f}, {hero.center_uv[1]:.1f}) um, "
          f"width={hero.width_um:.1f} um, chloroplasts={len(hero.chloroplast_items)}, nuc_diam={2*hero.nucleus_radius_um:.1f} um")
    print(f"Motion hook (t=0..46s)  : speed={min(speeds):.2f}..{max(speeds):.2f} um/s | "
          f"max step/0.25s={max_step_dist:.3f} um | min 3D sep={min_pair_sep:.3f} | min nuc clear={min_nuc_clear:+.2f} um")
    print(f"Hero-frame landmarks    : midrib=({mid_near[0]:+.0f}, {mid_near[1]:+.0f}) um | "
          f"edge=({edge_near[0]:+.0f}, {edge_near[1]:+.0f}) um | "
          f"dew=({dew_hero[0]:+.0f}, {dew_hero[1]:+.0f}, z={dew_hero[2]:+.0f}) um")
    print("=" * 76)

    return {
        "cell_count": len(leaf.cells),
        "mean_width_lamina": mean_w_lam,
        "smallest_wall_gap": smallest_wall_thick,
        "min_lumen_span": smallest_lumen_span,
        "chloroplasts_per_cell_lamina": (min(ch_lam), sum(ch_lam) / len(ch_lam), max(ch_lam)),
        "min_pair_sep": min_pair_sep,
    }


if __name__ == "__main__":
    verify_leaf_map()
