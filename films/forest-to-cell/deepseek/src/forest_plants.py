"""Low forest-floor plants + young trees near the dive target (numpy only).

Three low plant kinds (fern-like, shrub-like, grass/sedge), 0.3-0.9 m tall,
instanced at 2-4 plants/m^2 near the target tapering out to 80 m, plus young
conifers 1-4 m high outside the 5 m camera track.  Geometry is low-poly with
vertex colours (linear RGB) for material `ValleyPlants` / `ValleyNeedles`.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import forest_valley as fv


def _quad_tri(P, faces, cols, p0, p1, p2, p3, c):
    i0 = len(P)
    P.extend([p0, p1, p2, p3])
    faces.append((i0, i0 + 1, i0 + 2)); cols.append(c)
    faces.append((i0, i0 + 2, i0 + 3)); cols.append(c)


def _mesh(P, faces, cols):
    V = np.array(P, dtype=np.float64)
    T = np.array(faces, dtype=np.int32)
    C = np.array(cols, dtype=np.float32)
    return V, T, C


def fern_mesh(seed=1):
    rng = np.random.default_rng(seed)
    P, F, C = [], [], []
    nfr = 8
    c_base = np.array([0.026, 0.050, 0.022])
    c_tip = np.array([0.070, 0.112, 0.040])
    for i in range(nfr):
        az = 2.0 * math.pi * (i + rng.uniform(-0.18, 0.18)) / nfr
        L = rng.uniform(0.48, 0.68)
        wmax = rng.uniform(0.065, 0.095)
        ca, sa = math.cos(az), math.sin(az)
        stations = []
        nseg = 4
        for k in range(nseg + 1):
            s = k / nseg
            # arch up then droop: height ~0.50 m at mid, tips lower
            r = L * s
            z = 0.03 + 1.32 * s * (1.25 - 1.15 * s) * rng.uniform(0.9, 1.1)
            w = wmax * (math.sin(math.pi * min(1.0, s * 0.95 + 0.05)) ** 0.75)
            if k == 0:
                w = 0.012
            if k == nseg:
                w = 0.004
            stations.append((r, z, w, ca, sa))
        for k in range(nseg):
            r0, z0, w0, ca0, sa0 = stations[k]
            r1, z1, w1, ca1, sa1 = stations[k + 1]
            # lateral direction perpendicular to frond azimuth
            lx, ly = -sa, ca
            p0 = (ca * r0 - lx * w0, sa * r0 - ly * w0, z0)
            p1 = (ca * r0 + lx * w0, sa * r0 + ly * w0, z0)
            p2 = (ca * r1 + lx * w1, sa * r1 + ly * w1, z1)
            p3 = (ca * r1 - lx * w1, sa * r1 - ly * w1, z1)
            t = (k + 0.5) / nseg
            col = c_base * (1.0 - t) + c_tip * t
            _quad_tri(P, F, C, p0, p1, p2, p3, col)
    return _mesh(P, F, C)


def shrub_mesh(seed=2):
    rng = np.random.default_rng(seed)
    P, F, C = [], [], []
    c_stem = np.array([0.040, 0.058, 0.030])
    c_leaf = np.array([0.032, 0.066, 0.024])
    c_leaf2 = np.array([0.062, 0.095, 0.032])
    nb = 9
    for i in range(nb):
        az = 2.0 * math.pi * (i + rng.uniform(-0.25, 0.25)) / nb
        L = rng.uniform(0.55, 0.95)
        tilt = rng.uniform(0.45, 0.95)
        ca, sa = math.cos(az), math.sin(az)
        # woody stem as narrow triangle-strip quad
        dx = ca * math.cos(tilt); dy = sa * math.cos(tilt); dz = math.sin(tilt)
        w = 0.018
        lx, ly = -sa, ca
        base = np.array([0.0, 0.0, 0.0])
        mid = base + np.array([dx, dy, dz]) * L * 1.05
        p0 = (0.0 - lx * w, 0.0 - ly * w, 0.0)
        p1 = (0.0 + lx * w, 0.0 + ly * w, 0.0)
        p2 = (mid[0] + lx * w * 0.5, mid[1] + ly * w * 0.5, mid[2])
        p3 = (mid[0] - lx * w * 0.5, mid[1] - ly * w * 0.5, mid[2])
        _quad_tri(P, F, C, p0, p1, p2, p3, c_stem)
        # leaf clusters along the upper 65% of the branch
        for j in range(3):
            tt = 0.35 + 0.27 * j + rng.uniform(-0.06, 0.06)
            cen = base + np.array([dx, dy, dz]) * L * tt
            rr = rng.uniform(0.06, 0.13) * (1.05 - 0.25 * j)
            az2 = az + rng.uniform(-1.3, 1.3)
            ux, uy = math.cos(az2), math.sin(az2)
            vx, vy = -uy, ux
            a = cen + np.array([ux * rr, uy * rr, 0.03])
            b = cen + np.array([vx * rr * 0.6, vy * rr * 0.6, 0.09])
            c = cen + np.array([-ux * rr, -uy * rr, 0.02])
            d = cen + np.array([-vx * rr * 0.6, -vy * rr * 0.6, 0.07])
            col = c_leaf * (0.65 + 0.6 * rng.random()) + c_leaf2 * rng.uniform(0.1, 0.5)
            _quad_tri(P, F, C, tuple(a), tuple(b), tuple(c), tuple(d), col)
    return _mesh(P, F, C)


def sedge_mesh(seed=3):
    rng = np.random.default_rng(seed)
    P, F, C = [], [], []
    c0 = np.array([0.050, 0.076, 0.025])
    c1 = np.array([0.110, 0.140, 0.052])
    nb = 15
    for i in range(nb):
        az = 2.0 * math.pi * (i + rng.uniform(-0.3, 0.3)) / nb
        L = rng.uniform(0.30, 0.55)
        bend = rng.uniform(0.18, 0.55)
        ca, sa = math.cos(az), math.sin(az)
        lx, ly = -sa, ca
        stations = []
        nseg = 3
        wbase = rng.uniform(0.010, 0.016)
        for k in range(nseg + 1):
            s = k / nseg
            r = L * bend * s * s
            z = L * (s - 0.18 * s * s)
            w = wbase * (1.0 - 0.85 * s)
            stations.append((r, z, w))
        for k in range(nseg):
            r0, z0, w0 = stations[k]
            r1, z1, w1 = stations[k + 1]
            p0 = (ca * r0 - lx * w0, sa * r0 - ly * w0, z0)
            p1 = (ca * r0 + lx * w0, sa * r0 + ly * w0, z0)
            p2 = (ca * r1 + lx * w1, sa * r1 + ly * w1, z1)
            p3 = (ca * r1 - lx * w1, sa * r1 - ly * w1, z1)
            t = (k + 0.5) / nseg
            col = c0 * (1.0 - t) + c1 * t
            _quad_tri(P, F, C, p0, p1, p2, p3, col)
    return _mesh(P, F, C)


def sapling_mesh(seed=4):
    rng = np.random.default_rng(seed)
    P, F, C = [], [], []
    c_trunk = np.array([0.070, 0.052, 0.034])
    c_g0 = np.array([0.024, 0.052, 0.022])
    c_g1 = np.array([0.060, 0.100, 0.036])
    # 3-sided trunk from z=0 to z=0.62 m
    nside = 3
    ring0 = []
    ring1 = []
    for i in range(nside):
        az = 2 * math.pi * i / nside
        ring0.append((0.022 * math.cos(az), 0.022 * math.sin(az), 0.0))
        ring1.append((0.012 * math.cos(az), 0.012 * math.sin(az), 0.62))
    for i in range(nside):
        a = ring0[i]; b = ring0[(i + 1) % nside]
        c = ring1[(i + 1) % nside]; d = ring1[i]
        _quad_tri(P, F, C, a, b, c, d, c_trunk)
    # 4 tiers of drooping conifer skirts (single triangles, open cone)
    tiers = [(0.18, 0.36, 0.18), (0.32, 0.36, 0.22),
             (0.48, 0.32, 0.18), (0.64, 0.24, 0.14)]
    for ti, (z0, r, h) in enumerate(tiers):
        ns = 7
        azoff = rng.uniform(0, 2 * math.pi)
        apex = (rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015), z0 + h)
        ring = []
        for k in range(ns):
            az = azoff + 2 * math.pi * k / ns
            rr = r * rng.uniform(0.82, 1.12)
            zz = z0 - rng.uniform(0.0, 0.06) + 0.08 * math.sin(az * 2.0 + ti)
            ring.append((rr * math.cos(az), rr * math.sin(az), zz))
        col = c_g0 * (0.65 + 0.25 * ti / 3.0) + c_g1 * (0.25 + 0.3 * ti / 3.0)
        for k in range(ns):
            a = apex; b = ring[k]; c = ring[(k + 1) % ns]
            idx = len(P)
            P.extend([a, b, c])
            F.append((idx, idx + 1, idx + 2))
            C.append(col * rng.uniform(0.85, 1.1))
    return _mesh(P, F, C)


PLANT_KINDS = ("fern", "shrub", "sedge")


def build_protos():
    return {
        "fern": fern_mesh(1),
        "shrub": shrub_mesh(2),
        "sedge": sedge_mesh(3),
    }


def sapling_proto():
    return sapling_mesh(4)


def _path_dist_min(x, y, pp):
    return float(np.min(np.hypot(pp[:, 0] - x, pp[:, 1] - y)))


def plant_instances(seed=9001, path_pts=None, stream_b_fn=None):
    """Return list of dicts kind,x,y,z,yaw,scale,height,tint for plants within
    80 m of target: ~3.2/m^2 <=30 m, 1.8 30-50 m, 0.7 50-80 m."""
    rng = np.random.default_rng(seed)
    if path_pts is None:
        path_pts = fv.path_points()
    pp = np.asarray(path_pts, dtype=np.float64)[:, :2]
    # sample area density rings
    zones = [(0.0, 30.0, 3.2), (30.0, 50.0, 1.8), (50.0, 80.0, 0.7)]
    base_heights = {"fern": 0.50, "shrub": 0.72, "sedge": 0.45}
    out = []
    for r0, r1, dens in zones:
        area = math.pi * (r1 * r1 - r0 * r0)
        n = int(round(area * dens))
        rr = np.sqrt(rng.uniform(r0 * r0, r1 * r1, n))
        th = rng.uniform(0.0, 2.0 * math.pi, n)
        xs = rr * np.cos(th); ys = rr * np.sin(th)
        # exclude camera track 3.5 m, stream ribbon, tiny centre
        ok = np.hypot(xs, ys) > 0.7
        if stream_b_fn is not None:
            a, b = fv.xy_to_ab(xs, ys)
            sb = stream_b_fn(a)
            ok &= np.abs(b - sb) > 2.6
        for k in range(n):
            if not ok[k]:
                continue
            x = float(xs[k]); y = float(ys[k])
            dmin = 1e9
            for p in pp:
                d = math.hypot(x - p[0], y - p[1])
                if d < dmin:
                    dmin = d
                    if dmin < 3.5:
                        break
            if dmin < 3.5:
                continue
            kind = PLANT_KINDS[int(rng.integers(0, 3))]
            # choose base kind distribution ~ 40% fern, 28% shrub, 32% sedge
            u = rng.random()
            kind = "fern" if u < 0.40 else ("shrub" if u < 0.68 else "sedge")
            bh = base_heights[kind]
            target_h = rng.uniform(0.32, 0.86)
            sc = target_h / bh
            z = float(fv.height(x, y)) - 0.015
            tint = (rng.uniform(0.82, 1.16), rng.uniform(0.90, 1.18),
                    rng.uniform(0.75, 1.12))
            out.append(dict(kind=kind, x=x, y=y, z=z,
                            yaw=float(rng.uniform(0.0, 360.0)),
                            scale=float(sc), height=float(target_h),
                            tint=tint))
    return out


def sapling_instances(forest, seed=9002, count=260, max_r=80.0,
                      path_pts=None):
    """Young conifers 1-4 m high within max_r of target, outside 5 m track."""
    rng = np.random.default_rng(seed)
    if path_pts is None:
        path_pts = fv.path_points()
    pp = np.asarray(path_pts, dtype=np.float64)[:, :2]
    # spatial hash of existing tree trunks near the target
    fx = forest["x"]; fy = forest["y"]
    near = np.nonzero(np.hypot(fx, fy) < max_r + 2.0)[0]
    cells = {}
    for i in near:
        key = (int(fx[i] // 4.0), int(fy[i] // 4.0))
        cells.setdefault(key, []).append(i)
    out = []
    tries = 0
    while len(out) < count and tries < count * 40:
        tries += 1
        r = math.sqrt(rng.uniform(2.0 * 2.0, max_r * max_r))
        th = rng.uniform(0.0, 2.0 * math.pi)
        x = r * math.cos(th); y = r * math.sin(th)
        if any(math.hypot(x - p[0], y - p[1]) < 5.0 for p in pp):
            continue
        a, b = fv.xy_to_ab(x, y)
        if abs(b - fv._stream_b(a)) < 2.8:
            continue
        # avoid existing trunks within 1.2 m
        key = (int(x // 4.0), int(y // 4.0))
        bad = False
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for i in cells.get((key[0] + di, key[1] + dj), ()):
                    if math.hypot(fx[i] - x, fy[i] - y) < 1.2:
                        bad = True; break
                if bad:
                    break
            if bad:
                break
        if bad:
            continue
        h = float(np.exp(rng.uniform(math.log(1.0), math.log(4.0))))
        z = float(fv.height(x, y)) - 0.02
        tint = (rng.uniform(0.85, 1.10), rng.uniform(0.92, 1.15),
                rng.uniform(0.80, 1.08))
        out.append(dict(x=x, y=y, z=z, yaw=float(rng.uniform(0.0, 360.0)),
                        scale=float(h), height=float(h), tint=tint))
    return out


if __name__ == "__main__":
    protos = build_protos()
    for k, (V, T, C) in protos.items():
        print("plant %-5s tris=%d verts=%d height=%.2f m"
              % (k, len(T), len(V), float(V[:, 2].max())))
    V, T, C = sapling_proto()
    print("sapling tris=%d verts=%d height=%.2f m" % (len(T), len(V), float(V[:, 2].max())))
    F = fv.build_forest(verbose=False)
    pl = plant_instances(path_pts=fv.path_points(), stream_b_fn=fv._stream_b)
    from collections import Counter
    cnt = Counter(p["kind"] for p in pl)
    r = np.hypot([p["x"] for p in pl], [p["y"] for p in pl])
    heights = np.array([p["height"] for p in pl])
    print("plants", len(pl), dict(cnt), "density <=30m",
          round(float((r <= 30).sum() / (math.pi * 30 * 30)), 2),
          "/m2  30-50m", round(float(((r > 30) & (r <= 50)).sum() /
                                      (math.pi * (50 * 50 - 30 * 30))), 2),
          " 50-80m", round(float((r > 50).sum() /
                                  (math.pi * (80 * 80 - 50 * 50))), 2),
          "height range", round(float(heights.min()), 2), round(float(heights.max()), 2))
    sap = sapling_instances(F, path_pts=fv.path_points())
    hs = np.array([s["height"] for s in sap])
    print("saplings", len(sap), "height range", round(float(hs.min()), 2),
          round(float(hs.max()), 2))
