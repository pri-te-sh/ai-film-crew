"""NumPy geometry -> Blender meshes for the moss leaf and hero cell.

All coordinates are micrometres, origin at the hero cell centre.  Geometry
is generated from the single seeded map in micro_cells.py and merged into a
small number of numpy-built meshes (fast foreach_set upload).
"""

from __future__ import annotations

import math

import bpy
import numpy as np

import micro_cells as mc

STREAM_RADIUS = 180.0   # cells near the hero whose plastids stream on frames


# ----------------------------------------------------------------------------
# Mesh helpers
# ----------------------------------------------------------------------------
def _mesh_from_tris(name, verts, tris, material=None, smooth=True,
                    point_attrs=None, uvs=None):
    """Create a Blender mesh object from (N,3) verts and (M,3) triangles.

    point_attrs: optional {name: (N,4) float array} -> FLOAT_COLOR point
    attributes for the shader.
    """
    verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
    tris = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    nv = len(verts)
    nf = len(tris)
    mesh = bpy.data.meshes.new(name)
    if nv == 0 or nf == 0:
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    mesh.vertices.add(nv)
    mesh.vertices.foreach_set("co", verts.ravel())
    loops = tris.ravel()
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops)
    mesh.polygons.add(nf)
    starts = (np.arange(nf, dtype=np.int32) * 3)
    totals = np.full(nf, 3, dtype=np.int32)
    mesh.polygons.foreach_set("loop_start", starts)
    mesh.polygons.foreach_set("loop_total", totals)
    mesh.polygons.foreach_set("use_smooth", np.full(nf, bool(smooth), dtype=bool))
    if point_attrs:
        for aname, arr in point_attrs.items():
            a = mesh.color_attributes.new(aname, "FLOAT_COLOR", "POINT")
            a.data.foreach_set("color",
                               np.ascontiguousarray(arr, dtype=np.float32).reshape(-1))
    if uvs is not None:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_arr = np.ascontiguousarray(uvs, dtype=np.float32).reshape(-1, 2)
        loop_uv = uv_arr[tris.ravel()].reshape(-1)
        uv_layer.data.foreach_set("uv", loop_uv)
    mesh.update(calc_edges=False)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)
    return obj


def _combine(parts):
    vs = []
    ts = []
    off = 0
    for v, t in parts:
        if len(v) == 0 or len(t) == 0:
            continue
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    return np.vstack(vs), np.vstack(ts)


def _sphere_template(n_seg, n_ring, lens_exp=None):
    """UV sphere (or superellipsoid lens if lens_exp) poles on +z/-z."""
    verts = [(0.0, 0.0, 1.0)]
    for k in range(1, n_ring):
        theta = math.pi * k / n_ring
        z = math.cos(theta)
        r = math.sin(theta)
        for j in range(n_seg):
            phi = 2.0 * math.pi * j / n_seg
            verts.append((r * math.cos(phi), r * math.sin(phi), z))
    south = len(verts)
    verts.append((0.0, 0.0, -1.0))
    verts = np.asarray(verts, dtype=np.float64)
    if lens_exp is not None:
        rr = np.sqrt(verts[:, 0] ** 2 + verts[:, 1] ** 2)
        rr = np.clip(rr, 0.0, 1.0)
        zz = np.sign(verts[:, 2]) * np.maximum(0.0, 1.0 - rr ** lens_exp) ** (1.0 / lens_exp)
        zz[0] = 1.0
        zz[-1] = -1.0
        verts[:, 2] = zz
    tris = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((0, 1 + j, 1 + jn))
    for k in range(n_ring - 2):
        up = 1 + k * n_seg
        lo = 1 + (k + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((up + j, lo + j, up + jn))
            tris.append((up + jn, lo + j, lo + jn))
    last = 1 + (n_ring - 2) * n_seg
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((south, last + jn, last + j))
    return verts, np.asarray(tris, dtype=np.int32)


_LENS_TEMPLATES = {}


def _lens_template(n_seg, n_ring):
    key = (n_seg, n_ring)
    if key not in _LENS_TEMPLATES:
        tv, tt = _sphere_template(n_seg, n_ring, lens_exp=2.6)
        uv = np.empty((len(tv), 4), dtype=np.float64)
        uv[:, 0] = tv[:, 0] * 0.5 + 0.5
        uv[:, 1] = tv[:, 1] * 0.5 + 0.5
        uv[:, 2] = tv[:, 2] * 0.5 + 0.5
        uv[:, 3] = 1.0
        _LENS_TEMPLATES[key] = (tv, tt, uv)
    return _LENS_TEMPLATES[key]


def _cell_chloro_local(ch, template, template_uv):
    tv, tt, uv = template
    m = len(ch["pos"])
    local = tv[None, :, :] * ch["semi"][:, None, :]           # (M,V,3)
    semi = ch["semi"]
    a = semi[:, 0]
    x = local[:, :, 0].copy()
    y = local[:, :, 1].copy()
    z = local[:, :, 2].copy()

    # slight bend of the disc (banana-like oval)
    bend = ch["bend"]
    mb = np.abs(bend) > 1e-9
    if np.any(mb):
        xx = x[mb] / a[mb, None]
        y[mb] = y[mb] + (bend[mb, None] * a[mb, None]) * (xx * xx - 0.25) * 0.55

    # dividing dumbbells: pinch waist in y and z, stretch x a little
    pinch = ch["pinch"]
    mp = pinch > 1e-9
    if np.any(mp):
        xx = x[mp] / (a[mp, None] * 1.03)
        waist = 1.0 - pinch[mp, None] * np.exp(-(xx / 0.34) ** 2)
        y[mp] = y[mp] * waist
        z[mp] = z[mp] * waist
        x[mp] = x[mp] * 1.04

    # subtle irregular outline modulation in xy
    amp = ch["irr_amp"]
    phi = np.arctan2(y / np.maximum(semi[:, 1:2], 1e-6),
                     x / np.maximum(semi[:, 0:1], 1e-6))
    mod = 1.0 + amp[:, None] * (0.6 * np.sin(2.0 * phi + ch["irr_ph1"][:, None])
                                + 0.4 * np.cos(3.0 * phi + ch["irr_ph2"][:, None]))
    x = x * mod
    y = y * mod
    local = np.stack([x, y, z], axis=-1)

    v = len(tv)
    loco = np.tile(uv[None, :, :], (m, 1, 1))
    loco[:, :, 3] = ch["seed"][:, None]
    tint = np.ones((m, v, 4), dtype=np.float64)
    tint[:, :, :3] = ch["tint"][:, None, :]
    return local, loco, tint


def _lod_for_cell(cell, lod):
    if lod == "leaf":
        return _lens_template(8, 4)
    if cell.get("is_hero"):
        return _lens_template(64, 20)
    return _lens_template(24, 12)


def _build_chloro_state(cells, lod="leaf", stream_radius=STREAM_RADIUS):
    """Build chloroplast arrays + streaming state (t=0 positions)."""
    vparts = []
    tparts = []
    tint_parts = []
    loco_parts = []
    stream_cells = []
    off_v = 0
    off_t = 0
    for c in cells:
        ch = c["chloro"]
        m = len(ch["pos"])
        if m == 0:
            continue
        tpl = _lod_for_cell(c, lod)
        tv, tt, uv = tpl
        nv = len(tv)
        nf = len(tt)
        local, loco, tint = _cell_chloro_local(ch, tpl, uv)
        world = np.einsum("mij,mvj->mvi", ch["rot"], local) + ch["pos"][:, None, :]
        tv_flat = world.reshape(-1, 3)
        tt_flat = (tt[None, :, :] + (np.arange(m, dtype=np.int32) * nv)[:, None, None]).reshape(-1, 3)
        vparts.append(tv_flat)
        tparts.append(tt_flat + off_v)
        tint_parts.append(tint.reshape(-1, 4))
        loco_parts.append(loco.reshape(-1, 4))
        v0 = off_v
        v1 = off_v + m * nv
        if np.linalg.norm(c["center"]) <= stream_radius:
            stream_cells.append({
                "cell": c,
                "v0": v0,
                "v1": v1,
                "local": local,       # (M,V,3)
                "m": m,
                "nv": nv,
            })
        off_v = v1
        off_t += m * nf
    if not vparts:
        verts = np.zeros((0, 3))
        tris = np.zeros((0, 3), dtype=np.int32)
        attrs = {}
    else:
        verts = np.vstack(vparts)
        tris = np.vstack(tparts)
        attrs = {
            "tint": np.vstack(tint_parts),
            "loco": np.vstack(loco_parts),
        }
    state = {
        "verts0": verts,
        "stream_cells": stream_cells,
        "cell_count": len(cells),
        "chloroplasts": sum(len(c["chloro"]["pos"]) for c in cells),
    }
    return verts, tris, attrs, state


def update_chloro_object(obj, state, t):
    """Update chloroplast mesh vertices for streamed cells at time t."""
    coords = state["verts0"].copy()
    shift = state.get("surf_shift")
    for sc in state["stream_cells"]:
        c = sc["cell"]
        pos, rot = mc.stream_cell(c, t)
        if shift is not None:
            pos = pos.copy()
            pos[:, 2] += (_moss_leaf_height(pos[:, 0], pos[:, 1], shift)
                          - mc.leaf_z(pos[:, 0], pos[:, 1]))
        world = np.einsum("mij,mvj->mvi", rot, sc["local"]) + pos[:, None, :]
        coords[sc["v0"]:sc["v1"]] = world.reshape(-1, 3)
    mesh = obj.data
    mesh.vertices.foreach_set("co", np.ascontiguousarray(coords, dtype=np.float32).ravel())
    mesh.update(calc_edges=False)


# ----------------------------------------------------------------------------
# Leaf cell pillow + wall geometry
# ----------------------------------------------------------------------------
def _pillow_arrays(cells):
    vparts = []
    tparts = []
    off = 0
    for c in cells:
        poly = mc._inset_polygon(c["outline"], mc.PILLOW_INSET)
        if poly is None:
            continue
        n = len(poly)
        area, center = mc._poly_area_centroid(poly)
        if area <= 0:
            continue
        mid = center + 0.56 * (poly - center)
        pts = []
        pts.append([center[0], center[1], 0.0])
        for p in mid:
            pts.append([p[0], p[1], 0.0])
        for p in poly:
            pts.append([p[0], p[1], 0.0])
        pts = np.asarray(pts, dtype=np.float64)
        pts[0, 2] = mc.leaf_z(pts[0, 0], pts[0, 1]) + mc.CELL_HALF + mc.DOME_H
        pts[1:1 + n, 2] = mc.leaf_z(pts[1:1 + n, 0], pts[1:1 + n, 1]) + \
            mc.CELL_HALF + mc.DOME_H * (1.0 - 0.56 ** 2)
        pts[1 + n:1 + 2 * n, 2] = mc.leaf_z(pts[1 + n:, 0], pts[1 + n:, 1]) + mc.CELL_HALF
        ci = 0
        mi = lambda j: 1 + j
        oi = lambda j: 1 + n + j
        tris = []
        for j in range(n):
            jn = (j + 1) % n
            tris.append((ci, mi(j), mi(jn)))
            tris.append((mi(j), oi(j), oi(jn)))
            tris.append((mi(j), oi(jn), mi(jn)))
        tris = np.asarray(tris, dtype=np.int32)
        vparts.append(pts)
        tparts.append(tris + off)
        off += len(pts)
    if not vparts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    return np.vstack(vparts), np.vstack(tparts)


def _ray_polygon(center, angle, poly):
    d = np.array([math.cos(angle), math.sin(angle)])
    best_t = None
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12:
            continue
        t = ((a[0] - center[0]) * e[1] - (a[1] - center[1]) * e[0]) / den
        u = ((a[0] - center[0]) * d[1] - (a[1] - center[1]) * d[0]) / den
        if t > 0 and -1e-6 <= u <= 1.0 + 1e-6:
            if best_t is None or t < best_t:
                best_t = t
    if best_t is None:
        return center + d * 0.1
    return center + d * best_t


def _profile_arrays(cells, offsets, zs, z_extra=0.0, wall_t_attr=False):
    """Wall ribbon around each cell for a list of inward offsets."""
    vparts = []
    tparts = []
    wtparts = []
    off = 0
    nloops = len(offsets)
    for c in cells:
        outline = c["outline"]
        center = c["center"]
        n = len(outline)
        ang = np.arctan2(outline[:, 1] - center[1], outline[:, 0] - center[0])
        v = np.zeros((nloops * n, 3))
        wt = np.zeros(nloops * n)
        ok = True
        for k, (d, zoff) in enumerate(zip(offsets, zs)):
            poly = outline if d <= 1e-9 else mc._inset_polygon(outline, d)
            if poly is None:
                ok = False
                break
            for j in range(n):
                p = _ray_polygon(center, ang[j], poly)
                idx = k * n + j
                v[idx, 0] = p[0]
                v[idx, 1] = p[1]
                v[idx, 2] = mc.leaf_z(p[0], p[1]) + mc.CELL_HALF + zoff + z_extra
                wt[idx] = min(1.0, d / max(mc.PILLOW_INSET, 1e-6))
        if not ok:
            continue
        tris = []
        for k in range(nloops - 1):
            a0 = k * n
            b0 = (k + 1) * n
            for j in range(n):
                jn = (j + 1) % n
                tris.append((a0 + j, a0 + jn, b0 + j))
                tris.append((a0 + jn, b0 + jn, b0 + j))
        tris = np.asarray(tris, dtype=np.int32)
        vparts.append(v)
        tparts.append(tris + off)
        wtparts.append(wt)
        off += len(v)
    if not vparts:
        z3 = np.zeros((0, 3))
        if wall_t_attr:
            return z3, np.zeros((0, 3), dtype=np.int32), np.zeros(0)
        return z3, np.zeros((0, 3), dtype=np.int32)
    v = np.vstack(vparts)
    t = np.vstack(tparts)
    if wall_t_attr:
        return v, t, np.concatenate(wtparts)
    return v, t


def _corner_discs(cells):
    """Thicker rounded wall knobs at shared cell vertices (wall_t=0 core)."""
    seen = {}
    for c in cells:
        for p in c["outline"]:
            key = (int(round(p[0] * 20.0)), int(round(p[1] * 20.0)))
            if key not in seen:
                seen[key] = p
    if not seen:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), np.zeros(0)
    n_seg = 12
    radii = [1.9, 1.05]
    heights = [0.55, 1.18]
    vparts = []
    tparts = []
    wtparts = []
    off = 0
    for p in seen.values():
        x0, y0 = p
        v = []
        wt = []
        z0 = float(mc.leaf_z(x0, y0)) + mc.CELL_HALF
        # center apex
        v.append([x0, y0, z0 + 1.42])
        wt.append(0.04)
        for r, h in zip(radii, heights):
            for j in range(n_seg):
                a = 2.0 * math.pi * j / n_seg
                xx = x0 + r * math.cos(a)
                yy = y0 + r * math.sin(a)
                v.append([xx, yy, float(mc.leaf_z(xx, yy)) + mc.CELL_HALF + h])
                wt.append(0.42 if r > 1.5 else 0.12)
        v = np.asarray(v, dtype=np.float64)
        wt = np.asarray(wt)
        tris = []
        outer0 = 1
        inner0 = 1 + n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((0, inner0 + j, inner0 + jn))
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((outer0 + j, inner0 + jn, inner0 + j))
            tris.append((outer0 + j, outer0 + jn, inner0 + jn))
        tris = np.asarray(tris, dtype=np.int32)
        vparts.append(v)
        tparts.append(tris + off)
        wtparts.append(wt)
        off += len(v)
    return np.vstack(vparts), np.vstack(tparts), np.concatenate(wtparts)


def _hash2(x, y, seed=0.0):
    return math.sin(x * 0.137 + y * 0.211 + seed) * 0.5 + \
        math.cos(x * 0.091 - y * 0.173 + 2.3 * seed) * 0.5


def _deformed_outline(cell, hero=False):
    """Cell-view wall centreline: shared bowed sides (up to 1.5 um) and
    rounded irregular corners, consistent between neighbouring cells."""
    poly = cell["outline"]
    n = len(poly)
    pts = []
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        d = b - a
        if (d[0] < 0) or (d[0] == 0 and d[1] < 0):
            d = -d
        L = max(float(np.linalg.norm(d)), 1e-6)
        dn = d / L
        nrm = np.array([-dn[1], dn[0]])
        mid = 0.5 * (a + b)
        # deterministic shared bow amplitude, up to ~1.4 um; identical for
        # both cells sharing the edge (hero included) so walls meet cleanly
        h = _hash2(mid[0], mid[1], 0.7)
        amp = 1.15
        bow = amp * h
        # shared vertex jitter (rounded coordinates -> shared by neighbours)
        va = np.array([_hash2(round(a[0], 1), round(a[1], 1), 1.1),
                       _hash2(round(a[0], 1), round(a[1], 1), 2.7)]) * 0.55
        vb = np.array([_hash2(round(b[0], 1), round(b[1], 1), 1.1),
                       _hash2(round(b[0], 1), round(b[1], 1), 2.7)]) * 0.55
        for t in (0.0, 0.33, 0.67):
            p = a + (b - a) * t
            p = p + (1 - t) * va + t * vb
            p = p + nrm * (bow * math.sin(math.pi * t))
            pts.append(p)
    return np.asarray(pts, dtype=float)


def _profile_arrays_radial(center, outline, offsets, zs, half_w,
                           z_extra=0.0, wall_t_attr=False):
    """Star-shaped wall loop resampling for the deformed outline.

    Wall bands widen at polygon corners (no separate knob discs).
    """
    n = len(outline)
    rel = outline - center
    r = np.maximum(np.linalg.norm(rel, axis=1), 1e-6)
    # outline samples come in triples per edge (vertex, 1/3, 2/3)
    widen = np.ones(n)
    widen[0::3] = 1.65
    widen[1::3] = 1.15
    widen[2::3] = 1.15
    v = np.zeros((len(offsets) * n, 3))
    wt = np.zeros(len(offsets) * n)
    for k, (d, zoff) in enumerate(zip(offsets, zs)):
        fac = np.maximum(0.04, 1.0 - (d * widen) / r)
        p = center[None, :] + rel * fac[:, None]
        idx = slice(k * n, (k + 1) * n)
        v[idx, 0] = p[:, 0]
        v[idx, 1] = p[:, 1]
        v[idx, 2] = mc.leaf_z(p[:, 0], p[:, 1]) + mc.CELL_HALF + zoff + z_extra
        wt[idx] = min(1.0, d / max(half_w, 1e-6))
    tris = []
    for k in range(len(offsets) - 1):
        a0 = k * n
        b0 = (k + 1) * n
        for j in range(n):
            jn = (j + 1) % n
            tris.append((a0 + j, a0 + jn, b0 + j))
            tris.append((a0 + jn, b0 + jn, b0 + j))
    tris = np.asarray(tris, dtype=np.int32)
    if wall_t_attr:
        return v, tris, wt
    return v, tris


def _corner_discs_radius(centers, radius=1.9, n_seg=16, z_extra=0.0, cell_view=False):
    vparts, tparts, wtparts = [], [], []
    off = 0
    radii = [radius, radius * 0.55]
    heights = [0.55, 1.18]
    for (x0, y0) in centers:
        v, wt = [], []
        z0 = float(mc.leaf_z(x0, y0)) + mc.CELL_HALF
        v.append([x0, y0, z0 + 1.42 + z_extra])
        wt.append(0.06)
        for r, h in zip(radii, heights):
            for j in range(n_seg):
                a = 2.0 * math.pi * j / n_seg
                xx = x0 + r * math.cos(a)
                yy = y0 + r * math.sin(a)
                v.append([xx, yy, float(mc.leaf_z(xx, yy)) + mc.CELL_HALF + h + z_extra])
                wt.append(0.42 if r > radius * 0.8 else 0.14)
        v = np.asarray(v, dtype=np.float64)
        wt = np.asarray(wt)
        tris = []
        outer0 = 1
        inner0 = 1 + n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((0, inner0 + j, inner0 + jn))
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((outer0 + j, inner0 + jn, inner0 + j))
            tris.append((outer0 + j, outer0 + jn, inner0 + jn))
        tris = np.asarray(tris, dtype=np.int32)
        vparts.append(v)
        tparts.append(tris + off)
        wtparts.append(wt)
        off += len(v)
    if not vparts:
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32),
                np.zeros(0))
    return np.vstack(vparts), np.vstack(tparts), np.concatenate(wtparts)


def _wall_arrays(cells, cell_view=False):
    """Body (wall_t attribute), bright edge lines and dark seams."""
    if not cell_view:
        bv, bt, bwt = _profile_arrays(
            cells, [0.0, 0.5, 1.15, mc.PILLOW_INSET],
            [1.35, 1.27, 0.68, 0.06], wall_t_attr=True)
        c_pts = {}
        for c in cells:
            for p in c["outline"]:
                c_pts[(int(round(p[0] * 20.0)), int(round(p[1] * 20.0)))] = p
        cv, ct, cwt = _corner_discs_radius(list(c_pts.values()), radius=1.9)
        ev, et = _profile_arrays(cells, [1.06, mc.PILLOW_INSET], [0.36, 0.14],
                                 z_extra=0.05)
        sv, st = _profile_arrays(cells, [0.0, 0.15], [1.38, 1.37], z_extra=0.02)
    else:
        bparts, btparts, bwparts = [], [], []
        eparts, etparts = [], []
        sparts, stparts, swt_parts = [], [], []
        off_b = 0
        off_e = 0
        off_s = 0
        for c in cells:
            ol = _deformed_outline(c, hero=c.get("is_hero", False))
            h = _hash2(c["center"][0], c["center"][1], 4.1)
            wf = 1.0 + 0.10 * max(-1.0, min(1.0, h))   # width +-10 %
            hw = mc.PILLOW_INSET * wf
            center = c["center"]
            bv, bt, bwt = _profile_arrays_radial(
                center, ol, [0.0, 0.42 * wf, 1.05 * wf, hw],
                [1.35, 1.27, 0.68, 0.06], hw, wall_t_attr=True)
            ev, et = _profile_arrays_radial(
                center, ol, [1.06 * wf, hw], [0.36, 0.14], hw, z_extra=0.05)
            sv, st, swt = _profile_arrays_radial(
                center, ol, [0.0, 0.22], [1.38, 1.37], hw, z_extra=0.02,
                wall_t_attr=True)
            bparts.append(bv); btparts.append(bt + off_b); bwparts.append(bwt)
            off_b += len(bv)
            eparts.append(ev); etparts.append(et + off_e); off_e += len(ev)
            sparts.append(sv); stparts.append(st + off_s); off_s += len(sv)
            swt_parts.append(np.clip(swt * hw / 0.22, 0.0, 1.0))
        body_v = np.vstack(bparts) if bparts else np.zeros((0, 3))
        body_t = np.vstack(btparts) if btparts else np.zeros((0, 3), dtype=np.int32)
        body_wt = np.concatenate(bwparts) if bwparts else np.zeros(0)
        wall_t = np.ones((len(body_v), 4), dtype=np.float64)
        wall_t[:, 0] = body_wt
        wall_t[:, 1] = body_wt
        wall_t[:, 2] = body_wt
        edge_v = np.vstack(eparts) if eparts else np.zeros((0, 3))
        edge_t = np.vstack(etparts) if etparts else np.zeros((0, 3), dtype=np.int32)
        seam_v = np.vstack(sparts) if sparts else np.zeros((0, 3))
        seam_t = np.vstack(stparts) if stparts else np.zeros((0, 3), dtype=np.int32)
        seam_wt = np.ones((len(seam_v), 4), dtype=np.float64)
        if swt_parts:
            sw = np.concatenate(swt_parts)
            seam_wt[:, 0] = sw
            seam_wt[:, 1] = sw
            seam_wt[:, 2] = sw
        return {
            "body": (body_v, body_t, {"wall_t": wall_t}),
            "edge": (edge_v, edge_t, None),
            "seam": (seam_v, seam_t, {"wall_t": seam_wt}),
        }
    if len(bv) and len(cv):
        body_v = np.vstack([bv, cv])
        body_t = np.vstack([bt, ct + len(bv)])
        body_wt = np.concatenate([bwt, cwt])
    else:
        body_v, body_t, body_wt = bv, bt, bwt
    wall_t = np.ones((len(body_v), 4), dtype=np.float64)
    wall_t[:, 0] = body_wt
    wall_t[:, 1] = body_wt
    wall_t[:, 2] = body_wt
    return {
        "body": (body_v, body_t, {"wall_t": wall_t}),
        "edge": (ev, et, None),
        "seam": (sv, st, None),
    }


# ----------------------------------------------------------------------------
# Hero cell actors
# ----------------------------------------------------------------------------
def _nucleus_arrays(nucleus):
    tv, tt = _sphere_template(64, 32)
    rad = nucleus["radius"]
    scale = np.array(nucleus.get("scale", mc.NUC_SCALE), dtype=float).copy()
    scale[2] *= 1.10
    ux, uy, uz = tv[:, 0], tv[:, 1], tv[:, 2]
    lump = (1.0 + 0.035 * np.sin(2.3 * ux + 0.7) * np.sin(2.1 * uy + 1.3)
            + 0.020 * np.cos(3.0 * uz + 0.4))
    v = tv * lump[:, None] * (rad * scale)[None, :]
    return v, tt


def _strand_tube_points(pts, radii, n_sides=12):
    """Tapered tube mesh along a polyline, per-point radii."""
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    K = len(pts)
    if K < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    tang = np.zeros_like(pts)
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    for i in range(1, K - 1):
        tang[i] = pts[i + 1] - pts[i - 1]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    n = np.cross(tang[0], np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(n) < 1e-6:
        n = np.cross(tang[0], np.array([0.0, 1.0, 0.0]))
    n /= np.linalg.norm(n)
    frames_n = [n]
    for i in range(1, K):
        n_prev = frames_n[-1]
        n_new = n_prev - tang[i] * np.dot(n_prev, tang[i])
        ln = np.linalg.norm(n_new)
        if ln < 1e-6:
            n_new = np.cross(tang[i], np.array([0.0, 0.0, 1.0]))
            ln = np.linalg.norm(n_new)
        frames_n.append(n_new / max(ln, 1e-9))
    verts = np.zeros((K * n_sides, 3))
    for i in range(K):
        ni = frames_n[i]
        bi = np.cross(tang[i], ni)
        ri = radii[i]
        for j in range(n_sides):
            a = 2.0 * math.pi * j / n_sides
            verts[i * n_sides + j] = pts[i] + ri * (math.cos(a) * ni + math.sin(a) * bi)
    tris = []
    for i in range(K - 1):
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            a = i * n_sides + j
            b = i * n_sides + jn
            c = (i + 1) * n_sides + j
            d = (i + 1) * n_sides + jn
            tris.append((a, b, c))
            tris.append((b, d, c))
    return verts, np.asarray(tris, dtype=np.int32)


def _strand_sway_points(sd, t):
    pts = sd["points"].copy()
    K = len(pts)
    ts = np.linspace(0.0, 1.0, K)
    tang = np.gradient(pts, axis=0)
    txy = tang[:, :2]
    nrm = np.column_stack([-txy[:, 1], txy[:, 0]])
    ln = np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(ln[:, None], 1e-9)
    ph = 2.0 * math.pi * t / sd.get("sway_period", 5.5) + sd.get("sway_phase", 0.0)
    disp = mc.STRAND_SWAY_AMP * np.sin(math.pi * ts) * math.sin(ph)
    pts[:, 0] += nrm[:, 0] * disp
    pts[:, 1] += nrm[:, 1] * disp
    return pts


def _strand_arrays(strands, t=0.0):
    """Solid soft tubes with closed tapered ends embedded in nucleus/wall;
    returns verts, tris, per-vertex end fade."""
    parts = []
    fparts = []
    for sd in strands:
        pts = _strand_sway_points(sd, t).copy()
        K = len(pts)
        # push tips slightly into nucleus / wall band and close them
        d0 = pts[0] - pts[1]
        l0 = max(float(np.linalg.norm(d0)), 1e-9)
        pts[0] = pts[0] + d0 / l0 * 1.15
        d1 = pts[-1] - pts[-2]
        l1 = max(float(np.linalg.norm(d1)), 1e-9)
        pts[-1] = pts[-1] + d1 / l1 * 0.45
        base = sd.get("radii")
        ts = np.linspace(0.0, 1.0, K)
        if base is None:
            base = np.full(K, sd.get("radius", 0.2))
        u = np.clip((ts - 0.02) / 0.96, 0.0, 1.0)
        radii = np.interp(u, ts, base)
        taper = np.clip(ts / 0.02, 0.0, 1.0) * np.clip((1.0 - ts) / 0.02, 0.0, 1.0)
        taper = taper * taper * (3.0 - 2.0 * taper)
        radii = np.maximum(radii * taper, 0.012)
        # material fade: dissolve smoothly at both ends
        f0 = np.clip(ts / 0.075, 0.0, 1.0)
        f1 = np.clip((1.0 - ts) / 0.075, 0.0, 1.0)
        f0 = f0 * f0 * (3.0 - 2.0 * f0)
        f1 = f1 * f1 * (3.0 - 2.0 * f1)
        fade = f0 * f1
        v, tr = _strand_tube_points(pts, radii, n_sides=16)
        parts.append((v, tr))
        fparts.append(np.repeat(fade, 16))
    verts, tris = _combine(parts)
    return verts, tris, np.concatenate(fparts)


def _strand_state(strands):
    return {"strands": strands}


def update_strand_object(obj, state, t):
    verts, tris, _fade = _strand_arrays(state["strands"], t)
    mesh = obj.data
    mesh.vertices.foreach_set("co",
                              np.ascontiguousarray(verts, dtype=np.float32).ravel())
    mesh.update(calc_edges=False)


def _speck_arrays(specks, motion=None, t=0.0):
    tverts, ttris = _sphere_template(12, 8)
    n = len(specks)
    parts = []
    for i in range(n):
        x, y, z, r = specks[i]
        p = np.array([x, y, z], dtype=float)
        if motion is not None:
            amp = motion["amp"][i]
            freq = motion["freq"][i]
            phase = motion["phase"][i]
            dp = np.zeros(3)
            for ax in range(3):
                for c in range(amp.shape[1]):
                    dp[ax] += amp[ax, c] * (
                        math.sin(freq[ax, c] * t + phase[ax, c]) -
                        math.sin(phase[ax, c]))
            p = p + dp
        parts.append((tverts * r + p, ttris.copy()))
    return _combine(parts)


def _speck_state(specks, motion):
    return {"specks": specks, "motion": motion}


def update_speck_object(obj, state, t):
    verts, tris = _speck_arrays(state["specks"], state["motion"], t)
    mesh = obj.data
    mesh.vertices.foreach_set("co",
                              np.ascontiguousarray(verts, dtype=np.float32).ravel())
    mesh.update(calc_edges=False)


def _sleeve_arrays(nucleus):
    tv, tt = _sphere_template(64, 32)
    rad = nucleus["radius"] * nucleus.get("sleeve_factor", mc.SLEEVE_FACTOR)
    scale = np.array(nucleus.get("scale", mc.NUC_SCALE), dtype=float).copy()
    scale[2] *= 1.10
    ux, uy, uz = tv[:, 0], tv[:, 1], tv[:, 2]
    lump = (1.0 + 0.035 * np.sin(2.3 * ux + 0.7) * np.sin(2.1 * uy + 1.3)
            + 0.020 * np.cos(3.0 * uz + 0.4))
    v = tv * lump[:, None] * (rad * scale)[None, :]
    return v, tt


def _leaf_outside_arrays(cmap):
    """Ring backdrop outside the leaf silhouette for the 1.5 mm leaf view."""
    outline = cmap["leaf_outline"]
    center = cmap["leaf_center"]
    inner = center + 0.9985 * (outline - center)
    outer = center + 3.2 * (outline - center)
    n = len(outline)
    z = mc.leaf_z(inner[:, 0], inner[:, 1]) + 0.10
    vi = np.column_stack([inner, z])
    vo = np.column_stack([outer, z])
    v = np.vstack([vi, vo])
    tris = []
    for j in range(n):
        jn = (j + 1) % n
        tris.append((j, n + j, n + jn))
        tris.append((j, n + jn, jn))
    return v, np.asarray(tris, dtype=np.int32)


def _dew_arrays(dew):
    """Flattened water drop cap aligned to the local leaf tangent plane."""
    cx, cy = dew["center"]
    a = dew["contact_radius"]
    h = dew["height"]
    R = (a * a + h * h) / (2.0 * h)
    zc = h - R
    theta_max = math.acos(max(-1.0, min(1.0, -zc / R)))
    n_seg = 96
    n_ring = 44
    verts = [(0.0, 0.0, R + zc)]
    for k in range(1, n_ring + 1):
        th = theta_max * k / n_ring
        rr = R * math.sin(th)
        zz = R * math.cos(th) + zc
        for j in range(n_seg):
            phi = 2.0 * math.pi * j / n_seg
            verts.append((rr * math.cos(phi), rr * math.sin(phi), zz))
    verts = np.asarray(verts, dtype=np.float64)
    rim_start = 1 + (n_ring - 1) * n_seg
    tris = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((0, 1 + j, 1 + jn))
    for k in range(n_ring - 1):
        up = 1 + k * n_seg
        lo = 1 + (k + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((up + j, lo + j, up + jn))
            tris.append((up + jn, lo + j, lo + jn))
    bottom_center = len(verts)
    verts = np.vstack([verts, np.array([[0.0, 0.0, 0.0]])])
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        tris.append((bottom_center, rim_start + jn, rim_start + j))
    tris = np.asarray(tris, dtype=np.int32)

    n = np.asarray(mc.leaf_normal(cx, cy), dtype=np.float64)
    n /= np.linalg.norm(n)
    t = np.array([1.0, 0.0, 0.0]) - n * n[0]
    t /= np.linalg.norm(t)
    b = np.cross(n, t)
    base = np.array([cx, cy, dew["z_base"]])
    world = base[None, :] + verts[:, 0:1] * t[None, :] + \
        verts[:, 1:2] * b[None, :] + verts[:, 2:3] * n[None, :]
    return world, tris


def _bg_plane(z=-800.0, size=100000.0):
    h = size * 0.5
    verts = np.array([[-h, -h, z], [h, -h, z], [h, h, z], [-h, h, z]], dtype=np.float64)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, tris


# ----------------------------------------------------------------------------
# Scene builders
# ----------------------------------------------------------------------------
def _cells_within(cmap, radius=1e9, bbox=None):
    """Cells within a circle or whose outline overlaps a world xy bbox."""
    cells = []
    for c in cmap["cells"]:
        if bbox is not None:
            xmin, xmax, ymin, ymax = bbox
            o = c["outline"]
            if (o[:, 0].max() >= xmin and o[:, 0].min() <= xmax and
                    o[:, 1].max() >= ymin and o[:, 1].min() <= ymax):
                cells.append(c)
            continue
        if np.linalg.norm(c["center"]) <= radius:
            cells.append(c)
            continue
        d = np.linalg.norm(c["outline"], axis=1)
        if d.min() <= radius:
            cells.append(c)
    return cells


def _ss_local(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _moss_leaf_height(x, y, shift):
    """Micro z (um) of the moss hero leaf surface at micro (x,y) um."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shx, shy = float(shift[0]), float(shift[1])
    xl = x - shx
    hw = mc.leaf_half_width(xl)
    f = np.clip((y - shy) / np.maximum(hw, 1e-9), -1.0, 1.0)
    r = np.hypot(x * 1e-6, y * 1e-6)
    wc = _ss_local(0.00160, 0.00215, r)
    x_min, x_max = mc.LEAF_X_MIN, mc.LEAF_X_MAX
    bf = _ss_local(x_min + 0.00050, x_min + 0.00095, xl)
    w = wc * bf
    cup = 0.25e-3 * f * f
    tipw = _ss_local(x_max - 0.0011, x_max - 0.00015, xl)
    tip = 0.30e-3 * tipw
    u = (xl - x_min) / (x_max - x_min)
    wav = 0.035e-3 * np.abs(f) ** 3 * np.sin(2.0 * math.pi * 7.5 * u + 0.5)
    return w * (cup - tip + wav) * 1e6


def _hero_leaf_sheet_arrays(cmap):
    """Flat opaque cell sheet covering twice the old leaf dimensions
    (50 % beyond the old outline on every side) with regular extended net;
    UV keeps the old moss rib/gradient mapping.  No old outline / fan mesh."""
    outw = cmap["leaf_outline"]
    x_lo, x_hi = float(outw[:, 0].min()), float(outw[:, 0].max())
    y_lo, y_hi = float(outw[:, 1].min()), float(outw[:, 1].max())
    hx, hy = 0.5 * (x_hi - x_lo), 0.5 * (y_hi - y_lo)
    x_min, x_max = x_lo - hx, x_hi + hx
    y_min, y_max = y_lo - hy, y_hi + hy
    verts = np.array([[x_min, y_min, 0.0], [x_max, y_min, 0.0],
                      [x_max, y_max, 0.0], [x_min, y_max, 0.0]],
                     dtype=float)
    u0 = (x_min - x_lo) / max(x_hi - x_lo, 1e-9)
    u1 = (x_max - x_lo) / max(x_hi - x_lo, 1e-9)
    v0 = (y_min - y_lo) / max(y_hi - y_lo, 1e-9)
    v1 = (y_max - y_lo) / max(y_hi - y_lo, 1e-9)
    uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    info = np.ones((4, 4), dtype=float)
    return verts, tris, info, uv


def build_leaf_geometry(cmap, mats, radius=1300.0, stream=True, bbox=None):
    cells = _cells_within(cmap, radius, bbox)
    shift = cmap["leaf_center"]
    stats = {"cells": len(cells), "objects": 0, "verts": 0, "tris": 0}

    def add(name, v, t, mat, smooth=True, attrs=None, uvs=None):
        obj = _mesh_from_tris(name, v, t, mat, smooth=smooth,
                              point_attrs=attrs, uvs=uvs)
        stats["objects"] += 1
        stats["verts"] += len(v)
        stats["tris"] += len(t)
        return obj

    def apply_surf(v):
        if len(v) == 0:
            return v
        v2 = np.asarray(v, dtype=np.float64).copy()
        v2[:, 2] += (_moss_leaf_height(v2[:, 0], v2[:, 1], shift)
                     - mc.leaf_z(v2[:, 0], v2[:, 1]))
        return v2

    # exact moss hero leaf sheet: outline, midrib, tip bend, teeth, stem side
    lv, lt, linfo, luv = _hero_leaf_sheet_arrays(cmap)
    add("leaf_body", lv, lt, mats["leaf_body"], smooth=True,
        attrs={"info": linfo}, uvs=luv)

    cv, ct, cattrs, cstate = _build_chloro_state(
        cells, lod="leaf",
        stream_radius=STREAM_RADIUS if stream else 0.0)
    cv = apply_surf(cv)
    cstate["verts0"] = apply_surf(cstate["verts0"])
    cstate["surf_shift"] = np.asarray(shift, dtype=float)
    chloro_obj = add("leaf_chloroplasts", cv, ct, mats["chloroplast"],
                     attrs=cattrs)
    stats["_chloro_obj"] = chloro_obj
    stats["_chloro_state"] = cstate

    v, t = _pillow_arrays(cells)
    add("leaf_pillows", apply_surf(v), t, mats["pillow"])
    # ONE continuous sheet net walls (old interior centres preserved, rows
    # continued outside, calm midrib); old outline never used.
    sheet_cells = []
    for c in mc.build_sheet_net(cmap):
        cx, cy = c["center"]
        if -1900.0 <= cx <= 1900.0 and -1250.0 <= cy <= 1250.0:
            sheet_cells.append(c)
    walls = _wall_arrays(sheet_cells, cell_view=True)
    stats["cells"] = len(sheet_cells)

    def flat(v):
        if len(v) == 0:
            return v
        v2 = np.asarray(v, dtype=np.float64).copy()
        v2[:, 2] -= mc.leaf_z(v2[:, 0], v2[:, 1])
        return v2

    add("leaf_wall_body", flat(walls["body"][0]), walls["body"][1],
        mats["wall_body"], attrs=walls["body"][2])
    add("leaf_wall_seams", flat(walls["seam"][0]), walls["seam"][1],
        mats["wall_seam"], attrs=walls["seam"][2])
    # Leaf view has no flat bg plane / outside ring: the moss-shaped leaf
    # sheet is opaque inside its exact outline and transparent outside
    # (film_transparent), with moss matte look morphing to the micro glow.
    stats["chloroplasts"] = cstate["chloroplasts"]
    return stats


def build_cell_geometry(cmap, mats, radius=220.0, stream=True, bbox=None):
    cells = _cells_within(cmap, radius, bbox)
    if not any(c is cmap["hero"] for c in cells):
        cells.append(cmap["hero"])
    stats = {"cells": len(cells), "objects": 0, "verts": 0, "tris": 0}

    def add(name, v, t, mat, smooth=True, attrs=None, loc=None):
        obj = _mesh_from_tris(name, v, t, mat, smooth=smooth, point_attrs=attrs)
        if loc is not None:
            obj.location = loc
        stats["objects"] += 1
        stats["verts"] += len(v)
        stats["tris"] += len(t)
        return obj

    cv, ct, cattrs, cstate = _build_chloro_state(
        cells, lod="cell",
        stream_radius=STREAM_RADIUS if stream else 0.0)
    chloro_obj = add("cell_chloroplasts", cv, ct, mats["chloroplast"],
                     attrs=cattrs)
    stats["_chloro_obj"] = chloro_obj
    stats["_chloro_state"] = cstate

    walls = _wall_arrays(cells, cell_view=True)
    add("cell_wall_body", walls["body"][0], walls["body"][1],
        mats["wall_body"], attrs=walls["body"][2])
    add("cell_wall_seams", walls["seam"][0], walls["seam"][1],
        mats["wall_seam"], attrs=walls["seam"][2])
    # walls: translucent pale green-gold body fading at edges + soft bright
    # centre line (seam); no hard edge lines

    hero = cmap["hero"]
    nuc = hero["nucleus"]
    v, t = _nucleus_arrays(nuc)
    add("cell_nucleus", v, t, mats["nucleus"], loc=tuple(nuc["center"]))
    # sleeve geometry removed: nucleus has one soft luminous edge
    sv, st, sfade = _strand_arrays(hero["strands"], 0.0)
    sf_attr = np.ones((len(sv), 4), dtype=np.float64)
    sf_attr[:, 0] = sfade
    sf_attr[:, 1] = sfade
    sf_attr[:, 2] = sfade
    strand_obj = add("cell_strands", sv, st, mats["strand"],
                     attrs={"strand_fade": sf_attr})
    stats["_strand_obj"] = strand_obj
    stats["_strand_state"] = _strand_state(hero["strands"])
    spv, spt = _speck_arrays(hero["specks"], hero["speck_motion"], 0.0)
    speck_obj = add("cell_specks", spv, spt, mats["speck"])
    stats["_speck_obj"] = speck_obj
    stats["_speck_state"] = _speck_state(hero["specks"], hero["speck_motion"])
    bg = add("bg_plane", *_bg_plane(z=-160.0), mats["bg"], smooth=False)
    bg.visible_diffuse = False
    bg.visible_glossy = False
    bg.visible_transmission = True
    bg.visible_volume_scatter = False
    bg.visible_shadow = False
    stats["chloroplasts"] = cstate["chloroplasts"]
    return stats
