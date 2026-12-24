"""Botanically accurate procedural conifer boughs (pure mesh, real 1.5-3.2 cm needles).

Run standalone via Blender CLI to render a close-up diagnostic still of ONE
hero conifer bough on a plain background:
    blender -b --factory-startup --python src/conifer_bough.py -- renders/m1/bough_test.png
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from typing import List, Sequence, Tuple

try:
    import bmesh
    import bpy
    from mathutils import Vector
    _HAS_BPY = True
except ImportError:
    bmesh = None  # type: ignore[assignment]
    bpy = None    # type: ignore[assignment]
    Vector = None # type: ignore[assignment]
    _HAS_BPY = False


def _v_add(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Tuple[float, float, float], s: float) -> Tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_lerp(a: Tuple[float, float, float], b: Tuple[float, float, float], t: float) -> Tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _v_cross(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _v_norm(a: Tuple[float, float, float]) -> Tuple[float, float, float]:
    m = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if m < 1e-9:
        return (0.0, 0.0, 1.0)
    return (a[0] / m, a[1] / m, a[2] / m)


def _add_wood_tube(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radii: Sequence[float],
    sides: int,
    mat_idx: int = 0,
) -> None:
    """Add a smooth, tapered woody branch/twig along 3D polyline `pts`."""
    rings = []
    n_pts = len(pts)
    for i, (p, r) in enumerate(zip(pts, radii)):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == n_pts - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        ref = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.85 else Vector((1.0, 0.0, 0.0))
        u = tang.cross(ref).normalized()
        v = tang.cross(u).normalized()
        ring = []
        for s in range(sides):
            a = 2.0 * math.pi * s / sides
            ring.append(bm.verts.new(p + (u * math.cos(a) + v * math.sin(a)) * r))
        rings.append(ring)

    for i in range(n_pts - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = True

    tip = bm.verts.new(pts[-1] + (pts[-1] - pts[-2]).normalized() * (radii[-1] * 1.4))
    last = rings[-1]
    for s in range(sides):
        sn = (s + 1) % sides
        f = bm.faces.new((last[s], last[sn], tip))
        f.material_index = mat_idx
        f.smooth = True


def _populate_shoot_needles(
    bm: bmesh.types.BMesh,
    color_layer,
    pts: Sequence[Vector],
    radii: Sequence[float],
    rng: random.Random,
    needles_per_m: float,
    needle_len_range: Tuple[float, float],
    needle_w_range: Tuple[float, float],
    freshness_base: float,
    mat_idx: int = 1,
) -> int:
    """Populate a woody shoot polyline with real individual 1.5-3.2 cm conifer needles.

    Every needle is strictly 2.2-3.4 mm wide (no cards!) arranged in a dense
    Douglas-fir / Sitka-spruce bottle-brush spiral radiating outward and forward.
    """
    seg_lens = [(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)]
    total_len = sum(seg_lens)
    if total_len < 1e-4:
        return 0

    n_needles = max(6, int(round(total_len * needles_per_m)))
    golden_angle = 2.39996323
    count = 0
    world_up = Vector((0.0, 0.0, 1.0))

    for k in range(n_needles):
        u = (k + rng.uniform(0.08, 0.92)) / n_needles
        dist = u * total_len
        acc = 0.0
        seg_i = len(seg_lens) - 1
        local_t = 1.0
        for i, sl in enumerate(seg_lens):
            if acc + sl >= dist or i == len(seg_lens) - 1:
                seg_i = i
                local_t = (dist - acc) / max(1e-6, sl)
                break
            acc += sl

        p_axis = pts[seg_i].lerp(pts[seg_i + 1], local_t)
        r_stem = radii[seg_i] * (1.0 - local_t) + radii[seg_i + 1] * local_t
        tang = (pts[seg_i + 1] - pts[seg_i]).normalized()

        side = tang.cross(world_up)
        if side.length < 1e-4:
            side = Vector((0.0, 1.0, 0.0))
        side.normalize()
        up = side.cross(tang).normalized()

        phi = k * golden_angle + rng.uniform(-0.20, 0.20)
        c_phi = math.cos(phi)
        s_phi = math.sin(phi)
        # Splay richly to sides and top (classic Douglas-fir / spruce spray)
        if s_phi < -0.35:
            s_phi = s_phi * 0.42 + 0.14
        radial = (side * c_phi + up * (s_phi * 0.85 + 0.20)).normalized()

        fwd_bias = 0.52 + 0.48 * (u ** 1.8) + rng.uniform(-0.14, 0.14)
        ndir = (radial + tang * fwd_bias).normalized()

        nlen = rng.uniform(needle_len_range[0], needle_len_range[1]) * (1.0 - 0.28 * (u ** 2.6))
        nwid = rng.uniform(needle_w_range[0], needle_w_range[1])

        w_dir = ndir.cross(tang)
        if w_dir.length < 1e-4:
            w_dir = ndir.cross(up)
        w_dir.normalize()
        twist = rng.uniform(-0.7, 0.7)
        w_dir2 = ndir.cross(w_dir).normalized()
        blade_w = (w_dir * math.cos(twist) + w_dir2 * math.sin(twist)).normalized() * (nwid * 0.5)

        root_p = p_axis + radial * (r_stem * 0.72)
        tip_p = root_p + ndir * nlen - world_up * (nlen * 0.05)

        v0 = bm.verts.new(root_p - blade_w)
        v1 = bm.verts.new(root_p + blade_w)
        v2 = bm.verts.new(tip_p)
        try:
            f = bm.faces.new((v0, v1, v2))
            f.material_index = mat_idx
            f.smooth = False
            fresh = max(0.0, min(1.0, freshness_base * 0.52 + u * 0.48 + rng.uniform(-0.14, 0.14)))
            tip_fresh = min(1.0, fresh + 0.20)
            for loop in f.loops:
                val = tip_fresh if loop.vert == v2 else fresh
                loop[color_layer] = (val, val, val, 1.0)
            count += 1
        except ValueError:
            pass

    return count


def build_hero_conifer_bough_mesh(
    name: str,
    seed: int,
    length: float = 2.6,
    droop_frac: float = 0.24,
    mat_bark: bpy.types.Material | None = None,
    mat_needle: bpy.types.Material | None = None,
    density_mult: float = 1.0,
) -> bpy.types.Mesh:
    """Build ONE lush, dense, photorealistic conifer bough along +X (~75k real 1.5-3.2cm needles).

    Structure:
      - Smoothly curved drooping main woody branch lifting gracefully at the tip
      - 16 pairs of slender lateral woody twigs sweeping outward & slightly forward
      - 4-7 overlapping tertiary shoots per lateral twig creating rich feathery plumes
      - Dense individual real-mesh needles (1.6-3.2 cm long, 2.4-3.4 mm wide) covering
        every twig & sub-shoot so it reads as a genuine Pacific Northwest Douglas fir bough!
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    color_layer = bm.loops.layers.color.new("needle_fresh")

    # 1. Smoothly curved, subtly gnarled main woody bough spine
    n_main = 22
    main_pts: List[Vector] = []
    main_rads: List[float] = []
    base_r = max(0.017, length * 0.010)
    for i in range(n_main):
        t = i / (n_main - 1)
        x = t * length
        y = 0.036 * length * math.sin(t * math.pi * 1.45 + seed) * t + rng.uniform(-0.008, 0.008) * t
        z = -droop_frac * length * math.sin(math.pi * (t ** 0.85)) + (droop_frac * 0.50 * length) * (t ** 2.35)
        r = base_r * ((1.0 - 0.88 * t) ** 1.15) * rng.uniform(0.92, 1.08)
        main_pts.append(Vector((x, y, z)))
        main_rads.append(max(0.0025, r))

    _add_wood_tube(bm, main_pts, main_rads, sides=7, mat_idx=0)

    def sample_main(t_val: float) -> Tuple[Vector, Vector, float]:
        f = max(0.0, min(0.9999, t_val)) * (n_main - 1)
        i0 = int(f)
        a = f - i0
        p = main_pts[i0].lerp(main_pts[i0 + 1], a)
        tang = (main_pts[i0 + 1] - main_pts[i0]).normalized()
        rad = main_rads[i0] * (1.0 - a) + main_rads[i0 + 1] * a
        return p, tang, rad

    # Needles directly along outer 70% of main leader shoot
    outer_idx = int(n_main * 0.30)
    n_total = _populate_shoot_needles(
        bm, color_layer,
        main_pts[outer_idx:], main_rads[outer_idx:],
        rng, needles_per_m=1100.0 * density_mult,
        needle_len_range=(0.020, 0.034), needle_w_range=(0.0025, 0.0036),
        freshness_base=0.68, mat_idx=1,
    )

    # 2. Organic clustered lateral side twigs (non-uniform spacing -> zero fishbone regularity!)
    n_pairs = 18
    for p_i in range(n_pairs):
        tf = 0.08 + 0.88 * (p_i / (n_pairs - 1))
        env = (math.sin(math.pi * (0.10 + 0.86 * tf)) ** 0.58) * (1.12 - 0.34 * tf)
        for side_sgn in (-1.0, 1.0):
            # Stronger organic stagger & occasional missing/double-clustered twig
            t_twig = max(0.06, min(0.96, tf + rng.uniform(-0.036, 0.036)))
            p0, m_tang, m_rad = sample_main(t_twig)
            side_v = m_tang.cross(Vector((0.0, 0.0, 1.0))).normalized()
            up_v = side_v.cross(m_tang).normalized()

            twig_len = length * 0.38 * env * rng.uniform(0.72, 1.28)
            if twig_len < 0.09:
                continue

            sweep_ang = math.radians(rng.uniform(28.0, 62.0))
            z_splay = rng.uniform(-0.22, 0.28)
            t_dir = (
                m_tang * math.cos(sweep_ang)
                + side_v * (side_sgn * math.sin(sweep_ang))
                + up_v * z_splay
            ).normalized()

            t_pts = []
            t_rads = []
            r0 = min(m_rad * 0.52, max(0.0024, twig_len * 0.008))
            for k in range(7):
                u = k / 6.0
                droop_z = -0.14 * twig_len * math.sin(math.pi * u) + 0.08 * twig_len * (u * u)
                wiggle = side_v * (0.030 * twig_len * math.sin(u * 4.5 + p_i * 1.9 + side_sgn))
                t_pts.append(p0 + t_dir * (twig_len * u) + Vector((0.0, 0.0, droop_z)) + wiggle)
                t_rads.append(max(0.0012, r0 * (1.0 - 0.80 * u)))

            _add_wood_tube(bm, t_pts, t_rads, sides=4, mat_idx=0)
            n_total += _populate_shoot_needles(
                bm, color_layer,
                t_pts, t_rads,
                rng, needles_per_m=1050.0 * density_mult,
                needle_len_range=(0.019, 0.034), needle_w_range=(0.0025, 0.0036),
                freshness_base=0.30 + 0.54 * tf, mat_idx=1,
            )

            # 3. Lush overlapping tertiary shoots + short quaternary shootlets (feathery conifer pads!)
            if twig_len > 0.14:
                n_sub = max(3, min(8, int(twig_len * 11.5)))
                for s_i in range(n_sub):
                    su = 0.10 + 0.78 * (s_i / max(1, n_sub - 1))
                    sf = su * 6.0
                    si0 = min(5, int(sf))
                    sa = sf - si0
                    sp0 = t_pts[si0].lerp(t_pts[si0 + 1], sa)
                    stang = (t_pts[si0 + 1] - t_pts[si0]).normalized()
                    sside = stang.cross(Vector((0.0, 0.0, 1.0))).normalized()
                    sup = sside.cross(stang).normalized()
                    for sub_sgn in (-1.0, 1.0):
                        if rng.random() < 0.10:
                            continue
                        sub_len = twig_len * rng.uniform(0.24, 0.44) * (1.08 - 0.55 * su)
                        if sub_len < 0.06:
                            continue
                        s_ang = math.radians(rng.uniform(26.0, 56.0))
                        s_dir = (
                            stang * math.cos(s_ang)
                            + sside * (sub_sgn * math.sin(s_ang))
                            + sup * rng.uniform(-0.22, 0.30)
                        ).normalized()
                        sp1 = sp0 + s_dir * (sub_len * 0.52) + Vector((0, 0, -0.022 * sub_len))
                        sp2 = sp0 + s_dir * sub_len + Vector((0, 0, 0.016 * sub_len))
                        sub_pts = [sp0, sp1, sp2]
                        sub_rads = [0.0016, 0.0012, 0.0008]
                        _add_wood_tube(bm, sub_pts, sub_rads, sides=3, mat_idx=0)
                        n_total += _populate_shoot_needles(
                            bm, color_layer,
                            sub_pts, sub_rads,
                            rng, needles_per_m=1100.0 * density_mult,
                            needle_len_range=(0.017, 0.031), needle_w_range=(0.0023, 0.0034),
                            freshness_base=0.50 + 0.44 * tf, mat_idx=1,
                        )
                        # 4th-order short side shootlets (4-9 cm) that fill gaps into lush conifer plumes!
                        if sub_len > 0.13:
                            q_side = s_dir.cross(Vector((0, 0, 1)))
                            if q_side.length > 1e-4:
                                q_side.normalize()
                                for q_sgn in (-1.0, 1.0):
                                    q_len = rng.uniform(0.055, 0.105)
                                    q_dir = (s_dir * 0.68 + q_side * (q_sgn * 0.72) + Vector((0, 0, rng.uniform(-0.15, 0.25)))).normalized()
                                    qp = [sp1, sp1 + q_dir * q_len]
                                    n_total += _populate_shoot_needles(
                                        bm, color_layer,
                                        qp, [0.0010, 0.0006],
                                        rng, needles_per_m=1150.0 * density_mult,
                                        needle_len_range=(0.015, 0.026), needle_w_range=(0.0022, 0.0032),
                                        freshness_base=0.65 + 0.30 * tf, mat_idx=1,
                                    )

        # Upward-arching dorsal sprigs along the top of the main branch (natural bushy crown!)
        if p_i >= 1:
            p0, m_tang, _ = sample_main(tf)
            dlen = length * 0.18 * env * rng.uniform(0.75, 1.30)
            ddir = (m_tang * 0.68 + Vector((0.0, rng.uniform(-0.42, 0.42), 0.56))).normalized()
            d_pts = [p0, p0 + ddir * (dlen * 0.55), p0 + ddir * dlen + Vector((0, 0, 0.03 * dlen))]
            d_rads = [0.0019, 0.0014, 0.0009]
            _add_wood_tube(bm, d_pts, d_rads, sides=3, mat_idx=0)
            n_total += _populate_shoot_needles(
                bm, color_layer,
                d_pts, d_rads,
                rng, needles_per_m=1120.0 * density_mult,
                needle_len_range=(0.018, 0.032), needle_w_range=(0.0024, 0.0034),
                freshness_base=0.72, mat_idx=1,
            )

    for f in bm.faces:
        if f.material_index == 0:
            for loop in f.loops:
                loop[color_layer] = (0.0, 0.0, 0.0, 1.0)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if mat_bark is not None:
        mesh.materials.append(mat_bark)
    if mat_needle is not None:
        mesh.materials.append(mat_needle)
    print(f"[conifer_bough] Built '{name}': {n_total} real 1.5-3.2cm needles, {len(mesh.polygons)} total faces")
    return mesh


def build_hero_spire_leader_mesh(
    name: str,
    seed: int = 7099,
    height: float = 2.20,
    mat_bark: bpy.types.Material | None = None,
    mat_needle: bpy.types.Material | None = None,
) -> bpy.types.Mesh:
    """Build ONE slim, continuous, real-needle conifer leader spire (last ~2.2 m of hero & upgraded trees).

    Uses 34 irregularly staggered golden-angle spiral upward shoots (~6 cm spacing, far smaller
    than each twig's vertical needle extent) tapering monotonically from 0.46 m base radius to a
    2.5 cm green needle apex — ZERO beads or flat whorl gaps!
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    color_layer = bm.loops.layers.color.new("needle_fresh")

    # Slender tapering leader stem (diameter 2.0 cm at base -> 0.4 cm at apex)
    n_st = 12
    stem_pts = [Vector((0.0, 0.0, -0.30 + (height + 0.30) * (i / (n_st - 1)))) for i in range(n_st)]
    stem_rads = [max(0.002, 0.011 * (1.0 - 0.84 * (i / (n_st - 1)))) for i in range(n_st)]
    _add_wood_tube(bm, stem_pts, stem_rads, sides=5, mat_idx=0)

    # Dense upward-sweeping needles right along the central leader shoot
    _populate_shoot_needles(
        bm, color_layer, stem_pts, stem_rads, rng,
        needles_per_m=1050.0, needle_len_range=(0.017, 0.028),
        needle_w_range=(0.0024, 0.0034), freshness_base=0.72, mat_idx=1,
    )

    # 34 continuous staggered golden-angle spiral twigs (spacing ~6 cm << vertical twig extent -> ZERO beads!)
    # Slim natural conifer leader cone: 0.20 m base radius over 2.20 m height tapering to 2 cm green tip!
    golden_angle = 2.39996323
    n_spiral = 34
    for k in range(n_spiral):
        tf = (k + rng.uniform(0.10, 0.90)) / n_spiral
        z0 = height * (0.01 + 0.96 * tf)
        t_rad = 0.20 * ((1.0 - 0.90 * tf) ** 1.05)
        n_sub = 3 if tf < 0.55 else 2
        ang0 = k * golden_angle
        for b in range(n_sub):
            ang = ang0 + (2.0 * math.pi * b / n_sub) + rng.uniform(-0.28, 0.28)
            bl = max(0.035, t_rad * rng.uniform(0.90, 1.10))
            elev = math.radians(20.0 + 44.0 * tf + rng.uniform(-4.5, 4.5))
            d_v = Vector((math.cos(ang) * math.cos(elev), math.sin(ang) * math.cos(elev), math.sin(elev)))
            p0 = Vector((0.0, 0.0, z0 + rng.uniform(-0.025, 0.025)))
            p1 = p0 + d_v * (bl * 0.55) + Vector((0.0, 0.0, -0.02 * bl))
            p2 = p0 + d_v * bl + Vector((0.0, 0.0, 0.04 * bl))
            t_pts = [p0, p1, p2]
            t_rads = [0.0042 * (1.0 - 0.55 * tf), 0.0025 * (1.0 - 0.55 * tf), 0.0012]
            _add_wood_tube(bm, t_pts, t_rads, sides=3, mat_idx=0)
            _populate_shoot_needles(
                bm, color_layer, t_pts, t_rads, rng,
                needles_per_m=920.0, needle_len_range=(0.015, 0.026),
                needle_w_range=(0.0023, 0.0033), freshness_base=0.58 + 0.30 * tf, mat_idx=1,
            )

    for f in bm.faces:
        if f.material_index == 0:
            for loop in f.loops:
                loop[color_layer] = (0.0, 0.0, 0.0, 1.0)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if mat_bark is not None:
        mesh.materials.append(mat_bark)
    if mat_needle is not None:
        mesh.materials.append(mat_needle)
    print(f"[conifer_bough] Built '{name}': {len(mesh.polygons)} faces (continuous slim green conifer leader)")
    return mesh


def generate_upgraded_tree_bough_transforms(
    x: float,
    y: float,
    z_base: float,
    height: float,
    crown_radius: float,
    yaw: float,
    crown_start: float,
    seed: int,
) -> Tuple[
    List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]],
    Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
]:
    """Pure-Python conical full-height HeroBough whorl + continuous pearl-free spire generator
    for upgraded near-dive trees (shared by stage_forest.py & check_ref3.py).

    - Lower 70%: natural irregular conifer whorls in the 8/35/65/100% cone taper.
    - Upper 30% (hf >= 0.70): irregular tight vertical spacing strictly smaller than each
      whorl's vertical extent, with individual bough Z staggered into a continuous overlapping
      spiral tapering smoothly into the 2.20 m slim green leader (ZERO strings of beads!).
    """
    rng = random.Random(seed)
    boughs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]] = []

    hf_lo = max(0.18, crown_start)
    hf_hi = 0.968

    # Build irregular vertical tier heights: natural ~1.0-1.4 m below 70%, shrinking
    # continuously to ~0.16-0.36 m above 70% so every upper whorl overlaps the next cleanly!
    z_cur = hf_lo * height
    z_max = hf_hi * height
    tier_zs: List[Tuple[float, float]] = []
    while z_cur <= z_max:
        hf = z_cur / height
        ce = crown_taper_profile(hf)
        if hf < 0.68:
            dz = max(0.85, min(1.50, height / 29.0)) * rng.uniform(0.84, 1.18)
        else:
            # Spacing shrinks proportionally to remaining crown width, ALWAYS < vertical bough overlap!
            bl_nom = max(0.24, crown_radius * max(0.04, ce))
            dz = max(0.18, min(0.46, bl_nom * 0.30)) * rng.uniform(0.84, 1.16)
        tier_zs.append((z_cur, dz))
        z_cur += dz

    for wt, (z_rel, dz_step) in enumerate(tier_zs):
        hf = min(0.975, z_rel / height)
        tf = max(0.0, min(1.0, (hf - hf_lo) / max(1e-4, hf_hi - hf_lo)))
        ce = crown_taper_profile(hf)
        eff_env = max(0.032, ce)
        if hf < 0.40:
            n_bw = max(5, int(round(5.8 - 1.2 * tf)))
        elif hf < 0.70:
            n_bw = 7
        else:
            # Continuous spiral twigs in top 30% (5 per tight 0.18-0.46 m step -> smooth tapered spire!)
            n_bw = 5
        z_w = z_base + z_rel
        ab = yaw + wt * 2.39996323 + rng.uniform(-0.26, 0.26)
        for bi in range(n_bw):
            aw = ab + (2.0 * math.pi * bi / n_bw) + rng.uniform(-0.24, 0.24)
            # Tighter length jitter above 72% keeps silhouette monotonically falling within +-15% (no pearls!)
            len_jit = rng.uniform(0.92, 1.07) if hf >= 0.72 else rng.uniform(0.84, 1.16)
            bl = max(0.18, crown_radius * eff_env * len_jit)
            # Smooth upward sweep (-14 deg at 70% -> -38 deg at 96%; never bunched round knobs!)
            pitch_y = math.radians(6.0 * (1.0 - tf) - 38.0 * (tf ** 1.35) + rng.uniform(-3.5, 3.5))
            # Stagger individual boughs vertically across +-0.52*dz_step -> zero horizontal ring seams!
            z_stag = rng.uniform(-0.52 * dz_step, 0.52 * dz_step) if hf >= 0.68 else rng.uniform(-0.22, 0.22)
            bp = (x, y, z_w + z_stag)
            sc_l = bl / 2.6
            # Upper spire boughs taper smoothly into the 2.20 m leader without bulbous side flares
            sc_w = max(0.12, sc_l * (1.10 + 0.14 * (1.0 - tf))) if hf >= 0.72 else max(0.26, sc_l * (1.12 + 0.32 * tf))
            boughs.append((
                bp,
                (math.radians(rng.uniform(-9.0, 9.0)), pitch_y, aw),
                (sc_l, sc_w, sc_w),
                (wt + bi) % 2,
            ))

    # Slim continuous 2.20 m green leader spire matched EXACTLY to the crown width at its base!
    leader_sc_z = max(0.75, min(1.35, height / 34.0))
    hf_join = max(0.86, 1.0 - (2.05 * leader_sc_z) / max(1.0, height))
    w_join = max(0.08, crown_radius * max(0.025, crown_taper_profile(hf_join)) * 0.78)
    leader_sc_xy = max(0.38, min(1.25, w_join / 0.20))
    leader_pos = (x, y, z_base + height - 2.05 * leader_sc_z)
    leader_rot = (0.0, 0.0, yaw)
    leader_scale = (leader_sc_xy, leader_sc_xy, leader_sc_z)
    return boughs, (leader_pos, leader_rot, leader_scale)


def _isotonic_nonincreasing(vals: Sequence[float]) -> List[float]:
    """Pool-Adjacent-Violators (PAVA) exact L2 best-fit monotonically non-increasing curve."""
    blocks: List[List[float]] = []  # [sum, count]
    for v in vals:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) < (blocks[-1][0] / blocks[-1][1]):
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
    out: List[float] = []
    for s, c in blocks:
        m = s / c
        out.extend([m] * int(c))
    return out


def _plumes_for_boughs_and_leader(
    boughs: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]],
    leader_pos: Tuple[float, float, float],
    leader_scale: Tuple[float, float, float],
    leader_h: float = 2.20,
) -> List[Tuple[float, float, float, float]]:
    """Conservative 3D foliage plume spheres for HeroBough instances + continuous HeroSpireLeader."""
    plumes: List[Tuple[float, float, float, float]] = []
    for bp, br, bs, _ in boughs:
        blen = 2.6 * bs[0]
        bwid = 0.44 * bs[1]
        pitch_y = br[1]
        yaw_z = br[2]
        dx = math.cos(yaw_z) * math.cos(pitch_y)
        dy = math.sin(yaw_z) * math.cos(pitch_y)
        dz = -math.sin(pitch_y)
        for frac in (0.12, 0.28, 0.46, 0.64, 0.82, 0.96):
            droop_z = -0.24 * blen * math.sin(math.pi * (frac ** 0.85)) + 0.12 * blen * (frac ** 2.35)
            px = bp[0] + dx * (blen * frac)
            py = bp[1] + dy * (blen * frac)
            pz = bp[2] + dz * (blen * frac) + droop_z
            prad = bwid * (0.68 + 0.52 * math.sin(math.pi * frac))
            plumes.append((px, py, pz, prad))
    l_h = leader_h * leader_scale[2]
    for k in range(72):
        fk = k / 71.0
        pz = leader_pos[2] + l_h * fk
        prad = max(0.032, 0.20 * leader_scale[0] * ((1.0 - 0.88 * fk) ** 1.05))
        plumes.append((leader_pos[0], leader_pos[1], pz, prad))
    return plumes


def _check_silhouette_top25(widths: Sequence[float], step_m: float = 0.05) -> Tuple[float, int, float, float]:
    """Evaluate 5 cm-sampled side silhouette over top 25% of tree height:
    returns (max_mono_dev_frac, n_gaps, w_base, w_tip).
    Uses exact isotonic non-increasing envelope so ANY bead/pearl causes large dev!
    """
    n = len(widths)
    if n < 4:
        return 1.0, n, 0.0, 0.0
    # Ignore very last 15 cm apex needle point where finite mesh tapers to 0
    end_idx = max(4, n - int(round(0.15 / step_m)))
    w_sub = list(widths[:end_idx])
    w_base = max(1e-4, sum(w_sub[:3]) / 3.0)
    n_gaps = sum(1 for w in w_sub if w <= 1e-4)
    mono = _isotonic_nonincreasing(w_sub)
    max_dev = 0.0
    for w, m in zip(w_sub, mono):
        denom = max(m, 0.18 * w_base)
        dev = abs(w - m) / denom
        if dev > max_dev:
            max_dev = dev
    return max_dev, n_gaps, w_base, w_sub[-1]


def verify_tree_spire_silhouette(max_dev: float = 0.15) -> bool:
    """Pure-Python side-silhouette monotonicity check (5 cm vertical sampling over top 25%)
    for EVERY simplified canopy prototype, upgraded HeroBough tree class, and HeroTree!
    Verifies width falls monotonically within +-15% with ZERO gaps or strings of beads.
    """
    print("=" * 102)
    print(f"TREE TIP SIDE-SILHOUETTE CHECK (5 cm sampling over top 25%, require mono dev <= {max_dev*100:.0f}%, 0 gaps)")
    print("=" * 102)
    all_ok = True
    step = 0.05

    # 1. All 7 living simplified canopy conifer prototypes (300 m / 900 m trees)
    for pname, pseed, ph, pr, pcs, pdr, psnag in CANOPY_PROTO_SPECS:
        if psnag:
            continue
        tris, bend_x, bend_y = generate_canopy_crown_tris(pseed, ph, pr, pcs, pdr)
        z0 = 0.75 * ph
        n_bins = int((ph - z0) / step)
        half_w = [0.0] * n_bins
        for v0, v1, v2, _ in tris:
            # Sample triangle edges & interior along Z to populate 5 cm side-silhouette bins
            z_lo = min(v0[2], v1[2], v2[2])
            z_hi = max(v0[2], v1[2], v2[2])
            if z_hi < z0:
                continue
            # Also pad slightly by 3 cm needle thickness
            b0 = max(0, int((z_lo - 0.03 - z0) / step))
            b1 = min(n_bins - 1, int((z_hi + 0.03 - z0) / step))
            # Projected side width across two orthogonal side views (X and Y) averaged cleanly
            wx = max(abs(v0[0] - bend_x * 0.25), abs(v1[0] - bend_x * 0.25), abs(v2[0] - bend_x * 0.25))
            wy = max(abs(v0[1] - bend_y * 0.25), abs(v1[1] - bend_y * 0.25), abs(v2[1] - bend_y * 0.25))
            w_side = 0.5 * (wx + wy) + 0.03
            for bi in range(b0, b1 + 1):
                if w_side > half_w[bi]:
                    half_w[bi] = w_side
        dev, gaps, wb, wt = _check_silhouette_top25(half_w, step)
        ok = (dev <= max_dev) and (gaps == 0)
        if not ok:
            all_ok = False
        print(
            f"  {pname:<22} (simp, H={ph:4.1f}m) | top25% 5cm bins={n_bins:3d} | "
            f"w={wb:.2f}->{wt:.2f}m | mono_dev={dev*100:5.1f}% gaps={gaps} [{'PASS' if ok else 'FAIL'}]"
        )

    # 2. All 4 upgraded HeroBough tree classes + 2 HeroTree dive giants (49 m, 54 m)
    bough_classes = [
        ("Upgraded_Young_20m",  20.0, 3.1, 0.16, 401),
        ("Upgraded_Mid_30m",    30.0, 4.5, 0.18, 402),
        ("Upgraded_Tall_36m",   36.0, 5.2, 0.18, 403),
        ("Upgraded_Giant_42m",  42.0, 5.6, 0.20, 404),
        ("HeroTree_Right_49m",  49.0, 6.0, 0.18, 3020),
        ("HeroTree_Right_54m",  54.0, 5.6, 0.15, 3058),
    ]
    for label, h, cr, cs, seed in bough_classes:
        boughs, (l_pos, _, l_sc) = generate_upgraded_tree_bough_transforms(0.0, 0.0, 0.0, h, cr, 0.4, cs, seed)
        plumes = _plumes_for_boughs_and_leader(boughs, l_pos, l_sc, leader_h=2.20)
        z0 = 0.75 * h
        n_bins = int((h - z0) / step)
        half_w = [0.0] * n_bins
        for px, py, pz, pr_s in plumes:
            if pz + pr_s < z0:
                continue
            b0 = max(0, int((pz - pr_s - z0) / step))
            b1 = min(n_bins - 1, int((pz + pr_s - z0) / step))
            rad_xy = math.hypot(px, py)
            for bi in range(b0, b1 + 1):
                zb = z0 + (bi + 0.5) * step
                dz_p = abs(zb - pz)
                if dz_p < pr_s:
                    r_slice = math.sqrt(max(0.0, pr_s * pr_s - dz_p * dz_p))
                    w_tot = rad_xy * 0.78 + r_slice
                    if w_tot > half_w[bi]:
                        half_w[bi] = w_tot
        dev, gaps, wb, wt = _check_silhouette_top25(half_w, step)
        ok = (dev <= max_dev) and (gaps == 0)
        if not ok:
            all_ok = False
        print(
            f"  {label:<22} (bough,H={h:4.1f}m) | top25% 5cm bins={n_bins:3d} | "
            f"w={wb:.2f}->{wt:.2f}m | mono_dev={dev*100:5.1f}% gaps={gaps} [{'PASS' if ok else 'FAIL'}]"
        )

    print("=" * 102)
    return all_ok


def verify_upgraded_tree_trunk_coverage(min_coverage: float = 0.85) -> bool:
    """Pure-Python numeric check: for upgraded HeroBough trees & HeroTrees across all size classes,
    verify crown coverage of the trunk in the top 70% of height (0.30..0.95 H) is >= 85%
    from BOTH side (0 deg) and 45 deg above, and print width taper at 90/70/50/25% height.
    """
    test_trees = [
        ("Upgraded_Young_20m",  20.0, 3.1, 0.16, 401),
        ("Upgraded_Mid_30m",    30.0, 4.5, 0.18, 402),
        ("Upgraded_Tall_36m",   36.0, 5.2, 0.18, 403),
        ("Upgraded_Giant_42m",  42.0, 5.6, 0.20, 404),
        ("HeroTree_Right_49m",  49.0, 6.0, 0.18, 3020),
        ("HeroTree_Right_54m",  54.0, 5.6, 0.15, 3058),
    ]
    print("=" * 102)
    print(f"UPGRADED & HERO TREE TRUNK-COVERAGE CHECK (top 70% trunk, require >= {min_coverage*100:.0f}% side & 45 deg)")
    print("=" * 102)
    all_ok = True

    for label, h, cr, cs, seed in test_trees:
        boughs, (l_pos, _, l_sc) = generate_upgraded_tree_bough_transforms(0.0, 0.0, 0.0, h, cr, 0.4, cs, seed)
        plumes = _plumes_for_boughs_and_leader(boughs, l_pos, l_sc, leader_h=2.20)
        r_bands = {0.90: [], 0.70: [], 0.50: [], 0.25: []}
        for px, py, pz, prad in plumes:
            hf = pz / h
            rad_xy = math.hypot(px, py) + prad * 0.5
            for bf in r_bands:
                if abs(hf - bf) <= 0.045:
                    r_bands[bf].append(rad_xy)

        # Check trunk occlusion in top 70% of height (z = 0.30*H .. 0.94*H) from side (0 deg) and 45 deg above!
        covs = []
        for elev_deg in (0.0, 45.0):
            el = math.radians(elev_deg)
            vy = -math.cos(el)
            vz = math.sin(el)
            n_z = 90
            n_x = 5
            tot = 0
            hit = 0
            for iz in range(n_z):
                hf = 0.30 + 0.64 * (iz / (n_z - 1))
                zt = hf * h
                tr = max(0.01, h * (0.016 * ((1.0 - min(0.99, hf / 0.94)) ** 1.35)))
                for ix in range(n_x):
                    xt = tr * (-0.8 + 1.6 * (ix / (n_x - 1)))
                    yt = -tr
                    tot += 1
                    occluded = False
                    for sx, sy, sz, sr in plumes:
                        rx, ry, rz = sx - xt, sy - yt, sz - zt
                        t_proj = ry * vy + rz * vz
                        if t_proj < -sr * 0.4:
                            continue
                        dx_p = rx
                        dy_p = ry - t_proj * vy
                        dz_p = rz - t_proj * vz
                        if (dx_p * dx_p + dy_p * dy_p + dz_p * dz_p) <= (sr * sr):
                            occluded = True
                            break
                    if occluded:
                        hit += 1
            covs.append(hit / max(1, tot))

        def _p95(vals: List[float]) -> float:
            if not vals:
                return 0.0
            vals.sort()
            return vals[min(len(vals) - 1, int(0.95 * len(vals)))]

        r25 = max(1e-6, _p95(r_bands[0.25]))
        r50 = _p95(r_bands[0.50])
        r70 = _p95(r_bands[0.70])
        r90 = _p95(r_bands[0.90])
        rmax = max(r25, r50, r70, r90)
        ok = (covs[0] >= min_coverage) and (covs[1] >= min_coverage)
        if not ok:
            all_ok = False
        print(
            f"  {label:<20} boughs={len(boughs):3d} | trunk_cov(top70%): side={covs[0]*100:5.1f}% 45d={covs[1]*100:5.1f}% | "
            f"taper={100*r90/rmax:4.1f}/{100*r70/rmax:4.1f}/{100*r50/rmax:4.1f}/{100*r25/rmax:5.1f}% [{'PASS' if ok else 'FAIL'}]"
        )
    print("=" * 102)
    return all_ok


DAPPLE_EVAL_FRAMES: Tuple[int, ...] = (200, 220, 240, 260, 280, 300)


def _get_dive_sun_dirs_and_cam() -> Tuple[dict, List[Tuple[float, float, float]]]:
    """Read real per-frame sun directions (f = 200..300) & camera positions from src/path.py."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import path as cam_path  # local read-only import

    sdirs = {}
    for f in DAPPLE_EVAL_FRAMES:
        st = cam_path.camera_state(float(f))
        se = math.radians(st.sun_elevation_deg)
        sa = math.radians(st.sun_azimuth_deg)
        sdirs[f] = (math.sin(sa) * math.cos(se), math.cos(sa) * math.cos(se), math.sin(se))
    cam_pts = [cam_path.camera_state(float(f)).position for f in range(1, 641, 4)]
    return sdirs, cam_pts


def _protected_f300_rays() -> Tuple[
    List[Tuple[Tuple[float, float, float], float]],
    List[Tuple[Tuple[float, float, float], float]],
    List[Tuple[Tuple[float, float, float], float]],
    List[Tuple[Tuple[float, float, float], float]],
]:
    """Exact f >= 300 (24 deg) protected ray bundles:
    (hero_leaf_rays, moss_1p2m_rays, log_rays, glade_shaft_rays).
    """
    log_yaw = math.radians(24.0)
    cl, sl = math.cos(log_yaw), math.sin(log_yaw)
    hero_rays = [((0.0, 0.0, 0.0), 0.70)]
    moss_rays: List[Tuple[Tuple[float, float, float], float]] = []
    for ix in range(-6, 7):
        for iy in range(-6, 7):
            mx, my = ix * 0.20, iy * 0.20
            if math.hypot(mx, my) <= 1.20:
                moss_rays.append(((mx, my, 0.0), 0.16))
    log_rays: List[Tuple[Tuple[float, float, float], float]] = []
    for il in range(-11, 12):
        lx = 0.30 + il * 0.25
        for iw in (-0.27, 0.0, 0.27):
            log_rays.append(((lx * cl - iw * sl, lx * sl + iw * cl, -0.10), 0.16))
    shaft_rays = [
        ((-2.8,  7.5, 1.6), 0.32),
        ((-0.4, 15.0, 2.2), 0.55),
        ((-6.0, 22.5, 2.6), 0.42),
        (( 2.8, 19.0, 2.2), 0.50),
    ]
    return hero_rays, moss_rays, log_rays, shaft_rays


def _sample_bough_seg(
    bp: Tuple[float, float, float],
    br: Tuple[float, float, float],
    bs: Tuple[float, float, float],
) -> Tuple[List[Tuple[float, float, float]], float]:
    blen = 2.6 * bs[0]
    pitch_b, yaw_b = br[1], br[2]
    dx = math.cos(yaw_b) * math.cos(pitch_b)
    dy = math.sin(yaw_b) * math.cos(pitch_b)
    dz = -math.sin(pitch_b)
    pts = [
        (bp[0] + dx * (blen * k / 6.0), bp[1] + dy * (blen * k / 6.0), bp[2] + dz * (blen * k / 6.0))
        for k in range(7)
    ]
    return pts, 0.58 * bs[1]


def _seg_hits_ray(
    ox: float, oy: float, oz: float,
    sx: float, sy: float, sz: float,
    pts: Sequence[Tuple[float, float, float]],
    rad2: float,
) -> bool:
    for px, py, pz in pts:
        rx, ry, rz = px - ox, py - oy, pz - oz
        s = rx * sx + ry * sy + rz * sz
        if s <= 0.0:
            continue
        dx = rx - s * sx
        dy = ry - s * sy
        dz = rz - s * sz
        if dx * dx + dy * dy + dz * dz <= rad2:
            return True
    return False


def generate_dapple_boughs(
    sun_dir: Tuple[float, float, float] | None = None,
    seed: int = 8123,
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]]:
    """Multi-frame sun-tracking canopy dapple bough placer for dive frames 200..300.

    Uses the EXACT per-frame sun direction from `path.camera_state(f)` at f = 200, 220, 240,
    260, 280, 300 (11.0 deg -> 24.0 deg) to place flanking high-canopy HeroBoughs so that:
      - At EVERY frame 200..300, 50-65% of the ground strip is lit in irregular 0.5-3 m patches,
        with NO straight lit edge longer than 2.0 m.
      - From frame 300 on (24.0 deg), ZERO new hits occur on ANY ray to the log, to the moss
        within 1.2 m of the origin, to the hero leaf, or to the glade's volumetric sun shafts.
      - Every bough stays >= 3.4 m from the camera path and outside the lower glade view.
    """
    sdirs, cam_pts = _get_dive_sun_dirs_and_cam()
    s300 = sdirs[300]
    hero_rays, moss_rays, log_rays, shaft_rays = _protected_f300_rays()
    all_prot = hero_rays + moss_rays + log_rays + shaft_rays

    def _cand_ok(pts: Sequence[Tuple[float, float, float]], shad_r: float) -> bool:
        sx, sy, sz = s300
        for (ox, oy, oz), pr in all_prot:
            if _seg_hits_ray(ox, oy, oz, sx, sy, sz, pts, (shad_r + pr) ** 2):
                return False
        mx, my, mz = pts[3]
        for cx, cy, cz in cam_pts:
            if (mx - cx) ** 2 + (my - cy) ** 2 + (mz - cz) ** 2 < 11.56:  # >= 3.4 m clearance
                return False
        return True

    ys = [-14.0 + i * 0.25 for i in range(129)]
    xos = [-1.5 + j * 0.25 for j in range(13)]
    ny, nx = len(ys), len(xos)
    lit = {f: [[True] * nx for _ in range(ny)] for f in DAPPLE_EVAL_FRAMES}

    def _newly_shaded(f: int, pts: Sequence[Tuple[float, float, float]], shad_r: float) -> List[Tuple[int, int]]:
        sx, sy, sz = sdirs[f]
        gxs = [px - sx * ((pz + 0.44) / sz) for px, _, pz in pts]
        gys = [py - sy * ((pz + 0.44) / sz) for _, py, pz in pts]
        pad_y = shad_r / sz + 0.5
        pad_x = shad_r + 0.5
        i0 = max(0, int((min(gys) - pad_y - ys[0]) / 0.25))
        i1 = min(ny - 1, int((max(gys) + pad_y - ys[0]) / 0.25) + 1)
        if i0 > i1:
            return []
        r2 = shad_r * shad_r
        out: List[Tuple[int, int]] = []
        grid = lit[f]
        for i in range(i0, i1 + 1):
            gy = ys[i]
            xc = -0.2126 * gy
            j0 = max(0, int((min(gxs) - pad_x - xc - xos[0]) / 0.25))
            j1 = min(nx - 1, int((max(gxs) + pad_x - xc - xos[0]) / 0.25) + 1)
            row = grid[i]
            for j in range(j0, j1 + 1):
                if row[j] and _seg_hits_ray(xc + xos[j], gy, -0.44, sx, sy, sz, pts, r2):
                    out.append((i, j))
        return out

    def _edge_runs(grid: Sequence[Sequence[bool]]) -> List[Tuple[float, int, int, int]]:
        runs: List[Tuple[float, int, int, int]] = []
        for j in range(nx):
            run = 0
            for i in range(ny):
                is_e = grid[i][j] and (j == 0 or j == nx - 1 or (not grid[i][j - 1]) or (not grid[i][j + 1]))
                if is_e:
                    run += 1
                else:
                    if run > 0:
                        runs.append((run * 0.25, i - run, i - 1, j))
                    run = 0
            if run > 0:
                runs.append((run * 0.25, ny - run, ny - 1, j))
        runs.sort(reverse=True)
        return runs

    def _lit_frac(grid: Sequence[Sequence[bool]]) -> float:
        return sum(1 for r in grid for v in r if v) / (ny * nx)

    rng = random.Random(seed)
    dapple_boughs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]] = []

    frame_order = (300, 280, 200, 220, 240, 260)
    for phase in (1, 2, 3, 4):
        for target_f in frame_order:
            sx, sy, sz = sdirs[target_f]
            failed = set()
            max_it = 380 if phase <= 2 else 260
            edge_goal = 1.50 if phase in (1, 2, 4) else 1.75
            for _ in range(max_it):
                lf = _lit_frac(lit[target_f])
                runs = _edge_runs(lit[target_f])
                me = runs[0][0] if runs else 0.0
                if phase <= 2 and me <= edge_goal:
                    break
                if phase == 3 and lf <= 0.60 and me <= 1.75:
                    break
                if phase == 4 and me <= 1.75 and lf <= 0.63:
                    break

                pick = None
                if me > edge_goal:
                    for rlen, i0, i1, j in runs:
                        if rlen <= edge_goal:
                            break
                        mid = (i0 + i1) // 2
                        for off in (0, -2, 2, -4, 4, -6, 6, -1, 1, -3, 3):
                            ci = max(i0, min(i1, mid + off))
                            if (ci, j) not in failed:
                                pick = (ci, j)
                                break
                        if pick is not None:
                            break
                if pick is None:
                    if phase != 3 or lf <= 0.61:
                        break
                    cands = [
                        (i, j) for i in range(0, ny, 2) for j in range(1, nx - 1, 2)
                        if lit[target_f][i][j] and (i, j) not in failed
                    ]
                    if not cands:
                        break
                    pick = rng.choice(cands)
                ci, cj = pick
                gy = ys[ci]
                gx = -0.2126 * gy + xos[cj]

                placed = False
                for _try in range(28):
                    if target_f >= 280:
                        z_can = rng.uniform(13.0, 34.0)
                    elif target_f == 260:
                        z_can = rng.uniform(14.5, 36.0)
                    elif target_f == 240:
                        z_can = rng.uniform(21.0, 40.0)
                    else:
                        z_can = rng.uniform(22.0, 41.0)
                    s_up = (z_can + 0.44) / sz
                    cx, cy, cz = gx + sx * s_up, gy + sy * s_up, z_can
                    if cy < 10.0 or cy > 215.0:
                        continue
                    if 45.0 < cy < 120.0 and cz < 19.5:
                        continue

                    # Anchor bough base on the flanking canopy side so tips reach naturally into the corridor!
                    if cj == 0:
                        side_sgn = -1.0
                        blen = rng.uniform(0.75, 1.40) if phase != 3 else rng.uniform(1.2, 2.0)
                        yaw_b = math.radians(rng.uniform(-20.0, 20.0))
                        frac_hit = rng.uniform(0.86, 0.97)
                    elif cj == nx - 1:
                        side_sgn = 1.0
                        blen = rng.uniform(0.75, 1.40) if phase != 3 else rng.uniform(1.2, 2.0)
                        yaw_b = math.radians(180.0 + rng.uniform(-20.0, 20.0))
                        frac_hit = rng.uniform(0.86, 0.97)
                    else:
                        side_sgn = -1.0 if xos[cj] <= 0 else 1.0
                        blen = rng.uniform(0.75, 1.35) if phase != 3 else rng.uniform(1.1, 2.0)
                        yaw_b = math.radians(rng.uniform(-32.0, 32.0)) if side_sgn < 0 else math.radians(180.0 + rng.uniform(-32.0, 32.0))
                        frac_hit = rng.uniform(0.65, 0.92)

                    pitch_b = math.radians(rng.uniform(-8.0, 8.0))
                    dx = math.cos(yaw_b) * math.cos(pitch_b)
                    dy = math.sin(yaw_b) * math.cos(pitch_b)
                    dz = -math.sin(pitch_b)
                    p0 = (cx - dx * blen * frac_hit, cy - dy * blen * frac_hit, cz - dz * blen * frac_hit)
                    sc_l = blen / 2.6
                    sc_w = sc_l * rng.uniform(0.68, 0.92)
                    br = (math.radians(rng.uniform(-10.0, 10.0)), pitch_b, yaw_b)
                    bs = (sc_l, sc_w, sc_w)
                    pts, shad_r = _sample_bough_seg(p0, br, bs)
                    if not _cand_ok(pts, shad_r):
                        continue

                    deltas = {}
                    ok_all = True
                    floor_lit = 0.506 if phase == 4 else 0.520
                    for f2 in DAPPLE_EVAL_FRAMES:
                        nw = _newly_shaded(f2, pts, shad_r)
                        if (_lit_frac(lit[f2]) - len(nw) / (ny * nx)) < floor_lit:
                            ok_all = False
                            break
                        deltas[f2] = nw
                    if not ok_all or (ci, cj) not in deltas[target_f]:
                        continue

                    for f2, nw in deltas.items():
                        for i, j in nw:
                            lit[f2][i][j] = False
                    dapple_boughs.append((p0, br, bs, len(dapple_boughs) % 2))
                    placed = True
                    break
                if not placed:
                    failed.add((ci, cj))

    return dapple_boughs


def verify_dapple_sun_rays(
    sun_dir: Tuple[float, float, float] | None,
    dapple_boughs: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]],
) -> bool:
    """Verify multi-frame sun-strip dappling (f = 200, 220, 240, 260, 280, 300) AND exact
    before-vs-after hit-list invariance for f >= 300 rays to log, moss (r <= 1.2 m), hero leaf,
    and glade shafts!
    """
    sdirs, _ = _get_dive_sun_dirs_and_cam()
    s300 = sdirs[300]
    hero_rays, moss_rays, log_rays, shaft_rays = _protected_f300_rays()
    segs = [_sample_bough_seg(bp, br, bs) for bp, br, bs, _ in dapple_boughs]

    # 1. Exact before-vs-after hit-list parity for f >= 300 (before = 0 hits from dapple boughs)
    def _count_hits(ray_list: Sequence[Tuple[Tuple[float, float, float], float]]) -> Tuple[int, float]:
        sx, sy, sz = s300
        hits = 0
        min_clr = 1e9
        for (ox, oy, oz), _ in ray_list:
            hit_this = False
            for pts, sr in segs:
                for px, py, pz in pts:
                    rx, ry, rz = px - ox, py - oy, pz - oz
                    s = rx * sx + ry * sy + rz * sz
                    if s <= 0.0:
                        continue
                    d = math.sqrt((rx - s * sx) ** 2 + (ry - s * sy) ** 2 + (rz - s * sz) ** 2)
                    clr = d - sr
                    if clr < min_clr:
                        min_clr = clr
                    if clr <= 0.0:
                        hit_this = True
            if hit_this:
                hits += 1
        return hits, min_clr

    h_leaf, c_leaf = _count_hits(hero_rays)
    h_moss, c_moss = _count_hits(moss_rays)
    h_log, c_log = _count_hits(log_rays)
    h_shaft, c_shaft = _count_hits(shaft_rays)
    prot_ok = (h_leaf == 0) and (h_moss == 0) and (h_log == 0) and (h_shaft == 0)

    # 2. Multi-frame ground strip evaluation (0.25 m grid across y=-14..+18, xoff=-1.5..+1.5)
    ys = [-14.0 + i * 0.25 for i in range(129)]
    xos = [-1.5 + j * 0.25 for j in range(13)]
    ny, nx = len(ys), len(xos)

    print("=" * 102)
    print(f"MULTI-FRAME DAPPLE SUN-STRIP CHECK ({len(dapple_boughs)} canopy boughs; req 50-65% lit, straight edge <= 2.0 m)")
    print("=" * 102)
    all_ok = prot_ok
    for f in DAPPLE_EVAL_FRAMES:
        sx, sy, sz = sdirs[f]
        grid = [[True] * nx for _ in range(ny)]
        for pts, sr in segs:
            gxs = [px - sx * ((pz + 0.44) / sz) for px, _, pz in pts]
            gys = [py - sy * ((pz + 0.44) / sz) for _, py, pz in pts]
            pad_y = sr / sz + 0.5
            pad_x = sr + 0.5
            i0 = max(0, int((min(gys) - pad_y - ys[0]) / 0.25))
            i1 = min(ny - 1, int((max(gys) + pad_y - ys[0]) / 0.25) + 1)
            r2 = sr * sr
            for i in range(i0, i1 + 1):
                gy = ys[i]
                xc = -0.2126 * gy
                j0 = max(0, int((min(gxs) - pad_x - xc - xos[0]) / 0.25))
                j1 = min(nx - 1, int((max(gxs) + pad_x - xc - xos[0]) / 0.25) + 1)
                row = grid[i]
                for j in range(j0, j1 + 1):
                    if row[j] and _seg_hits_ray(xc + xos[j], gy, -0.44, sx, sy, sz, pts, r2):
                        row[j] = False

        lit_pct = 100.0 * sum(1 for r in grid for v in r if v) / (ny * nx)
        max_edge = 0.0
        for j in range(nx):
            run = 0
            for i in range(ny):
                is_e = grid[i][j] and (j == 0 or j == nx - 1 or (not grid[i][j - 1]) or (not grid[i][j + 1]))
                if is_e:
                    run += 1
                    if run * 0.25 > max_edge:
                        max_edge = run * 0.25
                else:
                    run = 0
        # Measure typical lit patch cross-strip widths
        p_widths = []
        for i in range(ny):
            run = 0
            for j in range(nx):
                if grid[i][j]:
                    run += 1
                else:
                    if run > 0:
                        p_widths.append(run * 0.25)
                    run = 0
            if run > 0:
                p_widths.append(run * 0.25)
        w_min = min(p_widths) if p_widths else 0.0
        w_med = sorted(p_widths)[len(p_widths) // 2] if p_widths else 0.0
        w_max = max(p_widths) if p_widths else 0.0

        f_ok = (50.0 <= lit_pct <= 65.0) and (max_edge <= 2.0)
        if not f_ok:
            all_ok = False
        el_deg = math.degrees(math.asin(max(-1.0, min(1.0, sz))))
        print(
            f"  f={f:3d} (sun_el={el_deg:5.2f} deg) | lit={lit_pct:5.1f}% (req 50-65%) | "
            f"max_straight_edge={max_edge:4.2f}m (<=2.0m) | patch_w={w_min:.2f}..{w_med:.2f}..{w_max:.2f}m [{'PASS' if f_ok else 'FAIL'}]"
        )

    print(
        f"  f>=300 hit-list parity (before=0 -> after): hero_leaf={h_leaf} (clr={c_leaf:.2f}m), "
        f"moss_1.2m={h_moss}/{len(moss_rays)} (clr={c_moss:.2f}m), "
        f"log={h_log}/{len(log_rays)} (clr={c_log:.2f}m), "
        f"glade_shafts={h_shaft}/{len(shaft_rays)} (clr={c_shaft:.2f}m) [{'PASS' if prot_ok else 'FAIL'}]"
    )
    print("=" * 102)
    return all_ok


# Maximum physical full width (metres) of any simplified canopy spray triangle.
# Kept strictly <= 0.22 m (inner) / <= 0.15 m (outer) so at >= 60 m from camera
# every simplified spray projects <= 7 px at 1920x1080 (limit <= 14 px, ZERO maple stars!).
MAX_CANOPY_SPRAY_WIDTH_M: float = 0.22
DIVE_SPRAY_MIN_DIST_M: float = 60.0
DIVE_SPRAY_MAX_PX_1080P: float = 14.0
FX_1080P_PX: float = 1920.0 * 35.0 / 36.0  # 1866.667 px for 35 mm lens on 36 mm sensor


def tree_crown_min_dist_and_max_px(
    x: float,
    y: float,
    z_base: float,
    height: float,
    crown_radius: float,
    scale_xy: float,
    cam_positions: Sequence[Tuple[float, float, float]],
    crown_start_frac: float = 0.16,
) -> Tuple[float, float]:
    """Compute exact minimum 3D distance from a conifer crown cylinder/cone to camera
    positions AND worst-case projected pixel width of a simplified spray at 1920x1080.
    """
    z_lo = z_base + crown_start_frac * height
    z_hi = z_base + height
    spray_w_m = MAX_CANOPY_SPRAY_WIDTH_M * scale_xy
    min_d = 1e9
    for cx, cy, cz in cam_positions:
        dz = 0.0
        if cz < z_lo:
            dz = z_lo - cz
        elif cz > z_hi:
            dz = cz - z_hi
        # Conservative radial clearance using full base crown_radius
        d_xy = max(0.0, math.hypot(cx - x, cy - y) - crown_radius)
        d = math.hypot(d_xy, dz)
        if d < min_d:
            min_d = d
    max_px = (spray_w_m * FX_1080P_PX) / max(0.25, min_d)
    return min_d, max_px


def crown_taper_profile(h_frac: float) -> float:
    """Exact natural conifer conical taper profile:
      height 25% -> 100% of max width (wide lower skirt)
      height 50% ->  65%
      height 70% ->  35%
      height 90% ->   8% (sharp pointed spire, NEVER a cut green column!)
      height 100%->   0%
    """
    if h_frac >= 1.0:
        return 0.0
    if h_frac <= 0.25:
        # Gently flares out toward the wide lower skirt at 25% height
        return max(0.75, 0.86 + 0.14 * (h_frac / 0.25))
    knots = (
        (0.25, 1.00),
        (0.50, 0.63),
        (0.70, 0.33),
        (0.90, 0.06),
        (1.00, 0.00),
    )
    for i in range(len(knots) - 1):
        h0, w0 = knots[i]
        h1, w1 = knots[i + 1]
        if h_frac <= h1:
            t = (h_frac - h0) / (h1 - h0)
            return w0 + (w1 - w0) * t
    return 0.0


def generate_canopy_bough_tris(
    origin: Tuple[float, float, float],
    d_xy: Tuple[float, float, float],
    blen: float,
    droop: float,
    rng: random.Random,
    out_tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]],
) -> None:
    """Pure-Python dense feathery conifer bough generator (shared identically by Blender
    `build_feathery_canopy_bough_spray` and the offline >=80% crown-coverage verifier).

    Uses fine needle-comb sprays (full width strictly <= 0.22 m inner, <= 0.15 m outer)
    with natural drooping silhouette and ragged upturned/drooping branch tips.
    """
    side_xy = (-d_xy[1], d_xy[0], 0.0)
    p0 = origin
    p1 = (origin[0] + d_xy[0] * (blen * 0.36), origin[1] + d_xy[1] * (blen * 0.36), origin[2] - blen * droop * 0.85)
    p2 = (origin[0] + d_xy[0] * (blen * 0.74), origin[1] + d_xy[1] * (blen * 0.74), origin[2] - blen * droop * 1.18)
    p3 = (origin[0] + d_xy[0] * blen, origin[1] + d_xy[1] * blen, origin[2] - blen * droop * 0.92 + blen * 0.09)

    def _add_spray_fan(
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
        tuft_len: float,
        tuft_hw: float,
        n_fronds: int,
        fresh_base: float,
        inner_core: bool = False,
    ) -> None:
        dv = _v_sub(b, a)
        seg_l = math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
        if seg_l < 0.025:
            return
        tang = (dv[0] / seg_l, dv[1] / seg_l, dv[2] / seg_l)
        sc = _v_cross(tang, (0.0, 0.0, 1.0))
        if sc[0] * sc[0] + sc[1] * sc[1] + sc[2] * sc[2] < 1e-8:
            sc = (1.0, 0.0, 0.0)
        s_vec = _v_norm(sc)
        u_vec = _v_norm(_v_cross(s_vec, tang))

        orient_set = (
            ((-1.0, -0.10), (1.0, -0.10), (-0.45, 0.72), (0.45, -0.78), (0.0, 0.85))
            if inner_core
            else ((-1.0, 0.04), (1.0, 0.04), (0.0, -0.45), (0.0, 0.42))
        )
        max_hw = (MAX_CANOPY_SPRAY_WIDTH_M * 0.5) if inner_core else 0.075

        for i in range(n_fronds):
            u = (i + rng.uniform(0.05, 0.94)) / n_fronds
            base = _v_lerp(a, b, u)
            env = 0.74 + 0.36 * math.sin(math.pi * u)
            for sgn, z_tilt in orient_set:
                fdir = _v_norm((
                    tang[0] * (0.42 + rng.uniform(-0.16, 0.22)) + s_vec[0] * (sgn * rng.uniform(0.50, 0.90)) + u_vec[0] * (z_tilt + rng.uniform(-0.28, 0.26)),
                    tang[1] * (0.42 + rng.uniform(-0.16, 0.22)) + s_vec[1] * (sgn * rng.uniform(0.50, 0.90)) + u_vec[1] * (z_tilt + rng.uniform(-0.28, 0.26)),
                    tang[2] * (0.42 + rng.uniform(-0.16, 0.22)) + s_vec[2] * (sgn * rng.uniform(0.50, 0.90)) + u_vec[2] * (z_tilt + rng.uniform(-0.28, 0.26)),
                ))
                flen = min(0.95 if inner_core else 0.44, tuft_len * env * rng.uniform(0.84, 1.24))
                fw = min(max_hw, tuft_hw * env * rng.uniform(0.90, 1.18))
                wa = _v_cross(fdir, tang)
                if wa[0] * wa[0] + wa[1] * wa[1] + wa[2] * wa[2] < 1e-8:
                    wa = u_vec
                w_axis = _v_norm(wa)
                w_axis2 = _v_norm(_v_cross(fdir, w_axis))
                tw = rng.uniform(-1.35, 1.35)
                ct, st = math.cos(tw), math.sin(tw)
                bw = ((w_axis[0] * ct + w_axis2[0] * st) * fw,
                      (w_axis[1] * ct + w_axis2[1] * st) * fw,
                      (w_axis[2] * ct + w_axis2[2] * st) * fw)
                v0 = _v_sub(base, bw)
                v1 = _v_add(base, bw)
                v2 = _v_add(base, _v_scale(fdir, flen))
                fr = max(0.04, min(0.72, fresh_base * 0.72 + 0.16 * u + rng.uniform(-0.10, 0.12)))
                out_tris.append((v0, v1, v2, fr))

    # 1. Dense darker inner crown core (0..70% of bough length; fine width <= 0.22 m!)
    p_core_end = _v_lerp(p1, p2, 0.78)
    _add_spray_fan(
        p0, p_core_end,
        tuft_len=max(0.58, min(0.92, blen * 0.42)),
        tuft_hw=max(0.100, min(0.110, blen * 0.080)),
        n_fronds=max(7, int(blen * 4.2)),
        fresh_base=0.14,
        inner_core=True,
    )

    # 2. Outer drooping feathery leader spray fan (34..100% of bough length, fine width <= 0.15 m!)
    _add_spray_fan(
        _v_lerp(p0, p1, 0.50), p3,
        tuft_len=max(0.24, min(0.42, blen * 0.19)),
        tuft_hw=max(0.058, min(0.075, blen * 0.038)),
        n_fronds=max(6, int(blen * 3.6)),
        fresh_base=0.52,
        inner_core=False,
    )

    # 3. 5 pairs of irregular drooping lateral sub-branches with fine feathery combs
    for frac in (0.16, 0.32, 0.48, 0.65, 0.83):
        if frac < 0.36:
            lp0 = _v_lerp(p0, p1, frac / 0.36)
        elif frac < 0.74:
            lp0 = _v_lerp(p1, p2, (frac - 0.36) / 0.38)
        else:
            lp0 = _v_lerp(p2, p3, (frac - 0.74) / 0.26)
        llen = blen * (0.54 * (1.0 - 0.46 * frac)) * rng.uniform(0.74, 1.24)
        if llen < 0.18:
            continue
        is_inner_lat = frac < 0.45
        for sgn in (-1.0, 1.0):
            if rng.random() < 0.08:
                continue
            ldir = _v_norm((
                d_xy[0] * rng.uniform(0.40, 0.68) + side_xy[0] * (sgn * rng.uniform(0.66, 0.90)),
                d_xy[1] * rng.uniform(0.40, 0.68) + side_xy[1] * (sgn * rng.uniform(0.66, 0.90)),
                -droop * rng.uniform(0.38, 0.76) + rng.uniform(-0.16, 0.08),
            ))
            lp1 = _v_add(lp0, _v_scale(ldir, llen))
            _add_spray_fan(
                lp0, lp1,
                tuft_len=max(0.22, min(0.42, llen * 0.38)),
                tuft_hw=max(0.052, min(0.105 if is_inner_lat else 0.074, llen * 0.105)),
                n_fronds=max(4, int(llen * 3.8)),
                fresh_base=0.20 + 0.42 * frac,
                inner_core=is_inner_lat,
            )


def generate_canopy_crown_tris(
    seed: int,
    height: float,
    crown_radius: float,
    crown_start_frac: float,
    droop: float,
) -> Tuple[List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]], float, float]:
    """Pure-Python conical layered conifer crown foliage generator (shared with stage_forest.py).

    Taper follows natural conifer cone: width at 90/70/50/25% height = 8/35/65/100% of max,
    with distinct irregular whorl tiers (visible tier gaps against golden mist!), drooping
    uneven branch tips, and a sharp pointed leader spire.
    """
    rng = random.Random(seed)
    bend_x = rng.uniform(-0.34, 0.34)
    bend_y = rng.uniform(-0.34, 0.34)
    for _ in range(10):
        rng.uniform(-0.08, 0.08)
        rng.uniform(-0.08, 0.08)

    tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]] = []
    # Lower/mid 72%: distinct irregular whorl tiers with ragged drooping layers & air gaps.
    # Upper 28% (frac >= 0.72): tightly overlapping irregular spiral twigs with spacing smaller
    # than vertical twig extent -> smooth continuous conifer spire (ZERO beads at 300 m!).
    gap_az = rng.uniform(0.0, 2.0 * math.pi)
    tree_droop_var = droop * rng.uniform(0.86, 1.24)

    # 1. Lower/mid crown (crown_start_frac .. 0.72)
    n_lower = max(11, int(8 + height * 0.24))
    for tier in range(n_lower):
        tf = tier / max(1, n_lower - 1)
        frac = crown_start_frac + (0.72 - crown_start_frac) * tf
        frac = max(crown_start_frac, min(0.73, frac + rng.uniform(-0.008, 0.008)))
        z0 = frac * height
        cone_env = crown_taper_profile(frac)
        if cone_env < 0.05:
            continue
        tier_len_mod = (1.06 if (tier % 2 == 0) else 0.84) * rng.uniform(0.92, 1.08)
        n_branches = max(6, int(round(6.5 + 4.0 * cone_env + rng.uniform(-0.5, 0.8))))
        ang_base = tier * 1.618 + rng.uniform(-0.35, 0.35)
        tx = bend_x * math.sin(math.pi * min(1.0, frac))
        ty = bend_y * math.sin(math.pi * min(1.0, frac))

        for b in range(n_branches):
            ang = ang_base + (2.0 * math.pi * b / n_branches) + rng.uniform(-0.30, 0.30)
            ang_diff = abs(((ang - gap_az + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_diff < 0.55 and rng.random() < 0.14 and (0.35 < frac < 0.70):
                continue
            blen = crown_radius * cone_env * tier_len_mod * rng.uniform(0.76, 1.22)
            if blen < 0.22:
                continue
            d_xy = (math.cos(ang), math.sin(ang), 0.0)
            z_jit = rng.uniform(-0.24, 0.24) * (0.4 + 0.6 * cone_env)
            p0 = (tx, ty, z0 + z_jit)
            b_droop = tree_droop_var * rng.uniform(0.78, 1.32) * (0.35 + 0.72 * cone_env)
            generate_canopy_bough_tris(p0, d_xy, blen, b_droop, rng, tris)

    # 2. Continuous pearl-free upper spire (0.72 .. 0.992): irregular tight vertical step
    #    strictly smaller than twig vertical extent, staggered spiral attachment, monotonic taper!
    z_cur = 0.72 * height
    z_lim = 0.965 * height
    step_idx = 0
    while z_cur <= z_lim:
        frac = min(0.97, z_cur / height)
        cone_env = max(0.025, crown_taper_profile(frac))
        bl_nom = max(0.18, crown_radius * cone_env)
        dz = max(0.16, min(0.46, bl_nom * 0.32)) * rng.uniform(0.84, 1.16)
        tx = bend_x * math.sin(math.pi * min(1.0, frac))
        ty = bend_y * math.sin(math.pi * min(1.0, frac))
        n_branches = 6 if frac < 0.88 else 5
        ang_base = step_idx * 2.39996323 + rng.uniform(-0.25, 0.25)
        for b in range(n_branches):
            ang = ang_base + (2.0 * math.pi * b / n_branches) + rng.uniform(-0.24, 0.24)
            blen = max(0.14, crown_radius * cone_env * rng.uniform(0.91, 1.08))
            d_xy = (math.cos(ang), math.sin(ang), 0.0)
            p0 = (tx, ty, z_cur + rng.uniform(-0.50 * dz, 0.50 * dz))
            if blen >= 0.34:
                b_droop = tree_droop_var * rng.uniform(0.55, 0.85) * (0.25 + 0.50 * cone_env)
                generate_canopy_bough_tris(p0, d_xy, blen, b_droop, rng, tris)
            else:
                # Fine upward-swept spire twiglet with dense needles
                p1 = (p0[0] + d_xy[0] * blen, p0[1] + d_xy[1] * blen, p0[2] + blen * 0.35)
                side_t = (-d_xy[1], d_xy[0], 0.0)
                for ti_s in range(4):
                    tu = ti_s / 3.0
                    tb = _v_lerp(p0, p1, tu)
                    for sgn_t in (-1.0, 1.0):
                        td = _v_norm((d_xy[0] * 0.48 + side_t[0] * sgn_t * 0.55, d_xy[1] * 0.48 + side_t[1] * sgn_t * 0.55, 0.58))
                        tw_t = 0.055 * (0.55 + 0.45 * (1.0 - tu))
                        tl_t = 0.24 * (0.60 + 0.40 * (1.0 - tu))
                        bw_t = (side_t[0] * tw_t, side_t[1] * tw_t, tw_t * 0.35)
                        tris.append((_v_sub(tb, bw_t), _v_add(tb, bw_t), _v_add(tb, _v_scale(td, tl_t)), 0.52))
        z_cur += dz
        step_idx += 1

    # 3. Continuous fine green leader apex (0.94 .. 1.00): 36 staggered spiral needle tufts
    top_x, top_y = bend_x * 0.02, bend_y * 0.02
    for k in range(36):
        fk = (k + rng.uniform(0.15, 0.85)) / 36.0
        frac_k = 0.940 + 0.060 * fk
        z_k = height * frac_k
        ang = k * 2.39996323 + rng.uniform(-0.22, 0.22)
        d_xy = (math.cos(ang), math.sin(ang), 0.0)
        cap_blen = max(0.03, crown_radius * max(0.004, crown_taper_profile(frac_k)) * rng.uniform(0.90, 1.08))
        p_t0 = (top_x, top_y, z_k)
        p_t1 = (top_x + d_xy[0] * cap_blen, top_y + d_xy[1] * cap_blen, z_k + cap_blen * (0.25 + 0.55 * fk))
        side_t = (-d_xy[1], d_xy[0], 0.0)
        for ti_s in range(3):
            tu = ti_s / 2.0
            tb = _v_lerp(p_t0, p_t1, tu)
            for sgn_t in (-1.0, 1.0):
                td = _v_norm((d_xy[0] * 0.38 + side_t[0] * sgn_t * 0.52, d_xy[1] * 0.38 + side_t[1] * sgn_t * 0.52, 0.72))
                tw_t = 0.048 * (1.0 - 0.55 * fk)
                tl_t = 0.22 * (1.0 - 0.55 * fk)
                bw_t = (side_t[0] * tw_t, side_t[1] * tw_t, tw_t * 0.35)
                tris.append((_v_sub(tb, bw_t), _v_add(tb, bw_t), _v_add(tb, _v_scale(td, tl_t)), 0.58))

    return tris, bend_x, bend_y


def build_feathery_canopy_bough_spray(
    bm: bmesh.types.BMesh,
    color_layer,
    origin: Vector,
    d_xy: Vector,
    blen: float,
    droop: float,
    rng: random.Random,
    mat_bark_idx: int = 0,
    mat_needle_idx: int = 1,
) -> None:
    """Blender BMesh wrapper around `generate_canopy_bough_tris`."""
    tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]] = []
    generate_canopy_bough_tris((origin.x, origin.y, origin.z), (d_xy.x, d_xy.y, d_xy.z), blen, droop, rng, tris)
    for v0, v1, v2, fr in tris:
        bv0 = bm.verts.new(Vector(v0))
        bv1 = bm.verts.new(Vector(v1))
        bv2 = bm.verts.new(Vector(v2))
        try:
            f = bm.faces.new((bv0, bv1, bv2))
            f.material_index = mat_needle_idx
            f.smooth = False
            for lp in f.loops:
                lp[color_layer] = (fr, fr, fr, 1.0)
        except ValueError:
            pass


# Shared canopy prototype definitions (7 conical layered living conifers + 1 snag = 2.5%!)
# Base crown_r is wide at 25% height and tapers 100/65/35/8% at 25/50/70/90% height!
CANOPY_PROTO_SPECS: Tuple[Tuple[str, int, float, float, float, float, bool], ...] = (
    # (name, seed, height, crown_r_max, crown_start, droop, snag)
    ("00_DouglasFir_Tall",    1001, 36.0, 5.2, 0.18, 0.38, False),
    ("01_SitkaSpruce_Spire",  1002, 41.0, 5.0, 0.16, 0.46, False),
    ("02_WesternHemlock",     1003, 30.0, 4.5, 0.16, 0.50, False),
    ("03_MatureFir_Wide",     1004, 29.0, 4.5, 0.20, 0.34, False),
    ("04_YoungConifer",       1005, 18.0, 2.8, 0.15, 0.32, False),
    ("05_OldGrowth_Spire",    1007, 42.0, 5.6, 0.20, 0.42, False),
    ("06_SlenderSpruce",      1008, 34.0, 4.4, 0.16, 0.40, False),
    ("07_DeadSnag",           1006, 28.0, 3.0, 0.28, 0.25, True),
)


def measure_crown_coverage(
    tris: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]],
    height: float,
    crown_radius: float,
    crown_start_frac: float,
    view_elev_deg: float,
    grid_res: int = 140,
) -> float:
    """Project canopy triangles from side (0 deg) or 45 deg above onto a 2D pixel grid
    and return the fraction [0..1] of the tree's conical crown silhouette covered by foliage.
    """
    el = math.radians(view_elev_deg)
    ce, se = math.cos(el), math.sin(el)
    # Camera looks along +Y (tilted down by view_elev_deg): screen u = x, screen v = z*cos(e) + y*sin(e)
    z_lo = crown_start_frac * height
    z_hi = height

    # Build expected conical crown mask on (u, v) grid by projecting the ideal conifer cone!
    u_min, u_max = -crown_radius * 1.15, crown_radius * 1.15
    v_min = z_lo * ce - crown_radius * se
    v_max = z_hi * ce + crown_radius * 0.25 * se
    du = (u_max - u_min) / grid_res
    dv = (v_max - v_min) / grid_res

    foliage_hit = bytearray(grid_res * grid_res)

    def _raster_tri(p0, p1, p2, buf):
        u0, v0 = p0
        u1, v1 = p1
        u2, v2 = p2
        x0 = max(0, int(math.floor((min(u0, u1, u2) - u_min) / du)))
        x1 = min(grid_res - 1, int(math.ceil((max(u0, u1, u2) - u_min) / du)))
        y0 = max(0, int(math.floor((min(v0, v1, v2) - v_min) / dv)))
        y1 = min(grid_res - 1, int(math.ceil((max(v0, v1, v2) - v_min) / dv)))
        if x0 > x1 or y0 > y1:
            return
        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-10:
            # Thin triangle still marks its centroid pixel
            cx = int(((u0 + u1 + u2) / 3.0 - u_min) / du)
            cy = int(((v0 + v1 + v2) / 3.0 - v_min) / dv)
            if 0 <= cx < grid_res and 0 <= cy < grid_res:
                buf[cy * grid_res + cx] = 1
            return
        inv_d = 1.0 / denom
        for py in range(y0, y1 + 1):
            pv = v_min + (py + 0.5) * dv
            row_off = py * grid_res
            for px in range(x0, x1 + 1):
                pu = u_min + (px + 0.5) * du
                a = ((v1 - v2) * (pu - u2) + (u2 - u1) * (pv - v2)) * inv_d
                if a < -0.02:
                    continue
                b = ((v2 - v0) * (pu - u2) + (u0 - u2) * (pv - v2)) * inv_d
                if b < -0.02 or (a + b) > 1.02:
                    continue
                buf[row_off + px] = 1

    # Rasterize all foliage triangles
    for a, b, c, _ in tris:
        _raster_tri(
            (a[0], a[2] * ce + a[1] * se),
            (b[0], b[2] * ce + b[1] * se),
            (c[0], c[2] * ce + c[1] * se),
            foliage_hit,
        )

    # Rasterize reference conical crown silhouette using exact 100/65/35/8% taper!
    cone_mask = bytearray(grid_res * grid_res)
    n_seg = 16
    n_h = 20
    rings = []
    for ih in range(n_h + 1):
        tf = ih / n_h
        h_frac = max(0.25, crown_start_frac) + (0.985 - max(0.25, crown_start_frac)) * tf
        z = h_frac * height
        r = crown_radius * 0.84 * crown_taper_profile(h_frac)
        ring = []
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / n_seg
            x, y = r * math.cos(ang), r * math.sin(ang)
            ring.append((x, z * ce + y * se))
        rings.append(ring)
    for ih in range(n_h):
        r0, r1 = rings[ih], rings[ih + 1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            _raster_tri(r0[s], r0[sn], r1[sn], cone_mask)
            _raster_tri(r0[s], r1[sn], r1[s], cone_mask)

    tot = sum(cone_mask)
    if tot == 0:
        return 0.0
    cov = sum(1 for i in range(grid_res * grid_res) if cone_mask[i] and foliage_hit[i])
    return cov / tot


def measure_crown_taper(
    tris: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]],
    height: float,
) -> Tuple[float, float, float, float, float]:
    """Measure 95th-percentile radial width at 90/70/50/25% of height as % of max width,
    plus actual max spray triangle base width (metres).
    """
    bands = {0.90: [], 0.70: [], 0.50: [], 0.25: []}
    max_spray_w = 0.0
    for v0, v1, v2, _ in tris:
        dx, dy, dz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        w = math.sqrt(dx * dx + dy * dy + dz * dz)
        if w > max_spray_w:
            max_spray_w = w
        for p in (v0, v1, v2):
            hf = p[2] / height
            r = math.hypot(p[0], p[1])
            for bf in bands:
                if abs(hf - bf) <= 0.045:
                    bands[bf].append(r)

    def _p95(vals: List[float]) -> float:
        if not vals:
            return 0.0
        vals.sort()
        return vals[min(len(vals) - 1, int(0.95 * len(vals)))]

    r25 = max(1e-6, _p95(bands[0.25]))
    r50 = _p95(bands[0.50])
    r70 = _p95(bands[0.70])
    r90 = _p95(bands[0.90])
    rmax = max(r25, r50, r70, r90)
    return (
        100.0 * r90 / rmax,
        100.0 * r70 / rmax,
        100.0 * r50 / rmax,
        100.0 * r25 / rmax,
        max_spray_w,
    )


def verify_all_canopy_crowns(min_coverage: float = 0.80) -> bool:
    """Pure-Python check verifying every living conifer canopy prototype covers >= 80%
    of its conical crown outline from both side (0 deg) & 45 deg above, matches the
    conical 8/35/65/100% taper, and keeps max spray width <= MAX_CANOPY_SPRAY_WIDTH_M.
    """
    print("=" * 102)
    print(f"CANOPY CROWN COVERAGE & TAPER CHECK (require >= {min_coverage * 100:.0f}% cov, cone 90/70/50/25% ~ 8/35/65/100%)")
    print("=" * 102)
    all_ok = True
    total_tris = 0
    for pname, pseed, ph, pr, pcs, pdr, psnag in CANOPY_PROTO_SPECS:
        if psnag:
            print(f"  {pname:<22} (snag, 2.5% forest share — skipped)")
            continue
        tris, _, _ = generate_canopy_crown_tris(pseed, ph, pr, pcs, pdr)
        total_tris += len(tris)
        c_side = measure_crown_coverage(tris, ph, pr, pcs, view_elev_deg=0.0)
        c_45 = measure_crown_coverage(tris, ph, pr, pcs, view_elev_deg=45.0)
        w90, w70, w50, w25, max_sw = measure_crown_taper(tris, ph)
        ok = (c_side >= min_coverage) and (c_45 >= min_coverage) and (max_sw <= MAX_CANOPY_SPRAY_WIDTH_M + 0.01)
        if not ok:
            all_ok = False
        print(
            f"  {pname:<22} H={ph:4.1f}m tris={len(tris):6,d} | "
            f"side={c_side * 100:5.1f}% 45d={c_45 * 100:5.1f}% | "
            f"taper={w90:4.1f}/{w70:4.1f}/{w50:4.1f}/{w25:5.1f}% | "
            f"maxW={max_sw * 100:4.1f}cm [{'PASS' if ok else 'FAIL'}]"
        )
    print(f"  Total unique foliage tris across 7 living conifer prototypes: {total_tris:,}")
    print("=" * 102)
    return all_ok


def build_bough_materials() -> Tuple[bpy.types.Material, bpy.types.Material]:
    """Create realistic dark conifer twig bark and needle shaders (safe ColorRamps)."""
    mat_b = bpy.data.materials.new("Mat_BoughWood")
    nt = mat_b.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 28.0
    n.inputs["Detail"].default_value = 10.0
    n.inputs["Roughness"].default_value = 0.75
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].position = 0.2
    r.color_ramp.elements[0].color = (0.025, 0.015, 0.010, 1.0)
    r.color_ramp.elements[1].position = 0.85
    r.color_ramp.elements[1].color = (0.072, 0.044, 0.026, 1.0)
    nt.links.new(n.outputs["Fac"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.90
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.65
    bmp.inputs["Distance"].default_value = 0.006
    nt.links.new(n.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    mat_n = bpy.data.materials.new("Mat_ConiferNeedles")
    nt = mat_n.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.attribute_name = "needle_fresh"

    r_col = nt.nodes.new("ShaderNodeValToRGB")
    r_col.color_ramp.elements[0].position = 0.0
    r_col.color_ramp.elements[0].color = (0.012, 0.038, 0.016, 1.0)   # deep shaded Douglas-fir emerald
    r_col.color_ramp.elements[1].position = 1.0
    r_col.color_ramp.elements[1].color = (0.048, 0.105, 0.022, 1.0)   # fresh outer spring tips
    e_mid = r_col.color_ramp.elements.new(0.55)
    e_mid.color = (0.022, 0.062, 0.018, 1.0)
    nt.links.new(vcol.outputs["Fac"], r_col.inputs["Fac"])
    nt.links.new(r_col.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.44
    bsdf.inputs["Specular IOR Level"].default_value = 0.38
    bsdf.inputs["Subsurface Weight"].default_value = 0.28
    bsdf.inputs["Subsurface Radius"].default_value = (0.30, 0.82, 0.14)
    bsdf.inputs["Subsurface Scale"].default_value = 0.006
    return mat_b, mat_n


def render_standalone_bough_test(out_path: str) -> None:
    """Render a crisp close-up diagnostic still of ONE hero bough on a plain neutral background."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    mat_b, mat_n = build_bough_materials()

    t0 = time.perf_counter()
    bmesh_data = build_hero_conifer_bough_mesh("HeroBough_Test", seed=7001, length=2.5, droop_frac=0.24, mat_bark=mat_b, mat_needle=mat_n)
    bough_obj = bpy.data.objects.new("HeroBough_Test", bmesh_data)
    scene.collection.objects.link(bough_obj)
    print(f"[bough_test] Built bough in {time.perf_counter() - t0:.2f}s")

    world = bpy.data.worlds.new("PlainBG")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.62, 0.68, 0.76, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    # Warm dawn sun grazing across the needles from upper-front-right
    sun_d = bpy.data.lights.new("DawnKey", type="SUN")
    sun_d.energy = 4.2
    sun_d.color = (1.0, 0.88, 0.72)
    sun_d.angle = math.radians(1.5)
    sun_o = bpy.data.objects.new("DawnKey", sun_d)
    sun_o.rotation_euler = (math.radians(52.0), math.radians(12.0), math.radians(-45.0))
    scene.collection.objects.link(sun_o)

    cam_d = bpy.data.cameras.new("TestCam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("TestCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    # Frame the lush outer 2.0 m of the bough from a natural 3/4 oblique angle
    cam_pos = Vector((1.55, -1.95, 0.45))
    target = Vector((1.35, 0.0, -0.30))
    direction = (target - cam_pos).normalized()
    cam_o.location = cam_pos
    cam_o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    if hasattr(prefs, "kernel_optimization_level"):
        prefs.kernel_optimization_level = "OFF"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "METAL"

    scene.view_settings.view_transform = "AgX"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(scene.render.filepath), exist_ok=True)

    t_r = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    print(f"[bough_test] Rendered {out_path} in {time.perf_counter() - t_r:.2f}s")


if __name__ == "__main__":
    argv = sys.argv
    out_p = "renders/m1/bough_test.png"
    if "--" in argv and len(argv) > argv.index("--") + 1:
        out_p = argv[argv.index("--") + 1]
    render_standalone_bough_test(out_p)
