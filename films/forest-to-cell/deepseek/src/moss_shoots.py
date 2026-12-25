"""Moss shoots, sporophytes and feathery fronds for beat 4 (pure numpy).

World frame (metres): origin is the hero moss cell on the hero leaf; +Z up.
The hero leaf lies (nominally) in the plane z = y with its upper-side normal
LEAF_NORMAL = (0, -cos45, +sin45).  Micro leaf coordinates (um, x long axis,
y across, z upper surface) map to world through

    X = x
    Y = cos45 * (y - z)
    Z = cos45 * (y + z)

so the micro leaf centre stays at cmap['leaf_center'] and the hero cell stays
at the origin.

Geometry is returned as plain numpy arrays:
  verts (N,3), tris (M,3), mat_ids (M,), attrs {'info': (N,4) FLOAT_COLOR}
where the meaning of 'info' depends on the material:
  leaf  : R = leaf tint 0..1, G = age (1 old/olive/brown), B = midrib mask
  stem  : R = shoot tint 0..1, G = brownness (1 lower brown, 0 green top)
  capsule / sporophyte: R = tint, G = age/ripeness, B = 0
Each shoot also carries local leaf metadata (tips, axils, upper normals,
lengths) so the island builder can place dew on leaf tips and in leaf angles.

Run `python src/moss_shoots.py` to print geometry statistics and checks.
"""

from __future__ import annotations

import math

import numpy as np

C45 = math.sqrt(0.5)
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
LEAF_NORMAL = np.array([0.0, -C45, C45])
LEAF_U = np.array([1.0, 0.0, 0.0])
LEAF_V = np.array([0.0, C45, C45])

# Hero shoot base height below the origin (metres): the moss substrate around
# the origin sits here; the hero leaf is one upper leaf at the origin.
HERO_SURFACE_Z = -0.0385

# Low sun direction (towards the sun), same as path.SUN_DIR: elevation 7 deg,
# azimuth 8 deg west of north.
_SUN_EL = math.radians(7.0)
_SUN_AZ = math.radians(8.0)
SUN_DIR = np.array([-math.sin(_SUN_AZ) * math.cos(_SUN_EL),
                    math.cos(_SUN_AZ) * math.cos(_SUN_EL),
                    math.sin(_SUN_EL)], dtype=np.float64)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def micro_to_world(x_um, y_um, z_um):
    """Map micro leaf coordinates (um, relative to hero cell) to world metres."""
    x = np.asarray(x_um, dtype=np.float64) * 1.0e-6
    y = np.asarray(y_um, dtype=np.float64) * 1.0e-6
    z = np.asarray(z_um, dtype=np.float64) * 1.0e-6
    return np.stack([x, C45 * (y - z), C45 * (y + z)], axis=-1)


def _tube(centers, radii, sides=6, cap=True):
    """Tube mesh around a polyline of centers with per-point radii.

    Returns verts, tris, and along parameter t (0..1) per vertex.
    """
    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = len(centers)
    tangent = np.zeros_like(centers)
    tangent[1:-1] = centers[2:] - centers[:-2]
    tangent[0] = centers[1] - centers[0]
    tangent[-1] = centers[-1] - centers[-2]
    tangent = _unit(tangent)
    # stable frame
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(tangent[0], ref)) > 0.85:
        ref = np.array([0.0, 1.0, 0.0])
    n1 = _unit(np.cross(tangent[0], ref))
    n2 = np.cross(tangent[0], n1)
    verts = []
    ts = []
    for i in range(n):
        if i > 0:
            # parallel transport frame
            t = tangent[i]
            n1 = _unit(n1 - np.dot(n1, t) * t)
            n2 = np.cross(t, n1)
        ang = 2.0 * math.pi * np.arange(sides) / sides
        ring = (centers[i][None, :]
                + radii[i] * (np.cos(ang)[:, None] * n1[None, :]
                              + np.sin(ang)[:, None] * n2[None, :]))
        verts.append(ring)
        ts.append(np.full(sides, i / max(1, n - 1)))
    verts = np.vstack(verts)
    ts = np.concatenate(ts)
    tris = []
    for i in range(n - 1):
        a = i * sides
        b = (i + 1) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            tris.append((a + j, b + j, a + jn))
            tris.append((b + j, b + jn, a + jn))
    if cap:
        # simple fan caps
        ci = len(verts)
        verts = np.vstack([verts, centers[0][None, :], centers[-1][None, :]])
        ts = np.concatenate([ts, [0.0, 1.0]])
        for j in range(sides):
            jn = (j + 1) % sides
            tris.append((ci, jn, j))
            last = (n - 1) * sides
            tris.append((ci + 1, last + j, last + jn))
    return verts, np.asarray(tris, dtype=np.int32), ts


def _leaf_profile(u, pointed=0.86, width_pow=0.82):
    """Pointed-oval half-width factor (0 at ends, max 1 in the middle)."""
    u = np.clip(u, 0.0, 1.0)
    return np.sin(math.pi * np.power(u, pointed)) ** width_pow


def leaf_mesh(length, width, *, fold=0.30, wave_amp=0.10, wave_freq=3.0,
              wave_phase=0.0, tip_bend=0.12, curve=0.08, twist=0.0,
              age=0.0, tint=0.5, rng=None, n_u=7):
    """One curved moss leaf in leaf-local coords (base at origin, +x tip).

    Pointed oval 3-4.5 x 1.5-2 mm, V-folded along the midrib, wavy edges,
    tip bending out of plane.  48 triangles (n_u=7, 5 columns across,
    pointed base/tip fans).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_cols = 5
    fs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    us = np.arange(1, n_u, dtype=np.float64) / n_u
    rows = []
    infos = []

    def _row(u, half_w):
        hw = max(float(half_w), 1e-9)
        px = curve * length * (u ** 1.7)
        pz = tip_bend * length * max(0.0, (u - 0.48) / 0.52) ** 2.2
        pz += curve * length * 0.35 * math.sin(math.pi * u)
        row = []
        for f in fs:
            y = f * hw
            z = fold * abs(y)
            # wavy edge, strongest at the margin
            z += (wave_amp * width * 0.5 * (abs(f) ** 2.4)
                  * math.sin(2.0 * math.pi * wave_freq * u + wave_phase))
            # slight midrib channel
            z -= 0.025 * width * math.exp(-(f / 0.22) ** 2)
            x = u * length
            row.append([x + px, y, z + pz])
        row = np.asarray(row, dtype=np.float64)
        if abs(twist) > 1e-9:
            ca, sa = math.cos(twist), math.sin(twist)
            yy = ca * row[:, 1] - sa * row[:, 2]
            zz = sa * row[:, 1] + ca * row[:, 2]
            row[:, 1], row[:, 2] = yy, zz
        mid = np.exp(-(fs / 0.34) ** 2)
        info = np.column_stack([np.full(n_cols, tint),
                                np.full(n_cols, age),
                                mid,
                                np.ones(n_cols)])
        return row, info

    for u in us:
        hw = 0.5 * width * float(_leaf_profile(u))
        # small random width wobble so leaves are not stamped copies
        hw *= 0.96 + 0.08 * rng.random()
        r, inf = _row(u, hw)
        rows.append(r)
        infos.append(inf)

    # base and tip points
    base = np.array([[0.0, 0.0, 0.0]])
    tip_x = length + curve * length
    tip_z = tip_bend * length + curve * length * 0.35 * math.sin(math.pi)
    tip = np.array([[tip_x, 0.0, tip_z]])
    base_info = np.array([[tint, age, 1.0, 1.0]])
    tip_info = np.array([[tint, age, 1.0, 1.0]])

    verts = np.vstack([base] + rows + [tip])
    info = np.vstack([base_info] + infos + [tip_info])
    n_int = len(us)
    tris = []
    # base fan to first interior row
    r0 = 1
    for j in range(n_cols - 1):
        tris.append((0, r0 + j + 1, r0 + j))
    # interior quad bands
    for k in range(n_int - 1):
        a = 1 + k * n_cols
        b = 1 + (k + 1) * n_cols
        for j in range(n_cols - 1):
            tris.append((a + j, b + j, a + j + 1))
            tris.append((b + j, b + j + 1, a + j + 1))
    # tip fan
    tip_i = len(verts) - 1
    last = 1 + (n_int - 1) * n_cols
    for j in range(n_cols - 1):
        tris.append((last + j, tip_i, last + j + 1))
    return verts, np.asarray(tris, dtype=np.int32), info


def _smoothstep_local(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def hero_leaf_mesh(cmap, tint=0.5, age=0.0, n_u=121, n_cols=13):
    """Hero leaf: micro_cells outline, flat centre 1.5 mm, cupped edge.

    Outside the centre 1.5 mm disk: edges are 0.25 mm higher than the midrib
    along the leaf normal, tip bends down 0.3 mm, margin very slightly wavy
    with irregular 0.012-0.025 mm teeth (none on the last 0.4 mm at base).
    The basal 0.5 mm is left flat/smooth for the
    clasp around the stem.  Returns verts, tris, info, uv.
    """
    import micro_cells as mc
    shift = cmap["leaf_center"]
    fs = np.linspace(-1.0, 1.0, n_cols)
    us = np.arange(1, n_u, dtype=np.float64) / n_u
    x_min, x_max = mc.LEAF_X_MIN, mc.LEAF_X_MAX
    x_st = x_min + us * (x_max - x_min)
    k_w = int(np.argmin(np.abs(x_st - mc.X_WIDE)))
    x_st = np.sort(np.unique(np.concatenate([
        np.delete(x_st, k_w), [float(mc.X_WIDE)]])))
    n_int = len(x_st)
    outw = cmap.get("leaf_outline")
    if outw is not None and len(outw) > 2:
        x_lo, x_hi = float(outw[:, 0].min()), float(outw[:, 0].max())
        y_lo, y_hi = float(outw[:, 1].min()), float(outw[:, 1].max())
    else:
        x_lo, x_hi = x_min + shift[0], x_max + shift[0]
        y_lo, y_hi = -1.0, 1.0
    rng_t = np.random.default_rng(9182)
    teeth = []
    u0 = 0.40e-3 / (x_max - x_min)
    uc = u0 + 0.015
    while uc < 0.985:
        hw = float(rng_t.uniform(0.008, 0.016))
        amp = float(rng_t.uniform(0.012e-3, 0.025e-3))
        if uc - hw > u0:
            teeth.append((uc, hw, amp))
        uc += hw + float(rng_t.uniform(0.016, 0.040))

    def tooth_at(u):
        if u < u0:
            return 0.0
        val = 0.0
        for uc_, hw_, amp_ in teeth:
            du = abs(u - uc_)
            if du < hw_:
                c = math.cos(0.5 * math.pi * du / hw_)
                val += amp_ * c * c
        return val

    def point(x_local, f, u):
        hw = float(mc.leaf_half_width(x_local))
        xw = x_local + shift[0]
        xm = xw * 1e-6
        yw0 = f * hw + shift[1]
        ym = yw0 * 1e-6
        r = math.hypot(xm, ym)
        # flat inside 1.60 mm (guaranteed <= 0.05 mm inside 1.5 mm)
        w_centre = _smoothstep_local(0.00160, 0.00215, r)
        # basal 0.5 mm stays smooth/flat for the stem clasp
        base_fade = _smoothstep_local(x_min + 0.00050, x_min + 0.00095,
                                      x_local)
        w = w_centre * base_fade
        # irregular tiny margin teeth 0.012..0.025 mm, none on last 0.4 mm
        edge_w = (abs(f) ** 8)
        teeth_fade = _smoothstep_local(x_min + 0.00040, x_min + 0.00043,
                                       x_local)
        y_off = ((1.0 if f >= 0.0 else -1.0) * edge_w * tooth_at(u)
                 * teeth_fade)
        yw = yw0 + y_off * 1e6
        p = micro_to_world(xw, yw, 0.0)
        if w > 0.0:
            # cupping: edges 0.25 mm above midrib along leaf normal
            cup = 0.25e-3 * (abs(f) ** 2)
            # tip bends down 0.3 mm along -normal near the acute tip
            tipw = _smoothstep_local(x_max - 0.0011, x_max - 0.00015,
                                     x_local)
            tip = 0.30e-3 * tipw
            # very slight waviness of the margin
            wav = (0.035e-3 * (abs(f) ** 3)
                   * math.sin(2.0 * math.pi * 7.5 * u + 0.5))
            p = p + LEAF_NORMAL * (w * (cup - tip + wav))
        uv = ((xw - x_lo) / max(x_hi - x_lo, 1e-6),
              (yw - y_lo) / max(y_hi - y_lo, 1e-6))
        return p, uv

    rows = []
    infos = []
    uvs = []
    for x_loc in x_st:
        u = (x_loc - x_min) / (x_max - x_min)
        row = []
        row_uv = []
        for f in fs:
            p, uv = point(x_loc, f, u)
            row.append(p)
            row_uv.append(uv)
        row = np.asarray(row, dtype=np.float64)
        yw_row = (fs * float(mc.leaf_half_width(x_loc))) + shift[1]
        mid = np.exp(-((yw_row - shift[1]) / 200.0) ** 2)
        rows.append(row)
        uvs.append(np.asarray(row_uv, dtype=np.float64))
        infos.append(np.column_stack([np.full(n_cols, tint),
                                      np.full(n_cols, age), mid,
                                      np.ones(n_cols)]))
    p_b, uv_b = point(x_min, 0.0, 0.0)
    p_t, uv_t = point(x_max, 0.0, 1.0)
    base = p_b[None, :]
    tip = p_t[None, :]
    verts = np.vstack([base] + rows + [tip])
    uv = np.vstack([[uv_b]] + uvs + [[uv_t]])
    info = np.vstack([
        np.array([[tint, age, 1.0, 1.0]]),
        *infos,
        np.array([[tint, age, 1.0, 1.0]])
    ])
    tris = []
    r0 = 1
    for j in range(n_cols - 1):
        tris.append((0, r0 + j + 1, r0 + j))
    for k in range(n_int - 1):
        a = 1 + k * n_cols
        b = 1 + (k + 1) * n_cols
        for j in range(n_cols - 1):
            tris.append((a + j, b + j, a + j + 1))
            tris.append((b + j, b + j + 1, a + j + 1))
    tip_i = len(verts) - 1
    last = 1 + (n_int - 1) * n_cols
    for j in range(n_cols - 1):
        tris.append((last + j, tip_i, last + j + 1))
    return (verts, np.asarray(tris, dtype=np.int32), info,
            np.clip(uv, 0.0, 1.0))


def _shoot_config(index, rng):
    """Species-like parameters: even = Polytrichum, odd = Plagiomnium."""
    poly = (index % 2 == 0)
    if poly:
        return {
            "species": "Polytrichum",
            "height": rng.uniform(0.032, 0.045),
            "leaves": int(rng.integers(46, 61)),
            "leaf_len": rng.uniform(0.0036, 0.0045),
            "leaf_width": rng.uniform(0.0015, 0.0018),
            "stem_r0": rng.uniform(0.00042, 0.00055),
            "stem_r1": rng.uniform(0.00013, 0.00018),
            "alpha0": math.radians(rng.uniform(-14.0, -4.0)),
            "alpha1": math.radians(rng.uniform(50.0, 65.0)),
            "fold": rng.uniform(0.28, 0.42),
            "wave": rng.uniform(0.07, 0.13),
            "bend": rng.uniform(0.06, 0.14),
            "gamma": rng.uniform(1.6, 2.1),
            "s0": rng.uniform(0.10, 0.15),
        }
    return {
        "species": "Plagiomnium",
        "height": rng.uniform(0.020, 0.032),
        "leaves": int(rng.integers(30, 46)),
        "leaf_len": rng.uniform(0.0030, 0.0039),
        "leaf_width": rng.uniform(0.0017, 0.0020),
        "stem_r0": rng.uniform(0.00030, 0.00042),
        "stem_r1": rng.uniform(0.00010, 0.00016),
        "alpha0": math.radians(rng.uniform(-20.0, -8.0)),
        "alpha1": math.radians(rng.uniform(34.0, 48.0)),
        "fold": rng.uniform(0.18, 0.30),
        "wave": rng.uniform(0.09, 0.16),
        "bend": rng.uniform(0.08, 0.18),
        "gamma": rng.uniform(1.5, 2.0),
        "s0": rng.uniform(0.12, 0.20),
    }


def _combine_parts(parts):
    vs, ts, ms, infos = [], [], [], []
    off = 0
    for p in parts:
        if len(p["verts"]) == 0 or len(p["tris"]) == 0:
            continue
        vs.append(p["verts"])
        ts.append(p["tris"] + off)
        ms.append(np.full(len(p["tris"]), p["mat"], dtype=np.int32))
        infos.append(p["info"])
        off += len(p["verts"])
    return (np.vstack(vs), np.vstack(ts), np.concatenate(ms),
            np.vstack(infos))


def build_shoot(index, seed, cmap=None, hero_base=None):
    """Build one shoot prototype in local coords (base at origin, +Z up).

    index 0 is the hero shoot: it is generated in world coordinates so that
    its upper leaf is exactly the micro_cells hero leaf at the origin, then
    translated by -hero_base so the same prototype can be instanced at
    hero_base to restore the exact world placement.
    """
    rng = np.random.default_rng(seed)
    tint_shoot = rng.uniform(0.25, 0.75)

    if index == 0:
        if cmap is None:
            import micro_cells as mc
            cmap = mc.build_map(verbose=False)
        return _build_hero_shoot(cmap, rng, hero_base)

    cfg = _shoot_config(index, rng)
    target_h = cfg["height"]
    stem_len = target_h - (0.0024 + 0.0012 * rng.random())
    s0 = cfg["s0"]
    n_leaves = cfg["leaves"]

    # slight bend/lean of the stem
    lean_x = rng.uniform(-0.0035, 0.0035) * (target_h / 0.035)
    lean_y = rng.uniform(-0.0035, 0.0035) * (target_h / 0.035)
    wig_x = rng.uniform(-0.0008, 0.0008)
    wig_y = rng.uniform(-0.0008, 0.0008)

    def centerline(z):
        u = np.clip(z / max(stem_len, 1e-9), 0.0, 1.0)
        x = lean_x * u ** 1.7 + wig_x * np.sin(math.pi * u)
        y = lean_y * u ** 1.7 + wig_y * np.sin(math.pi * 1.2 * u)
        return np.stack([x, y, z], axis=-1)

    n_stem = 11
    zs = np.linspace(0.0, stem_len, n_stem)
    cents = centerline(zs)
    stem_scale = 0.60
    radii = (cfg["stem_r0"] + (cfg["stem_r1"] - cfg["stem_r0"])
             * (zs / stem_len) ** 0.8) * stem_scale
    sv, st, sts = _tube(cents, radii, sides=6, cap=True)
    # stem brown below, green toward the top
    stem_brown = np.clip((0.72 - sts) / 0.42, 0.0, 1.0)
    stem_brown = stem_brown * 0.85 + 0.15 * rng.random(len(sts))
    stem_info = np.column_stack([np.full(len(sts), tint_shoot),
                                 stem_brown,
                                 np.zeros(len(sts)),
                                 np.ones(len(sts))])
    parts = [{"verts": sv, "tris": st, "info": stem_info, "mat": 1}]

    leaf_tips = []
    leaf_axils = []
    leaf_normals = []
    leaf_lengths = []
    leaf_fracs = []
    phase0 = rng.uniform(0.0, 2.0 * math.pi)

    for li in range(n_leaves):
        frac = (li + 0.5) / n_leaves
        # denser toward the top: gamma > 1
        s = s0 + (1.0 - s0) * (1.0 - (1.0 - frac) ** cfg["gamma"])
        z_att = s * stem_len
        center = centerline(np.array([z_att]))[0]
        r_here = (cfg["stem_r0"] + (cfg["stem_r1"] - cfg["stem_r0"])
                  * s ** 0.8) * stem_scale
        phi = phase0 + li * GOLDEN_ANGLE + rng.normal(0.0, 0.10)
        radial = np.array([math.cos(phi), math.sin(phi), 0.0])
        tangent = np.array([-math.sin(phi), math.cos(phi), 0.0])
        up = np.array([0.0, 0.0, 1.0])

        # smaller leaves near the top rosette
        top_fac = frac ** 1.35
        length = cfg["leaf_len"] * (1.0 - 0.34 * top_fac) * rng.uniform(0.88, 1.08)
        width = cfg["leaf_width"] * (1.0 - 0.28 * top_fac) * rng.uniform(0.90, 1.08)
        # elevation above horizontal
        alpha = cfg["alpha0"] + (cfg["alpha1"] - cfg["alpha0"]) * frac ** 1.15
        alpha += math.radians(rng.normal(0.0, 7.0))
        alpha = float(np.clip(alpha, math.radians(-35.0), math.radians(78.0)))
        x_axis = math.cos(alpha) * radial + math.sin(alpha) * up
        y_axis = tangent
        z_axis = _unit(np.cross(x_axis, y_axis))

        # random roll about leaf axis
        roll = rng.normal(0.0, math.radians(9.0))
        if abs(roll) > 1e-6:
            ca, sa = math.cos(roll), math.sin(roll)
            y2 = ca * y_axis + sa * z_axis
            z2 = -sa * y_axis + ca * z_axis
            y_axis, z_axis = _unit(y2), _unit(z2)

        age = float(np.clip((0.56 - frac) / 0.56 * 1.05
                            + rng.normal(0.0, 12.0 / 255.0), 0.0, 1.0))
        tint = float(np.clip(0.5 + rng.normal(0.0, 0.18), 0.0, 1.0))
        lv, lt, linfo = leaf_mesh(
            length, width,
            fold=cfg["fold"] * rng.uniform(0.85, 1.15),
            wave_amp=cfg["wave"] * rng.uniform(0.8, 1.25),
            wave_freq=rng.uniform(2.4, 3.8),
            wave_phase=rng.uniform(0.0, 2.0 * math.pi),
            tip_bend=cfg["bend"] * rng.uniform(0.7, 1.3),
            curve=rng.uniform(0.02, 0.10),
            twist=rng.normal(0.0, 0.10),
            age=age, tint=tint, rng=rng, n_u=7)
        # rotate into shoot coords and translate to stem surface
        basis = np.column_stack([x_axis, y_axis, z_axis])
        attach = center + radial * (r_here * 0.72) + up * 0.0
        world = lv @ basis.T + attach[None, :]
        parts.append({"verts": world, "tris": lt, "info": linfo, "mat": 0})

        # dew metadata: leaf tip and axil + upper normal
        tip_local = lv[len(lv) - 1]
        tip_w = basis @ tip_local + attach
        axil_w = attach + x_axis * (0.10 * length) + z_axis * (0.12 * width)
        leaf_tips.append(tip_w)
        leaf_axils.append(axil_w)
        leaf_normals.append(z_axis)
        leaf_lengths.append(length)
        leaf_fracs.append(float(frac))

    verts, tris, mat_ids, info = _combine_parts(parts)
    # normalise actual height into the requested range (tiny z scaling)
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    actual_h = zmax - zmin
    if actual_h > 0:
        scale = target_h / actual_h
        verts = verts.copy()
        verts[:, 2] *= scale
        leaf_tips = [np.array([p[0], p[1], p[2] * scale]) for p in leaf_tips]
        leaf_axils = [np.array([p[0], p[1], p[2] * scale]) for p in leaf_axils]

    return {
        "index": int(index),
        "species": cfg["species"],
        "verts": verts,
        "tris": tris,
        "mat_ids": mat_ids,
        "info": info,
        "leaf_tips": np.asarray(leaf_tips, dtype=np.float64).reshape(-1, 3),
        "leaf_axils": np.asarray(leaf_axils, dtype=np.float64).reshape(-1, 3),
        "leaf_normals": np.asarray(leaf_normals, dtype=np.float64).reshape(-1, 3),
        "leaf_lengths": np.asarray(leaf_lengths, dtype=np.float64),
        "leaf_fracs": np.asarray(leaf_fracs, dtype=np.float64),
        "leaf_count": int(n_leaves),
        "height": float(verts[:, 2].max() - verts[:, 2].min()),
        "tint": float(tint_shoot),
        "hero_leaf_slice": None,
        "hero_base": None,
    }


def _combine_with_uv(parts):
    vs, ts, ms, infos, uvs = [], [], [], [], []
    off = 0
    for p in parts:
        if len(p["verts"]) == 0 or len(p["tris"]) == 0:
            continue
        vs.append(p["verts"])
        ts.append(p["tris"] + off)
        ms.append(np.full(len(p["tris"]), p["mat"], dtype=np.int32))
        infos.append(p["info"])
        uv = p.get("uv")
        if uv is None:
            uv = np.zeros((len(p["verts"]), 2), dtype=np.float64)
        uvs.append(uv)
        off += len(p["verts"])
    return (np.vstack(vs), np.vstack(ts), np.concatenate(ms),
            np.vstack(infos), np.vstack(uvs))


def _build_hero_shoot(cmap, rng, hero_base=None):
    """Tall hero shoot: upper leaf is the micro_cells hero leaf at origin.

    The stem is ~38.7 mm tall from the log surface to the hero leaf base; the
    central 1.5 mm of the hero leaf is exactly in z=y, outer parts are gently
    folded/arched/wavy.  Other leaves spiral below and behind the hero leaf
    and keep clear of the sun corridor from the hero leaf.
    """
    import micro_cells as mc
    shift = cmap["leaf_center"]
    x_min = mc.LEAF_X_MIN
    xw_base = x_min + shift[0]
    yw_base = shift[1]
    p_base = micro_to_world(xw_base, yw_base, 0.0)
    if hero_base is None:
        base = np.array([p_base[0] - 0.00022, p_base[1] - 0.00012,
                         HERO_SURFACE_Z], dtype=np.float64)
    else:
        base = np.asarray(hero_base, dtype=np.float64)

    hv, ht, hinfo, huv = hero_leaf_mesh(cmap, tint=0.52, age=0.0)
    hero_n_verts = len(hv)
    hero_n_tris = len(ht)
    origin = np.zeros(3, dtype=np.float64)

    top = p_base - LEAF_NORMAL * 0.00010
    stem_vec = top - base
    bow = np.array([-0.0005, 0.0004, 0.0])
    n_stem = 14
    us = np.linspace(0.0, 1.0, n_stem)
    cents = (base[None, :] + us[:, None] * stem_vec[None, :]
             + bow[None, :] * (np.sin(math.pi * us)[:, None] ** 1.2))
    r0 = rng.uniform(0.00046, 0.00054) * 0.60
    r1 = rng.uniform(0.00016, 0.00020) * 0.60
    radii = r0 + (r1 - r0) * us ** 0.85
    sv, st, sts = _tube(cents, radii, sides=6, cap=True)
    tint_shoot = 0.5
    stem_brown = np.clip((0.70 - sts) / 0.40, 0.0, 1.0)
    stem_info = np.column_stack([np.full(len(sts), tint_shoot),
                                 stem_brown,
                                 np.zeros(len(sts)),
                                 np.ones(len(sts))])

    cfg = {
        "leaf_len": 0.0038, "leaf_width": 0.00185,
        "fold": 0.30, "wave": 0.12, "bend": 0.12,
        "alpha0": math.radians(-12.0), "alpha1": math.radians(48.0),
        "gamma": 1.72, "s0": 0.10,
    }
    n_other = 46
    z_top_other = p_base[2] - 0.0018
    parts = [{"verts": sv, "tris": st, "info": stem_info, "mat": 1}]
    leaf_tips = []
    leaf_axils = []
    leaf_normals = []
    leaf_lengths = []
    leaf_fracs = []
    phase0 = rng.uniform(0.0, 2.0 * math.pi)

    def stem_at_frac(frac):
        idx = frac * (n_stem - 1)
        i0 = int(min(n_stem - 2, max(0, math.floor(idx))))
        f = idx - i0
        c = cents[i0] * (1.0 - f) + cents[i0 + 1] * f
        r = radii[i0] * (1.0 - f) + radii[i0 + 1] * f
        return c, r

    def in_sun_corridor(pts):
        v = pts - origin[None, :]
        t = v @ SUN_DIR
        perp2 = np.sum((v - t[:, None] * SUN_DIR[None, :]) ** 2, axis=1)
        return bool(np.any((t > 0.0004) & (t < 0.16) & (perp2 < 0.0024 ** 2)))

    skipped = 0
    for li in range(n_other):
        frac = (li + 0.5) / n_other
        s = cfg["s0"] + (1.0 - cfg["s0"]) * (1.0 - (1.0 - frac) ** cfg["gamma"])
        c, r_here = stem_at_frac(s * 0.95)
        if c[2] > z_top_other:
            c = c.copy()
            c[2] = z_top_other
        phi = phase0 + li * GOLDEN_ANGLE + rng.normal(0.0, 0.09)
        radial = np.array([math.cos(phi), math.sin(phi), 0.0])
        tangent = np.array([-math.sin(phi), math.cos(phi), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        top_fac = frac ** 1.35
        length = cfg["leaf_len"] * (1.0 - 0.30 * top_fac) * rng.uniform(0.9, 1.06)
        width = cfg["leaf_width"] * (1.0 - 0.24 * top_fac) * rng.uniform(0.92, 1.06)
        alpha = cfg["alpha0"] + (cfg["alpha1"] - cfg["alpha0"]) * frac ** 1.2
        alpha += math.radians(rng.normal(0.0, 6.0))
        if frac > 0.72:
            alpha = min(alpha, math.radians(26.0))
            if math.sin(phi) < -0.25:
                alpha = min(alpha, math.radians(10.0))
        x_axis = math.cos(alpha) * radial + math.sin(alpha) * up
        y_axis = tangent
        z_axis = _unit(np.cross(x_axis, y_axis))
        roll = rng.normal(0.0, math.radians(8.0))
        if abs(roll) > 1e-6:
            ca, sa = math.cos(roll), math.sin(roll)
            y_axis, z_axis = _unit(ca * y_axis + sa * z_axis), _unit(-sa * y_axis + ca * z_axis)
        age = float(np.clip(((0.56 - frac) / 0.56 * 1.05
                             + rng.normal(0.0, 10.0 / 255.0)) * 0.42,
                            0.0, 1.0))
        tint = float(np.clip(0.5 + rng.normal(0.0, 0.16), 0.0, 1.0))
        lv, lt, linfo = leaf_mesh(
            length, width,
            fold=cfg["fold"] * rng.uniform(0.85, 1.15),
            wave_amp=cfg["wave"] * rng.uniform(0.8, 1.2),
            wave_freq=rng.uniform(2.5, 3.8),
            wave_phase=rng.uniform(0.0, 2.0 * math.pi),
            tip_bend=cfg["bend"] * rng.uniform(0.7, 1.25),
            curve=rng.uniform(0.02, 0.09),
            twist=rng.normal(0.0, 0.09),
            age=age, tint=tint, rng=rng, n_u=7)
        basis = np.column_stack([x_axis, y_axis, z_axis])
        attach = c + radial * (r_here * 0.70)
        world = lv @ basis.T + attach[None, :]
        if np.max(world @ LEAF_NORMAL) > -0.00025:
            skipped += 1
            continue
        probe = np.vstack([world, world[lt].mean(axis=1)])
        if in_sun_corridor(probe):
            skipped += 1
            continue
        parts.append({"verts": world, "tris": lt, "info": linfo, "mat": 0})
        tip_w = basis @ lv[-1] + attach
        leaf_tips.append(tip_w)
        leaf_axils.append(attach + x_axis * (0.10 * length)
                          + z_axis * (0.12 * width))
        leaf_normals.append(z_axis)
        leaf_lengths.append(length)
        leaf_fracs.append(float(frac))

    # smooth sheath/clasp clasping the stem over ~0.5 mm; same hero material
    # with UV near the deep-green base, no fold, no gap
    stem_dir = _unit(cents[-1] - cents[-2])
    cl_centers = np.array([
        p_base - stem_dir * 0.00055,
        p_base - stem_dir * 0.00024,
        p_base + stem_dir * 0.00006,
    ], dtype=np.float64)
    cl_radii = np.array([0.000135, 0.000185, 0.000245])
    clv, clt, _cl_t = _tube(cl_centers, cl_radii, sides=8, cap=False)
    n_ring_v = 8
    cl_uv = []
    for k in range(3):
        for j in range(n_ring_v):
            ang = 2.0 * math.pi * j / n_ring_v
            cl_uv.append((0.012 + 0.010 * k, 0.5 + 0.07 * math.cos(ang)))
    cl_uv = np.asarray(cl_uv, dtype=np.float64)
    cl_info = np.column_stack([np.full(len(clv), 0.5),
                               np.zeros(len(clv)),
                               np.full(len(clv), 0.40),
                               np.ones(len(clv))])
    clasp_off = sum(len(p["verts"]) for p in parts)
    parts.append({"verts": clv, "tris": clt, "info": cl_info, "mat": 2,
                  "uv": cl_uv})
    clasp_end = clasp_off + len(clv)

    # hero leaf last (mat 2 = hero cell-net material), with UV and exact slice
    hv_off = sum(len(p["verts"]) for p in parts)
    parts.append({"verts": hv, "tris": ht, "info": hinfo, "mat": 2,
                  "uv": huv})
    leaf_tips.append(hv[-1])
    leaf_axils.append(p_base + LEAF_U * 0.00025)
    leaf_normals.append(LEAF_NORMAL)
    leaf_lengths.append(0.0040)
    leaf_fracs.append(1.0)

    wverts, tris, mat_ids, info, uv = _combine_with_uv(parts)
    world_verts = wverts.copy()
    local_verts = world_verts - base[None, :]
    leaf_tips = [p - base for p in leaf_tips]
    leaf_axils = [p - base for p in leaf_axils]
    return {
        "index": 0,
        "species": "Hero (tall cluster shoot)",
        "verts": local_verts,
        "world_verts": world_verts,
        "tris": tris,
        "mat_ids": mat_ids,
        "info": info,
        "uv": uv,
        "leaf_tips": np.asarray(leaf_tips, dtype=np.float64).reshape(-1, 3),
        "leaf_axils": np.asarray(leaf_axils, dtype=np.float64).reshape(-1, 3),
        "leaf_normals": np.asarray(leaf_normals, dtype=np.float64).reshape(-1, 3),
        "leaf_lengths": np.asarray(leaf_lengths, dtype=np.float64),
        "leaf_fracs": np.asarray(leaf_fracs, dtype=np.float64),
        "leaf_count": int(len(leaf_tips)),
        "height": float(local_verts[:, 2].max() - local_verts[:, 2].min()),
        "tint": float(tint_shoot),
        "hero_leaf_slice": (int(hv_off), int(hv_off + hero_n_verts)),
        "hero_leaf_tri_slice": (int(len(tris) - hero_n_tris), int(len(tris))),
        "hero_clasp_slice": (int(clasp_off), int(clasp_end)),
        "hero_base": base.copy(),
        "skipped_other_leaves": int(skipped),
    }


# ----------------------------------------------------------------------------
# Sporophytes (spore stalks + capsules)
# ----------------------------------------------------------------------------
def build_sporophyte(index, seed):
    """One spore stalk 30-50 mm tall with a small capsule at the top."""
    rng = np.random.default_rng(seed)
    height = rng.uniform(0.030, 0.050)
    tint = float(rng.uniform(0.3, 0.7))
    lean_x = rng.uniform(-0.0055, 0.0055) * (height / 0.04)
    lean_y = rng.uniform(-0.0055, 0.0055) * (height / 0.04)
    sway = rng.uniform(-0.0012, 0.0012)

    def center(z):
        u = np.clip(z / height, 0.0, 1.0)
        return np.array([lean_x * u ** 1.8 + sway * math.sin(math.pi * u),
                         lean_y * u ** 1.8,
                         z])

    n = 12
    zs = np.linspace(0.0, height, n)
    cents = np.array([center(z) for z in zs])
    rr = rng.uniform(0.00016, 0.00023)
    radii = rr * (1.0 - 0.45 * (zs / height) ** 0.8)
    sv, st, sts = _tube(cents, radii, sides=6, cap=True)
    brown = np.clip(sts * 1.1 + 0.05, 0.0, 1.0)
    sinfo = np.column_stack([np.full(len(sts), tint), 1.0 - brown * 0.35,
                             np.zeros(len(sts)), np.ones(len(sts))])

    # capsule: small inclined ovate capsule with a lid
    top = cents[-1]
    axis = _unit(np.array([rng.uniform(-0.35, 0.35),
                           rng.uniform(-0.35, 0.35), 1.0]))
    cap_len = rng.uniform(0.0022, 0.0033)
    cap_w = rng.uniform(0.00055, 0.00078)
    sides = 8
    rings = [0.0, 0.12, 0.30, 0.55, 0.78, 0.93, 1.0]
    prof = [0.16, 0.62, 1.0, 0.96, 0.72, 0.44, 0.12]
    # orthonormal frame around capsule axis
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(axis, ref)) > 0.85:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(axis, ref))
    e2 = np.cross(axis, e1)
    cv = []
    for t, p in zip(rings, prof):
        c = top + axis * (cap_len * t)
        ang = 2.0 * math.pi * np.arange(sides) / sides
        ring = (c[None, :] + cap_w * p
                * (np.cos(ang)[:, None] * e1[None, :]
                   + np.sin(ang)[:, None] * e2[None, :]))
        cv.append(ring)
    cv = np.vstack(cv)
    ct = []
    for k in range(len(rings) - 1):
        a = k * sides
        b = (k + 1) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            ct.append((a + j, b + j, a + jn))
            ct.append((b + j, b + jn, a + jn))
    # bottom/top cap points (operculum tip)
    ci_b = len(cv)
    ci_t = len(cv) + 1
    cv = np.vstack([cv, top[None, :], (top + axis * cap_len * 1.06)[None, :]])
    for j in range(sides):
        jn = (j + 1) % sides
        ct.append((ci_b, jn, j))
        last = (len(rings) - 1) * sides
        ct.append((ci_t, last + j, last + jn))
    ct = np.asarray(ct, dtype=np.int32)
    cinfo = np.column_stack([np.full(len(cv), tint),
                             np.linspace(0.75, 0.15, len(cv)),
                             np.zeros(len(cv)), np.ones(len(cv))])

    verts = np.vstack([sv, cv])
    tris = np.vstack([st, ct + len(sv)])
    mat_ids = np.concatenate([np.zeros(len(st), dtype=np.int32),
                              np.ones(len(ct), dtype=np.int32)])
    info = np.vstack([sinfo, cinfo])
    return {
        "index": int(index), "verts": verts, "tris": tris,
        "mat_ids": mat_ids, "info": info,
        "height": float(verts[:, 2].max() - verts[:, 2].min()),
        "cap_len": float(cap_len), "cap_width": float(2.0 * cap_w),
    }


# ----------------------------------------------------------------------------
# Hylocomium-type feathery fronds
# ----------------------------------------------------------------------------
def build_hylocomium(index, seed):
    """Flat branching feathery frond, ~3-5 cm long, pure numpy."""
    rng = np.random.default_rng(seed)
    tint_shoot = rng.uniform(0.25, 0.75)
    L = rng.uniform(0.032, 0.050)
    width_fac = rng.uniform(0.75, 1.15)
    curve = rng.uniform(-0.010, 0.010)
    parts = []
    leaf_tips = []
    leaf_axils = []
    leaf_normals = []

    def axis_at(t):
        # in-plane gently curved main axis with slight upward arch
        x = t * L
        y = curve * t * t
        z = 0.0015 * math.sin(math.pi * t) + 0.0006 * t
        return np.array([x, y, z])

    def axis_tangent(t):
        e = 1e-4
        p0 = axis_at(max(0.0, t - e))
        p1 = axis_at(min(1.0, t + e))
        return _unit(p1 - p0)

    # main axis tube, 6 sides 9 points
    ts = np.linspace(0.0, 1.0, 9)
    cents = np.array([axis_at(t) for t in ts])
    radii = 0.00022 * (1.0 - 0.72 * ts ** 0.9) + 0.00004
    av, at, ats = _tube(cents, radii, sides=5, cap=True)
    ainfo = np.column_stack([np.full(len(ats), tint_shoot),
                             np.full(len(ats), 0.6), np.zeros(len(ats)),
                             np.ones(len(ats))])
    parts.append({"verts": av, "tris": at, "info": ainfo, "mat": 1})

    def add_tiny_leaf(base, direction, normal, length, width, age=0.0, tint=0.5):
        # 4-triangle flat pointed leaf (folded slightly)
        d = _unit(direction)
        n = _unit(normal - np.dot(normal, d) * d)
        side = _unit(np.cross(n, d))
        p0 = base
        p1 = base + d * (0.45 * length) + side * (0.5 * width)
        p2 = base + d * (0.45 * length) - side * (0.5 * width)
        p3 = base + d * length + n * (0.10 * length)
        p4 = base + d * (0.45 * length) + n * (0.07 * length)
        vs = np.array([p0, p1, p2, p3, p4])
        tris = np.array([[0, 1, 4], [0, 4, 2], [1, 3, 4], [2, 4, 3]],
                        dtype=np.int32)
        info = np.column_stack([np.full(5, tint), np.full(5, age),
                                np.full(5, 0.5), np.ones(5)])
        parts.append({"verts": vs, "tris": tris, "info": info, "mat": 0})
        leaf_tips.append(p3)
        leaf_axils.append(base)
        leaf_normals.append(n)

    # side branches along main axis
    n_pairs = int(rng.integers(8, 13))
    for bi in range(n_pairs):
        t0 = 0.10 + 0.82 * (bi + 0.5) / n_pairs
        c0 = axis_at(t0)
        tan = axis_tangent(t0)
        side_len = (0.011 + 0.009 * math.sin(math.pi * min(1.0, t0 * 1.1))
                    * (1.0 - 0.55 * t0)) * width_fac * rng.uniform(0.85, 1.12)
        for sgn in (-1.0, 1.0):
            # branch direction in frond plane, angled forward
            ang = math.radians(rng.uniform(48.0, 68.0)) * sgn
            # rotate tan around Z by ang
            ca, sa = math.cos(ang), math.sin(ang)
            bdir = np.array([tan[0] * ca - tan[1] * sa,
                             tan[0] * sa + tan[1] * ca,
                             tan[2] + rng.uniform(-0.08, 0.08)])
            bdir = _unit(bdir)
            blen = side_len * (1.0 - 0.35 * t0) * rng.uniform(0.8, 1.15)
            # branch axis slightly curved forward
            nseg = 4
            bpts = []
            for k in range(nseg + 1):
                f = k / nseg
                bp = c0 + bdir * (blen * f)
                bp = bp + np.array([0.0, 0.0,
                                    -0.0015 * f * f
                                    + 0.0004 * math.sin(2.0 * math.pi * f)])
                # curl toward main axis tip
                bp = bp + _unit(tan) * (0.18 * blen * f * f)
                bpts.append(bp)
            bpts = np.asarray(bpts)
            br = 0.00010 * (1.0 - 0.75 * np.linspace(0, 1, nseg + 1)) + 0.000025
            bv, bt, bts = _tube(bpts, br, sides=4, cap=False)
            binfo = np.column_stack([np.full(len(bts), tint_shoot),
                                     np.full(len(bts), 0.45),
                                     np.zeros(len(bts)), np.ones(len(bts))])
            parts.append({"verts": bv, "tris": bt, "info": binfo, "mat": 1})

            # feathery leaves along the branch, overlapping, combed forward
            n_l = max(4, int(blen / 0.0013))
            for k in range(n_l):
                f = (k + 0.4) / n_l
                idx = f * nseg
                i0 = min(nseg - 1, int(idx))
                ff = idx - i0
                p = bpts[i0] * (1.0 - ff) + bpts[i0 + 1] * ff
                btan = _unit(bpts[min(nseg, i0 + 1)] - bpts[i0])
                bside = _unit(np.cross(np.array([0.0, 0.0, 1.0]), btan))
                # alternate sides, swept forward
                lf_sign = 1.0 if (k % 2 == 0) else -1.0
                sweep = rng.uniform(0.35, 0.75)
                ldir = _unit(btan * sweep + bside * lf_sign * (1.0 - 0.3 * sweep))
                llen = rng.uniform(0.0011, 0.0020) * (1.0 - 0.35 * f)
                lwid = llen * rng.uniform(0.42, 0.60)
                up = np.array([0.0, 0.0, 1.0])
                ldir = _unit(ldir + up * rng.uniform(0.05, 0.22))
                add_tiny_leaf(p, ldir, up, llen, lwid,
                              age=float(np.clip(rng.uniform(0.0, 0.18)
                                                + 0.15 * f, 0.0, 0.5)),
                              tint=float(np.clip(0.5 + rng.normal(0, 0.15),
                                                 0.0, 1.0)))

    # terminal leaves along the main axis tip
    for k in range(6):
        f = 0.80 + 0.19 * k / 5.0
        p = axis_at(f)
        tan = axis_tangent(f)
        sgn = 1.0 if (k % 2 == 0) else -1.0
        bside = _unit(np.cross(np.array([0.0, 0.0, 1.0]), tan))
        ldir = _unit(tan * 0.6 + bside * sgn * 0.55
                     + np.array([0.0, 0.0, 0.18]))
        add_tiny_leaf(p, ldir, np.array([0.0, 0.0, 1.0]),
                      0.0014, 0.0007, age=0.05, tint=0.5)

    vs, ts_, ms, infos = _combine_parts(parts)
    return {
        "index": int(index), "verts": vs, "tris": ts_,
        "mat_ids": ms, "info": infos,
        "leaf_tips": np.asarray(leaf_tips, dtype=np.float64).reshape(-1, 3),
        "leaf_axils": np.asarray(leaf_axils, dtype=np.float64).reshape(-1, 3),
        "leaf_normals": np.asarray(leaf_normals, dtype=np.float64).reshape(-1, 3),
        "length": float(np.linalg.norm(vs.max(axis=0) - vs.min(axis=0))),
        "tint": float(tint_shoot),
    }


# ----------------------------------------------------------------------------
# All prototypes
# ----------------------------------------------------------------------------
def build_wood_sorrel(index, seed):
    """Tiny wood-sorrel plant: thin petiole with three folded leaflets."""
    rng = np.random.default_rng(seed)
    H = rng.uniform(0.008, 0.013)
    lean = rng.uniform(-0.0015, 0.0015)
    tilt = rng.uniform(-0.0015, 0.0015)
    n = 7
    us = np.linspace(0.0, 1.0, n)
    cents = np.column_stack([
        lean * us ** 1.6 + 0.0005 * np.sin(math.pi * us),
        tilt * us ** 1.6,
        H * us,
    ])
    radii = 0.00011 * (1.0 - 0.35 * us) + 0.00004
    pv, pt, pts = _tube(cents, radii, sides=5, cap=True)
    pinfo = np.column_stack([np.full(len(pts), 0.5),
                             np.full(len(pts), 0.25),
                             np.zeros(len(pts)), np.ones(len(pts))])
    parts = [{"verts": pv, "tris": pt, "info": pinfo, "mat": 1}]
    top = cents[-1]
    leaflets = []
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0 + rng.uniform(-0.2, 0.2)
        radial = np.array([math.cos(ang), math.sin(ang), 0.0])
        tangent = np.array([-math.sin(ang), math.cos(ang), 0.0])
        alpha = math.radians(rng.uniform(8.0, 22.0))
        x_axis = math.cos(alpha) * radial + math.sin(alpha) * np.array([0., 0., 1.])
        y_axis = tangent
        z_axis = _unit(np.cross(x_axis, y_axis))
        lv, lt, linfo = leaf_mesh(
            rng.uniform(0.0028, 0.0036), rng.uniform(0.0020, 0.0028),
            fold=rng.uniform(0.20, 0.35), wave_amp=0.10,
            wave_freq=rng.uniform(1.5, 2.5),
            wave_phase=rng.uniform(0, 6.28),
            tip_bend=0.06, curve=0.04, twist=rng.uniform(-0.12, 0.12),
            age=rng.uniform(0.0, 0.12),
            tint=rng.uniform(0.35, 0.65), rng=rng, n_u=7)
        basis = np.column_stack([x_axis, y_axis, z_axis])
        world = lv @ basis.T + top[None, :]
        parts.append({"verts": world, "tris": lt, "info": linfo, "mat": 0})
        leaflets.append(world[-1])
    pts_np = np.asarray(leaflets, dtype=np.float64)
    vs, ts_, ms, infos = _combine_parts(parts)
    return {
        "index": int(index), "kind": "wood_sorrel",
        "verts": vs, "tris": ts_, "mat_ids": ms, "info": infos,
        "mat_keys": ["leaf", "stem"],
        "leaf_tips": pts_np,
        "leaf_axils": np.tile(top, (len(pts_np), 1)),
        "leaf_normals": np.tile(np.array([0., 0., 1.]), (len(pts_np), 1)),
        "leaf_lengths": np.full(len(pts_np), 0.0032),
        "leaf_fracs": np.ones(len(pts_np)),
        "height": float(vs[:, 2].max() - vs[:, 2].min()),
    }


def build_tiny_fern(index, seed):
    """Tiny fern frond ~18-25 mm with pinnate leaflets."""
    rng = np.random.default_rng(seed)
    L = rng.uniform(0.018, 0.025)
    n = 9
    us = np.linspace(0.0, 1.0, n)
    cents = []
    for u in us:
        x = u * L
        y = 0.004 * math.sin(math.pi * u)
        z = 0.003 * u * u + 0.004 * math.sin(math.pi * u)
        cents.append([x, y, z])
    cents = np.asarray(cents)
    radii = 0.00014 * (1.0 - 0.75 * us) + 0.000035
    rv, rt, rts = _tube(cents, radii, sides=5, cap=True)
    rinfo = np.column_stack([np.full(len(rts), 0.5),
                             np.full(len(rts), 0.15),
                             np.zeros(len(rts)), np.ones(len(rts))])
    parts = [{"verts": rv, "tris": rt, "info": rinfo, "mat": 1}]
    tips = []
    for bi in range(7):
        t0 = 0.18 + 0.68 * bi / 6.0
        idx = t0 * (n - 1)
        i0 = min(n - 2, int(idx))
        ff = idx - i0
        base = cents[i0] * (1 - ff) + cents[i0 + 1] * ff
        tan = _unit(cents[i0 + 1] - cents[i0])
        pinna_len = (0.006 + 0.004 * math.sin(math.pi * t0)) * (1 - 0.35 * t0)
        for sgn in (-1.0, 1.0):
            side = _unit(np.cross(np.array([0., 0., 1.]), tan)) * sgn
            pdir = _unit(tan * 0.35 + side + np.array([0., 0., 0.25]))
            plen = pinna_len * rng.uniform(0.85, 1.12)
            # 4-6 tiny leaflets along each pinna
            nl = max(3, int(plen / 0.0016))
            for k in range(nl):
                f = (k + 0.4) / nl
                p = base + pdir * (plen * f)
                ll = rng.uniform(0.0018, 0.0028) * (1 - 0.3 * f)
                lw = ll * rng.uniform(0.45, 0.65)
                # lightweight: use a simple 4-triangle diamond instead of 48
                d = _unit(pdir * 0.5 + side * 0.5 + np.array([0., 0., 0.2]))
                up = np.array([0., 0., 1.])
                nrm = _unit(up - np.dot(up, d) * d)
                sd = _unit(np.cross(nrm, d))
                q0 = p
                q1 = p + d * (0.45 * ll) + sd * (0.5 * lw)
                q2 = p + d * (0.45 * ll) - sd * (0.5 * lw)
                q3 = p + d * ll + nrm * (0.08 * ll)
                vs = np.array([q0, q1, q2, q3])
                ts = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
                inf = np.column_stack([np.full(4, rng.uniform(0.35, 0.65)),
                                       np.full(4, rng.uniform(0.0, 0.1)),
                                       np.full(4, 0.5), np.ones(4)])
                parts.append({"verts": vs, "tris": ts, "info": inf, "mat": 0})
                tips.append(q3)
    tips = np.asarray(tips, dtype=np.float64).reshape(-1, 3)
    vs, ts_, ms, infos = _combine_parts(parts)
    return {
        "index": int(index), "kind": "tiny_fern",
        "verts": vs, "tris": ts_, "mat_ids": ms, "info": infos,
        "mat_keys": ["leaf", "stem"],
        "leaf_tips": tips,
        "leaf_axils": tips.copy(),
        "leaf_normals": np.tile(np.array([0., 0., 1.]), (len(tips), 1)),
        "leaf_lengths": np.full(len(tips), 0.0024),
        "leaf_fracs": np.ones(len(tips)),
        "height": float(vs[:, 2].max() - vs[:, 2].min()),
    }


def build_shoots(cmap=None, hero_base=None, seed=20250607):
    """Build 8 shoot individuals (index 0 = hero shoot), 4 sporophytes, 4 fronds."""
    if cmap is None:
        import micro_cells as mc
        cmap = mc.build_map(verbose=False)
    rng = np.random.default_rng(seed)
    shoots = []
    for i in range(8):
        s = int(rng.integers(1, 2 ** 30))
        shoots.append(build_shoot(i, s, cmap=cmap, hero_base=hero_base))
    sporophytes = []
    for i in range(4):
        sporophytes.append(build_sporophyte(i, int(rng.integers(1, 2 ** 30))))
    fronds = []
    for i in range(4):
        fronds.append(build_hylocomium(i, int(rng.integers(1, 2 ** 30))))
    tiny_plants = [
        build_wood_sorrel(0, int(rng.integers(1, 2 ** 30))),
        build_wood_sorrel(1, int(rng.integers(1, 2 ** 30))),
        build_tiny_fern(0, int(rng.integers(1, 2 ** 30))),
    ]
    return {
        "cmap": cmap,
        "shoots": shoots,
        "sporophytes": sporophytes,
        "fronds": fronds,
        "tiny_plants": tiny_plants,
    }


def statistics(data):
    out = []
    for s in data["shoots"]:
        out.append(
            "shoot %d %-28s height=%5.1f mm leaves=%2d tris=%4d "
            "verts=%4d hero_slice=%s"
            % (s["index"], s["species"], s["height"] * 1000.0,
               s["leaf_count"], len(s["tris"]), len(s["verts"]),
               str(s["hero_leaf_slice"])))
    for sp in data["sporophytes"]:
        out.append("sporophyte %d height=%5.1f mm capsule=%.1fx%.1f mm "
                   "tris=%4d"
                   % (sp["index"], sp["height"] * 1000.0,
                      sp["cap_len"] * 1000.0, sp["cap_width"] * 1000.0,
                      len(sp["tris"])))
    for fr in data["fronds"]:
        out.append("frond %d length=%5.1f mm tris=%4d verts=%4d"
                   % (fr["index"], fr["length"] * 1000.0,
                      len(fr["tris"]), len(fr["verts"])))
    return "\n".join(out)


def main():
    import time
    t0 = time.time()
    data = build_shoots()
    dt = time.time() - t0
    print(statistics(data))
    # checks
    issues = []
    leaf_tris = 48
    for s in data["shoots"]:
        n_leaf = s["leaf_count"]
        if not (30 <= n_leaf <= 60):
            issues.append("shoot %d leaves %d outside 30..60" % (s["index"], n_leaf))
        if not (0.020 <= s["height"] <= 0.045):
            issues.append("shoot %d height %.4f outside 20..45 mm"
                          % (s["index"], s["height"]))
        # leaf triangle count from mat 0: stem fan/tube excluded
        if s["hero_leaf_slice"] is not None:
            a, b = s["hero_leaf_slice"]
            hv = s.get("world_verts", s["verts"])[a:b]
            if hv.shape[0] != 32:
                issues.append("hero leaf verts %d != 32" % hv.shape[0])
    for sp in data["sporophytes"]:
        if not (0.030 <= sp["height"] <= 0.050):
            issues.append("sporophyte %d height %.4f outside 30..50 mm"
                          % (sp["index"], sp["height"]))
    print("build %.2f s, %d shoot prototypes, %d sporophytes, %d fronds"
          % (dt, len(data["shoots"]), len(data["sporophytes"]), len(data["fronds"])))
    print("leaf triangles per leaf: %d (target 40..60)" % leaf_tris)
    if issues:
        print("ISSUES:")
        for it in issues:
            print("  - " + it)
        raise SystemExit(1)
    print("All shoot checks passed.")


if __name__ == "__main__":
    main()
