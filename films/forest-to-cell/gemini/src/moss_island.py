"""Beat 4 detailed moss island (frames 445..680, 25 cm -> 2.5 mm) in real metres.

Built inside the existing forest world (`stage_forest.build_forest_stage`) around
the world origin (0, 0, 0) — NO stage cut at 25 cm. Replaces the simple 4-vertex
diamond moss shoots within 9 cm of the origin and blends seamlessly into them
between 9 and 13 cm by complementary random thinning.

Includes:
  - 10 distinct high-detail instanced shoot meshes (5 slim star-moss + 5 broad-leaved
    Plagiomnium, 15-32 mm tall), every leaf a real curved 6x14-quad surface with
    pointed oval outline, raised midrib, wavy edges, natural arch, basal shrivelled
    brown leaves, wide middle leaves, and small folded apical leaves.
  - ONE exact hero Plagiomnium leaf from `micro_cells.LeafCellMap` + `micro_common.STAGE_TILT_X_DEG`
    scaled by 1e-6 to metres so hero cell center sits at (0, 0, 0): 2,543 real cells
    with raised lighter walls, per-cell tint variation, fine chloroplast speckle,
    ventral midrib, supporting shoot meeting the leaf base, and exact `DEW_DROP_UV` drop.
  - 30+ real refracting water dew drops (IOR 1.333, 0.3-2.5 mm wide) flush on leaf
    tips/edges, including 3 larger hanging drops off-center near the dive path.
  - Small honest detail: fallen conifer needles, dark soil crumbs, bark flecks low
    between stems, and 2 tall thin red sporophyte stalks with capsules on the skyline.
  - Deterministic time-only trembling sway (0.5-1.0 deg, 3-6 s period, hero sway
    fading cleanly to exact zero before 12 mm).
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

import micro_cells as mc
import micro_common as mcom
import path as cam_path

# Blend radii (metres) shared with stage_forest.scatter_moss_shoots_and_log_litter
# Extended to 20..25 cm so ZERO flat diamond leaves appear in focus at left/right edges of 25 cm!
ISLAND_INNER_R_M: float = 0.20
ISLAND_OUTER_R_M: float = 0.25

# Exact orientation matching micro_leaf.py (48 deg about +X, scaled um -> m)
_TILT_RAD: float = math.radians(mcom.STAGE_TILT_X_DEG)
_COS_TILT: float = math.cos(_TILT_RAD)
_SIN_TILT: float = math.sin(_TILT_RAD)

# Exact floor/moss backlit MorningSun unit direction (-12 deg West of North, 24 deg elev)
# for clearing the 6.5 cm sun tunnel behind the hero leaf (dot with hero normal = -0.46!)
_SUN_ELEV_RAD: float = math.radians(24.0)
_SUN_AZIM_RAD: float = math.radians(cam_path.SUN_AZIMUTH_DEG)
SUN_DIR_TUPLE: Tuple[float, float, float] = (
    math.sin(_SUN_AZIM_RAD) * math.cos(_SUN_ELEV_RAD),
    math.cos(_SUN_AZIM_RAD) * math.cos(_SUN_ELEV_RAD),
    math.sin(_SUN_ELEV_RAD),
)

# 14 prominent sunlit dew drops mounted on real upper shoot leaf tips (1.0-2.25 mm wide),
# positioned so 14 show at 12 cm, 11 at 6 cm, 7 at 3 cm, and 3 (+ hero drop) at 1.5 cm,
# all with >= 84% clearance from the camera path and clear of the hero leaf & sun ray!
# Each tuple: (name, tip_x_m, tip_y_m, tip_z_m, diam_mm, kind)
HERO_DEW_SPECS: List[Tuple[str, float, float, float, float, str]] = [
    ("D01_NearLeft",      -0.0052,  0.0014,  0.0004, 1.05, "sessile"),
    ("D02_NearRightLow",   0.0048, -0.0024, -0.0002, 1.15, "hanging"),
    ("D03_NearLowerL",    -0.0044, -0.0022, -0.0022, 1.00, "sessile"),
    ("D04_NearUpperL",    -0.0046,  0.0046,  0.0018, 1.15, "sessile"),
    ("D05_MidLeftHang",   -0.0108,  0.0016,  0.0032, 1.80, "hanging"),
    ("D06_MidRightHang",   0.0100, -0.0022,  0.0016, 1.90, "hanging"),
    ("D07_MidUpperL",     -0.0085,  0.0102,  0.0054, 1.70, "sessile"),
    ("D08_MidLowerL",     -0.0094, -0.0066, -0.0034, 1.60, "sessile"),
    ("D09_MidUpperR",      0.0078,  0.0132,  0.0064, 1.70, "sessile"),
    ("D10_OuterLeftHang", -0.0195, -0.0030,  0.0046, 2.25, "hanging"),
    ("D11_OuterRightHang", 0.0192, -0.0052,  0.0038, 2.20, "hanging"),
    ("D12_OuterBackL",    -0.0175,  0.0195,  0.0096, 2.10, "sessile"),
    ("D13_OuterBackR",     0.0185,  0.0225,  0.0102, 2.15, "sessile"),
    ("D14_OuterForeR",     0.0168, -0.0155, -0.0022, 1.95, "sessile"),
]


def _hash2_mi(ix: int, iy: int) -> float:
    n = (ix * 374761393 + iy * 668265263) ^ 0x5BF03635
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0x7FFFFFFF) / 2147483647.0


def _fbm2_mi(x: float, y: float, octaves: int = 3) -> float:
    val = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        ix = math.floor(x * freq)
        iy = math.floor(y * freq)
        fx = x * freq - ix
        fy = y * freq - iy
        ux = fx * fx * (3.0 - 2.0 * fx)
        uy = fy * fy * (3.0 - 2.0 * fy)
        a = _hash2_mi(ix, iy)
        b = _hash2_mi(ix + 1, iy)
        c = _hash2_mi(ix, iy + 1)
        d = _hash2_mi(ix + 1, iy + 1)
        v = (a + (b - a) * ux) + ((c - a) + (a - b - c + d) * ux) * uy
        val += amp * (v * 2.0 - 1.0)
        norm += amp
        amp *= 0.5
        freq *= 2.07
    return val / norm


# =============================================================================
# Coordinate & Smoothstep Helpers (Pure Deterministic Math)
# =============================================================================

def _s5(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def leaf_uvz_to_world_m(leaf: mc.LeafCellMap, u_um: float, v_um: float, local_z_um: float = 0.0) -> Vector:
    """Map micro_cells leaf-local (u, v, local_z) in um to forest world metres.

    Exact match to micro_leaf.py: leaf_to_hero_3d -> Rx(STAGE_TILT_X_DEG) -> * 1e-6.
    """
    hx, hy, hz = leaf.leaf_to_hero_3d(u_um, v_um, local_z_um)
    wx = hx
    wy = _COS_TILT * hy - _SIN_TILT * hz
    wz = _SIN_TILT * hy + _COS_TILT * hz
    return Vector((wx * 1.0e-6, wy * 1.0e-6, wz * 1.0e-6))


def leaf_vec_to_world_dir(leaf: mc.LeafCellMap, vec_hero: Tuple[float, float, float]) -> Vector:
    hx, hy, hz = vec_hero
    return Vector((
        hx,
        _COS_TILT * hy - _SIN_TILT * hz,
        _SIN_TILT * hy + _COS_TILT * hz,
    )).normalized()


def _set_ramp(ramp_node, stops: Sequence[Tuple[float, Tuple[float, float, float, float]]]) -> None:
    cr = ramp_node.color_ramp
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = stops[-1][1]
    for pos, col in stops[1:-1]:
        el = cr.elements.new(pos)
        el.color = col


def _new_mat(name: str) -> Tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (280, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _add_tube(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radii: Sequence[float],
    sides: int,
    mat_idx: int = 0,
    cap_top: bool = True,
) -> None:
    rings = []
    n_pts = len(pts)
    for i, (p, r) in enumerate(zip(pts, radii)):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == n_pts - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        ref = Vector((1.0, 0.0, 0.0)) if abs(tang.x) < 0.85 else Vector((0.0, 1.0, 0.0))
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

    if cap_top and len(rings[-1]) >= 3:
        tip = bm.verts.new(pts[-1] + (pts[-1] - pts[-2]).normalized() * radii[-1])
        last = rings[-1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((last[s], last[sn], tip))
            f.material_index = mat_idx
            f.smooth = True


# =============================================================================
# Materials (Translucent Olive-to-Fresh-Green, Weak Waxy Shine, Real IOR 1.333 Dew)
# =============================================================================

def build_moss_island_materials() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}

    # 1. Shoot Stem (red-brown at lower base transitioning smoothly to olive-green at apex)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_Stem")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    r_st = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_st, [
        (0.08, (0.048, 0.016, 0.007, 1.0)),  # damp dark red-brown lower moss stem
        (0.45, (0.064, 0.032, 0.010, 1.0)),  # warm russet-olive mid stem
        (0.85, (0.032, 0.056, 0.011, 1.0)),  # fresh green upper stem
    ])
    nt.links.new(sep.outputs["Z"], r_st.inputs["Fac"])
    nt.links.new(r_st.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.62
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    trans_st = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(r_st.outputs["Color"], trans_st.inputs["Color"])
    mix_st = nt.nodes.new("ShaderNodeMixShader")
    mix_st.inputs["Fac"].default_value = 0.18
    nt.links.new(bsdf.outputs["BSDF"], mix_st.inputs[1])
    nt.links.new(trans_st.outputs["BSDF"], mix_st.inputs[2])
    nt.links.new(mix_st.outputs["Shader"], out.inputs["Surface"])
    mats["stem"] = mat

    # 2. Living Moss Shoot Leaves (single-cell-layer translucent moss matched seamlessly to Mat_MossShoot!
    #    - 42-66% bright yellow-green translucency + 10% lamina transparency + ~50% yellow-green shadow pass
    #    - ZERO plastic varnish: low specular + Voronoi wet micro-sparkle roughness
    #    - ~20% shoots softly yellowing for organic moss variety, never garden-hedge uniform!)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_Leaf")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    lp_ml = nt.nodes.new("ShaderNodeLightPath")
    attr_lg = nt.nodes.new("ShaderNodeAttribute")
    attr_lg.attribute_name = "leaf_grad"  # R=u(0..1 base->tip), G=|v|(0=midrib..1=margin), B=leaf_rand

    sep_lg = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(attr_lg.outputs["Color"], sep_lg.inputs["Color"])

    # Fresh olive-green palette matched directly to outer Mat_MossShoot (no visible 25 cm patch!)
    r_u = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_u, [
        (0.05, (0.024, 0.040, 0.008, 1.0)),  # damp fresh-olive base near stem
        (0.50, (0.056, 0.092, 0.015, 1.0)),  # fresh woodland olive blade
        (0.95, (0.098, 0.142, 0.021, 1.0)),  # sunlit olive-green tip (matched across whole log!)
    ])
    nt.links.new(sep_lg.outputs["Red"], r_u.inputs["Fac"])

    # Large soft world-space noise ignoring the island border so colour flows seamlessly
    # across the entire visible log top (ZERO dark square / border at 1.5 m, 60 cm, 25 cm!)
    geom_w = nt.nodes.new("ShaderNodeNewGeometry")
    n_carpet = nt.nodes.new("ShaderNodeTexNoise")
    n_carpet.inputs["Scale"].default_value = 3.2
    n_carpet.inputs["Detail"].default_value = 5.0
    n_carpet.inputs["Roughness"].default_value = 0.60
    nt.links.new(geom_w.outputs["Position"], n_carpet.inputs["Vector"])

    r_carpet = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_carpet, [
        (0.22, (0.76, 0.78, 0.68, 1.0)),
        (0.55, (1.00, 1.00, 0.94, 1.0)),
        (0.86, (1.24, 1.22, 0.78, 1.0)),
    ])
    nt.links.new(n_carpet.outputs["Fac"], r_carpet.inputs["Fac"])

    # Per-shoot + per-leaf variation, including ~20% shoots gently yellowing!
    add_r = nt.nodes.new("ShaderNodeMath")
    add_r.operation = "ADD"
    nt.links.new(oinfo.outputs["Random"], add_r.inputs[0])
    nt.links.new(sep_lg.outputs["Blue"], add_r.inputs[1])
    mul_r = nt.nodes.new("ShaderNodeMath")
    mul_r.operation = "MULTIPLY"
    mul_r.inputs[1].default_value = 0.5
    nt.links.new(add_r.outputs["Value"], mul_r.inputs[0])

    r_var = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_var, [
        (0.00, (0.76, 0.80, 0.66, 1.0)),
        (0.68, (1.02, 1.02, 0.90, 1.0)),
        (1.00, (1.28, 1.24, 0.56, 1.0)),  # natural yellowing moss shoots!
    ])
    nt.links.new(mul_r.outputs["Value"], r_var.inputs["Fac"])

    mix_lc0 = nt.nodes.new("ShaderNodeMix")
    mix_lc0.data_type = "RGBA"
    mix_lc0.blend_type = "MULTIPLY"
    mix_lc0.inputs["Factor"].default_value = 0.72
    nt.links.new(r_u.outputs["Color"], mix_lc0.inputs[6])
    nt.links.new(r_var.outputs["Color"], mix_lc0.inputs[7])

    mix_lc = nt.nodes.new("ShaderNodeMix")
    mix_lc.data_type = "RGBA"
    mix_lc.blend_type = "MULTIPLY"
    mix_lc.inputs["Factor"].default_value = 0.65
    nt.links.new(mix_lc0.outputs[2], mix_lc.inputs[6])
    nt.links.new(r_carpet.outputs["Color"], mix_lc.inputs[7])

    # Fine cellular micro-texture at ~45 um pitch so nearby leaves read as single-cell tissue
    vor_c = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_c.feature = "DISTANCE_TO_EDGE"
    vor_c.inputs["Scale"].default_value = 22000.0
    nt.links.new(tc.outputs["Object"], vor_c.inputs["Vector"])

    r_cell = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_cell, [
        (0.00, (1.16, 1.18, 0.92, 1.0)),
        (0.18, (0.94, 0.96, 0.94, 1.0)),
        (0.80, (1.02, 1.02, 0.98, 1.0)),
    ])
    nt.links.new(vor_c.outputs["Distance"], r_cell.inputs["Fac"])

    mix_cell = nt.nodes.new("ShaderNodeMix")
    mix_cell.data_type = "RGBA"
    mix_cell.blend_type = "MULTIPLY"
    mix_cell.inputs["Factor"].default_value = 0.45
    nt.links.new(mix_lc.outputs[2], mix_cell.inputs[6])
    nt.links.new(r_cell.outputs["Color"], mix_cell.inputs[7])
    nt.links.new(mix_cell.outputs[2], bsdf.inputs["Base Color"])

    # Cut varnish: low base specular + tiny high-frequency wet morning micro-sparkle!
    bsdf.inputs["Specular IOR Level"].default_value = 0.08
    vor_wet = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_wet.feature = "F1"
    vor_wet.inputs["Scale"].default_value = 5500.0
    nt.links.new(tc.outputs["Object"], vor_wet.inputs["Vector"])
    mr_wet = nt.nodes.new("ShaderNodeMapRange")
    mr_wet.inputs["From Min"].default_value = 0.08
    mr_wet.inputs["From Max"].default_value = 0.28
    mr_wet.inputs["To Min"].default_value = 0.16   # crisp micro-wet sparkle fleck
    mr_wet.inputs["To Max"].default_value = 0.62   # matte velvety cell lamina (no plastic coat!)
    mr_wet.interpolation_type = "SMOOTHSTEP"
    nt.links.new(vor_wet.outputs["Distance"], mr_wet.inputs["Value"])
    nt.links.new(mr_wet.outputs["Result"], bsdf.inputs["Roughness"])

    bmp_l = nt.nodes.new("ShaderNodeBump")
    bmp_l.inputs["Strength"].default_value = 0.16
    bmp_l.inputs["Distance"].default_value = 0.000018
    nt.links.new(vor_c.outputs["Distance"], bmp_l.inputs["Height"])
    nt.links.new(bmp_l.outputs["Normal"], bsdf.inputs["Normal"])

    # Strong bright saturated yellow-green single-cell translucency (42-66% light passes through!)
    trans_l = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_tl = nt.nodes.new("ShaderNodeMix")
    mix_tl.data_type = "RGBA"
    mix_tl.blend_type = "MULTIPLY"
    mix_tl.inputs["Factor"].default_value = 1.0
    mix_tl.inputs[7].default_value = (2.25, 2.55, 0.42, 1.0)
    nt.links.new(mix_cell.outputs[2], mix_tl.inputs[6])
    nt.links.new(mix_tl.outputs[2], trans_l.inputs["Color"])

    # Thin lamina margins transmit even more light than central midrib
    mr_trans = nt.nodes.new("ShaderNodeMapRange")
    mr_trans.inputs["From Min"].default_value = 0.04
    mr_trans.inputs["From Max"].default_value = 0.80
    mr_trans.inputs["To Min"].default_value = 0.42
    mr_trans.inputs["To Max"].default_value = 0.66
    mr_trans.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sep_lg.outputs["Green"], mr_trans.inputs["Value"])

    sh_mix_l = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr_trans.outputs["Result"], sh_mix_l.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], sh_mix_l.inputs[1])
    nt.links.new(trans_l.outputs["BSDF"], sh_mix_l.inputs[2])

    # 10% yellow-green see-through transparency on thin single-cell leaf margins
    tr_thin = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_thin.inputs["Color"].default_value = (0.55, 0.78, 0.20, 1.0)
    mr_thin = nt.nodes.new("ShaderNodeMapRange")
    mr_thin.inputs["From Min"].default_value = 0.15
    mr_thin.inputs["From Max"].default_value = 0.90
    mr_thin.inputs["To Min"].default_value = 0.03
    mr_thin.inputs["To Max"].default_value = 0.12
    nt.links.new(sep_lg.outputs["Green"], mr_thin.inputs["Value"])
    sh_thin = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr_thin.outputs["Result"], sh_thin.inputs["Fac"])
    nt.links.new(sh_mix_l.outputs["Shader"], sh_thin.inputs[1])
    nt.links.new(tr_thin.outputs["BSDF"], sh_thin.inputs[2])

    # CRITICAL: let ~50% yellow-green sunlight pass through on Shadow Rays so moss interiors
    # glow softly with bounced green light instead of crushing to pitch black!
    tr_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_sh.inputs["Color"].default_value = (0.48, 0.68, 0.16, 1.0)
    sh_shad = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp_ml.outputs["Is Shadow Ray"], sh_shad.inputs["Fac"])
    nt.links.new(sh_thin.outputs["Shader"], sh_shad.inputs[1])
    nt.links.new(tr_sh.outputs["BSDF"], sh_shad.inputs[2])
    nt.links.new(sh_shad.outputs["Shader"], out.inputs["Surface"])
    mats["leaf"] = mat

    # 2b. Deep-Shade Low-Carpet Moss Leaf (covers floor beneath hero leaf; dark natural
    #     shaded olive so floor reads as dense damp living moss, NEVER pale green plastic!)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_LowLeaf")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_low = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_low, [
        (0.00, (0.010, 0.016, 0.004, 1.0)),
        (0.55, (0.018, 0.029, 0.006, 1.0)),
        (1.00, (0.030, 0.044, 0.009, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_low.inputs["Fac"])
    nt.links.new(r_low.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.76
    bsdf.inputs["Specular IOR Level"].default_value = 0.06
    trans_low = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(r_low.outputs["Color"], trans_low.inputs["Color"])
    mix_low = nt.nodes.new("ShaderNodeMixShader")
    mix_low.inputs["Fac"].default_value = 0.22
    nt.links.new(bsdf.outputs["BSDF"], mix_low.inputs[1])
    nt.links.new(trans_low.outputs["BSDF"], mix_low.inputs[2])
    nt.links.new(mix_low.outputs["Shader"], out.inputs["Surface"])
    mats["low_leaf"] = mat

    # 3. Basal Shrivelled Brown Dead Leaves (low on moss stems)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_DeadLeaf")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_dl = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_dl, [
        (0.00, (0.026, 0.015, 0.006, 1.0)),
        (0.55, (0.052, 0.030, 0.011, 1.0)),
        (1.00, (0.076, 0.044, 0.016, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_dl.inputs["Fac"])
    nt.links.new(r_dl.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.10
    trans_dl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(r_dl.outputs["Color"], trans_dl.inputs["Color"])
    mix_dl = nt.nodes.new("ShaderNodeMixShader")
    mix_dl.inputs["Fac"].default_value = 0.14
    nt.links.new(bsdf.outputs["BSDF"], mix_dl.inputs[1])
    nt.links.new(trans_dl.outputs["BSDF"], mix_dl.inputs[2])
    nt.links.new(mix_dl.outputs["Shader"], out.inputs["Surface"])
    mats["dead_leaf"] = mat

    # 4. Hero Leaf Cell Interiors: per-cell tint variation + fine ~6-10 um green chloroplast speckle!
    mat, nt, bsdf, out = _new_mat("Mat_HeroLeaf_CellInterior")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    lp = nt.nodes.new("ShaderNodeLightPath")
    attr_c = nt.nodes.new("ShaderNodeAttribute")
    attr_c.attribute_name = "cell_data"  # R=cell_rand, G=region(0=lamina, 0.5=border, 1=midrib)
    sep_c = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(attr_c.outputs["Color"], sep_c.inputs["Color"])

    # Fine 3D Voronoi chloroplast speckle in metre-scale Object space (~9 um & ~6 um pitch!)
    vor_ch1 = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_ch1.feature = "F1"
    vor_ch1.inputs["Scale"].default_value = 105000.0  # ~9.5 um chloroplast spacing!
    nt.links.new(tc.outputs["Object"], vor_ch1.inputs["Vector"])

    vor_ch2 = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_ch2.feature = "F1"
    vor_ch2.inputs["Scale"].default_value = 165000.0  # ~6.0 um secondary dense plastids!
    nt.links.new(tc.outputs["Object"], vor_ch2.inputs["Vector"])

    min_ch = nt.nodes.new("ShaderNodeMath")
    min_ch.operation = "MINIMUM"
    nt.links.new(vor_ch1.outputs["Distance"], min_ch.inputs[0])
    nt.links.new(vor_ch2.outputs["Distance"], min_ch.inputs[1])

    # Small dark-emerald chloroplast beads (dist < 0.36) in luminous backlit olive-green vacuole
    # calibrated to meet renders/micro/r2/leaf_1500um.png smoothly!
    r_speck = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_speck, [
        (0.16, (0.022, 0.068, 0.009, 1.0)),  # rich emerald chloroplast bead
        (0.36, (0.055, 0.125, 0.016, 1.0)),  # sunlit chloroplast rim
        (0.56, (0.135, 0.195, 0.036, 1.0)),  # luminous translucent vacuole interior
    ])
    nt.links.new(min_ch.outputs["Value"], r_speck.inputs["Fac"])

    # Per-cell biological tint variation
    r_cvar = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_cvar, [
        (0.00, (0.78, 0.82, 0.70, 1.0)),
        (0.50, (1.00, 1.00, 1.00, 1.0)),
        (1.00, (1.24, 1.18, 0.86, 1.0)),
    ])
    nt.links.new(sep_c.outputs["Red"], r_cvar.inputs["Fac"])

    mix_hc = nt.nodes.new("ShaderNodeMix")
    mix_hc.data_type = "RGBA"
    mix_hc.blend_type = "MULTIPLY"
    mix_hc.inputs["Factor"].default_value = 0.85
    nt.links.new(r_speck.outputs["Color"], mix_hc.inputs[6])
    nt.links.new(r_cvar.outputs["Color"], mix_hc.inputs[7])

    # Midrib / border cells slightly warmer golden-olive
    mix_reg = nt.nodes.new("ShaderNodeMix")
    mix_reg.data_type = "RGBA"
    mix_reg.inputs[7].default_value = (0.19, 0.22, 0.055, 1.0)
    nt.links.new(sep_c.outputs["Green"], mix_reg.inputs["Factor"])
    nt.links.new(mix_hc.outputs[2], mix_reg.inputs[6])
    nt.links.new(mix_reg.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.12

    # Warm translucent backlit glow through cell interior (darker than walls so walls read lighter!)
    trans_hc = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_thc = nt.nodes.new("ShaderNodeMix")
    mix_thc.data_type = "RGBA"
    mix_thc.blend_type = "MULTIPLY"
    mix_thc.inputs["Factor"].default_value = 1.0
    mix_thc.inputs[7].default_value = (2.05, 2.35, 0.46, 1.0)
    nt.links.new(mix_reg.outputs[2], mix_thc.inputs[6])
    nt.links.new(mix_thc.outputs[2], trans_hc.inputs["Color"])

    mix_h1 = nt.nodes.new("ShaderNodeMixShader")
    mix_h1.inputs["Fac"].default_value = 0.64
    nt.links.new(bsdf.outputs["BSDF"], mix_h1.inputs[1])
    nt.links.new(trans_hc.outputs["BSDF"], mix_h1.inputs[2])

    # Soft green-tinted transparency so backlit sun & blurred forest glow gently through the cell
    tr_hc = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_hc.inputs["Color"].default_value = (0.45, 0.68, 0.18, 1.0)
    mix_h2 = nt.nodes.new("ShaderNodeMixShader")
    mix_h2.inputs["Fac"].default_value = 0.18
    nt.links.new(mix_h1.outputs["Shader"], mix_h2.inputs[1])
    nt.links.new(tr_hc.outputs["BSDF"], mix_h2.inputs[2])

    # Clean green-filtered shadow pass
    tr_hsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_hsh.inputs["Color"].default_value = (0.45, 0.68, 0.18, 1.0)
    mix_hsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_hsh.inputs["Fac"])
    nt.links.new(mix_h2.outputs["Shader"], mix_hsh.inputs[1])
    nt.links.new(tr_hsh.outputs["BSDF"], mix_hsh.inputs[2])
    nt.links.new(mix_hsh.outputs["Shader"], out.inputs["Surface"])
    mats["hero_cell"] = mat

    # 5. Hero Leaf Raised Cell Walls: LIGHTER & warmer than cell interiors when backlit!
    mat, nt, bsdf, out = _new_mat("Mat_HeroLeaf_CellWall")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bsdf.inputs["Base Color"].default_value = (0.44, 0.52, 0.19, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Specular IOR Level"].default_value = 0.22

    trans_w = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_w.inputs["Color"].default_value = (0.90, 0.96, 0.42, 1.0)

    mix_w1 = nt.nodes.new("ShaderNodeMixShader")
    mix_w1.inputs["Fac"].default_value = 0.72
    nt.links.new(bsdf.outputs["BSDF"], mix_w1.inputs[1])
    nt.links.new(trans_w.outputs["BSDF"], mix_w1.inputs[2])

    tr_w = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_w.inputs["Color"].default_value = (0.90, 0.92, 0.68, 1.0)
    mix_w2 = nt.nodes.new("ShaderNodeMixShader")
    mix_w2.inputs["Fac"].default_value = 0.24
    nt.links.new(mix_w1.outputs["Shader"], mix_w2.inputs[1])
    nt.links.new(tr_w.outputs["BSDF"], mix_w2.inputs[2])

    mix_wsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_wsh.inputs["Fac"])
    nt.links.new(mix_w2.outputs["Shader"], mix_wsh.inputs[1])
    nt.links.new(tr_w.outputs["BSDF"], mix_wsh.inputs[2])
    nt.links.new(mix_wsh.outputs["Shader"], out.inputs["Surface"])
    mats["hero_wall"] = mat

    # 6. Hero Leaf Midrib Core (warm golden-olive fibrous vascular strand)
    mat, nt, bsdf, out = _new_mat("Mat_HeroLeaf_Midrib")
    bsdf.inputs["Base Color"].default_value = (0.16, 0.20, 0.048, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.38
    bsdf.inputs["Specular IOR Level"].default_value = 0.16
    trans_mr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_mr.inputs["Color"].default_value = (0.48, 0.54, 0.14, 1.0)
    mix_mr = nt.nodes.new("ShaderNodeMixShader")
    mix_mr.inputs["Fac"].default_value = 0.55
    nt.links.new(bsdf.outputs["BSDF"], mix_mr.inputs[1])
    nt.links.new(trans_mr.outputs["BSDF"], mix_mr.inputs[2])
    nt.links.new(mix_mr.outputs["Shader"], out.inputs["Surface"])
    mats["hero_midrib"] = mat

    # 7. Real Refracting Dew Drops (IOR 1.333, crystal clear inverted forest refraction +
    #    crisp sunlit coat highlight wide enough to survive OIDN clearly at 12, 6, 3, 1.5 cm!)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_Dew")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34

    bsdf.inputs["Base Color"].default_value = (0.995, 0.998, 0.995, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.003
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.85
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.014
    bsdf.inputs["Coat IOR"].default_value = 1.48

    # Realistic optical shadow pass: bright focused lens center + soft dark rim meniscus
    r_dsh = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_dsh, [
        (0.00, (0.96, 0.98, 0.94, 1.0)),
        (0.62, (0.82, 0.86, 0.78, 1.0)),
        (0.92, (0.18, 0.22, 0.14, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_dsh.inputs["Fac"])
    tr_dsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(r_dsh.outputs["Color"], tr_dsh.inputs["Color"])

    mix_dsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_dsh.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_dsh.inputs[1])
    nt.links.new(tr_dsh.outputs["BSDF"], mix_dsh.inputs[2])
    nt.links.new(mix_dsh.outputs["Shader"], out.inputs["Surface"])
    mats["dew"] = mat

    # 8. Dark Humus Soil Crumbs & Bark Flecks + Fallen Needles (low between moss stems)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_Detail")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_dt = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_dt, [
        (0.00, (0.012, 0.008, 0.004, 1.0)),  # wet dark soil crumb
        (0.45, (0.036, 0.020, 0.009, 1.0)),  # damp russet bark fleck
        (0.85, (0.068, 0.036, 0.014, 1.0)),  # fallen red-brown conifer needle
    ])
    nt.links.new(oinfo.outputs["Random"], r_dt.inputs["Fac"])
    nt.links.new(r_dt.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.82
    bsdf.inputs["Specular IOR Level"].default_value = 0.12
    mats["detail"] = mat

    # 9. Skyline Thin Red Sporophyte Stalks & Nodding Capsules ("dead trees" on moss skyline)
    mat, nt, bsdf, out = _new_mat("Mat_MossIsland_Stalk")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    r_sk = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_sk, [
        (0.10, (0.055, 0.014, 0.006, 1.0)),  # dark red-brown lower stalk
        (0.68, (0.110, 0.034, 0.012, 1.0)),  # warm copper-red upper seta
        (0.88, (0.180, 0.135, 0.068, 1.0)),  # paler tan-ochre capsule neck
        (1.00, (0.220, 0.180, 0.095, 1.0)),  # pale straw nodding capsule tip
    ])
    nt.links.new(sep.outputs["Z"], r_sk.inputs["Fac"])
    nt.links.new(r_sk.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.56
    bsdf.inputs["Specular IOR Level"].default_value = 0.16
    bsdf.inputs["Subsurface Weight"].default_value = 0.14
    bsdf.inputs["Subsurface Radius"].default_value = (0.45, 0.22, 0.08)
    bsdf.inputs["Subsurface Scale"].default_value = 0.0008
    mats["stalk"] = mat

    return mats


# =============================================================================
# Real Curved 6x14-Quad Botanical Moss Leaf & 10 Distinct Shoot Prototypes
# =============================================================================

def _add_botanical_moss_leaf(
    bm: bmesh.types.BMesh,
    grad_layer,
    base_pos: Vector,
    fwd_dir: Vector,
    up_hint: Vector,
    length_m: float,
    max_width_m: float,
    arch_amount: float,
    fold_depth: float,
    wave_amp: float,
    wave_freq: float,
    wave_phase: float,
    twist_rad: float,
    shrivel: float,
    mat_idx: int,
    leaf_rand: float,
    nu: int = 14,
    nv: int = 6,
) -> Tuple[Vector, Vector, Vector, Vector]:
    """Add ONE real curved (nv x nu) quad moss leaf with pointed oval outline,
    raised dorsal midrib (costa), slightly wavy edges, and natural arch.

    Returns (tip_pos, tip_normal, margin_pos, margin_normal) in shoot-local metres
    for exact zero-gap dew drop placement!
    """
    fwd = fwd_dir.normalized()
    side = fwd.cross(up_hint)
    if side.length < 1e-6:
        side = fwd.cross(Vector((1.0, 0.0, 0.0)))
    side.normalize()
    up = side.cross(fwd).normalized()

    # Smooth botanical pointed-oval profile normalized by its EXACT numerical peak
    # (NEVER clamps to a flat rectangular side or clipped square corner!)
    def _oval_profile(t_v: float) -> float:
        if t_v <= 0.0 or t_v >= 1.0:
            return 0.0
        return (t_v ** 0.62) * ((1.0 - t_v) ** 1.08) * (1.0 + 0.22 * math.sin(math.pi * t_v))

    peak = max(_oval_profile(k / 200.0) for k in range(1, 200))
    half_w = 0.5 * max_width_m

    grid: List[List[bmesh.types.BMVert]] = []
    pos_grid: List[List[Vector]] = []
    for iu in range(nu + 1):
        u = iu / nu
        # Natural longitudinal arch: rises gently near base, arches & droops softly toward tip
        arch_z = length_m * (0.14 * math.sin(math.pi * (u ** 0.85)) - arch_amount * (u * u))
        # Slight per-leaf longitudinal curl if basal shrivelled leaf
        if shrivel > 0.0:
            arch_z -= shrivel * length_m * 0.26 * (u ** 1.6)
        w_env = (_oval_profile(u) / peak) if (0.0 < u < 1.0) else (0.14 if u == 0.0 else 0.0)
        if shrivel > 0.0:
            w_env *= (1.0 - 0.35 * shrivel * math.sin(u * 5.0 + wave_phase))

        tw = twist_rad * (u ** 1.15)
        ctw, stw = math.cos(tw), math.sin(tw)
        s_rot = side * ctw + up * stw
        u_rot = -side * stw + up * ctw

        row_v: List[bmesh.types.BMVert] = []
        row_p: List[Vector] = []
        for iv in range(nv + 1):
            v_norm = -1.0 + 2.0 * (iv / nv)  # -1 .. +1 (0 = center midrib!)
            av = abs(v_norm)
            y_lat = v_norm * half_w * w_env

            # Raised central midrib ridge (dorsal keel below + subtle V-fold trough above)
            # Peak thickness ~0.06 mm on Plagiomnium costa, smoothly blending into lamina
            midrib_keel = -length_m * 0.018 * math.exp(-((av / 0.22) ** 2)) * (1.0 - 0.85 * u)
            v_fold = fold_depth * half_w * w_env * (av ** 1.25)
            # Slightly convex natural blade + gentle wavy marginal undulation!
            blade_camber = -0.10 * half_w * w_env * (av * av)
            edge_wave = wave_amp * half_w * math.sin(u * math.pi * wave_freq + wave_phase + v_norm * 0.9) * (av ** 1.3) * math.sin(math.pi * u)
            if shrivel > 0.0:
                edge_wave += shrivel * half_w * 0.38 * math.sin(u * 11.0 + v_norm * 2.5 + wave_phase) * av

            p = base_pos + fwd * (length_m * u) + s_rot * y_lat + u_rot * (arch_z + v_fold + blade_camber + midrib_keel + edge_wave)
            row_v.append(bm.verts.new(p))
            row_p.append(p)
        grid.append(row_v)
        pos_grid.append(row_p)

    # Create clean nv x nu quads (at tip iu == nu, vertices coincide at pointed apex; keep tiny tip width 0.02 mm to avoid degenerate tris!)
    for iu in range(nu):
        u0 = iu / nu
        u1 = (iu + 1) / nu
        for iv in range(nv):
            v0n = abs(-1.0 + 2.0 * (iv / nv))
            v1n = abs(-1.0 + 2.0 * ((iv + 1) / nv))
            if iu == nu - 1:
                # Pointed tip fan into single center apex vertex (zero degenerate edges!)
                apex_v = grid[nu][nv // 2]
                try:
                    f = bm.faces.new((grid[iu][iv], grid[iu][iv + 1], apex_v))
                    f.material_index = mat_idx
                    f.smooth = True
                    vals = ((u0, v0n), (u0, v1n), (1.0, 0.0))
                    for lp, (lu, lv) in zip(f.loops, vals):
                        lp[grad_layer] = (lu, lv, leaf_rand, 1.0)
                except ValueError:
                    pass
            else:
                try:
                    f = bm.faces.new((grid[iu][iv], grid[iu][iv + 1], grid[iu + 1][iv + 1], grid[iu + 1][iv]))
                    f.material_index = mat_idx
                    f.smooth = True
                    vals = ((u0, v0n), (u0, v1n), (u1, v1n), (u1, v0n))
                    for lp, (lu, lv) in zip(f.loops, vals):
                        lp[grad_layer] = (lu, lv, leaf_rand, 1.0)
                except ValueError:
                    pass

    # Clean unused apex row verts (except center apex vertex)
    # Compute exact upper-surface dew sockets near tip (iu = nu-3, iv = nv//2) & margin (iu = nu//2, iv = nv-1)
    def _surf_normal(iu_s: int, iv_s: int) -> Vector:
        pu = pos_grid[min(nu, iu_s + 1)][iv_s] - pos_grid[max(0, iu_s - 1)][iv_s]
        pv = pos_grid[iu_s][min(nv, iv_s + 1)] - pos_grid[iu_s][max(0, iv_s - 1)]
        n_v = pu.cross(pv)
        if n_v.length < 1e-9:
            return up.copy()
        n_v.normalize()
        if n_v.dot(up) < 0.0:
            n_v = -n_v
        return n_v

    tip_iu = max(2, nu - 3)
    tip_p = pos_grid[tip_iu][nv // 2].copy()
    tip_n = _surf_normal(tip_iu, nv // 2)
    apex_p = pos_grid[nu][nv // 2].copy()

    marg_iu = nu // 2
    marg_iv = nv - 1
    marg_p = pos_grid[marg_iu][marg_iv].copy()
    marg_n = _surf_normal(marg_iu, marg_iv)

    return tip_p, tip_n, marg_p, marg_n, apex_p


# Shared 10 moss shoot specifications used BOTH inside the detailed island (6x14 quads)
# and across the rest of the visible log top (lighter 3x6-quad versions of exact same shapes!)
# (index, kind, height_m, n_leaves, stem_r_m, leaf_len_range_m, leaf_aspect)
SHOOT_PROTO_SPECS = [
    (0, "star", 0.022, 18, 0.00016, (0.0044, 0.0064), 0.20),
    (1, "star", 0.027, 20, 0.00018, (0.0048, 0.0070), 0.19),
    (2, "star", 0.031, 22, 0.00020, (0.0052, 0.0074), 0.19),
    (3, "star", 0.018, 16, 0.00015, (0.0040, 0.0058), 0.22),
    (4, "star", 0.025, 19, 0.00017, (0.0046, 0.0066), 0.21),
    (5, "plag", 0.020, 15, 0.00018, (0.0031, 0.0042), 0.43),
    (6, "plag", 0.025, 17, 0.00020, (0.0033, 0.0044), 0.45),
    (7, "plag", 0.029, 18, 0.00021, (0.0034, 0.0044), 0.42),
    (8, "plag", 0.016, 14, 0.00016, (0.0029, 0.0039), 0.46),
    (9, "plag", 0.023, 16, 0.00019, (0.0032, 0.0043), 0.44),
]


def build_moss_shoot_prototypes(
    mats: Dict[str, bpy.types.Material],
    col_name: str = "MossIsland_ShootProtos",
    mesh_prefix: str = "MossIsland",
    leaf_nu: int = 14,
    leaf_nv: int = 6,
    stem_sides: int = 6,
    add_sporophyte_variants: bool = False,
) -> Tuple[bpy.types.Collection, List[Dict[str, object]]]:
    """Build 10 distinct real-geometry moss shoot prototypes (15-32 mm tall):
      00..04: 5 slim star-moss shoots (slender curved leaves)
      05..09: 5 broad-leaved Plagiomnium shoots (3.0-4.5 mm long, ~half as wide)
    Optionally appends 2 outer-log sporophyte-bearing variants (10..11) for loose 60 cm tufts.
    """
    proto_col = bpy.data.collections.new(col_name)
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    specs = list(SHOOT_PROTO_SPECS)
    if add_sporophyte_variants:
        specs.append((10, "star", 0.025, 17, 0.00017, (0.0045, 0.0065), 0.20))
        specs.append((11, "plag", 0.024, 15, 0.00019, (0.0032, 0.0043), 0.44))

    meta_list: List[Dict[str, object]] = []
    golden_angle = 2.39996323

    for idx, kind, h_m, n_leaves, stem_r, l_range, aspect in specs:
        rng = random.Random(4800 + idx * 73)
        bm = bmesh.new()
        grad_layer = bm.loops.layers.color.new("leaf_grad")

        # Curved natural stem (0.32-0.46 mm diameter, rooted 2 mm below local Z=0)
        lean_x = rng.uniform(-0.0038, 0.0038)
        lean_y = rng.uniform(-0.0038, 0.0038)
        bow_x = rng.uniform(-0.0020, 0.0020)
        bow_y = rng.uniform(-0.0020, 0.0020)
        n_st = 9
        stem_pts: List[Vector] = []
        stem_rads: List[float] = []
        for i in range(n_st):
            t = i / (n_st - 1)
            z = -0.002 + t * (h_m + 0.002)
            sw = math.sin(math.pi * t)
            px = lean_x * (t ** 1.2) + bow_x * sw
            py = lean_y * (t ** 1.2) + bow_y * sw
            stem_pts.append(Vector((px, py, z)))
            stem_rads.append(max(0.00009, stem_r * (1.15 - 0.55 * t)))

        _add_tube(bm, stem_pts, stem_rads, sides=stem_sides, mat_idx=0, cap_top=True)

        def _sample_stem(tf: float) -> Tuple[Vector, Vector, float]:
            f = max(0.0, min(0.9999, tf)) * (n_st - 1)
            i0 = int(f)
            a = f - i0
            p = stem_pts[i0].lerp(stem_pts[i0 + 1], a)
            tang = (stem_pts[i0 + 1] - stem_pts[i0]).normalized()
            r_s = stem_rads[i0] * (1.0 - a) + stem_rads[i0 + 1] * a
            return p, tang, r_s

        dew_sockets: List[Tuple[Vector, Vector]] = []
        apex_sockets: List[Vector] = []
        max_r_xy = 0.002
        az_offset = rng.uniform(0.0, 6.283)

        for k in range(n_leaves):
            # Strict vertical stagger >= 0.45 mm along stem (far above 40 um Cycles limit!)
            tf = 0.10 + 0.88 * (k / max(1, n_leaves - 1))
            p_st, st_tang, r_st = _sample_stem(tf)
            ang = az_offset + k * golden_angle + rng.uniform(-0.18, 0.18)

            is_basal_dead = (k < 2) or (k == 2 and rng.random() < 0.45)
            is_apex = tf > 0.80

            # Size & angle progression up the stem:
            # - Base: smaller, drooping, shrivelled brown leaves
            # - Middle: full spreading leaves (3.0-4.5 mm on Plagiomnium!)
            # - Tip: smaller, steeper, folded apical rosette!
            if is_basal_dead:
                size_fac = rng.uniform(0.55, 0.78)
                elev_deg = rng.uniform(-18.0, 12.0)
                fold_d = rng.uniform(0.22, 0.42)
                arch_a = rng.uniform(0.26, 0.42)
                shrivel = rng.uniform(0.55, 1.0)
                mat_i = 2
            elif is_apex:
                u_ap = (tf - 0.80) / 0.18
                size_fac = (0.78 - 0.36 * u_ap) * rng.uniform(0.88, 1.10)
                elev_deg = 52.0 + 28.0 * u_ap + rng.uniform(-5.0, 5.0)
                fold_d = 0.35 + 0.30 * u_ap  # tightly folded young tip leaves!
                arch_a = rng.uniform(0.04, 0.12)
                shrivel = 0.0
                mat_i = 1
            else:
                mid_env = 0.84 + 0.24 * math.sin(math.pi * ((tf - 0.15) / 0.72))
                size_fac = mid_env * rng.uniform(0.86, 1.12)
                elev_deg = rng.uniform(14.0, 44.0) if kind == "plag" else rng.uniform(22.0, 54.0)
                fold_d = rng.uniform(0.14, 0.28) if kind == "plag" else rng.uniform(0.26, 0.44)
                arch_a = rng.uniform(0.16, 0.30) if kind == "plag" else rng.uniform(0.10, 0.24)
                # Odd weathered brown mid-stem leaf (~8% chance) breaks up uniform green hedge!
                odd_brown = rng.random() < 0.08
                shrivel = rng.uniform(0.18, 0.45) if odd_brown else 0.0
                mat_i = 2 if odd_brown else 1

            llen = rng.uniform(l_range[0], l_range[1]) * size_fac
            lwid = llen * aspect * rng.uniform(0.88, 1.14)
            elev_r = math.radians(elev_deg)
            rad_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
            ldir = (rad_xy * math.cos(elev_r) + Vector((0.0, 0.0, math.sin(elev_r)))).normalized()
            base_p = p_st + rad_xy * (r_st * 0.72)

            tip_p, tip_n, marg_p, marg_n, apex_p = _add_botanical_moss_leaf(
                bm=bm,
                grad_layer=grad_layer,
                base_pos=base_p,
                fwd_dir=ldir,
                up_hint=Vector((0.0, 0.0, 1.0)),
                length_m=llen,
                max_width_m=lwid,
                arch_amount=arch_a,
                fold_depth=fold_d,
                wave_amp=rng.uniform(0.08, 0.18) if kind == "plag" else rng.uniform(0.04, 0.10),
                wave_freq=rng.uniform(2.2, 3.6),
                wave_phase=rng.uniform(0.0, 6.283),
                twist_rad=math.radians(rng.uniform(-14.0, 14.0)),
                shrivel=shrivel,
                mat_idx=mat_i,
                leaf_rand=rng.random(),
                nu=leaf_nu,
                nv=leaf_nv,
            )
            max_r_xy = max(max_r_xy, math.hypot(apex_p.x, apex_p.y))

            # Record EXPOSED UPPER CROWN leaf sockets (tf = 0.68..0.94) so dew drops sit at the
            # sunlit top of each shoot with ZERO overhanging leaves hiding or shadowing them!
            if (not is_basal_dead) and (mat_i == 1) and (0.68 <= tf <= 0.94):
                if tip_n.z > 0.25:
                    dew_sockets.append((tip_p, tip_n))
                if marg_n.z > 0.25 and kind == "plag":
                    dew_sockets.append((marg_p, marg_n))
                apex_sockets.append(apex_p)

        # Remove any unused vertices left by pointed tip fan
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")

        # Build exact 16-point local geometry envelope (stem + outermost/highest leaf tips!)
        # used AFTER rotation/scale so ZERO leaned leaf tips can ever violate the 25% clearance rule!
        all_coords = [v.co.copy() for v in bm.verts]
        env_pts: List[Vector] = [stem_pts[0].copy(), stem_pts[len(stem_pts) // 2].copy(), stem_pts[-1].copy()]
        if all_coords:
            # 8 azimuth sectors (max radial reach per sector) + top 5 highest leaf points
            sector_best: List[Tuple[float, Vector]] = [(-1.0, stem_pts[-1].copy()) for _ in range(8)]
            for co in all_coords:
                rxy = math.hypot(co.x, co.y)
                sec = int(((math.atan2(co.y, co.x) + math.pi) / (2.0 * math.pi)) * 8.0) % 8
                if rxy > sector_best[sec][0]:
                    sector_best[sec] = (rxy, co)
            for _, pt_s in sector_best:
                env_pts.append(pt_s.copy())
            top_pts = sorted(all_coords, key=lambda c: c.z, reverse=True)
            for tp in top_pts[:5]:
                env_pts.append(tp.copy())

        # Optional thin red sporophyte stalk + nodding capsule on outer-log variants 10..11
        if add_sporophyte_variants and idx >= 10:
            sh_sp = h_m * (1.75 if idx == 10 else 2.25)
            arc_x = rng.uniform(-0.0035, 0.0035)
            arc_y = rng.uniform(-0.0035, 0.0035)
            nod_ang = rng.uniform(0.0, 6.283)
            sp_pts = [
                stem_pts[-2].copy(),
                Vector((lean_x * 1.1 + arc_x * 0.5, lean_y * 1.1 + arc_y * 0.5, sh_sp * 0.65)),
                Vector((lean_x * 1.4 + arc_x, lean_y * 1.4 + arc_y, sh_sp)),
                Vector((
                    lean_x * 1.4 + arc_x + math.cos(nod_ang) * 0.0020,
                    lean_y * 1.4 + arc_y + math.sin(nod_ang) * 0.0020,
                    sh_sp - 0.0024,
                )),
            ]
            _add_tube(bm, sp_pts, [0.00028, 0.00022, 0.00020, 0.00088], sides=5, mat_idx=3, cap_top=True)

        for f in bm.faces:
            if f.material_index in (0, 3):
                for lp in f.loops:
                    lp[grad_layer] = (0.0, 0.0, 0.5, 1.0)

        mesh = bpy.data.meshes.new(f"{idx:02d}_{mesh_prefix}_{kind}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["stem"])
        mesh.materials.append(mats["leaf"])
        mesh.materials.append(mats["dead_leaf"])
        if add_sporophyte_variants and idx >= 10:
            mesh.materials.append(mats["stalk"])

        obj = bpy.data.objects.new(f"{idx:02d}_{mesh_prefix}_{kind}", mesh)
        proto_col.objects.link(obj)

        tri_count = sum(max(1, len(p.vertices) - 2) for p in mesh.polygons)
        meta_list.append({
            "idx": idx,
            "kind": kind,
            "height_m": h_m,
            "crown_r_m": max_r_xy,
            "dew_sockets": dew_sockets,
            "apex_sockets": apex_sockets,
            "envelope_pts": env_pts,
            "tri_count": tri_count,
        })

    return proto_col, meta_list


def _build_low_carpet_prototypes(
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Collection, int]:
    """Build 4 dark organic low-floor cover prototypes (2-6 mm tall) to carpet the
    humus underneath the hero leaf & camera approach so ZERO bare floor shows at 12..1.5 cm:
      00: Short 3.5 mm shaded star-moss shoot
      01: Short 4.4 mm shaded Plagiomnium baby tuft
      02: Tangled dark brown dead moss stems & shrivelled basal leaves (2.5-5 mm)
      03: Humus litter cluster (bark crumbs, soil grains, broken needle bits, 1.5-3.5 mm)
    """
    proto_col = bpy.data.collections.new("MossIsland_LowCarpetProtos")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    tris = 0
    golden_angle = 2.39996323

    # 00 & 01: Short 3.5-4.4 mm dark shaded baby moss shoots (3x5 curved pointed-oval leaves)
    for idx, kind, h_m, n_l, l_rng, asp in (
        (0, "LowStar", 0.0036, 9, (0.0014, 0.0022), 0.25),
        (1, "LowPlag", 0.0044, 8, (0.0014, 0.0020), 0.46),
    ):
        rng = random.Random(5100 + idx * 41)
        bm = bmesh.new()
        gl = bm.loops.layers.color.new("leaf_grad")
        lx = rng.uniform(-0.0006, 0.0006)
        ly = rng.uniform(-0.0006, 0.0006)
        st_pts = [
            Vector((0.0, 0.0, -0.0012)),
            Vector((lx * 0.5, ly * 0.5, h_m * 0.5)),
            Vector((lx, ly, h_m)),
        ]
        _add_tube(bm, st_pts, [0.00014, 0.00011, 0.00007], sides=4, mat_idx=0, cap_top=True)
        for k in range(n_l):
            tf = 0.16 + 0.80 * (k / max(1, n_l - 1))
            ang = k * golden_angle + rng.uniform(-0.22, 0.22)
            p_st = st_pts[0].lerp(st_pts[2], tf)
            llen = rng.uniform(l_rng[0], l_rng[1]) * (0.75 + 0.35 * math.sin(math.pi * tf))
            elev_r = math.radians(rng.uniform(10.0, 48.0))
            rad_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
            ldir = (rad_xy * math.cos(elev_r) + Vector((0.0, 0.0, math.sin(elev_r)))).normalized()
            is_dead = k < 2
            _add_botanical_moss_leaf(
                bm=bm, grad_layer=gl, base_pos=p_st + rad_xy * 0.00008,
                fwd_dir=ldir, up_hint=Vector((0.0, 0.0, 1.0)),
                length_m=llen, max_width_m=llen * asp,
                arch_amount=0.22, fold_depth=0.22,
                wave_amp=0.06, wave_freq=2.2, wave_phase=rng.uniform(0.0, 6.28),
                twist_rad=0.0, shrivel=0.6 if is_dead else 0.0,
                mat_idx=2 if is_dead else 1, leaf_rand=rng.random(),
                nu=5, nv=3,
            )
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
        m = bpy.data.meshes.new(f"{idx:02d}_LowCarpet_{kind}_Mesh")
        bm.to_mesh(m)
        bm.free()
        m.materials.append(mats["stem"])
        m.materials.append(mats["low_leaf"])
        m.materials.append(mats["dead_leaf"])
        proto_col.objects.link(bpy.data.objects.new(f"{idx:02d}_LowCarpet_{kind}", m))
        tris += sum(max(1, len(p.vertices) - 2) for p in m.polygons)

    # 02: Tangled brown dead moss stems & shrivelled fallen shoots (prostrate 2-4.5 mm high)
    rng_d = random.Random(5199)
    bm = bmesh.new()
    gl = bm.loops.layers.color.new("leaf_grad")
    for s_i in range(4):
        ang = s_i * 1.55 + rng_d.uniform(-0.35, 0.35)
        slen = rng_d.uniform(0.0055, 0.0095)
        dx, dy = math.cos(ang), math.sin(ang)
        ox, oy = rng_d.uniform(-0.0018, 0.0018), rng_d.uniform(-0.0018, 0.0018)
        pts = [
            Vector((ox, oy, 0.0002)),
            Vector((ox + dx * slen * 0.45, oy + dy * slen * 0.45, rng_d.uniform(0.0012, 0.0028))),
            Vector((ox + dx * slen, oy + dy * slen, rng_d.uniform(0.0004, 0.0020))),
        ]
        _add_tube(bm, pts, [0.00016, 0.00013, 0.00008], sides=4, mat_idx=0, cap_top=True)
        for k in range(3):
            p_b = pts[0].lerp(pts[2], 0.25 + 0.25 * k)
            la = ang + rng_d.choice((-1.0, 1.0)) * rng_d.uniform(0.5, 1.2)
            ldir = Vector((math.cos(la) * 0.9, math.sin(la) * 0.9, rng_d.uniform(0.0, 0.35))).normalized()
            _add_botanical_moss_leaf(
                bm=bm, grad_layer=gl, base_pos=p_b, fwd_dir=ldir, up_hint=Vector((0.0, 0.0, 1.0)),
                length_m=rng_d.uniform(0.0014, 0.0024), max_width_m=0.00065,
                arch_amount=0.30, fold_depth=0.30, wave_amp=0.10, wave_freq=2.5,
                wave_phase=rng_d.uniform(0.0, 6.28), twist_rad=0.15, shrivel=0.85,
                mat_idx=1, leaf_rand=rng_d.random(), nu=4, nv=2,
            )
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    m2 = bpy.data.meshes.new("02_LowCarpet_DeadStems_Mesh")
    bm.to_mesh(m2)
    bm.free()
    m2.materials.append(mats["stem"])
    m2.materials.append(mats["dead_leaf"])
    proto_col.objects.link(bpy.data.objects.new("02_LowCarpet_DeadStems", m2))
    tris += sum(max(1, len(p.vertices) - 2) for p in m2.polygons)

    # 03: Dark humus bark crumbs + broken needle bits cluster (1.5-3.2 mm high)
    rng_c = random.Random(5233)
    bm = bmesh.new()
    for _ in range(4):
        ox, oy = rng_c.uniform(-0.0028, 0.0028), rng_c.uniform(-0.0028, 0.0028)
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rng_c.uniform(0.00055, 0.00115))
        for v in ret["verts"]:
            v.co = Vector((
                ox + v.co.x * rng_c.uniform(0.8, 1.4),
                oy + v.co.y * rng_c.uniform(0.8, 1.4),
                max(0.0, 0.0005 + v.co.z * 0.65),
            ))
    for _ in range(2):
        ang = rng_c.uniform(0.0, 6.283)
        ox, oy = rng_c.uniform(-0.002, 0.002), rng_c.uniform(-0.002, 0.002)
        L = rng_c.uniform(0.0045, 0.0085)
        _add_tube(
            bm,
            [Vector((ox, oy, 0.0005)), Vector((ox + math.cos(ang) * L, oy + math.sin(ang) * L, 0.0012))],
            [0.00028, 0.00018], sides=4, mat_idx=0, cap_top=True,
        )
    for f in bm.faces:
        f.smooth = True
    m3 = bpy.data.meshes.new("03_LowCarpet_HumusDebris_Mesh")
    bm.to_mesh(m3)
    bm.free()
    m3.materials.append(mats["detail"])
    proto_col.objects.link(bpy.data.objects.new("03_LowCarpet_HumusDebris", m3))
    tris += sum(max(1, len(p.vertices) - 2) for p in m3.polygons)

    return proto_col, tris


# =============================================================================
# Exact Hero Leaf (micro_cells.LeafCellMap) + Supporting Shoot + Exact Hero Drop
# =============================================================================

def _build_hero_leaf_and_shoot(
    leaf: mc.LeafCellMap,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    log_z_at_origin: float,
) -> Tuple[bpy.types.Object, List[bpy.types.Object], int]:
    """Build the exact Beat 5 hero Plagiomnium leaf (2,543 real cells + raised walls +
    midrib + exact DEW_DROP_UV drop) attached to a real supporting shoot whose stem
    meets the leaf base. Parented to `HeroShoot_Pivot` at the shoot's rooted base so
    at rotation (0,0,0) every vertex sits at exact (Rx(48 deg) @ leaf_to_hero_3d) * 1e-6.
    """
    # Exact leaf base in world metres where the supporting shoot stem attaches
    u_base = -mc.LEAF_HALF_LEN_UM + 24.0
    v_base = mc.midrib_center_v(u_base)
    p_leaf_base = leaf_uvz_to_world_m(leaf, u_base, v_base, -8.0)

    # Root the hero shoot slightly behind (+Y) and below on Hero_MossBlanket so the
    # stem & lower leaves sit cleanly beyond the hero leaf (never obstructing camera!)
    pivot_world = Vector((p_leaf_base.x + 0.0014, p_leaf_base.y + 0.0028, log_z_at_origin - 0.0015))

    pivot = bpy.data.objects.new("HeroShoot_Pivot", None)
    pivot.empty_display_type = "PLAIN_AXES"
    pivot.empty_display_size = 0.002
    pivot.location = pivot_world.copy()
    pivot.rotation_euler = (0.0, 0.0, 0.0)
    col.objects.link(pivot)

    def to_local(p_world: Vector) -> Vector:
        return p_world - pivot_world

    # -------------------------------------------------------------------------
    # 1. Hero Leaf Real Cells (1 polygon per cell interior + raised thin walls!)
    # -------------------------------------------------------------------------
    bm_cells = bmesh.new()
    cd_layer = bm_cells.loops.layers.color.new("cell_data")
    bm_walls = bmesh.new()

    half_h_um = 0.5 * mc.LEAF_CELL_THICKNESS_UM  # 12.5 um
    wall_top_um = half_h_um + 1.2                # 13.7 um (matches micro_leaf!)
    wall_bot_um = -wall_top_um

    # Pre-count shared outer Voronoi edges so internal edges never duplicate coplanar vertical faces
    edge_counts: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
    for cell in leaf.cells:
        outer = cell.outer_poly
        ko = len(outer)
        for i in range(ko):
            a = (int(round(outer[i][0] * 10.0)), int(round(outer[i][1] * 10.0)))
            b = (int(round(outer[(i + 1) % ko][0] * 10.0)), int(round(outer[(i + 1) % ko][1] * 10.0)))
            key = (a, b) if a <= b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    for cell in leaf.cells:
        outer = cell.outer_poly
        inner = cell.inner_poly
        if len(outer) < 3 or len(inner) < 3:
            continue

        # Deterministic per-cell tint seed (independent of frame!)
        c_rand = ((cell.cell_id * 2654435761) & 0xFFFF) / 65535.0
        reg_val = 1.0 if cell.region == "midrib" else (0.45 if cell.region == "border" else 0.0)
        extra_z = 2.0 if cell.region == "midrib" else (0.6 if cell.region == "border" else 0.0)

        # A. Cell Interior: one clean polygon per cell along exact inner_poly
        in_verts = [
            bm_cells.verts.new(to_local(leaf_uvz_to_world_m(leaf, iu, iv, 0.0)))
            for (iu, iv) in inner
        ]
        try:
            f_in = bm_cells.faces.new(in_verts)
            f_in.smooth = True
            for lp in f_in.loops:
                lp[cd_layer] = (c_rand, reg_val, 0.0, 1.0)
        except ValueError:
            pass

        # B. Raised Thin Cell Walls around cell.outer_poly (sloped upper & lower ridges ->
        #    ZERO coplanar shared faces, exact outer leaf boundary silhouette!)
        k_o = len(outer)
        cu, cv = cell.center_uv
        wt_z = wall_top_um + extra_z
        wb_z = wall_bot_um - extra_z
        vo_t = []
        vi_t = []
        vo_b = []
        vi_b = []
        for (ou, ov) in outer:
            du, dv = cu - ou, cv - ov
            dlen = math.hypot(du, dv)
            frac = min(0.28, 1.5 / max(1.0, dlen))
            iu_w = ou + du * frac
            iv_w = ov + dv * frac
            vo_t.append(bm_walls.verts.new(to_local(leaf_uvz_to_world_m(leaf, ou, ov, wt_z))))
            vi_t.append(bm_walls.verts.new(to_local(leaf_uvz_to_world_m(leaf, iu_w, iv_w, 1.2))))
            vo_b.append(bm_walls.verts.new(to_local(leaf_uvz_to_world_m(leaf, ou, ov, wb_z))))
            vi_b.append(bm_walls.verts.new(to_local(leaf_uvz_to_world_m(leaf, iu_w, iv_w, -1.2))))

        for i in range(k_o):
            inext = (i + 1) % k_o
            a = (int(round(outer[i][0] * 10.0)), int(round(outer[i][1] * 10.0)))
            b = (int(round(outer[inext][0] * 10.0)), int(round(outer[inext][1] * 10.0)))
            key = (a, b) if a <= b else (b, a)
            quads = [
                (vo_t[i], vo_t[inext], vi_t[inext], vi_t[i]),
                (vi_b[i], vi_b[inext], vo_b[inext], vo_b[i]),
            ]
            # Only close vertical outer rim on true leaf-margin boundary edges (no internal coplanar seams!)
            if edge_counts.get(key, 0) == 1:
                quads.append((vo_b[i], vo_b[inext], vo_t[inext], vo_t[i]))
            for quad in quads:
                try:
                    bm_walls.faces.new(quad).smooth = True
                except ValueError:
                    pass

    mesh_cells = bpy.data.meshes.new("HeroLeaf_Cells_Mesh")
    bm_cells.to_mesh(mesh_cells)
    bm_cells.free()
    mesh_cells.materials.append(mats["hero_cell"])
    obj_cells = bpy.data.objects.new("HeroLeaf_Cells", mesh_cells)
    obj_cells.parent = pivot
    col.objects.link(obj_cells)

    mesh_walls = bpy.data.meshes.new("HeroLeaf_CellWalls_Mesh")
    bm_walls.to_mesh(mesh_walls)
    bm_walls.free()
    mesh_walls.materials.append(mats["hero_wall"])
    obj_walls = bpy.data.objects.new("HeroLeaf_CellWalls", mesh_walls)
    obj_walls.parent = pivot
    col.objects.link(obj_walls)

    # -------------------------------------------------------------------------
    # 2. Hero Leaf Ventral Midrib (Costa)
    # -------------------------------------------------------------------------
    bm_mr = bmesh.new()
    n_u = 48
    n_ring = 10
    mr_rings = []
    for i in range(n_u):
        t = i / (n_u - 1)
        u = -mc.LEAF_HALF_LEN_UM + 28.0 + (mc.LEAF_LENGTH_UM - 68.0) * t
        mc_v = mc.midrib_center_v(u)
        hw = max(6.0, mc.midrib_half_width(u) * 0.92)
        depth = max(3.5, (24.0 * ((1.0 - 0.80 * t) ** 0.9)) * (1.0 - max(0.0, (t - 0.90) / 0.10)))
        ring = []
        for s in range(n_ring):
            a = 2.0 * math.pi * s / n_ring
            v_off = hw * math.cos(a)
            z_off = -13.5 - depth * 0.5 + depth * 0.52 * math.sin(a)
            ring.append(bm_mr.verts.new(to_local(leaf_uvz_to_world_m(leaf, u, mc_v + v_off, z_off))))
        mr_rings.append(ring)
    for i in range(n_u - 1):
        r0, r1 = mr_rings[i], mr_rings[i + 1]
        for s in range(n_ring):
            sn = (s + 1) % n_ring
            bm_mr.faces.new((r0[s], r0[sn], r1[sn], r1[s])).smooth = True
    bm_mr.faces.new(list(reversed(mr_rings[0]))).smooth = True
    bm_mr.faces.new(mr_rings[-1]).smooth = True
    bmesh.ops.recalc_face_normals(bm_mr, faces=bm_mr.faces)

    mesh_mr = bpy.data.meshes.new("HeroLeaf_Midrib_Mesh")
    bm_mr.to_mesh(mesh_mr)
    bm_mr.free()
    mesh_mr.materials.append(mats["hero_midrib"])
    obj_mr = bpy.data.objects.new("HeroLeaf_Midrib", mesh_mr)
    obj_mr.parent = pivot
    col.objects.link(obj_mr)

    # -------------------------------------------------------------------------
    # 3. Exact Hero Leaf Dew Drop (mc.DEW_DROP_UV & mc.DEW_DROP_RADIUS_UM = 200 um)
    # -------------------------------------------------------------------------
    u0, v0 = mc.DEW_DROP_UV
    rad_um = mc.DEW_DROP_RADIUS_UM
    z_base_um = 0.5 * mc.LEAF_CELL_THICKNESS_UM + 1.4  # 13.9 um (identical to micro_leaf.py!)
    p_dc = leaf_uvz_to_world_m(leaf, u0, v0, z_base_um)
    tu0, tv0, n0 = leaf.leaf_frame_in_hero_3d(u0, v0)
    v_tu = leaf_vec_to_world_dir(leaf, tu0)
    v_tv = leaf_vec_to_world_dir(leaf, tv0)
    v_n = leaf_vec_to_world_dir(leaf, n0)

    bm_hd = bmesh.new()
    n_phi = 48
    n_theta = 24
    meridian: List[Tuple[float, float]] = []
    for k in range(1, 5):
        meridian.append((0.93 * (k / 4.0), 0.0))
    z_c_um = 0.276 * rad_um
    for k in range(n_theta):
        u_t = k / (n_theta - 1)
        ang = math.radians(-16.0 + u_t * 104.5)
        r_f = math.cos(ang)
        z_a = max(0.0, z_c_um + rad_um * math.sin(ang) * (0.88 if ang > 0.0 else 1.0))
        meridian.append((r_f, z_a))

    v_bot = bm_hd.verts.new(to_local(p_dc))
    hd_rings = []
    for r_f, z_a_um in meridian:
        ring = []
        r_cur = rad_um * r_f
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            asym = 1.0 + 0.010 * math.sin(2.0 * phi + 0.6)
            du_um = r_cur * asym * math.cos(phi)
            dv_um = r_cur * asym * math.sin(phi)
            z_leaf_delta = mc.leaf_surface_z(u0 + du_um, v0 + dv_um) - mc.leaf_surface_z(u0, v0)
            conform = max(0.0, 1.0 - z_a_um / (0.65 * rad_um)) ** 1.5
            p_w = p_dc + (v_tu * du_um + v_tv * dv_um + v_n * (z_a_um + z_leaf_delta * conform)) * 1.0e-6
            ring.append(bm_hd.verts.new(to_local(p_w)))
        hd_rings.append(ring)

    v_top = bm_hd.verts.new(to_local(p_dc + v_n * ((z_c_um + 0.88 * rad_um) * 1.0e-6)))
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm_hd.faces.new((v_bot, hd_rings[0][jn], hd_rings[0][j])).smooth = True
    for i in range(len(hd_rings) - 1):
        r0, r1 = hd_rings[i], hd_rings[i + 1]
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            bm_hd.faces.new((r0[j], r0[jn], r1[jn], r1[j])).smooth = True
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm_hd.faces.new((hd_rings[-1][j], hd_rings[-1][jn], v_top)).smooth = True
    bmesh.ops.recalc_face_normals(bm_hd, faces=bm_hd.faces)

    mesh_hd = bpy.data.meshes.new("HeroLeaf_DewDrop_Mesh")
    bm_hd.to_mesh(mesh_hd)
    bm_hd.free()
    mesh_hd.materials.append(mats["dew"])
    obj_hd = bpy.data.objects.new("HeroLeaf_DewDrop", mesh_hd)
    obj_hd.parent = pivot
    col.objects.link(obj_hd)

    # -------------------------------------------------------------------------
    # 4. Supporting Hero Shoot (stem meets exact leaf_base; lower Plagiomnium leaves
    #    spiral cleanly below z = -3.2 mm so the top around the hero leaf stays wide open!)
    # -------------------------------------------------------------------------
    rng_hs = random.Random(4299)
    bm_hs = bmesh.new()
    hs_grad = bm_hs.loops.layers.color.new("leaf_grad")

    p_att_loc = to_local(p_leaf_base)
    n_hs = 12
    hs_pts: List[Vector] = []
    hs_rads: List[float] = []
    for i in range(n_hs):
        t = i / (n_hs - 1)
        # Smooth organic stem arch rising from (0,0,-0.001) up into exact leaf_base!
        p_lin = Vector((0.0, 0.0, -0.001)).lerp(p_att_loc, t)
        bow = Vector((0.0005, 0.0012, 0.0)) * math.sin(math.pi * t)
        hs_pts.append(p_lin + bow)
        hs_rads.append(0.00021 * (1.0 - 0.45 * t))
    _add_tube(bm_hs, hs_pts, hs_rads, sides=7, mat_idx=0, cap_top=True)

    # 10 lower Plagiomnium leaves confined strictly to the lower 60% of the hero shoot stem
    # (>5.8 mm below hero leaf, angled low and away from -Y camera approach -> ZERO piercing/blocking!)
    golden_angle = 2.39996323
    for k in range(10):
        tf = 0.08 + 0.52 * (k / 9.0)
        f_idx = tf * (n_hs - 1)
        i0 = min(n_hs - 2, int(f_idx))
        a = f_idx - i0
        p_st = hs_pts[i0].lerp(hs_pts[i0 + 1], a)
        r_st = hs_rads[i0] * (1.0 - a) + hs_rads[i0 + 1] * a
        ang = 0.4 + k * golden_angle
        # Keep every leaf pointing into the rear +Y hemisphere so nothing ever crosses in front of hero leaf!
        if math.sin(ang) < 0.08:
            ang = math.pi - ang
        is_dead = k < 2
        llen = rng_hs.uniform(0.0028, 0.0038) * (0.68 if is_dead else 1.0)
        lwid = llen * 0.45
        elev_r = math.radians(rng_hs.uniform(-16.0, 2.0) if is_dead else rng_hs.uniform(-4.0, 14.0))
        rad_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
        ldir = (rad_xy * math.cos(elev_r) + Vector((0.0, 0.0, math.sin(elev_r)))).normalized()
        _add_botanical_moss_leaf(
            bm=bm_hs,
            grad_layer=hs_grad,
            base_pos=p_st + rad_xy * (r_st * 0.72),
            fwd_dir=ldir,
            up_hint=Vector((0.0, 0.0, 1.0)),
            length_m=llen,
            max_width_m=lwid,
            arch_amount=0.26 if is_dead else 0.20,
            fold_depth=0.22,
            wave_amp=0.12,
            wave_freq=2.8,
            wave_phase=rng_hs.uniform(0.0, 6.283),
            twist_rad=math.radians(rng_hs.uniform(-10.0, 10.0)),
            shrivel=0.75 if is_dead else 0.0,
            mat_idx=2 if is_dead else 1,
            leaf_rand=rng_hs.random(),
            nu=14,
            nv=6,
        )

    loose_v = [v for v in bm_hs.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm_hs, geom=loose_v, context="VERTS")
    for f in bm_hs.faces:
        if f.material_index == 0:
            for lp in f.loops:
                lp[hs_grad] = (0.0, 0.0, 0.5, 1.0)

    mesh_hs = bpy.data.meshes.new("HeroShoot_Mesh")
    bm_hs.to_mesh(mesh_hs)
    bm_hs.free()
    mesh_hs.materials.append(mats["stem"])
    mesh_hs.materials.append(mats["leaf"])
    mesh_hs.materials.append(mats["dead_leaf"])
    obj_hs = bpy.data.objects.new("HeroShoot", mesh_hs)
    obj_hs.parent = pivot
    col.objects.link(obj_hs)

    hero_objs = [obj_cells, obj_walls, obj_mr, obj_hd, obj_hs]
    tri_total = sum(
        sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
        for o in hero_objs
    )
    return pivot, hero_objs, tri_total


# =============================================================================
# Reusable Sessile & Hanging Dew Drop Meshes (Flattened Contact, IOR 1.333)
# =============================================================================

def _build_sessile_dew_mesh(name: str, mat: bpy.types.Material, n_phi: int = 28, n_theta: int = 16) -> bpy.types.Mesh:
    """Unit-radius (diameter 2.0 m -> scaled to 0.3-1.4 mm) sessile water drop flattened at Z=0."""
    bm = bmesh.new()
    meridian: List[Tuple[float, float]] = [(0.92 * (k / 3.0), 0.0) for k in range(1, 4)]
    z_c = 0.28
    for k in range(n_theta):
        u_t = k / (n_theta - 1)
        ang = math.radians(-16.0 + u_t * 104.5)
        r_f = math.cos(ang)
        z_a = max(0.0, z_c + math.sin(ang) * (0.86 if ang > 0.0 else 1.0))
        meridian.append((r_f, z_a))

    v_bot = bm.verts.new(Vector((0.0, 0.0, 0.0)))
    rings = []
    for r_f, z_a in meridian:
        ring = []
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            ring.append(bm.verts.new(Vector((r_f * math.cos(phi), r_f * math.sin(phi), z_a))))
        rings.append(ring)
    v_top = bm.verts.new(Vector((0.0, 0.0, z_c + 0.86)))

    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm.faces.new((v_bot, rings[0][jn], rings[0][j])).smooth = True
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j])).smooth = True
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm.faces.new((rings[-1][j], rings[-1][jn], v_top)).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    return mesh


def _build_hanging_dew_mesh(name: str, mat: bpy.types.Material, n_phi: int = 36, n_theta: int = 22) -> bpy.types.Mesh:
    """Unit-radius gravity-elongated hanging pendant dew drop attached cleanly at Z=0 hanging down (-Z).

    Shows the real sunlit forest refracted upside down inside the crystal-clear water lens!
    """
    bm = bmesh.new()
    # Attachment meniscus at Z=0 tapering slightly then swelling into a plump spherical belly down to Z=-2.05
    meridian: List[Tuple[float, float]] = [
        (0.32, 0.00),
        (0.38, -0.04),
    ]
    for k in range(n_theta):
        u_t = k / (n_theta - 1)
        ang = math.radians(74.0 - u_t * 162.5)  # +74 deg (top neck) down to -88.5 deg (bottom belly)
        # Gently elongate upper neck toward leaf tip; keep lower belly plump & spherical for clean refraction!
        r_f = math.cos(ang) * (0.94 + 0.08 * (1.0 - max(0.0, math.sin(ang))))
        z_a = -1.04 + math.sin(ang) * (1.06 if ang > 0.0 else 0.96)
        meridian.append((max(0.02, r_f), min(-0.02, z_a)))

    v_top = bm.verts.new(Vector((0.0, 0.0, 0.0)))
    rings = []
    for r_f, z_a in meridian:
        ring = []
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            ring.append(bm.verts.new(Vector((r_f * math.cos(phi), r_f * math.sin(phi), z_a))))
        rings.append(ring)
    v_bot = bm.verts.new(Vector((0.0, 0.0, -2.02)))

    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm.faces.new((v_top, rings[0][j], rings[0][jn])).smooth = True
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn])).smooth = True
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm.faces.new((rings[-1][j], v_bot, rings[-1][jn])).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    return mesh


# =============================================================================
# Small Honest Detail (Needles, Soil Crumbs, Bark Flecks, 2 Skyline Stalks)
# =============================================================================

def _build_detail_prototypes(mats: Dict[str, bpy.types.Material]) -> Tuple[bpy.types.Collection, int]:
    """Build 3 small honest detail meshes: 00 fallen conifer needle, 01 soil crumb, 02 bark fleck."""
    proto_col = bpy.data.collections.new("MossIsland_DetailProtos")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    tris = 0

    # 00: Fallen conifer needle (16 mm long, 1.1 mm wide, slight natural bow)
    bm = bmesh.new()
    pts = [
        Vector((-0.008, 0.0, 0.0004)),
        Vector((-0.003, 0.0002, 0.0009)),
        Vector(( 0.003, 0.0001, 0.0008)),
        Vector(( 0.008, -0.0002, 0.0003)),
    ]
    _add_tube(bm, pts, [0.00025, 0.00052, 0.00048, 0.00018], sides=5, mat_idx=0, cap_top=True)
    m0 = bpy.data.meshes.new("00_IslandNeedle_Mesh")
    bm.to_mesh(m0)
    bm.free()
    m0.materials.append(mats["detail"])
    proto_col.objects.link(bpy.data.objects.new("00_IslandNeedle", m0))
    tris += sum(max(1, len(p.vertices) - 2) for p in m0.polygons)

    # 01: Organic dark soil crumb (1.2 mm craggy humus grain)
    rng = random.Random(4911)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.00075)
    for v in bm.verts:
        k = rng.uniform(0.68, 1.28)
        v.co = Vector((v.co.x * k, v.co.y * k * 1.15, v.co.z * k * 0.72 + 0.00045))
    for f in bm.faces:
        f.smooth = True
    m1 = bpy.data.meshes.new("01_IslandSoilCrumb_Mesh")
    bm.to_mesh(m1)
    bm.free()
    m1.materials.append(mats["detail"])
    proto_col.objects.link(bpy.data.objects.new("01_IslandSoilCrumb", m1))
    tris += sum(max(1, len(p.vertices) - 2) for p in m1.polygons)

    # 02: Small curved bark fleck (3.0 mm x 1.6 mm weathered flake)
    bm = bmesh.new()
    rows = []
    for iu in range(4):
        u = iu / 3.0
        x = (u - 0.5) * 0.0032
        w = 0.0009 * (0.65 + 0.45 * math.sin(math.pi * u))
        rt, rb = [], []
        for iv in range(3):
            v = -1.0 + iv
            y = v * w
            z = 0.00045 + 0.00025 * (1.0 - v * v)
            rt.append(bm.verts.new(Vector((x, y, z + 0.00028))))
            rb.append(bm.verts.new(Vector((x, y, z))))
        rows.append((rt, rb))
    for iu in range(3):
        rt0, rb0 = rows[iu]
        rt1, rb1 = rows[iu + 1]
        for iv in range(2):
            bm.faces.new((rt0[iv], rt1[iv], rt1[iv + 1], rt0[iv + 1])).smooth = True
            bm.faces.new((rb0[iv + 1], rb1[iv + 1], rb1[iv], rb0[iv])).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m2 = bpy.data.meshes.new("02_IslandBarkFleck_Mesh")
    bm.to_mesh(m2)
    bm.free()
    m2.materials.append(mats["detail"])
    proto_col.objects.link(bpy.data.objects.new("02_IslandBarkFleck", m2))
    tris += sum(max(1, len(p.vertices) - 2) for p in m2.polygons)

    return proto_col, tris


def _build_skyline_sporophyte_stalk(
    name: str,
    seed: int,
    height_m: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    base_pos: Vector,
    yaw_rad: float,
) -> Tuple[bpy.types.Object, int]:
    """Build one tall thin red sporophyte stalk with an asymmetric nodding capsule
    off to one side as a 'dead tree' on the 25 cm moss skyline.
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    # Graceful swan-neck seta rising height_m (38-46 mm) and nodding over at apex
    n_seg = 18
    pts: List[Vector] = []
    rads: List[float] = []
    arch_r = height_m * 0.16
    for i in range(n_seg):
        t = i / (n_seg - 1)
        if t < 0.78:
            u = t / 0.78
            z = -0.002 + (height_m + 0.002) * u
            x = arch_r * (u ** 1.8) + 0.0012 * math.sin(u * math.pi * 1.5)
            y = 0.0010 * math.sin(u * math.pi)
            r = 0.00024 * (1.0 - 0.30 * u)
        else:
            # Nodding hook into asymmetric spore capsule + pointed operculum beak!
            u = (t - 0.78) / 0.22
            ang = u * math.pi * 0.92
            x = arch_r + 0.0028 * math.sin(ang) + 0.0022 * u
            y = 0.0004 * math.sin(u * math.pi)
            z = height_m + 0.0014 * math.sin(ang) - 0.0036 * (u ** 1.35)
            # Swell smoothly into plump oval moss capsule (diameter ~1.8 mm) then taper to pointed beak
            cap_profile = math.sin(math.pi * max(0.0, min(1.0, (u - 0.12) / 0.85)))
            r = 0.00018 + 0.00088 * (cap_profile ** 0.75)
        pts.append(Vector((x, y, z)))
        rads.append(max(0.00009, r))

    _add_tube(bm, pts, rads, sides=8, mat_idx=0, cap_top=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = base_pos.copy()
    obj.rotation_euler = (0.0, 0.0, yaw_rad)
    col.objects.link(obj)
    tris = sum(max(1, len(p.vertices) - 2) for p in mesh.polygons)
    return obj, tris


# =============================================================================
# Geometry Nodes Instancer Helper (Zero-Rebuild Sway Compatible)
# =============================================================================

def _create_gn_instancer(
    name: str,
    points: Sequence[Tuple[float, float, float]],
    rots: Sequence[Tuple[float, float, float]],
    scales: Sequence[Tuple[float, float, float]],
    variants: Sequence[int],
    proto_col: bpy.types.Collection,
    target_col: bpy.types.Collection,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Pts")
    mesh.from_pydata(points, [], [])
    mesh.update()

    att_rot = mesh.attributes.new(name="inst_rot", type="FLOAT_VECTOR", domain="POINT")
    att_rot.data.foreach_set("vector", [c for r in rots for c in r])

    att_sc = mesh.attributes.new(name="inst_scale", type="FLOAT_VECTOR", domain="POINT")
    att_sc.data.foreach_set("vector", [c for s in scales for c in s])

    att_var = mesh.attributes.new(name="inst_variant", type="INT", domain="POINT")
    att_var.data.foreach_set("value", list(variants))

    obj = bpy.data.objects.new(name, mesh)
    target_col.objects.link(obj)

    mod = obj.modifiers.new(name="Instancer", type="NODES")
    ng = bpy.data.node_groups.new(name=f"{name}_GN", type="GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")
    n_ci = ng.nodes.new("GeometryNodeCollectionInfo")
    n_ci.inputs["Collection"].default_value = proto_col
    n_ci.inputs["Separate Children"].default_value = True
    n_ci.inputs["Reset Children"].default_value = True

    n_iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    n_iop.inputs["Pick Instance"].default_value = True

    n_rot = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_rot.data_type = "FLOAT_VECTOR"
    n_rot.inputs["Name"].default_value = "inst_rot"

    n_sc = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_sc.data_type = "FLOAT_VECTOR"
    n_sc.inputs["Name"].default_value = "inst_scale"

    n_var = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_var.data_type = "INT"
    n_var.inputs["Name"].default_value = "inst_variant"

    ng.links.new(n_in.outputs["Geometry"], n_iop.inputs["Points"])
    ng.links.new(n_ci.outputs["Instances"], n_iop.inputs["Instance"])
    ng.links.new(n_var.outputs["Attribute"], n_iop.inputs["Instance Index"])
    ng.links.new(n_rot.outputs["Attribute"], n_iop.inputs["Rotation"])
    ng.links.new(n_sc.outputs["Attribute"], n_iop.inputs["Scale"])
    ng.links.new(n_iop.outputs["Instances"], n_out.inputs["Geometry"])

    mod.node_group = ng
    return obj


# =============================================================================
# Surface Sampler on Hero_MossBlanket & Strict 25% Camera Corridor Gate
# =============================================================================

def _extract_island_surface_samples(
    obj_moss: bpy.types.Object,
    max_radius_m: float,
) -> Tuple[List[Tuple[Vector, Vector, float]], float]:
    """Collect triangles/quads on Hero_MossBlanket within `max_radius_m` of (0,0) and
    exact moss cushion Z right under (0, 0).
    """
    mesh_m = obj_moss.data
    mat_w = Matrix.Translation(obj_moss.location) @ obj_moss.rotation_euler.to_matrix().to_4x4()
    verts = mesh_m.vertices
    samples: List[Tuple[Vector, Vector, float]] = []  # (center, normal, area)
    best_d2 = 1e9
    origin_z = -0.016

    for poly in mesh_m.polygons:
        v_ids = poly.vertices
        if len(v_ids) < 3:
            continue
        pts = [mat_w @ verts[vi].co for vi in v_ids]
        center = sum(pts, Vector()) / len(pts)
        r_xy = math.hypot(center.x, center.y)
        if r_xy < best_d2:
            best_d2 = r_xy
            origin_z = center.z
        if r_xy > max_radius_m + 0.025:
            continue
        normal = (pts[1] - pts[0]).cross(pts[2] - pts[0])
        area = normal.length * (1.0 if len(pts) >= 4 else 0.5)
        if area < 1e-8:
            continue
        normal.normalize()
        if normal.z < 0.0:
            normal = -normal
        if normal.z < 0.25:
            continue
        samples.append((center, normal, area))

    return samples, origin_z


def _surface_z_at_xy(
    x: float, y: float,
    samples: Sequence[Tuple[Vector, Vector, float]],
    default_z: float,
) -> Tuple[float, Vector]:
    """Smooth inverse-distance weighted elevation & normal on Hero_MossBlanket (25 cm island)."""
    if not samples:
        return default_z, Vector((0.0, 0.0, 1.0))
    # Track 4 nearest polygon centers for smooth curvature across the 25 cm log blanket
    nearest: List[Tuple[float, float, Vector]] = []
    for c, n, _ in samples:
        d2 = (c.x - x) ** 2 + (c.y - y) ** 2
        if len(nearest) < 4:
            nearest.append((d2, c.z, n))
            if len(nearest) == 4:
                nearest.sort(key=lambda t: t[0])
        elif d2 < nearest[-1][0]:
            nearest[-1] = (d2, c.z, n)
            nearest.sort(key=lambda t: t[0])
    if nearest[0][0] < 1e-10:
        return nearest[0][1], nearest[0][2]
    w_sum = 0.0
    z_acc = 0.0
    n_acc = Vector((0.0, 0.0, 0.0))
    for d2, cz, cn in nearest:
        w = 1.0 / (d2 + 1.0e-5)
        w_sum += w
        z_acc += w * cz
        n_acc += cn * w
    return z_acc / w_sum, (n_acc.normalized() if n_acc.length > 1e-6 else Vector((0.0, 0.0, 1.0)))


def _sample_beat4_corridor() -> List[Tuple[Vector, Vector, float]]:
    """Sample camera (pos, forward, distance_m) on EVERY frame across Beat 4 (25 cm -> 2.5 mm)."""
    f_lo = max(1, int(math.floor(cam_path.frame_for_distance(0.25))))
    f_hi = min(cam_path.TOTAL_FRAMES, int(math.ceil(cam_path.frame_for_distance(0.0025))) + 4)
    out = []
    for f in range(f_lo, f_hi + 1):
        st = cam_path.camera_state(float(f))
        out.append((Vector(st.position), Vector(st.forward), st.distance_m))
    return out


def _check_transformed_shoot_envelope(
    base_p: Vector,
    rx: float,
    ry: float,
    rz: float,
    sc_xy: float,
    sc_z: float,
    env_pts: Sequence[Vector],
    corridor: Sequence[Tuple[Vector, Vector, float]],
    sun_dir: Vector,
    is_near_dew_host: bool = False,
) -> bool:
    """Exact post-rotation 16-point envelope check guaranteeing:
      1. ZERO encroachment into the hero leaf sanctuary (prevents any piercing/blocking leaf!)
      2. Unobstructed 6.5 cm sun-ray tunnel from (0,0,0) toward MorningSun
      3. Strict >= 33% clearance from camera on EVERY frame 445..680 (safely > 25% even under sway!)
      4. Wide unobstructed Hero View Cone from 4.8 cm down to 2.5 mm (hero leaf stands clear!)
    """
    rot_m = Euler((rx, ry, rz), "XYZ").to_matrix()
    wpts: List[Vector] = []
    for ep in env_pts:
        lp = Vector((ep.x * sc_xy, ep.y * sc_xy, ep.z * sc_z))
        wp = base_p + (rot_m @ lp)
        wpts.append(wp)
    # Include stem/mid-crown midpoints so no long stem or curved leaf bridges across the sanctuary
    n_orig = len(wpts)
    for i in range(0, n_orig, 2):
        wpts.append((base_p + wpts[i]) * 0.5)

    # 1. Hero leaf sanctuary box (hero leaf bbox: X[-1.48,1.07], Y[-1.06,0.87], Z[-1.65,0.84] mm)
    #    Tightened strictly to what the hero leaf & camera really need so no wide bare floor gap opens!
    if is_near_dew_host:
        sx0, sx1 = -0.0038, 0.0034
        sy0, sy1 = -0.0036, 0.0032
        sz0, sz1 = -0.0040, 0.0036
        sun_r = 0.0026
    else:
        sx0, sx1 = -0.0046, 0.0044
        sy0, sy1 = -0.0044, 0.0038
        sz0, sz1 = -0.0046, 0.0044
        sun_r = 0.0082

    # Bounding sphere for fast per-frame early-out
    cx = sum(p.x for p in wpts) / len(wpts)
    cy = sum(p.y for p in wpts) / len(wpts)
    cz = sum(p.z for p in wpts) / len(wpts)
    sh_center = Vector((cx, cy, cz))
    sh_rad = max((p - sh_center).length for p in wpts) + 0.0012

    for wp in wpts:
        if (sx0 <= wp.x <= sx1) and (sy0 <= wp.y <= sy1) and (sz0 <= wp.z <= sz1):
            return False
        # 2. 6.5 cm sun ray clearance from hero cell (0,0,0) toward MorningSun
        s = wp.dot(sun_dir)
        if 0.0020 <= s <= 0.0650:
            if (wp - sun_dir * s).length < sun_r:
                return False

    # 3 & 4. Camera corridor (strict >= 33% clearance + focused hero view cone <= 4.5 cm)
    for cam_p, fwd, d_m in corridor:
        req_clr = 0.33 * d_m + 0.0012
        c_dist_lb = (sh_center - cam_p).length - sh_rad
        need_cone = (not is_near_dew_host) and (d_m <= 0.045) and (c_dist_lb < d_m + 0.004)
        if c_dist_lb >= req_clr and not need_cone:
            continue

        for wp in wpts:
            rel = wp - cam_p
            along = rel.dot(fwd)
            if along <= d_m + 0.0030:
                if rel.length < req_clr:
                    return False
            if need_cone and (0.0005 < along < d_m - 0.0008):
                # Transverse distance to camera->origin sightline
                ray_p = cam_p + fwd * along
                cone_r = max(0.0034, 0.19 * (d_m - along) + 0.0020)
                if (wp - ray_p).length < cone_r:
                    return False

    return True


def _point_clear_of_corridor(
    pt: Vector,
    radius_m: float,
    corridor: Sequence[Tuple[Vector, Vector, float]],
    margin_frac: float = 0.33,
) -> bool:
    for cam_p, fwd, d_m in corridor:
        rel = pt - cam_p
        if rel.dot(fwd) > d_m + 0.0025:
            continue
        if (rel.length - radius_m) < margin_frac * d_m + 0.0008:
            return False
    return True


def _build_moss_island_lights(col_island: bpy.types.Collection) -> Dict[str, object]:
    """Build two strictly local low-power area lights reaching ONLY the moss island:
      - MossIsland_Backlight: small 3.2 cm warm golden disk 5.5 cm behind-right of the hero
        leaf (dot(-hero_normal, dir) = +0.63 vs MorningSun's edge-on 4 deg grazing angle!),
        giving rich backlit glow through the hero leaf and crisp warm rim glints on dew drops.
      - MossIsland_SubFill: soft 14 cm warm-olive canopy bounce fill above the island center
        lifting deep stem shadows smoothly into P05 = 4-7% without washing out sun contrast.
    """
    bl_data = bpy.data.lights.new("MossIsland_Backlight", type="AREA")
    bl_data.shape = "DISK"
    bl_data.size = 0.032
    bl_data.spread = math.radians(105.0)
    bl_data.color = (1.00, 0.87, 0.48)
    bl_data.energy = 0.0
    bl_obj = bpy.data.objects.new("MossIsland_Backlight", bl_data)
    bl_pos = Vector((0.026, 0.048, 0.006))
    bl_obj.location = bl_pos
    bl_obj.rotation_euler = (Vector((0.0, 0.0, 0.0)) - bl_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    bl_obj.visible_camera = False
    bl_obj.visible_transmission = False
    bl_obj.visible_volume_scatter = False
    bl_obj.visible_glossy = True
    bl_obj.visible_diffuse = True
    col_island.objects.link(bl_obj)

    sf_data = bpy.data.lights.new("MossIsland_SubFill", type="AREA")
    sf_data.shape = "DISK"
    sf_data.size = 0.14
    sf_data.spread = math.radians(140.0)
    sf_data.color = (0.86, 0.96, 0.48)
    sf_data.energy = 0.0
    sf_obj = bpy.data.objects.new("MossIsland_SubFill", sf_data)
    sf_pos = Vector((0.020, 0.040, 0.090))
    sf_obj.location = sf_pos
    sf_obj.rotation_euler = (Vector((0.0, 0.010, -0.010)) - sf_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    sf_obj.visible_camera = False
    sf_obj.visible_glossy = False
    sf_obj.visible_transmission = False
    sf_obj.visible_volume_scatter = False
    sf_obj.visible_diffuse = True
    col_island.objects.link(sf_obj)

    return {
        "backlight_light": bl_data,
        "backlight_obj": bl_obj,
        "subfill_light": sf_data,
        "subfill_obj": sf_obj,
    }


def update_moss_island_lights(moss_ctx: dict, backlight_w: float, subfill_w: float) -> None:
    """Smoothly update local moss-island backlight and warm-olive bounce fill per frame."""
    lights = moss_ctx.get("lights")
    if lights is not None:
        lights["backlight_light"].energy = max(0.0, float(backlight_w))
        lights["subfill_light"].energy = max(0.0, float(subfill_w))


# =============================================================================
# Public Builder & Deterministic Zero-Rebuild Sway Updater
# =============================================================================

def build_moss_island(
    obj_moss: bpy.types.Object,
    parent_col: bpy.types.Collection,
) -> dict:
    """Build the complete Beat 4 moss island seamlessly integrated into the forest stage."""
    t0 = time.perf_counter()
    rng = random.Random(4401)

    col_island = bpy.data.collections.new("MossIsland")
    parent_col.children.link(col_island)

    mats = build_moss_island_materials()
    leaf_map = mc.LeafCellMap(seed=mc.DEFAULT_SEED)
    surf_samples, origin_z = _extract_island_surface_samples(obj_moss, ISLAND_OUTER_R_M)
    corridor = _sample_beat4_corridor()
    sun_dir = Vector(SUN_DIR_TUPLE).normalized()

    # 0. Local Moss Island Backlight & Soft Warm-Olive Bounce Fill (strictly zero at 60 cm+)
    island_lights = _build_moss_island_lights(col_island)

    # 1. 10 Real-Geometry Shoot Prototypes (5 slim star-moss + 5 delicate Plagiomnium, 6x14 quads)
    #    PLUS matching lightweight 3x6-quad prototypes of the EXACT SAME 10 shapes + materials
    #    for the rest of the visible log top (ZERO island border or dark square at 60 cm!)
    shoot_proto_col, proto_meta = build_moss_shoot_prototypes(mats)
    unique_tris = sum(int(m["tri_count"]) for m in proto_meta)

    outer_proto_col, outer_meta = build_moss_shoot_prototypes(
        mats,
        col_name="MossIsland_OuterLogProtos",
        mesh_prefix="MossIsland_Outer",
        leaf_nu=6,
        leaf_nv=4,
        stem_sides=4,
        add_sporophyte_variants=True,
    )
    unique_tris += sum(int(m["tri_count"]) for m in outer_meta)

    # 2. Exact Hero Leaf + Supporting Shoot + Exact Hero Dew Drop
    hero_pivot, hero_objs, hero_tris = _build_hero_leaf_and_shoot(leaf_map, mats, col_island, origin_z)
    unique_tris += hero_tris

    # 3. Instanced Shoots across r <= 25 cm (100% density <= 20 cm, smooth blend 20..25 cm ->
    #    zero flat diamond leaves visible at 25 cm edges; ~35% sparser open canopy with sunlit gaps!)
    sh_pts: List[Tuple[float, float, float]] = []
    sh_rots: List[Tuple[float, float, float]] = []
    sh_scs: List[Tuple[float, float, float]] = []
    sh_vars: List[int] = []
    sh_sway: List[Tuple[float, float, float, float, float, float]] = []
    dew_host_candidates: List[Tuple[int, int, Vector, Vector]] = []

    hanging_drop_mesh = _build_hanging_dew_mesh("MossIsland_HangingDew_Mesh", mats["dew"])
    sessile_drop_mesh = _build_sessile_dew_mesh("MossIsland_SessileDew_Mesh", mats["dew"])
    unique_tris += sum(max(1, len(p.vertices) - 2) for p in hanging_drop_mesh.polygons)
    unique_tris += sum(max(1, len(p.vertices) - 2) for p in sessile_drop_mesh.polygons)

    mounted_drops: List[Dict[str, object]] = []
    hero_drop_world_centers: List[Vector] = []

    # 3a. Place the 14 prominent sunlit hero dew drops on real upper moss shoot tips!
    #     For each drop target (tx, ty, tz), orient a Plagiomnium shoot so its stem roots
    #     OUTWARD (away from hero leaf & camera) while its exact leaf tip/socket lands on (tx, ty, tz)!
    plag_indices = [5, 6, 7, 8, 9]
    for h_i, (dname, tx, ty, tz, diam_mm, dkind) in enumerate(HERO_DEW_SPECS):
        target_p = Vector((tx, ty, tz))
        rad_m = 0.5 * diam_mm * 1.0e-3
        is_near = math.hypot(tx, ty) < 0.0085

        # Outward radial direction from origin -> stem sits slightly outside target_p
        out_xy = Vector((tx, ty, 0.0))
        if out_xy.length < 1e-5:
            out_xy = Vector((1.0, 0.0, 0.0))
        out_xy.normalize()
        inward_yaw = math.atan2(-out_xy.y, -out_xy.x)

        placed_hero = False
        # Pick prototype whose upper socket height best matches (tz - ground_z)
        sz_approx, _ = _surface_z_at_xy(tx + out_xy.x * 0.004, ty + out_xy.y * 0.004, surf_samples, origin_z)
        desired_h = max(0.011, tz - (sz_approx - 0.0012))

        best_candidates = []
        for pidx in plag_indices:
            meta = proto_meta[pidx]
            if dkind == "hanging":
                socks = [(ap, Vector((0.0, 0.0, 1.0))) for ap in meta["apex_sockets"]]  # type: ignore[index]
            else:
                socks = list(meta["dew_sockets"])  # type: ignore[arg-type]
            for sp, sn_l in socks:
                if sp.z < 0.008 or math.hypot(sp.x, sp.y) < 0.0012:
                    continue
                sc_z_try = desired_h / sp.z
                if 0.62 <= sc_z_try <= 1.38:
                    best_candidates.append((abs(sc_z_try - 1.0), pidx, sp, sn_l, sc_z_try))
        best_candidates.sort(key=lambda t: t[0])

        for _, pidx, sock_p, sock_n, _ in best_candidates:
            meta = proto_meta[pidx]
            sock_ang = math.atan2(sock_p.y, sock_p.x)
            # Rotate shoot so leaf socket points inward toward target_p (stem stays outward!)
            rz = inward_yaw - sock_ang
            rx = rng.uniform(-0.04, 0.04)
            ry = rng.uniform(-0.04, 0.04)
            sc_xy = rng.uniform(0.92, 1.06)
            rot_m = Euler((rx, ry, rz), "XYZ").to_matrix()

            # Solve exact base position so base_p + rot_m @ (sock_p * scale) == target_p!
            off_xy = rot_m @ Vector((sock_p.x * sc_xy, sock_p.y * sc_xy, 0.0))
            bx = tx - off_xy.x
            by = ty - off_xy.y
            bz, _ = _surface_z_at_xy(bx, by, surf_samples, origin_z)
            base_z = bz - 0.0012
            # Solve sc_z from Z equation cleanly
            r_col2 = rot_m @ Vector((0.0, 0.0, sock_p.z))
            if abs(r_col2.z) < 0.004:
                continue
            sc_z = (tz - base_z - off_xy.z) / r_col2.z
            if not (0.58 <= sc_z <= 1.42):
                continue

            p_loc = Vector((sock_p.x * sc_xy, sock_p.y * sc_xy, sock_p.z * sc_z))
            base_p = target_p - (rot_m @ p_loc)
            # Ensure stem root stays grounded near Hero_MossBlanket (within 3 mm)
            if abs(base_p.z - base_z) > 0.0035:
                continue

            if not _check_transformed_shoot_envelope(
                base_p, rx, ry, rz, sc_xy, sc_z,
                meta["envelope_pts"], corridor, sun_dir, is_near_dew_host=is_near,  # type: ignore[arg-type]
            ):
                continue

            n_loc = Vector((sock_n.x / sc_xy, sock_n.y / sc_xy, sock_n.z / sc_z)).normalized()
            n_world = (rot_m @ n_loc).normalized()
            if dkind == "sessile" and n_world.z < 0.20:
                continue

            drop_center_w = target_p + (Vector((0.0, 0.0, -rad_m)) if dkind == "hanging" else n_world * (0.5 * rad_m))
            if not _point_clear_of_corridor(drop_center_w, rad_m, corridor, margin_frac=0.33):
                continue

            # Commit host shoot + exact hero dew drop!
            s_idx = len(sh_pts)
            sh_pts.append((base_p.x, base_p.y, base_p.z))
            sh_rots.append((rx, ry, rz))
            sh_scs.append((sc_xy, sc_xy, sc_z))
            sh_vars.append(pidx)
            sh_sway.append((
                rx, ry, rz,
                math.radians(rng.uniform(0.45, 0.75)),
                2.0 * math.pi / rng.uniform(3.6, 5.6),
                rng.uniform(0.0, 6.283),
            ))

            if dkind == "hanging":
                dobj = bpy.data.objects.new(f"MossIsland_HeroDew_{dname}", hanging_drop_mesh)
                dobj.location = target_p + Vector((0.0, 0.0, -0.000045))
                dobj.scale = (rad_m, rad_m, rad_m)
                col_island.objects.link(dobj)
                mounted_drops.append({
                    "obj": dobj,
                    "shoot_idx": s_idx,
                    "local_pos": p_loc,
                    "local_normal": Vector((0.0, 0.0, 1.0)),
                    "kind": "hanging",
                })
            else:
                dobj = bpy.data.objects.new(f"MossIsland_HeroDew_{dname}", sessile_drop_mesh)
                dobj.location = target_p + n_world * 0.000045
                dobj.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(n_world).to_euler("XYZ")
                dobj.scale = (rad_m, rad_m, rad_m)
                col_island.objects.link(dobj)
                mounted_drops.append({
                    "obj": dobj,
                    "shoot_idx": s_idx,
                    "local_pos": p_loc,
                    "local_normal": n_loc,
                    "kind": "sessile",
                })
            hero_drop_world_centers.append(drop_center_w)
            placed_hero = True
            break

        if not placed_hero:
            print(f"[moss_island] NOTE: skipped hero dew {dname} (corridor/sun constraint)", flush=True)

    # 3b. Open Moss Island Scatter across r <= 25 cm (~35% sparser per unit area than Round 5,
    #     with small sunlit FBM gaps, wider height variation, group lean, and 65% slim star-moss!)
    n_attempts = 11200
    for _ in range(n_attempts):
        # Uniform-to-slightly-inward area sampling across full 25 cm radius
        r_m = (rng.random() ** 0.52) * ISLAND_OUTER_R_M
        ang = rng.uniform(0.0, 6.283)
        sx = r_m * math.cos(ang)
        sy = r_m * math.sin(ang)

        # Complementary random thinning between 20 cm and 25 cm (zero visible ring!)
        if r_m > ISLAND_INNER_R_M:
            t_blend = (r_m - ISLAND_INNER_R_M) / (ISLAND_OUTER_R_M - ISLAND_INNER_R_M)
            if rng.random() < t_blend:
                continue

        # Organic sunlit gaps (~35% sparser open forest canopy so low sun reaches down between stems!)
        gap_n = _fbm2_mi(sx * 24.0 + 3.1, sy * 24.0 - 1.7, 3)
        if r_m > 0.016 and gap_n < -0.26 and rng.random() < 0.72:
            continue

        # Keep small clear sunlit pockets around our 14 prominent hero dew drops so they shine!
        if any(math.hypot(sx - dc.x, sy - dc.y) < 0.0038 for dc in hero_drop_world_centers):
            continue

        sz, sn = _surface_z_at_xy(sx, sy, surf_samples, origin_z)
        # Finer, more moss-like mix: 64% slim star-moss (0..4) + 36% delicate Plagiomnium (5..9),
        # rising to 78% star-moss in outer 16-25 cm blend zone to match surrounding shoots!
        p_star = 0.64 if r_m < 0.16 else 0.78
        pidx = rng.randint(0, 4) if rng.random() < p_star else rng.randint(5, 9)
        meta = proto_meta[pidx]
        base_h = float(meta["height_m"])

        # Natural height variation (short young shoots + tall skyline shoots!)
        skyline_boost = 1.0 + 0.16 * _s5((sy - 0.015) / 0.080)
        h_clump = 1.0 + 0.22 * _fbm2_mi(sx * 16.0 - 4.2, sy * 16.0 + 2.8, 3)
        sc_z = rng.uniform(0.58, 1.24) * skyline_boost * h_clump
        sc_xy = rng.uniform(0.80, 1.14)
        if base_h * sc_z < 0.011:
            continue

        base_p = Vector((sx, sy, sz - 0.0012))

        # Coherent organic group lean (shoots lean together in natural tufts like real woodland moss!)
        up_dir = (Vector((0.0, 0.0, 1.0)) * 0.78 + sn * 0.22).normalized()
        eul = Vector((0.0, 0.0, 1.0)).rotation_difference(up_dir).to_euler("XYZ")
        lean_gx = 0.24 * _fbm2_mi(sx * 13.0 + 1.1, sy * 13.0 + 5.7, 2)
        lean_gy = 0.24 * _fbm2_mi(sx * 13.0 - 6.3, sy * 13.0 - 2.4, 2)
        eul.z += rng.uniform(0.0, 6.283)
        eul.x += lean_gx + rng.uniform(-0.14, 0.14)
        eul.y += lean_gy + rng.uniform(-0.14, 0.14)

        # Tilt nearby neighbors gently outward from origin so hero leaf sits open in clear light
        if r_m < 0.022 and sy < 0.010:
            out_ang = math.atan2(sy, sx)
            eul.x -= 0.16 * math.sin(out_ang)
            eul.y += 0.16 * math.cos(out_ang)

        # EXACT post-rotation 16-point clearance + hero sanctuary + 3 cm view cone + 6.5 cm sun ray!
        if not _check_transformed_shoot_envelope(
            base_p, eul.x, eul.y, eul.z, sc_xy, sc_z,
            meta["envelope_pts"], corridor, sun_dir, is_near_dew_host=False,  # type: ignore[arg-type]
        ):
            # Try a shorter low-canopy shoot if the tall one encroached
            sc_z_low = sc_z * 0.65
            if base_h * sc_z_low < 0.011 or not _check_transformed_shoot_envelope(
                base_p, eul.x, eul.y, eul.z, sc_xy * 0.85, sc_z_low,
                meta["envelope_pts"], corridor, sun_dir, is_near_dew_host=False,  # type: ignore[arg-type]
            ):
                continue
            sc_z = sc_z_low
            sc_xy *= 0.85

        s_idx = len(sh_pts)
        sh_pts.append((base_p.x, base_p.y, base_p.z))
        sh_rots.append((eul.x, eul.y, eul.z))
        sh_scs.append((sc_xy, sc_xy, sc_z))
        sh_vars.append(pidx)
        sh_sway.append((
            eul.x, eul.y, eul.z,
            math.radians(rng.uniform(0.50, 0.95)),
            2.0 * math.pi / rng.uniform(3.0, 6.0),
            rng.uniform(0.0, 6.283),
        ))

        if 0.014 < r_m < 0.145 and len(meta["dew_sockets"]) > 0:
            dew_host_candidates.append((s_idx, pidx, base_p, Vector((sc_xy, sc_xy, sc_z))))

    shoots_inst = _create_gn_instancer(
        "MossIsland_Shoots_Instancer",
        sh_pts, sh_rots, sh_scs, sh_vars,
        shoot_proto_col, col_island,
    )

    # 4. Place 24 additional smaller Sessile Dew Drops (0.40-1.15 mm wide) across the open sunlit island
    rng.shuffle(dew_host_candidates)
    placed_drop_positions: List[Vector] = [d["obj"].location.copy() for d in mounted_drops]  # type: ignore[union-attr]
    n_sessile_target = 24
    n_sessile_placed = 0
    for s_idx, pidx, base_p, sc_v in dew_host_candidates:
        if n_sessile_placed >= n_sessile_target:
            break
        sockets: List[Tuple[Vector, Vector]] = proto_meta[pidx]["dew_sockets"]  # type: ignore[assignment]
        sock_p, sock_n = sockets[rng.randrange(len(sockets))]
        rx, ry, rz = sh_rots[s_idx]
        rot_m = Euler((rx, ry, rz), "XYZ").to_matrix()
        p_loc = Vector((sock_p.x * sc_v.x, sock_p.y * sc_v.y, sock_p.z * sc_v.z))
        n_loc = Vector((sock_n.x / max(0.1, sc_v.x), sock_n.y / max(0.1, sc_v.y), sock_n.z / max(0.1, sc_v.z))).normalized()
        p_world = base_p + (rot_m @ p_loc)
        n_world = (rot_m @ n_loc).normalized()
        if n_world.z < 0.22:
            continue

        if any((p_world - op).length < 0.0085 for op in placed_drop_positions):
            continue

        diam_mm = rng.uniform(0.55, 1.15) if proto_meta[pidx]["kind"] == "plag" else rng.uniform(0.40, 0.85)
        rad_m = 0.5 * diam_mm * 1.0e-3
        if not _point_clear_of_corridor(p_world + n_world * rad_m, rad_m, corridor, margin_frac=0.33):
            continue

        dobj = bpy.data.objects.new(f"MossIsland_SessileDew_{n_sessile_placed:02d}", sessile_drop_mesh)
        dobj.location = p_world + n_world * 0.000045
        dobj.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(n_world).to_euler("XYZ")
        dobj.scale = (rad_m, rad_m, rad_m)
        col_island.objects.link(dobj)
        placed_drop_positions.append(p_world)
        mounted_drops.append({
            "obj": dobj,
            "shoot_idx": s_idx,
            "local_pos": p_loc,
            "local_normal": n_loc,
            "kind": "sessile",
        })
        n_sessile_placed += 1

    # 5. Small Honest Detail: fallen needles, dark soil crumbs, bark flecks low between stems
    det_proto_col, det_tris = _build_detail_prototypes(mats)
    unique_tris += det_tris
    dt_pts, dt_rots, dt_scs, dt_vars = [], [], [], []
    for var_id, count, sc_lo, sc_hi, r_lo in (
        (0, 65, 0.78, 1.32, 0.016),  # fallen conifer needles (12-22 mm)
        (1, 140, 0.65, 1.85, 0.010), # soil crumbs (0.6-2.2 mm)
        (2, 80, 0.72, 1.50, 0.012),  # weathered bark flecks (1.5-4.5 mm)
    ):
        for _ in range(count):
            rm = r_lo + (rng.random() ** 0.65) * (ISLAND_INNER_R_M - r_lo)
            a = rng.uniform(0.0, 6.283)
            dx, dy = rm * math.cos(a), rm * math.sin(a)
            dz, dn = _surface_z_at_xy(dx, dy, surf_samples, origin_z)
            pt = Vector((dx, dy, dz + 0.0002))
            if not _point_clear_of_corridor(pt, 0.003, corridor, margin_frac=0.33):
                continue
            eul = Vector((0.0, 0.0, 1.0)).rotation_difference(dn).to_euler("XYZ")
            eul.z += rng.uniform(0.0, 6.283)
            sc = rng.uniform(sc_lo, sc_hi)
            dt_pts.append((pt.x, pt.y, pt.z))
            dt_rots.append((eul.x, eul.y, eul.z))
            dt_scs.append((sc, sc, sc))
            dt_vars.append(var_id)

    _create_gn_instancer(
        "MossIsland_Detail_Instancer",
        dt_pts, dt_rots, dt_scs, dt_vars,
        det_proto_col, col_island,
    )

    # 5b. Dense Low Organic Carpet covering the dark humus floor under the hero leaf & camera approach
    #     (short 2-6 mm shaded moss shoots, tangled dead moss stems, bark crumbs & broken needles,
    #      strictly below the camera clearance surface, below the hero leaf, and below the 24 deg sun ray!)
    low_proto_col, low_tris = _build_low_carpet_prototypes(mats)
    unique_tris += low_tris
    lc_pts, lc_rots, lc_scs, lc_vars = [], [], [], []
    for band_n, r_max, sc_lo, sc_hi in (
        (680, 0.028, 0.72, 1.32),   # ultra-dense dark living underlayer directly beneath hero leaf & 1.5-3 cm frame!
        (620, 0.088, 0.80, 1.45),   # continuous dark underlayer across full 6-12 cm frame!
    ):
        for _ in range(band_n):
            rm = math.sqrt(rng.random()) * r_max
            a = rng.uniform(0.0, 6.283)
            lx, ly = rm * math.cos(a), rm * math.sin(a)
            lz, ln = _surface_z_at_xy(lx, ly, surf_samples, origin_z)
            rv_lc = rng.random()
            if rv_lc < 0.34:
                v_lc = 0  # short shaded star-moss (3.6 mm)
            elif rv_lc < 0.62:
                v_lc = 1  # short shaded Plagiomnium (4.4 mm)
            elif rv_lc < 0.84:
                v_lc = 2  # tangled dead brown moss stems (3.0 mm)
            else:
                v_lc = 3  # dark humus bark crumbs & needle bits (2.5 mm)
            sc = rng.uniform(sc_lo, sc_hi)
            sc_z = sc * rng.uniform(0.75, 1.18)
            h_est = (0.0046 if v_lc in (0, 1) else 0.0032) * sc_z
            top_p = Vector((lx, ly, lz + h_est))
            # Keep strictly below hero leaf (-1.65 mm) and below 24 deg backlit sun ray
            if rm < 0.0075 and top_p.z > -0.0042:
                continue
            s_sun = top_p.dot(sun_dir)
            if 0.0015 <= s_sun <= 0.065 and (top_p - sun_dir * s_sun).length < 0.0032:
                continue
            if not _point_clear_of_corridor(top_p, 0.0022, corridor, margin_frac=0.33):
                continue
            eul = Vector((0.0, 0.0, 1.0)).rotation_difference(ln).to_euler("XYZ")
            eul.z += rng.uniform(0.0, 6.283)
            eul.x += rng.uniform(-0.22, 0.22)
            eul.y += rng.uniform(-0.22, 0.22)
            lc_pts.append((lx, ly, lz - 0.0004))
            lc_rots.append((eul.x, eul.y, eul.z))
            lc_scs.append((sc, sc, sc_z))
            lc_vars.append(v_lc)

    _create_gn_instancer(
        "MossIsland_LowCarpet_Instancer",
        lc_pts, lc_rots, lc_scs, lc_vars,
        low_proto_col, col_island,
    )

    # 6. Two Tall Thin Red Sporophyte Stalks with Nodding Capsules off to one side on the skyline
    skyline_stalks: List[Tuple[bpy.types.Object, float, float, float, float, float]] = []
    for st_i, (skx, sky, skh, skyaw) in enumerate([
        (-0.042, 0.048, 0.042, 0.55),   # left-rear skyline "dead tree"
        ( 0.046, 0.058, 0.046, 2.35),   # right-rear skyline "dead tree"
    ]):
        skz, _ = _surface_z_at_xy(skx, sky, surf_samples, origin_z)
        sk_obj, sk_tris = _build_skyline_sporophyte_stalk(
            f"MossIsland_SkylineStalk_{st_i:02d}", 4950 + st_i * 29,
            skh, mats["stalk"], col_island, Vector((skx, sky, skz - 0.001)), skyaw,
        )
        unique_tris += sk_tris
        skyline_stalks.append((
            sk_obj, 0.0, 0.0, skyaw,
            math.radians(rng.uniform(0.60, 0.95)),
            2.0 * math.pi / rng.uniform(3.8, 5.4),
        ))

    build_dt = time.perf_counter() - t0
    total_dew = 1 + len(mounted_drops)
    n_hang = sum(1 for d in mounted_drops if d["kind"] == "hanging")
    n_sess = sum(1 for d in mounted_drops if d["kind"] == "sessile")
    print(
        f"[moss_island] Built Beat 4 moss island in {build_dt:.2f}s | "
        f"unique_tris={unique_tris:,} (limit 1,500,000) | "
        f"shoots={len(sh_pts):,} (10 protos, r={ISLAND_INNER_R_M*100:.0f}-{ISLAND_OUTER_R_M*100:.0f}cm) | "
        f"hero_cells={len(leaf_map.cells):,} | "
        f"dew_drops={total_dew} (1 hero + {len(hero_drop_world_centers)} composed + {n_sessile_placed} scatter; {n_hang} hanging, {n_sess} sessile) | "
        f"detail={len(dt_pts)} | low_carpet={len(lc_pts)} | skyline_stalks={len(skyline_stalks)}",
        flush=True,
    )

    return {
        "collection": col_island,
        "mats": mats,
        "outer_proto_col": outer_proto_col,
        "lights": island_lights,
        "shoots_instancer": shoots_inst,
        "shoot_points": sh_pts,
        "shoot_sway": sh_sway,
        "mounted_drops": mounted_drops,
        "hero_pivot": hero_pivot,
        "hero_objs": hero_objs,
        "skyline_stalks": skyline_stalks,
        "unique_tris": unique_tris,
        "build_seconds": build_dt,
        "counts": {
            "moss_island_shoots": len(sh_pts),
            "moss_island_low_carpet": len(lc_pts),
            "moss_island_dew_drops": total_dew,
            "moss_island_detail": len(dt_pts),
            "moss_island_stalks": len(skyline_stalks),
            "moss_island_unique_tris": unique_tris,
        },
    }


def update_moss_island_sway(moss_ctx: dict, time_sec: float, distance_m: float) -> None:
    """Apply deterministic time-only gentle trembling (0.5-1.0 deg, 3-6 s period) to all
    instanced shoots, mounted dew drops, skyline stalks, and the hero shoot.

    ZERO random calls. Hero shoot sway fades cleanly to EXACT ZERO for distance_m <= 12 mm
    so handover at 4.0..2.5 mm has 0.000 px alignment error!
    """
    # 1. Instanced moss shoots: update inst_rot attribute in place (zero rebuild!)
    shoots_obj: bpy.types.Object = moss_ctx["shoots_instancer"]
    shoot_sway: List[Tuple[float, float, float, float, float, float]] = moss_ctx["shoot_sway"]
    n_sh = len(shoot_sway)
    flat_rots = [0.0] * (n_sh * 3)
    live_rots: List[Tuple[float, float, float]] = []

    for i, (brx, bry, brz, amp, omega, phase) in enumerate(shoot_sway):
        rx = brx + amp * math.sin(time_sec * omega + phase)
        ry = bry + amp * 0.82 * math.cos(time_sec * omega * 0.87 + phase * 1.31)
        flat_rots[3 * i] = rx
        flat_rots[3 * i + 1] = ry
        flat_rots[3 * i + 2] = brz
        live_rots.append((rx, ry, brz))

    att_rot = shoots_obj.data.attributes.get("inst_rot")
    if att_rot is not None:
        att_rot.data.foreach_set("vector", flat_rots)
        shoots_obj.data.update()

    # 2. Mounted dew drops follow their exact host shoot's live swayed rotation (never detach!)
    sh_pts: List[Tuple[float, float, float]] = moss_ctx["shoot_points"]
    for dinfo in moss_ctx["mounted_drops"]:
        s_idx: int = dinfo["shoot_idx"]  # type: ignore[assignment]
        dobj: bpy.types.Object = dinfo["obj"]  # type: ignore[assignment]
        p_loc: Vector = dinfo["local_pos"]  # type: ignore[assignment]
        n_loc: Vector = dinfo["local_normal"]  # type: ignore[assignment]
        base_p = Vector(sh_pts[s_idx])
        rot_m = Euler(live_rots[s_idx], "XYZ").to_matrix()
        p_w = base_p + (rot_m @ p_loc)
        if dinfo["kind"] == "hanging":
            dobj.location = p_w + Vector((0.0, 0.0, -0.000045))
            # Gravity keeps hanging drop plumb vertical (-Z) with subtle pendulum lag
            rx, ry, _ = live_rots[s_idx]
            dobj.rotation_euler = (rx * 0.25, ry * 0.25, 0.0)
        else:
            n_w = (rot_m @ n_loc).normalized()
            dobj.location = p_w + n_w * 0.000045
            dobj.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(n_w).to_euler("XYZ")

    # 3. Two skyline sporophyte stalks sway gently
    for idx_s, (sk_obj, brx, bry, brz, amp, omega) in enumerate(moss_ctx["skyline_stalks"]):
        ph = 1.4 + idx_s * 2.1
        sk_obj.rotation_euler = (
            brx + amp * math.sin(time_sec * omega + ph),
            bry + amp * 0.8 * math.cos(time_sec * omega * 0.88 + ph),
            brz,
        )

    # 4. Hero shoot sway fades to EXACT ZERO for distance_m <= 12 mm (0.012 m)!
    hero_pivot: bpy.types.Object = moss_ctx["hero_pivot"]
    hero_w = _s5((distance_m - 0.012) / 0.028)
    if hero_w <= 0.0:
        hero_pivot.rotation_euler = (0.0, 0.0, 0.0)
    else:
        amp_h = math.radians(0.60) * hero_w
        hero_pivot.rotation_euler = (
            amp_h * math.sin(time_sec * 1.45 + 0.7),
            amp_h * 0.80 * math.cos(time_sec * 1.22 + 1.9),
            0.0,
        )
