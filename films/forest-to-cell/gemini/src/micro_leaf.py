"""Beat 5 asset: ONE Plagiomnium moss leaf in micrometre units (1 BU = 1 um).

Reads the exact seeded cell map from src/micro_cells.py so cell walls, leaf
curvature, and chloroplast positions line up identically with Beat 6
(src/micro_cell.py).

Look (Round 2):
  - Rich sunlit-forest bokeh World behind the leaf (deep moss green to warm gold
    with large faint round highlights; ZERO white background).
  - Clear, glassy cell walls (~2 um) with thin bright refracting edges, faint
    warm tint, and a thin dark middle-lamella line where adjacent cells meet.
  - Thin, slightly domed 100% colorless clear cell pillows.
  - ALL green comes exclusively from ~215,000 smooth lens-shaped instanced
    chloroplasts (70-110 per lamina cell, 5-7 um across, upper & lower faces +
    side walls), glowing warm yellow-green where backlit and deeper emerald at
    the rim.
  - Crisp 400 um wide water dew drop (IOR 1.333) tucked near the lower-right
    corner with clean bright rim, soft dark meniscus edge, and sharp sun glint.
  - Deterministic zero-rebuild `update_leaf_time(scene_ctx, t)` for sequences.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Vector

import micro_cells as mc
import micro_common as mcom

Vec2 = Tuple[float, float]


# =============================================================================
# Convex Ray-Matched Ring Pairing (exact Voronoi outer <-> rounded inner lumen)
# =============================================================================

def _ray_intersect_convex_poly(origin: Vec2, dx: float, dy: float, poly: Sequence[Vec2]) -> Vec2:
    """Intersect ray origin + t*(dx, dy) (t >= 0) with a convex CCW 2D polygon."""
    ox, oy = origin
    best_t = 1e18
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-12:
            continue
        rx, ry = ax - ox, ay - oy
        t = (rx * ey - ry * ex) / denom
        s = (rx * dy - ry * dx) / denom
        if t >= -1e-6 and -1e-4 <= s <= 1.0 + 1e-4:
            if t < best_t:
                best_t = t
    if best_t > 1e12:
        return origin
    t_c = max(0.0, best_t)
    return (ox + t_c * dx, oy + t_c * dy)


def _paired_cell_rings(
    center: Vec2,
    outer_poly: Sequence[Vec2],
    inner_poly: Sequence[Vec2],
) -> Tuple[List[Vec2], List[Vec2]]:
    """Return 1-to-1 matched (outer_ring, inner_ring) preserving every Voronoi corner
    and every rounded inner lumen corner in strict CCW angular order.
    """
    cx, cy = center
    angles: List[float] = []
    for p in outer_poly:
        angles.append(math.atan2(p[1] - cy, p[0] - cx))
    for p in inner_poly:
        angles.append(math.atan2(p[1] - cy, p[0] - cx))
    angles.sort()

    uniq: List[float] = []
    for a in angles:
        if not uniq or (a - uniq[-1]) > 0.022:
            uniq.append(a)
    if len(uniq) > 1 and (uniq[0] + 2.0 * math.pi - uniq[-1]) <= 0.022:
        uniq.pop()

    outer_ring: List[Vec2] = []
    inner_ring: List[Vec2] = []
    for a in uniq:
        dx, dy = math.cos(a), math.sin(a)
        po = _ray_intersect_convex_poly(center, dx, dy, outer_poly)
        pi = _ray_intersect_convex_poly(center, dx, dy, inner_poly)
        outer_ring.append(po)
        inner_ring.append(pi)
    return outer_ring, inner_ring


def _wobble(u: float, v: float, amp: float = 0.14) -> float:
    """Deterministic subtle organic micro-relief (um) breaking geometric flatness."""
    return amp * (
        0.60 * math.sin(u * 0.047 + v * 0.039)
        + 0.40 * math.cos(u * 0.091 - v * 0.073 + 1.2)
    )


def _s5(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


# =============================================================================
# Leaf Materials (Fast Glassy Walls, Pale-Green Midrib, Fresh Chloroplasts)
# =============================================================================

def build_leaf_materials() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}

    # 1. Cell Walls:
    # - At 4.0-2.5 mm (`HandoverWall = 1.0`): matches src/moss_island.py Mat_HeroLeaf_CellWall
    #   (bright raised pale yellow-green net of walls lighter than the dark-green cell cushions!)
    # - By 900 -> 400 um (`HandoverWall = 0.0`): thin clear glass-like cellulose with a fine bright
    #   warm yellow-lime edge next to the crisp darker green middle-lamella line!
    mat, nt, bsdf, out = mcom.new_material("Mat_Leaf_CellWall")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.24

    # (a) Microscope clear-glass wall shader (<= 900 um)
    tr_mid = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_mid.inputs["Color"].default_value = (0.97, 0.99, 0.90, 1.0)

    trans_edge = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_edge.inputs["Color"].default_value = (0.96, 0.99, 0.72, 1.0)
    gl_edge = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_edge.inputs["Color"].default_value = (1.00, 0.99, 0.84, 1.0)
    gl_edge.inputs["Roughness"].default_value = 0.07

    mix_edge = nt.nodes.new("ShaderNodeMixShader")
    mix_edge.inputs["Fac"].default_value = 0.35
    nt.links.new(trans_edge.outputs["BSDF"], mix_edge.inputs[1])
    nt.links.new(gl_edge.outputs["BSDF"], mix_edge.inputs[2])

    r_edge = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_edge, [
        (0.00, (0.00, 0.00, 0.00, 1.0)),
        (0.64, (0.03, 0.03, 0.03, 1.0)),
        (0.84, (0.62, 0.62, 0.62, 1.0)),
        (1.00, (0.92, 0.92, 0.92, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_edge.inputs["Fac"])

    mix_micro_w = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_edge.outputs["Color"], mix_micro_w.inputs["Fac"])
    nt.links.new(tr_mid.outputs["BSDF"], mix_micro_w.inputs[1])
    nt.links.new(mix_edge.outputs["Shader"], mix_micro_w.inputs[2])

    # (b) Macro handover wall shader (bright raised pale yellow-green net matching d_05mm & d_2p5mm!)
    bsdf.inputs["Base Color"].default_value = (0.52, 0.60, 0.30, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    trans_mw = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_mw.inputs["Color"].default_value = (0.94, 0.98, 0.62, 1.0)
    mix_mw1 = nt.nodes.new("ShaderNodeMixShader")
    mix_mw1.inputs["Fac"].default_value = 0.72
    nt.links.new(bsdf.outputs["BSDF"], mix_mw1.inputs[1])
    nt.links.new(trans_mw.outputs["BSDF"], mix_mw1.inputs[2])
    tr_mw = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_mw.inputs["Color"].default_value = (0.92, 0.94, 0.76, 1.0)
    mix_mw2 = nt.nodes.new("ShaderNodeMixShader")
    mix_mw2.inputs["Fac"].default_value = 0.22
    nt.links.new(mix_mw1.outputs["Shader"], mix_mw2.inputs[1])
    nt.links.new(tr_mw.outputs["BSDF"], mix_mw2.inputs[2])

    # Smooth distance blend between macro raised wall net and microscope glass wall
    val_hw = nt.nodes.new("ShaderNodeValue")
    val_hw.name = "HandoverWall"
    val_hw.outputs[0].default_value = 0.0

    mix_clear = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(val_hw.outputs[0], mix_clear.inputs["Fac"])
    nt.links.new(mix_micro_w.outputs["Shader"], mix_clear.inputs[1])
    nt.links.new(mix_mw2.outputs["Shader"], mix_clear.inputs[2])

    tr_shad = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_shad.inputs["Color"].default_value = (0.94, 0.96, 0.80, 1.0)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_clear.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(tr_shad.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    mats["cell_wall"] = mat

    # 1b. Thin Darker Botanical-Green Middle Lamella Line (sits next to the bright wall edge
    # so walls clearly read as living cellulose walls at 400-150 um without grey fill!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Leaf_MiddleLamella")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.085, 0.015, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.30
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    tr_ml = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_ml.inputs["Color"].default_value = (0.50, 0.60, 0.24, 1.0)
    mix_ml = nt.nodes.new("ShaderNodeMixShader")
    mix_ml.inputs["Fac"].default_value = 0.54
    nt.links.new(bsdf.outputs["BSDF"], mix_ml.inputs[1])
    nt.links.new(tr_ml.outputs["BSDF"], mix_ml.inputs[2])

    # Fades to invisible when HandoverWall=1 (4.0-2.5 mm uses bright raised wall net like moss_island!)
    val_ml = nt.nodes.new("ShaderNodeValue")
    val_ml.name = "MicroLamellaMix"
    val_ml.outputs[0].default_value = 1.0
    tr_ml_clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_ml_clear.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix_ml_vis = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(val_ml.outputs[0], mix_ml_vis.inputs["Fac"])
    nt.links.new(tr_ml_clear.outputs["BSDF"], mix_ml_vis.inputs[1])
    nt.links.new(mix_ml.outputs["Shader"], mix_ml_vis.inputs[2])

    tr_mlsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_mlsh.inputs["Color"].default_value = (0.94, 0.96, 0.86, 1.0)
    mix_mlsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_mlsh.inputs["Fac"])
    nt.links.new(mix_ml_vis.outputs["Shader"], mix_mlsh.inputs[1])
    nt.links.new(tr_mlsh.outputs["BSDF"], mix_mlsh.inputs[2])
    nt.links.new(mix_mlsh.outputs["Shader"], out.inputs["Surface"])
    mats["middle_lamella"] = mat

    # 2. Domed Cell Pillows:
    # - At 4.0-2.5 mm (`HandoverGlow = 1.0`): matches src/moss_island.py Mat_HeroLeaf_CellInterior
    #   (darker rich warm yellow-green cushion inside the brighter raised pale yellow-green walls!)
    # - By 900 -> 400 um (`HandoverGlow = 0.0`): crystal-clear membrane (ZERO pale veil!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Leaf_CellPillow")
    lp = nt.nodes.new("ShaderNodeLightPath")
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.35

    mul_f = nt.nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    mul_f.inputs[1].default_value = 0.32
    nt.links.new(fres.outputs["Fac"], mul_f.inputs[0])

    tr_clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_clear.inputs["Color"].default_value = (0.994, 0.996, 0.988, 1.0)

    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (1.0, 0.99, 0.90, 1.0)
    gloss.inputs["Roughness"].default_value = 0.06

    mix_pil = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_f.outputs["Value"], mix_pil.inputs["Fac"])
    nt.links.new(tr_clear.outputs["BSDF"], mix_pil.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_pil.inputs[2])

    # Luminous lime-olive cell cushion at 4.0-2.5 mm (matches d_05mm & d_2p5mm; real blue channel,
    # darker than the bright raised walls so every cell cushion pops!)
    c_base = nt.nodes.new("ShaderNodeRGB")
    c_base.outputs[0].default_value = (0.155, 0.230, 0.062, 1.0)
    c_base_w = mcom.add_warmth_tint(nt, c_base.outputs[0], node_name="Warmth")
    c_base_lg = mcom.add_scalar_color_gain(nt, c_base_w, node_name="LeafGain", default_val=1.0)
    nt.links.new(c_base_lg, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.12

    mix_th = nt.nodes.new("ShaderNodeMix")
    mix_th.data_type = "RGBA"
    mix_th.blend_type = "MULTIPLY"
    mix_th.inputs["Factor"].default_value = 1.0
    mix_th.inputs[7].default_value = (1.72, 1.88, 0.98, 1.0)
    nt.links.new(c_base_lg, mix_th.inputs[6])

    trans_hg = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(mix_th.outputs[2], trans_hg.inputs["Color"])

    mix_cush = nt.nodes.new("ShaderNodeMixShader")
    mix_cush.inputs["Fac"].default_value = 0.66
    nt.links.new(bsdf.outputs["BSDF"], mix_cush.inputs[1])
    nt.links.new(trans_hg.outputs["BSDF"], mix_cush.inputs[2])

    val_hg = nt.nodes.new("ShaderNodeValue")
    val_hg.name = "HandoverGlow"
    val_hg.outputs[0].default_value = 0.0

    mul_hg = nt.nodes.new("ShaderNodeMath")
    mul_hg.operation = "MULTIPLY"
    mul_hg.inputs[1].default_value = 0.70
    nt.links.new(val_hg.outputs[0], mul_hg.inputs[0])

    mix_hg = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_hg.outputs["Value"], mix_hg.inputs["Fac"])
    nt.links.new(mix_pil.outputs["Shader"], mix_hg.inputs[1])
    nt.links.new(mix_cush.outputs["Shader"], mix_hg.inputs[2])

    tr_pshad = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_pshad.inputs["Color"].default_value = (0.98, 0.99, 0.96, 1.0)
    mix_psh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_psh.inputs["Fac"])
    nt.links.new(mix_hg.outputs["Shader"], mix_psh.inputs[1])
    nt.links.new(tr_pshad.outputs["BSDF"], mix_psh.inputs[2])
    nt.links.new(mix_psh.outputs["Shader"], out.inputs["Surface"])
    mats["cell_pillow"] = mat

    # 3. Midrib (Costa): exact src/moss_island.py Mat_HeroLeaf_Midrib — darker rich olive-green
    # with warm sunlit edge (matching d_05mm.png & d_2p5mm.png, NEVER white mint, NEVER brown!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Leaf_MidribCore")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.015, 0.14, 0.14)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    n_m = nt.nodes.new("ShaderNodeTexNoise")
    n_m.inputs["Scale"].default_value = 1.6
    n_m.inputs["Detail"].default_value = 5.0
    nt.links.new(mp.outputs["Vector"], n_m.inputs["Vector"])

    r_m = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_m, [
        (0.20, (0.12, 0.16, 0.045, 1.0)),  # darker olive-green midrib core (d_05mm!)
        (0.82, (0.26, 0.32, 0.105, 1.0)),  # bright sunlit yellow-green midrib edge
    ])
    nt.links.new(n_m.outputs["Fac"], r_m.inputs["Fac"])
    mid_col = mcom.add_warmth_tint(nt, r_m.outputs["Color"], node_name="Warmth")
    nt.links.new(mid_col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.18

    mix_mt = nt.nodes.new("ShaderNodeMix")
    mix_mt.data_type = "RGBA"
    mix_mt.blend_type = "MULTIPLY"
    mix_mt.inputs["Factor"].default_value = 1.0
    mix_mt.inputs[7].default_value = (1.85, 2.00, 0.92, 1.0)
    nt.links.new(mid_col, mix_mt.inputs[6])

    trans_m = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(mix_mt.outputs[2], trans_m.inputs["Color"])
    mix_m = nt.nodes.new("ShaderNodeMixShader")
    mix_m.inputs["Fac"].default_value = 0.45
    nt.links.new(bsdf.outputs["BSDF"], mix_m.inputs[1])
    nt.links.new(trans_m.outputs["BSDF"], mix_m.inputs[2])

    tr_msh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_msh.inputs["Color"].default_value = (0.46, 0.56, 0.18, 1.0)
    mix_msh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_msh.inputs["Fac"])
    nt.links.new(mix_m.outputs["Shader"], mix_msh.inputs[1])
    nt.links.new(tr_msh.outputs["BSDF"], mix_msh.inputs[2])
    nt.links.new(mix_msh.outputs["Shader"], out.inputs["Surface"])
    mats["midrib_core"] = mat

    # 4. Chloroplasts: RICH WARM LEAF GREEN (dark anchor of the picture: 26-38% single,
    # 14-22% overlap, R ~ 0.55*G, B ~ 0.15*G; out-of-focus keep colour, NEVER pale mint!).
    mat, nt, bsdf, out = mcom.new_material("Mat_Leaf_Chloroplast")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44

    vor_g = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_g.feature = "SMOOTH_F1"
    vor_g.inputs["Scale"].default_value = 6.2
    nt.links.new(tc.outputs["Object"], vor_g.inputs["Vector"])

    r_face = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_face, [
        (0.00, (0.175, 0.315, 0.038, 1.0)),  # glowing backlit warm leaf-green centre (~2.2x brighter!)
        (0.54, (0.072, 0.138, 0.016, 1.0)),  # rich saturated warm living leaf green
        (0.90, (0.018, 0.040, 0.005, 1.0)),  # darker sculpted botanical rim
    ])
    nt.links.new(lw.outputs["Facing"], r_face.inputs["Fac"])

    r_gr = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_gr, [
        (0.15, (0.64, 0.70, 0.62, 1.0)),
        (0.65, (1.04, 1.04, 1.00, 1.0)),
    ])
    nt.links.new(vor_g.outputs["Distance"], r_gr.inputs["Fac"])

    r_inst = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_inst, [
        (0.00, (0.76, 0.80, 0.72, 1.0)),
        (0.50, (1.00, 1.00, 1.00, 1.0)),
        (1.00, (1.28, 1.15, 0.72, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_inst.inputs["Fac"])

    mix_g1 = nt.nodes.new("ShaderNodeMix")
    mix_g1.data_type = "RGBA"
    mix_g1.blend_type = "MULTIPLY"
    mix_g1.inputs["Factor"].default_value = 0.82
    nt.links.new(r_face.outputs["Color"], mix_g1.inputs[6])
    nt.links.new(r_gr.outputs["Color"], mix_g1.inputs[7])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MULTIPLY"
    mix_col.inputs["Factor"].default_value = 0.88
    nt.links.new(mix_g1.outputs[2], mix_col.inputs[6])
    nt.links.new(r_inst.outputs["Color"], mix_col.inputs[7])

    # Live --warmth and --chl-dark controls (zero rebuild!)
    col_warm = mcom.add_warmth_tint(nt, mix_col.outputs[2], node_name="Warmth")
    col_final = mcom.add_scalar_color_gain(nt, col_warm, node_name="ChlDark", default_val=1.0)
    nt.links.new(col_final, bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    bsdf.inputs["Subsurface Weight"].default_value = 0.25
    bsdf.inputs["Subsurface Radius"].default_value = (0.55, 0.85, 0.14)
    bsdf.inputs["Subsurface Scale"].default_value = 1.2

    mix_tcol = nt.nodes.new("ShaderNodeMix")
    mix_tcol.data_type = "RGBA"
    mix_tcol.blend_type = "MULTIPLY"
    mix_tcol.inputs["Factor"].default_value = 1.0
    mix_tcol.inputs[7].default_value = (1.85, 1.75, 0.44, 1.0)  # strong warm backlit glow through centre!
    nt.links.new(col_final, mix_tcol.inputs[6])

    trans_ch = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(mix_tcol.outputs[2], trans_ch.inputs["Color"])

    mix_ch1 = nt.nodes.new("ShaderNodeMixShader")
    mix_ch1.inputs["Fac"].default_value = 0.64
    nt.links.new(bsdf.outputs["BSDF"], mix_ch1.inputs[1])
    nt.links.new(trans_ch.outputs["BSDF"], mix_ch1.inputs[2])

    # Clear translucent centre (0.14 -> 0.01) tinted rich warm green so overlaps drop to 15-20%
    r_ctr = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_ctr, [
        (0.00, (0.14, 0.14, 0.14, 1.0)),
        (0.60, (0.05, 0.05, 0.05, 1.0)),
        (1.00, (0.01, 0.01, 0.01, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_ctr.inputs["Fac"])

    tr_base = nt.nodes.new("ShaderNodeRGB")
    tr_base.outputs[0].default_value = (0.28, 0.48, 0.055, 1.0)
    tr_col_g = mcom.add_scalar_color_gain(nt, tr_base.outputs[0], node_name="ChlDark", default_val=1.0)
    tr_ch = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr_col_g, tr_ch.inputs["Color"])

    mix_ch2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_ctr.outputs["Color"], mix_ch2.inputs["Fac"])
    nt.links.new(mix_ch1.outputs["Shader"], mix_ch2.inputs[1])
    nt.links.new(tr_ch.outputs["BSDF"], mix_ch2.inputs[2])

    tr_sh_base = nt.nodes.new("ShaderNodeRGB")
    tr_sh_base.outputs[0].default_value = (0.26, 0.44, 0.050, 1.0)
    tr_sh_g = mcom.add_scalar_color_gain(nt, tr_sh_base.outputs[0], node_name="ChlDark", default_val=1.0)
    tr_csh = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr_sh_g, tr_csh.inputs["Color"])

    mix_csh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_csh.inputs["Fac"])
    nt.links.new(mix_ch2.outputs["Shader"], mix_csh.inputs[1])
    nt.links.new(tr_csh.outputs["BSDF"], mix_csh.inputs[2])
    nt.links.new(mix_csh.outputs["Shader"], out.inputs["Surface"])
    mats["chloroplast"] = mat

    # 5. Dew Drop (~400 um bright crystal water lens with luminous sky rim & sharp highlight!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Leaf_DewWater")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34

    bsdf.inputs["Base Color"].default_value = (0.995, 0.998, 0.995, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.003
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.90
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.012
    bsdf.inputs["Coat IOR"].default_value = 1.48

    # Crisp bright grazing rim reflection (matches d_05mm.png & d_2p5mm.png, NEVER a grey ghost!)
    r_drim = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_drim, [
        (0.00, (0.00, 0.00, 0.00, 1.0)),
        (0.76, (0.02, 0.02, 0.02, 1.0)),
        (0.90, (0.45, 0.45, 0.45, 1.0)),
        (1.00, (0.85, 0.85, 0.85, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_drim.inputs["Fac"])

    gl_drim = nt.nodes.new("ShaderNodeBsdfTranslucent")
    gl_drim.inputs["Color"].default_value = (0.88, 0.96, 1.00, 1.0)
    mix_drim = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_drim.outputs["Color"], mix_drim.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_drim.inputs[1])
    nt.links.new(gl_drim.outputs["BSDF"], mix_drim.inputs[2])

    r_dsh = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_dsh, [
        (0.00, (0.96, 0.98, 0.94, 1.0)),
        (0.62, (0.82, 0.86, 0.78, 1.0)),
        (0.92, (0.18, 0.22, 0.14, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_dsh.inputs["Fac"])
    tr_dsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(r_dsh.outputs["Color"], tr_dsh.inputs["Color"])

    mix_dsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_dsh.inputs["Fac"])
    nt.links.new(mix_drim.outputs["Shader"], mix_dsh.inputs[1])
    nt.links.new(tr_dsh.outputs["BSDF"], mix_dsh.inputs[2])
    nt.links.new(mix_dsh.outputs["Shader"], out.inputs["Surface"])
    mats["dew_water"] = mat

    mat_nuc, mat_nl = mcom.build_hero_nucleus_materials()
    mats["nucleus"] = mat_nuc
    mats["nucleolus"] = mat_nl

    return mats


# =============================================================================
# Leaf Geometry Builders (Glassy Walls + Dark Seam, Pillows, Midrib, 400um Dew Drop)
# =============================================================================

def _build_walls_and_pillows(
    leaf: mc.LeafCellMap,
    mats: Dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Build glassy cell walls (~2 um), thin dark middle lamella seam, and domed clear pillows."""
    bm_wall = bmesh.new()
    bm_lam = bmesh.new()
    bm_pil = bmesh.new()

    half_h = 0.5 * mc.LEAF_CELL_THICKNESS_UM  # 12.5 um
    wall_ridge_lift = 1.20
    wall_inner_z = half_h - 0.35

    for cell in leaf.cells:
        outer_ring, inner_ring = _paired_cell_rings(cell.center_uv, cell.outer_poly, cell.inner_poly)
        k = len(outer_ring)
        if k < 3:
            continue

        extra_z = 2.0 if cell.region == "midrib" else (0.7 if cell.region == "border" else 0.0)
        z_out_top = half_h + wall_ridge_lift + extra_z
        z_out_bot = -(half_h + wall_ridge_lift + extra_z)
        z_in_top = wall_inner_z + extra_z
        z_in_bot = -(wall_inner_z + extra_z)

        vo_t, vi_t, vi_b, vo_b = [], [], [], []
        inner_vis = []
        for (ou, ov), (iu, iv) in zip(outer_ring, inner_ring):
            w_o = _wobble(ou, ov, amp=0.14)
            w_i = _wobble(iu, iv, amp=0.10)
            # ~40% thinner delicate glass-like cellulose wall (0.04 .. 0.48)
            u_g = ou + 0.04 * (iu - ou)
            v_g = ov + 0.04 * (iv - ov)
            u_iv = ou + 0.48 * (iu - ou)
            v_iv = ov + 0.48 * (iv - ov)
            inner_vis.append((u_iv, v_iv))
            vo_t.append(bm_wall.verts.new(leaf.leaf_to_hero_3d(u_g, v_g, z_out_top + w_o)))
            vi_t.append(bm_wall.verts.new(leaf.leaf_to_hero_3d(u_iv, v_iv, z_in_top + w_i)))
            vi_b.append(bm_wall.verts.new(leaf.leaf_to_hero_3d(u_iv, v_iv, z_in_bot - w_i)))
            vo_b.append(bm_wall.verts.new(leaf.leaf_to_hero_3d(u_g, v_g, z_out_bot - w_o)))

        for i in range(k):
            inext = (i + 1) % k
            bm_wall.faces.new((vo_t[i], vo_t[inext], vi_t[inext], vi_t[i])).smooth = True
            bm_wall.faces.new((vi_t[i], vi_t[inext], vi_b[inext], vi_b[i])).smooth = True
            bm_wall.faces.new((vi_b[i], vi_b[inext], vo_b[inext], vo_b[i])).smooth = True
            bm_wall.faces.new((vo_b[i], vo_b[inext], vo_t[inext], vo_t[i])).smooth = True

        # Delicate pale-lime middle lamella ribbon along exact outer Voronoi boundary
        lam_t = [bm_lam.verts.new(leaf.leaf_to_hero_3d(ou, ov, z_out_top + 0.06)) for (ou, ov) in outer_ring]
        lam_b = [bm_lam.verts.new(leaf.leaf_to_hero_3d(ou, ov, z_out_bot - 0.06)) for (ou, ov) in outer_ring]
        for i in range(k):
            inext = (i + 1) % k
            bm_lam.faces.new((lam_t[i], lam_t[inext], lam_b[inext], lam_b[i])).smooth = True

        # Single-layer domed clear top pillow (drops redundant bottom pillow for 2x fewer transparent bounces!)
        cu, cv = cell.center_uv
        dome_h = cell.dome_height_um
        w_c = _wobble(cu, cv, amp=0.18)

        p_rim_t = [bm_pil.verts.new(leaf.leaf_to_hero_3d(iu, iv, z_in_top + _wobble(iu, iv, 0.08))) for (iu, iv) in inner_vis]
        p_mid_t = [
            bm_pil.verts.new(
                leaf.leaf_to_hero_3d(
                    iu + 0.48 * (cu - iu),
                    iv + 0.48 * (cv - iv),
                    z_in_top + 0.74 * dome_h + 0.5 * w_c,
                )
            )
            for (iu, iv) in inner_vis
        ]
        p_ctr_t = bm_pil.verts.new(leaf.leaf_to_hero_3d(cu, cv, z_in_top + dome_h + w_c))
        for i in range(k):
            inext = (i + 1) % k
            bm_pil.faces.new((p_rim_t[i], p_rim_t[inext], p_mid_t[inext], p_mid_t[i])).smooth = True
            bm_pil.faces.new((p_mid_t[i], p_mid_t[inext], p_ctr_t)).smooth = True

    def _finish(bm: bmesh.types.BMesh, name: str, mat: bpy.types.Material) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        obj.parent = parent
        col.objects.link(obj)
        return obj

    return (
        _finish(bm_wall, "Leaf_CellWalls", mats["cell_wall"]),
        _finish(bm_lam, "Leaf_MiddleLamella", mats["middle_lamella"]),
        _finish(bm_pil, "Leaf_CellPillows", mats["cell_pillow"]),
    )


def _build_midrib_core(
    leaf: mc.LeafCellMap,
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build the slightly thicker ventral translucent midrib (costa) vascular bundle."""
    bm = bmesh.new()
    n_u = 80
    n_ring = 14
    rings = []

    for i in range(n_u):
        t = i / (n_u - 1)
        u = -mc.LEAF_HALF_LEN_UM + 28.0 + (mc.LEAF_LENGTH_UM - 68.0) * t
        mc_v = mc.midrib_center_v(u)
        hw = max(6.0, mc.midrib_half_width(u) * 0.92)
        depth = (24.0 * ((1.0 - 0.80 * t) ** 0.9)) * (1.0 - max(0.0, (t - 0.90) / 0.10))
        depth = max(3.5, depth)

        ring = []
        for s in range(n_ring):
            a = 2.0 * math.pi * s / n_ring
            v_off = hw * math.cos(a)
            z_off = -13.0 - depth * 0.5 + depth * 0.55 * math.sin(a)
            ring.append(bm.verts.new(leaf.leaf_to_hero_3d(u, mc_v + v_off, z_off)))
        rings.append(ring)

    for i in range(n_u - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(n_ring):
            sn = (s + 1) % n_ring
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s])).smooth = True

    bm.faces.new(list(reversed(rings[0]))).smooth = True
    bm.faces.new(rings[-1]).smooth = True

    mesh = bpy.data.meshes.new("Leaf_MidribCore_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Leaf_MidribCore", mesh)
    obj.parent = parent
    col.objects.link(obj)
    return obj


def _build_dew_drop(
    leaf: mc.LeafCellMap,
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build a clean ~400 um wide sessile water drop tucked near the lower-right leaf corner.

    Uses a smooth, clean, pinched-free oblate spherical cap (contact angle ~106 deg)
    whose base follows the local curved leaf tangent smoothly so there is zero
    edge-fringe smearing, with a clean bright refractive rim and crisp sun glint.
    """
    u0, v0 = mc.DEW_DROP_UV
    rad = mc.DEW_DROP_RADIUS_UM  # 200 um -> 400 um wide!

    bm = bmesh.new()
    n_phi = 80
    n_theta = 40
    z_base_leaf = 0.5 * mc.LEAF_CELL_THICKNESS_UM + 1.4  # 13.9 um, resting cleanly on top domes

    p_center_leaf = Vector(leaf.leaf_to_hero_3d(u0, v0, z_base_leaf))
    tu0, tv0, n0 = leaf.leaf_frame_in_hero_3d(u0, v0)
    v_tu, v_tv, v_n = Vector(tu0), Vector(tv0), Vector(n0)

    # Clean sessile sphere: contact angle ~106 deg (sin(16 deg) = 0.276, cos(16 deg) = 0.961).
    # Flat circular contact base of radius 0.94*rad, smoothly curving through equator (1.0*rad)
    # up to a gently gravity-flattened dome apex at height 1.12*rad (~224 um).
    meridian: List[Tuple[float, float]] = []
    # 1. Clean flat contact disc from center out to 0.93*rad
    for k in range(1, 6):
        f = k / 5.0
        meridian.append((0.93 * f, 0.0))

    # 2. Smooth tangent arc from contact angle (-16 deg) up to apex (+88.5 deg)
    # Center of sphere sits at z_c = 0.276 * rad; vertical flattening factor 0.88 on upper cap
    z_c = 0.276 * rad
    for k in range(n_theta):
        u_t = k / (n_theta - 1)
        ang = math.radians(-16.0 + u_t * 104.5)
        r_f = math.cos(ang)
        z_a = z_c + rad * math.sin(ang) * (0.88 if ang > 0.0 else 1.0)
        z_a = max(0.0, z_a)
        meridian.append((r_f, z_a))

    v_bot = bm.verts.new(p_center_leaf)
    rings = []
    for r_f, z_a in meridian:
        ring = []
        r_cur = rad * r_f
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            # Very subtle natural roundness (+-1%) so it reads as real water, never lumpy
            asym = 1.0 + 0.010 * math.sin(2.0 * phi + 0.6)
            du = r_cur * asym * math.cos(phi)
            dv = r_cur * asym * math.sin(phi)
            # Smoothly conform bottom contact to curved leaf surface while keeping upper dome
            # optically clean and spherical (eliminates rim-smear distortion!).
            z_leaf_delta = mc.leaf_surface_z(u0 + du, v0 + dv) - mc.leaf_surface_z(u0, v0)
            conform = max(0.0, 1.0 - z_a / (0.65 * rad)) ** 1.5
            p = p_center_leaf + v_tu * du + v_tv * dv + v_n * (z_a + z_leaf_delta * conform)
            ring.append(bm.verts.new(p))
        rings.append(ring)

    v_top = bm.verts.new(p_center_leaf + v_n * (z_c + 0.88 * rad))

    first = rings[0]
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm.faces.new((v_bot, first[jn], first[j])).smooth = True

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j])).smooth = True

    last = rings[-1]
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        bm.faces.new((last[j], last[jn], v_top)).smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Leaf_DewDrop_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Leaf_DewDrop", mesh)
    obj.parent = parent
    col.objects.link(obj)
    return obj


def _build_leaf_chloroplasts(
    leaf: mc.LeafCellMap,
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    t: float = 0.0,
) -> Tuple[bpy.types.Object, int]:
    """Instance all seeded smooth lens chloroplasts across the leaf via Geometry Nodes."""
    proto_col = bpy.data.collections.new("Leaf_ChloroProtos")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    # 6 smooth biconvex lens prototypes (subdivisions=3 -> 320 smooth faces, round at 1920x1080, matching cell stage!)
    for k in range(6):
        bm = mcom.build_chloroplast_lens_bmesh(
            seed=9100 + k * 37,
            subdivisions=3,
            cup_amount=0.05 + 0.015 * (k % 3),
            bump_amount=0.018,
        )
        mesh = bpy.data.meshes.new(f"Proto_LeafChloro_{k:02d}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(f"Proto_LeafChloro_{k:02d}", mesh)
        proto_col.objects.link(obj)

    pts: List[Tuple[float, float, float]] = []
    rots: List[Tuple[float, float, float]] = []
    scs: List[Tuple[float, float, float]] = []
    vars_idx: List[int] = []

    for cell in leaf.cells:
        poses = cell.chloroplast_poses(t=t, seed=leaf.seed)
        for pose in poses:
            p, e, sc = mcom.chloroplast_pose_to_hero_transform(leaf, pose)
            pts.append(p)
            rots.append(e)
            scs.append(sc)
            vars_idx.append(pose.variant)

    inst_obj = mcom.create_gn_instancer(
        name="Leaf_Chloroplasts_Instancer",
        points=pts,
        rots=rots,
        scales=scs,
        variants=vars_idx,
        proto_col=proto_col,
        target_col=col,
        parent=parent,
    )
    return inst_obj, len(pts)


def update_leaf_time(
    scene_ctx: dict,
    time_sec: float,
    motion_blur_frame: int | None = None,
    fps: float = 24.0,
) -> None:
    """Deterministically advance all leaf chloroplasts to `time_sec` in place (zero rebuild).

    When `motion_blur_frame` is given, also populates per-frame velocity attributes and
    keyframes SubframeDelta across [f-1, f, f+1] for native Cycles chloroplast motion blur.
    """
    leaf: mc.LeafCellMap = scene_ctx["leaf_map"]
    inst_obj: bpy.types.Object = scene_ctx["objects"]["chloroplasts"]

    pts: List[Tuple[float, float, float]] = []
    rots: List[Tuple[float, float, float]] = []
    vels: List[Tuple[float, float, float]] | None = [] if motion_blur_frame is not None else None
    rvels: List[Tuple[float, float, float]] | None = [] if motion_blur_frame is not None else None
    dt = 1.0 / fps

    for cell in leaf.cells:
        poses_c = cell.chloroplast_poses(t=time_sec, seed=leaf.seed)
        if motion_blur_frame is not None:
            poses_p = cell.chloroplast_poses(t=time_sec + dt, seed=leaf.seed)
            for pc, pp in zip(poses_c, poses_p):
                p0, e0, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pc)
                p1, e1, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pp)
                pts.append(p0)
                rots.append(e0)
                assert vels is not None and rvels is not None
                vels.append((p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]))
                rvels.append(mcom.unwrap_euler_delta(e0, e1))
        else:
            for pc in poses_c:
                p0, e0, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pc)
                pts.append(p0)
                rots.append(e0)

    mcom.update_gn_instancer_transforms(
        inst_obj,
        pts,
        rots,
        vels=vels,
        rot_vels=rvels,
        keyframe_at=motion_blur_frame,
    )


# =============================================================================
# Morning-Sun Backlight, Dew Sun Glint & Rich Forest Bokeh World
# =============================================================================

def _build_leaf_lighting_and_world(
    leaf: mc.LeafCellMap,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    backlight_ev: float = 0.0,
) -> Dict[str, object]:
    """Warm golden morning sun from behind (invisible to camera so bokeh World shows!),
    directional falloff across frame, weak cool top fill, and a small sharp dew sun glint.
    """
    back_mult = 2.0 ** backlight_ev

    # 1. Warm sunlit backlight from upper-left behind (3x brighter at 4-2.5 mm, easing to 3.40 by 600 um)
    sun_back_pos = Vector((-880.0, 580.0, -1350.0))
    sun_back_aim = (Vector((0.0, 0.0, 0.0)) - sun_back_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    back_light = mcom.create_disk_area_light(
        name="Leaf_Backlight_MorningSun",
        diameter_um=3600.0,
        target_radiance=3.40 * back_mult,
        color=(1.0, 0.96, 0.76),  # warm sunlit daylight with clean blue channel!
        local_pos=(sun_back_pos.x, sun_back_pos.y, sun_back_pos.z),
        local_euler=(sun_back_aim.x, sun_back_aim.y, sun_back_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=True,
        visible_glossy=True,
        visible_transmission=False,
        spread_rad=math.pi,
    )

    # 2. Restrained lower-right warm-lime bounce (modulated by --veil, default 0.15 -> ~0.27!)
    bounce_pos = Vector((650.0, -450.0, -1500.0))
    bounce_aim = (Vector((0.0, 0.0, 0.0)) - bounce_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    back_bounce = mcom.create_disk_area_light(
        name="Leaf_BackBounce_Moss",
        diameter_um=4600.0,
        target_radiance=0.27 * back_mult,
        color=(0.95, 0.96, 0.44),
        local_pos=(bounce_pos.x, bounce_pos.y, bounce_pos.z),
        local_euler=(bounce_aim.x, bounce_aim.y, bounce_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=True,
        visible_glossy=False,
        visible_transmission=False,
        spread_rad=math.pi,
    )

    # 3. Very faint cool sky top fill (modulated by --veil, default 0.15 -> ~0.08, no flat veil!)
    top_pos = Vector((-900.0, 1150.0, 2200.0))
    top_aim = (Vector((0.0, 0.0, 0.0)) - top_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    top_cool = mcom.create_disk_area_light(
        name="Leaf_TopFill_CoolSky",
        diameter_um=3200.0,
        target_radiance=0.08 * back_mult,
        color=(0.88, 0.94, 0.98),
        local_pos=(top_pos.x, top_pos.y, top_pos.z),
        local_euler=(top_aim.x, top_aim.y, top_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=True,
        visible_glossy=True,
        visible_transmission=False,
        spread_rad=math.pi,
    )

    # 4a. Crisp sharp sun glint + 4b. Soft cool-sky glossy reflector aimed at the 400 um dew drop
    # (glossy-only so leaf diffuse stays crisp while dew drop gets a bright sky reflection + rim!)
    dew_p = Vector(leaf.leaf_to_hero_3d(mc.DEW_DROP_UV[0], mc.DEW_DROP_UV[1], 140.0))
    glint_pos = Vector((-180.0, 440.0, 1400.0))
    glint_aim = (dew_p - glint_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    dew_glint = mcom.create_disk_area_light(
        name="Leaf_DewSunGlint",
        diameter_um=260.0,
        target_radiance=36.0,
        color=(1.00, 0.98, 0.92),
        local_pos=(glint_pos.x, glint_pos.y, glint_pos.z),
        local_euler=(glint_aim.x, glint_aim.y, glint_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=False,
        visible_glossy=True,
        visible_transmission=False,
        spread_rad=math.pi,
    )
    sky_ref_pos = Vector((620.0, 560.0, 1100.0))
    sky_ref_aim = (dew_p - sky_ref_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    dew_sky = mcom.create_disk_area_light(
        name="Leaf_DewSkyReflector",
        diameter_um=1150.0,
        target_radiance=2.2,
        color=(0.76, 0.90, 1.00),
        local_pos=(sky_ref_pos.x, sky_ref_pos.y, sky_ref_pos.z),
        local_euler=(sky_ref_aim.x, sky_ref_aim.y, sky_ref_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=False,
        visible_glossy=True,
        visible_transmission=False,
        spread_rad=math.pi,
    )

    # 5. Deep forest -> pale warm yellow-lime cream microscope World
    world = mcom.build_sunlit_bokeh_world("World_LeafMicro", backlight_ev=backlight_ev, cell_mode=False)

    return {
        "backlight": back_light,
        "back_bounce": back_bounce,
        "top_cool": top_cool,
        "dew_glint": dew_glint,
        "dew_sky": dew_sky,
        "world": world,
    }


# =============================================================================
# Public Stage Builder & Camera Setters
# =============================================================================

def build_leaf_stage(
    seed: int = mc.DEFAULT_SEED,
    backlight_ev: float = 0.0,
    time_sec: float = 0.0,
) -> dict:
    """Build the complete Beat 5 Plagiomnium moss leaf stage in micrometre units."""
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    leaf = mc.LeafCellMap(seed=seed)
    root = mcom.create_stage_root("MicroStageRoot")

    col_leaf = bpy.data.collections.new("Micro_Leaf")
    col_lights = bpy.data.collections.new("Micro_Leaf_Lights")
    scene.collection.children.link(col_leaf)
    scene.collection.children.link(col_lights)

    mats = build_leaf_materials()
    obj_walls, obj_lam, obj_pillows = _build_walls_and_pillows(leaf, mats, root, col_leaf)
    obj_midrib = _build_midrib_core(leaf, mats["midrib_core"], root, col_leaf)
    obj_dew = _build_dew_drop(leaf, mats["dew_water"], root, col_leaf)
    obj_chloro, n_chloroplasts = _build_leaf_chloroplasts(leaf, mats["chloroplast"], root, col_leaf, t=time_sec)
    obj_nuc, obj_nl, _, _, _, _ = mcom.build_hero_nucleus_meshes(
        leaf, mats["nucleus"], mats["nucleolus"], root, col_leaf
    )

    lights = _build_leaf_lighting_and_world(leaf, root, col_lights, backlight_ev=backlight_ev)
    cam_obj = mcom.setup_micro_camera("MicroLeafCamera")

    build_s = time.perf_counter() - t0
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    total_polys = sum(len(o.data.polygons) for o in mesh_objs if o.data is not None)

    stats = {
        "stage": "leaf",
        "build_seconds": build_s,
        "cells": len(leaf.cells),
        "chloroplast_instances": n_chloroplasts,
        "mesh_objects": len(mesh_objs),
        "light_objects": len([o for o in bpy.data.objects if o.type == "LIGHT"]),
        "total_objects": len(bpy.data.objects),
        "base_mesh_polygons": total_polys,
    }
    print(
        f"[micro_leaf] Built leaf stage in {build_s:.2f}s | cells={len(leaf.cells):,} | "
        f"chloroplasts={n_chloroplasts:,} | objects={stats['total_objects']} "
        f"(meshes={stats['mesh_objects']}, lights={stats['light_objects']}, "
        f"base_polys={total_polys:,})",
        flush=True,
    )

    return {
        "stage": "leaf",
        "leaf_map": leaf,
        "root": root,
        "camera": cam_obj,
        "materials": mats,
        "backlight_ev": backlight_ev,
        "objects": {
            "walls": obj_walls,
            "middle_lamella": obj_lam,
            "pillows": obj_pillows,
            "midrib": obj_midrib,
            "dew": obj_dew,
            "chloroplasts": obj_chloro,
            "nucleus": obj_nuc,
            "nucleolus": obj_nl,
        },
        "lights": lights,
        "stats": stats,
    }


def _s3(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def leaf_look_curve_values(
    distance_um: float,
    bg_gain: float = 1.0,
    leaf_gain: float = 1.0,
    backlight_ev: float = 0.0,
) -> Dict[str, float]:
    """Pure-math smooth transition curve over 2500 -> 600 um in log distance (and 400 -> 150 um
    into Beat 6), using perceptual log-luminance background mixing so no frame changes mean
    brightness by more than 1.2 points.
    """
    ld = math.log(max(100.0, min(6000.0, distance_um)))
    # Cubic smoothstep over 2500 -> 600 um in log distance (gentle peak slope, zero jump!)
    u_micro = _s3((math.log(2500.0) - ld) / (math.log(2500.0) - math.log(600.0)))
    # Exact log-luminance interpolation across 27:1 macro->micro backdrop ratio (even sRGB step!)
    u_bg = (27.0 ** u_micro - 1.0) / 26.0
    hg = 1.0 - u_micro

    ev_cam = 2.0 ** (0.85 * backlight_ev)
    u_cell = _s3((math.log(400.0) - ld) / (math.log(400.0) - math.log(150.0)))
    cam_str = (0.95 * (1.0 - u_micro) + (0.82 + 0.18 * u_cell) * u_micro) * bg_gain * ev_cam

    # 3x brighter linear leaf backlight at 4000-2500 um (6.80), easing smoothly to 3.40 by 600 um
    # (exact match to cell_150um backlight = 3.40!)
    bl_rad = (6.80 * hg + 3.40 * u_micro) * (1.0 + (leaf_gain - 1.0) * hg) * (2.0 ** backlight_ev)
    return {
        "u_micro": u_micro,
        "u_bg": u_bg,
        "hg": hg,
        "cam_str": cam_str,
        "bl_rad": bl_rad,
    }


def set_leaf_look_for_distance(
    scene_ctx: dict,
    distance_um: float,
    keyframe_at: int | None = None,
) -> None:
    """Smoothly transition leaf appearance over 2500 -> 600 um -> 150 um."""
    look = scene_ctx.get("look", {})
    vals = leaf_look_curve_values(
        distance_um=distance_um,
        bg_gain=float(look.get("bg_gain", 1.0)),
        leaf_gain=float(look.get("leaf_gain", 1.0)),
        backlight_ev=float(scene_ctx.get("backlight_ev", 0.0)),
    )
    u_micro = vals["u_micro"]
    u_bg = vals["u_bg"]
    hg = vals["hg"]
    cam_str = vals["cam_str"]
    bl_rad = vals["bl_rad"]

    world = scene_ctx["lights"]["world"]
    w_nt = world.node_tree
    n_mix = w_nt.nodes.get("MicroBackMix")
    if n_mix is not None:
        n_mix.outputs[0].default_value = u_bg
        if keyframe_at is not None:
            n_mix.outputs[0].keyframe_insert(data_path="default_value", frame=keyframe_at)

    n_str = w_nt.nodes.get("WorldCamStrength")
    if n_str is not None:
        n_str.outputs[0].default_value = cam_str
        if keyframe_at is not None:
            n_str.outputs[0].keyframe_insert(data_path="default_value", frame=keyframe_at)

    pil_mat = scene_ctx["materials"]["cell_pillow"]
    n_hg = pil_mat.node_tree.nodes.get("HandoverGlow")
    if n_hg is not None:
        n_hg.outputs[0].default_value = hg
        if keyframe_at is not None:
            n_hg.outputs[0].keyframe_insert(data_path="default_value", frame=keyframe_at)

    wall_mat = scene_ctx["materials"]["cell_wall"]
    n_hw = wall_mat.node_tree.nodes.get("HandoverWall")
    if n_hw is not None:
        n_hw.outputs[0].default_value = hg
        if keyframe_at is not None:
            n_hw.outputs[0].keyframe_insert(data_path="default_value", frame=keyframe_at)

    lam_mat = scene_ctx["materials"]["middle_lamella"]
    n_ml = lam_mat.node_tree.nodes.get("MicroLamellaMix")
    if n_ml is not None:
        n_ml.outputs[0].default_value = u_micro
        if keyframe_at is not None:
            n_ml.outputs[0].keyframe_insert(data_path="default_value", frame=keyframe_at)

    bl = scene_ctx["lights"]["backlight"]
    mcom.set_disk_light_radiance(bl, bl_rad)
    if keyframe_at is not None:
        bl.data.keyframe_insert(data_path="energy", frame=keyframe_at)

    # Fade dew-drop glossy-only reflectors to 0 by 600 um (dew drop is off-screen <=700 um!)
    # so they never cast pale grey-white specular streaks across cell pillows at 400-150 um!
    dew_glint = scene_ctx["lights"].get("dew_glint")
    if dew_glint is not None:
        mcom.set_disk_light_radiance(dew_glint, 36.0 * hg)
        if keyframe_at is not None:
            dew_glint.data.keyframe_insert(data_path="energy", frame=keyframe_at)
    dew_sky = scene_ctx["lights"].get("dew_sky")
    if dew_sky is not None:
        mcom.set_disk_light_radiance(dew_sky, 2.2 * hg)
        if keyframe_at is not None:
            dew_sky.data.keyframe_insert(data_path="energy", frame=keyframe_at)


def keyframe_leaf_look_window(scene_ctx: dict, frame_int: int) -> None:
    """Keyframe Beat 5 handover look values across [f-1, f, f+1] for motion blur."""
    import path as cam_path
    scene_ctx["lights"]["world"].node_tree.animation_data_clear()
    scene_ctx["materials"]["cell_pillow"].node_tree.animation_data_clear()
    scene_ctx["materials"]["cell_wall"].node_tree.animation_data_clear()
    scene_ctx["materials"]["middle_lamella"].node_tree.animation_data_clear()
    scene_ctx["lights"]["backlight"].data.animation_data_clear()
    if "dew_glint" in scene_ctx["lights"]:
        scene_ctx["lights"]["dew_glint"].data.animation_data_clear()
    if "dew_sky" in scene_ctx["lights"]:
        scene_ctx["lights"]["dew_sky"].data.animation_data_clear()
    for kf in (frame_int - 1, frame_int, frame_int + 1):
        f_clamped = float(max(1, min(cam_path.TOTAL_FRAMES, kf)))
        d_um = cam_path.camera_state(f_clamped).distance_m * 1.0e6
        set_leaf_look_for_distance(scene_ctx, d_um, keyframe_at=kf)
    d_center = cam_path.camera_state(float(max(1, min(cam_path.TOTAL_FRAMES, frame_int)))).distance_m * 1.0e6
    set_leaf_look_for_distance(scene_ctx, d_center, keyframe_at=None)


def leaf_na_for_distance(distance_um: float) -> float:
    """Keep proven Beat 5 macro focus at 1500/400 um, easing cleanly into Beat 6 at 150 um."""
    if distance_um >= 800.0:
        return 0.130
    if distance_um >= 300.0:
        return 0.160
    t = max(0.0, min(1.0, (math.log(distance_um) - math.log(150.0)) / (math.log(300.0) - math.log(150.0))))
    return 0.125 + (0.160 - 0.125) * t


def apply_leaf_camera(scene_ctx: dict, distance_um: float) -> None:
    """Position camera at `distance_um` with smooth handover look & shallow macro DOF."""
    set_leaf_look_for_distance(scene_ctx, distance_um)
    mcom.apply_micro_camera_at_distance(
        cam_obj=scene_ctx["camera"],
        distance_um=distance_um,
        numerical_aperture=leaf_na_for_distance(distance_um),
        focus_offset_um=0.0,
    )


def apply_leaf_frame(scene_ctx: dict, frame: float) -> None:
    """Position camera from src/path.py at exact `frame`."""
    import path as cam_path
    st = cam_path.camera_state(frame)
    d_um = st.distance_m * 1.0e6
    set_leaf_look_for_distance(scene_ctx, d_um)
    mcom.apply_micro_camera_at_frame(
        cam_obj=scene_ctx["camera"],
        frame=frame,
        numerical_aperture=leaf_na_for_distance(d_um),
        focus_offset_um=0.0,
    )
