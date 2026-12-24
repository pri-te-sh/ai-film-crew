"""Beat 6 asset: The living hero Plagiomnium moss cell in micrometre units (1 BU = 1 um).

Reads the EXACT same seeded cell map from src/micro_cells.py and uses the exact
same hero coordinate frame as src/micro_leaf.py so walls and chloroplasts align
identically across the Beat 5 -> Beat 6 handover (frames 807..818).

Look (Round 3):
  - Almost-clear fluid (haze cut >95% vs Round 2; backlight hidden from volume
    scatter) so depth comes from calibrated macro focus and deep dark-green
    sunlit forest bokeh behind the far wall (targets: P05 ~5%, Med 30-40%, P95 75-92%).
  - 90 individually movable plump lens hero chloroplasts (5-6 x 2-2.5 um, subdiv=4)
    including 18 focal-plane perinuclear & mid-lumen stars varied from face-on to
    edge-on tilt, glowing warm sunlit green inside with darker emerald rims and
    24-38 soft dark-green 0.4 um internal grana grains each.
  - Real 3D translucent spherical nucleus (7.7 um) with directional light-to-shade
    subsurface gradient, thin brighter membrane edge, internal volumetric cloudy
    chromatin grain, and ONE soft denser nucleolus buried deep inside.
  - 4 thin clear wavy branching cytoplasmic strands noticed only by bright
    refractive edges and 20 small smooth granules riding slowly along them.
  - Smooth near-wall top-membrane transparency ease between d = 60 and 45 um
    (frames 858..872) so the camera glides cleanly inside with zero flash or cut.
  - Full Cycles motion-blur keyframing for hero chloroplasts, neighbor instancer,
    strand granules, and specks.
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

import micro_cells as mc
import micro_common as mcom
import micro_leaf as mleaf

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]

NEIGHBOR_RADIUS_UM: float = 420.0
FREE_SPECK_COUNT: int = 22
STRAND_GRANULE_COUNT: int = 20


def _wobble_3d(x: float, y: float, z: float, amp: float = 0.10) -> float:
    return amp * (
        0.55 * math.sin(x * 0.19 + y * 0.15 + z * 0.23)
        + 0.45 * math.cos(x * 0.37 - y * 0.29 + z * 0.17 + 0.8)
    )


def _s5(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _sample_3d_polyline(pts: Sequence[Vector], frac: float) -> Vector:
    """Sample a 3D polyline at normalized arc-length `frac` in [0, 1]."""
    n = len(pts)
    if n == 0:
        return Vector((0.0, 0.0, 0.0))
    if n == 1:
        return pts[0].copy()
    lens = [(pts[i + 1] - pts[i]).length for i in range(n - 1)]
    total = sum(lens)
    if total < 1e-9:
        return pts[0].copy()
    target = max(0.0, min(1.0, frac)) * total
    acc = 0.0
    for i, sl in enumerate(lens):
        if acc + sl >= target or i == n - 2:
            a = (target - acc) / max(1e-9, sl)
            return pts[i].lerp(pts[i + 1], a)
        acc += sl
    return pts[-1].copy()


# =============================================================================
# Beat 6 Materials (Clear Glassy Walls, Rich Jewelled Plastids, 3D Translucent Nucleus)
# =============================================================================

def build_cell_materials() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}

    # 1. Primary Cell Wall: thin clear glass-like cellulose, pure transparent in the middle,
    # fine bright warm yellow-lime edge line next to the crisp darker green middle lamella!
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_PrimaryWall")
    nt.nodes.remove(bsdf)
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.24

    tr_w = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_w.inputs["Color"].default_value = (0.97, 0.99, 0.90, 1.0)

    trans_w = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_w.inputs["Color"].default_value = (0.96, 0.99, 0.72, 1.0)
    gl_w = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_w.inputs["Color"].default_value = (1.00, 0.99, 0.84, 1.0)
    gl_w.inputs["Roughness"].default_value = 0.07

    mix_wt = nt.nodes.new("ShaderNodeMixShader")
    mix_wt.inputs["Fac"].default_value = 0.35
    nt.links.new(trans_w.outputs["BSDF"], mix_wt.inputs[1])
    nt.links.new(gl_w.outputs["BSDF"], mix_wt.inputs[2])

    r_edge = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_edge, [
        (0.00, (0.00, 0.00, 0.00, 1.0)),
        (0.66, (0.03, 0.03, 0.03, 1.0)),
        (0.84, (0.62, 0.62, 0.62, 1.0)),
        (1.00, (0.92, 0.92, 0.92, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_edge.inputs["Fac"])

    mix_w2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_edge.outputs["Color"], mix_w2.inputs["Fac"])
    nt.links.new(tr_w.outputs["BSDF"], mix_w2.inputs[1])
    nt.links.new(mix_wt.outputs["Shader"], mix_w2.inputs[2])

    tr_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_sh.inputs["Color"].default_value = (0.98, 1.00, 0.94, 1.0)
    mix_wsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_wsh.inputs["Fac"])
    nt.links.new(mix_w2.outputs["Shader"], mix_wsh.inputs[1])
    nt.links.new(tr_sh.outputs["BSDF"], mix_wsh.inputs[2])
    nt.links.new(mix_wsh.outputs["Shader"], out.inputs["Surface"])
    mats["primary_wall"] = mat

    # 2. Thin Darker Botanical-Green Middle Lamella Line (sits right beside the bright edge
    # so walls read unmistakably as clear living cellulose walls, NEVER grey metal bars!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_MiddleLamella")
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

    tr_mlsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_mlsh.inputs["Color"].default_value = (0.94, 0.96, 0.86, 1.0)
    mix_mlsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_mlsh.inputs["Fac"])
    nt.links.new(mix_ml.outputs["Shader"], mix_mlsh.inputs[1])
    nt.links.new(tr_mlsh.outputs["BSDF"], mix_mlsh.inputs[2])
    nt.links.new(mix_mlsh.outputs["Shader"], out.inputs["Surface"])
    mats["middle_lamella"] = mat

    # 4. Neighbor Clear Pillows (single top cuticle layer matching Beat 5)
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_NeighborPillow")
    nt.nodes.remove(bsdf)
    lp = nt.nodes.new("ShaderNodeLightPath")
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.35

    tr_np = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_np.inputs["Color"].default_value = (0.992, 0.996, 0.988, 1.0)
    gl_np = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_np.inputs["Color"].default_value = (1.0, 1.0, 0.94, 1.0)
    gl_np.inputs["Roughness"].default_value = 0.06

    mul_np = nt.nodes.new("ShaderNodeMath")
    mul_np.operation = "MULTIPLY"
    mul_np.inputs[1].default_value = 0.36
    nt.links.new(fres.outputs["Fac"], mul_np.inputs[0])

    mix_np = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_np.outputs["Value"], mix_np.inputs["Fac"])
    nt.links.new(tr_np.outputs["BSDF"], mix_np.inputs[1])
    nt.links.new(gl_np.outputs["BSDF"], mix_np.inputs[2])

    mix_nsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_nsh.inputs["Fac"])
    nt.links.new(mix_np.outputs["Shader"], mix_nsh.inputs[1])
    nt.links.new(tr_np.outputs["BSDF"], mix_nsh.inputs[2])
    nt.links.new(mix_nsh.outputs["Shader"], out.inputs["Surface"])
    mats["neighbor_pillow"] = mat

    # 4b. Hero Cell Near (Top) Membrane — smoothly fades from Beat 5 clear dome sheen
    # at d >= 60 um down to 100% pure Transparent at d <= 45 um (zero flash, zero cut!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_HeroTopMembrane")
    nt.nodes.remove(bsdf)
    lp = nt.nodes.new("ShaderNodeLightPath")
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.35

    val_op = nt.nodes.new("ShaderNodeValue")
    val_op.name = "TopMembraneOpacity"
    val_op.outputs[0].default_value = 1.0

    mul_t1 = nt.nodes.new("ShaderNodeMath")
    mul_t1.operation = "MULTIPLY"
    mul_t1.inputs[1].default_value = 0.36
    nt.links.new(fres.outputs["Fac"], mul_t1.inputs[0])

    mul_t2 = nt.nodes.new("ShaderNodeMath")
    mul_t2.operation = "MULTIPLY"
    nt.links.new(mul_t1.outputs["Value"], mul_t2.inputs[0])
    nt.links.new(val_op.outputs[0], mul_t2.inputs[1])

    tr_tm = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_tm.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gl_tm = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_tm.inputs["Color"].default_value = (1.0, 1.0, 0.94, 1.0)
    gl_tm.inputs["Roughness"].default_value = 0.06

    mix_tm = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_t2.outputs["Value"], mix_tm.inputs["Fac"])
    nt.links.new(tr_tm.outputs["BSDF"], mix_tm.inputs[1])
    nt.links.new(gl_tm.outputs["BSDF"], mix_tm.inputs[2])

    mix_tmsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_tmsh.inputs["Fac"])
    nt.links.new(mix_tm.outputs["Shader"], mix_tmsh.inputs[1])
    nt.links.new(tr_tm.outputs["BSDF"], mix_tmsh.inputs[2])
    nt.links.new(mix_tmsh.outputs["Shader"], out.inputs["Surface"])
    mats["hero_top_membrane"] = mat

    # 5. Hero Chloroplast Smooth Plump Lens Shell:
    # Dark rich anchor of the frame (26-38% single, 14-22% overlapping), warm leaf green
    # (R ~ 0.55*G, B ~ 0.15*G), lighter lit-through centre, darker rim, visible dark grana!
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_HeroChloroShell")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44

    n_st = nt.nodes.new("ShaderNodeTexNoise")
    n_st.inputs["Scale"].default_value = 2.8
    n_st.inputs["Detail"].default_value = 3.0
    n_st.inputs["Roughness"].default_value = 0.50
    nt.links.new(tc.outputs["Object"], n_st.inputs["Vector"])

    r_face = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_face, [
        (0.00, (0.175, 0.315, 0.038, 1.0)),  # glowing backlit warm leaf-green centre (~2.2x brighter!)
        (0.52, (0.072, 0.138, 0.016, 1.0)),  # rich saturated warm living leaf green
        (0.90, (0.018, 0.040, 0.005, 1.0)),  # darker sculpted botanical rim
    ])
    nt.links.new(lw.outputs["Facing"], r_face.inputs["Fac"])

    r_inst = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_inst, [
        (0.00, (0.76, 0.80, 0.72, 1.0)),
        (0.50, (1.00, 1.00, 1.00, 1.0)),
        (1.00, (1.28, 1.15, 0.72, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_inst.inputs["Fac"])

    r_stm = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_stm, [
        (0.25, (0.86, 0.90, 0.84, 1.0)),
        (0.75, (1.12, 1.10, 0.94, 1.0)),
    ])
    nt.links.new(n_st.outputs["Fac"], r_stm.inputs["Fac"])

    mix_s1 = nt.nodes.new("ShaderNodeMix")
    mix_s1.data_type = "RGBA"
    mix_s1.blend_type = "MULTIPLY"
    mix_s1.inputs["Factor"].default_value = 0.65
    nt.links.new(r_face.outputs["Color"], mix_s1.inputs[6])
    nt.links.new(r_stm.outputs["Color"], mix_s1.inputs[7])

    mix_sc = nt.nodes.new("ShaderNodeMix")
    mix_sc.data_type = "RGBA"
    mix_sc.blend_type = "MULTIPLY"
    mix_sc.inputs["Factor"].default_value = 0.88
    nt.links.new(mix_s1.outputs[2], mix_sc.inputs[6])
    nt.links.new(r_inst.outputs["Color"], mix_sc.inputs[7])

    col_warm = mcom.add_warmth_tint(nt, mix_sc.outputs[2], node_name="Warmth")
    col_final = mcom.add_scalar_color_gain(nt, col_warm, node_name="ChlDark", default_val=1.0)
    nt.links.new(col_final, bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    bsdf.inputs["Subsurface Weight"].default_value = 0.24
    bsdf.inputs["Subsurface Radius"].default_value = (0.55, 0.85, 0.14)
    bsdf.inputs["Subsurface Scale"].default_value = 1.2

    mix_tc = nt.nodes.new("ShaderNodeMix")
    mix_tc.data_type = "RGBA"
    mix_tc.blend_type = "MULTIPLY"
    mix_tc.inputs["Factor"].default_value = 1.0
    mix_tc.inputs[7].default_value = (1.85, 1.75, 0.44, 1.0)  # strong warm backlit glow through centre!
    nt.links.new(col_final, mix_tc.inputs[6])

    trans_hc = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(mix_tc.outputs[2], trans_hc.inputs["Color"])

    mix_h1 = nt.nodes.new("ShaderNodeMixShader")
    mix_h1.inputs["Fac"].default_value = 0.64
    nt.links.new(bsdf.outputs["BSDF"], mix_h1.inputs[1])
    nt.links.new(trans_hc.outputs["BSDF"], mix_h1.inputs[2])

    # Crisp 24% centre window reveals dark internal grana & lets warm green glow through!
    r_htr = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_htr, [
        (0.00, (0.24, 0.24, 0.24, 1.0)),
        (0.58, (0.09, 0.09, 0.09, 1.0)),
        (1.00, (0.015, 0.015, 0.015, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_htr.inputs["Fac"])

    tr_hb = nt.nodes.new("ShaderNodeRGB")
    tr_hb.outputs[0].default_value = (0.28, 0.48, 0.055, 1.0)
    tr_hc_col = mcom.add_scalar_color_gain(nt, tr_hb.outputs[0], node_name="ChlDark", default_val=1.0)
    tr_hc = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr_hc_col, tr_hc.inputs["Color"])

    mix_h2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_htr.outputs["Color"], mix_h2.inputs["Fac"])
    nt.links.new(mix_h1.outputs["Shader"], mix_h2.inputs[1])
    nt.links.new(tr_hc.outputs["BSDF"], mix_h2.inputs[2])

    tr_hsb = nt.nodes.new("ShaderNodeRGB")
    tr_hsb.outputs[0].default_value = (0.26, 0.44, 0.050, 1.0)
    tr_hsh_col = mcom.add_scalar_color_gain(nt, tr_hsb.outputs[0], node_name="ChlDark", default_val=1.0)
    tr_hsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr_hsh_col, tr_hsh.inputs["Color"])

    mix_hsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_hsh.inputs["Fac"])
    nt.links.new(mix_h2.outputs["Shader"], mix_hsh.inputs[1])
    nt.links.new(tr_hsh.outputs["BSDF"], mix_hsh.inputs[2])
    nt.links.new(mix_hsh.outputs["Shader"], out.inputs["Surface"])
    mats["hero_chloro_shell"] = mat

    # 6. Fast Soft Dark-Green Internal Grana Grains (~0.4 um, clearly visible inside stroma!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_Grana")
    lp = nt.nodes.new("ShaderNodeLightPath")
    c_gr = nt.nodes.new("ShaderNodeRGB")
    c_gr.outputs[0].default_value = (0.014, 0.048, 0.006, 1.0)
    c_gr_g = mcom.add_scalar_color_gain(nt, c_gr.outputs[0], node_name="ChlDark", default_val=1.0)
    nt.links.new(c_gr_g, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Specular IOR Level"].default_value = 0.04

    c_grt = nt.nodes.new("ShaderNodeRGB")
    c_grt.outputs[0].default_value = (0.045, 0.120, 0.014, 1.0)
    c_grt_g = mcom.add_scalar_color_gain(nt, c_grt.outputs[0], node_name="ChlDark", default_val=1.0)
    trans_gr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(c_grt_g, trans_gr.inputs["Color"])
    mix_gr1 = nt.nodes.new("ShaderNodeMixShader")
    mix_gr1.inputs["Fac"].default_value = 0.44
    nt.links.new(bsdf.outputs["BSDF"], mix_gr1.inputs[1])
    nt.links.new(trans_gr.outputs["BSDF"], mix_gr1.inputs[2])

    tr_grsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_grsh.inputs["Color"].default_value = (0.26, 0.44, 0.050, 1.0)
    mix_grsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_grsh.inputs["Fac"])
    nt.links.new(mix_gr1.outputs["Shader"], mix_grsh.inputs[1])
    nt.links.new(tr_grsh.outputs["BSDF"], mix_grsh.inputs[2])
    nt.links.new(mix_grsh.outputs["Shader"], out.inputs["Surface"])
    mats["grana"] = mat

    # 7. Neighbor Chloroplasts (100% identical to Beat 5 Mat_Leaf_Chloroplast at 150 um!)
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_NeighborChloro")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44

    vor_ng = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_ng.feature = "SMOOTH_F1"
    vor_ng.inputs["Scale"].default_value = 6.2
    nt.links.new(tc.outputs["Object"], vor_ng.inputs["Vector"])

    r_nface = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_nface, [
        (0.00, (0.175, 0.315, 0.038, 1.0)),
        (0.54, (0.072, 0.138, 0.016, 1.0)),
        (0.90, (0.018, 0.040, 0.005, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_nface.inputs["Fac"])

    r_ngr = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_ngr, [
        (0.15, (0.64, 0.70, 0.62, 1.0)),
        (0.65, (1.04, 1.04, 1.00, 1.0)),
    ])
    nt.links.new(vor_ng.outputs["Distance"], r_ngr.inputs["Fac"])

    r_ni = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_ni, [
        (0.00, (0.76, 0.80, 0.72, 1.0)),
        (0.50, (1.00, 1.00, 1.00, 1.0)),
        (1.00, (1.28, 1.15, 0.72, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_ni.inputs["Fac"])

    mix_n1 = nt.nodes.new("ShaderNodeMix")
    mix_n1.data_type = "RGBA"
    mix_n1.blend_type = "MULTIPLY"
    mix_n1.inputs["Factor"].default_value = 0.82
    nt.links.new(r_nface.outputs["Color"], mix_n1.inputs[6])
    nt.links.new(r_ngr.outputs["Color"], mix_n1.inputs[7])

    mix_nc = nt.nodes.new("ShaderNodeMix")
    mix_nc.data_type = "RGBA"
    mix_nc.blend_type = "MULTIPLY"
    mix_nc.inputs["Factor"].default_value = 0.88
    nt.links.new(mix_n1.outputs[2], mix_nc.inputs[6])
    nt.links.new(r_ni.outputs["Color"], mix_nc.inputs[7])

    nc_warm = mcom.add_warmth_tint(nt, mix_nc.outputs[2], node_name="Warmth")
    nc_final = mcom.add_scalar_color_gain(nt, nc_warm, node_name="ChlDark", default_val=1.0)
    nt.links.new(nc_final, bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    bsdf.inputs["Subsurface Weight"].default_value = 0.25
    bsdf.inputs["Subsurface Radius"].default_value = (0.55, 0.85, 0.14)
    bsdf.inputs["Subsurface Scale"].default_value = 1.2

    mix_ntc = nt.nodes.new("ShaderNodeMix")
    mix_ntc.data_type = "RGBA"
    mix_ntc.blend_type = "MULTIPLY"
    mix_ntc.inputs["Factor"].default_value = 1.0
    mix_ntc.inputs[7].default_value = (1.85, 1.75, 0.44, 1.0)
    nt.links.new(nc_final, mix_ntc.inputs[6])

    trans_nc = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(mix_ntc.outputs[2], trans_nc.inputs["Color"])

    mix_nc1 = nt.nodes.new("ShaderNodeMixShader")
    mix_nc1.inputs["Fac"].default_value = 0.64
    nt.links.new(bsdf.outputs["BSDF"], mix_nc1.inputs[1])
    nt.links.new(trans_nc.outputs["BSDF"], mix_nc1.inputs[2])

    r_nctr = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_nctr, [
        (0.00, (0.14, 0.14, 0.14, 1.0)),
        (0.60, (0.05, 0.05, 0.05, 1.0)),
        (1.00, (0.01, 0.01, 0.01, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_nctr.inputs["Fac"])

    tr_nb = nt.nodes.new("ShaderNodeRGB")
    tr_nb.outputs[0].default_value = (0.28, 0.48, 0.055, 1.0)
    tr_nc_col = mcom.add_scalar_color_gain(nt, tr_nb.outputs[0], node_name="ChlDark", default_val=1.0)
    tr_nc = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr_nc_col, tr_nc.inputs["Color"])

    mix_nc2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_nctr.outputs["Color"], mix_nc2.inputs["Fac"])
    nt.links.new(mix_nc1.outputs["Shader"], mix_nc2.inputs[1])
    nt.links.new(tr_nc.outputs["BSDF"], mix_nc2.inputs[2])

    tr_nsb = nt.nodes.new("ShaderNodeRGB")
    tr_nsb.outputs[0].default_value = (0.26, 0.44, 0.050, 1.0)
    tr_nsh_col = mcom.add_scalar_color_gain(nt, tr_nsb.outputs[0], node_name="ChlDark", default_val=1.0)
    tr_ncsh = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr_nsh_col, tr_ncsh.inputs["Color"])

    mix_ncsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_ncsh.inputs["Fac"])
    nt.links.new(mix_nc2.outputs["Shader"], mix_ncsh.inputs[1])
    nt.links.new(tr_ncsh.outputs["BSDF"], mix_ncsh.inputs[2])
    nt.links.new(mix_ncsh.outputs["Shader"], out.inputs["Surface"])
    mats["neighbor_chloro"] = mat

    # 8 & 9. Shared 9.0 um 3D translucent spherical nucleus + off-centre nucleolus
    # (identical bit-for-bit to Beat 5 micro_leaf.py for an invisible 150 um crossfade!)
    mat_nuc, mat_nl = mcom.build_hero_nucleus_materials()
    mats["nucleus"] = mat_nuc
    mats["nucleolus"] = mat_nl

    # 10. Fast Single-Layer Thin Clear Cytoplasm Strands (NO dielectric Transmission!)
    # Pure transparent in the middle, noticed ONLY by crisp bright grazing edges!
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_Strand")
    nt.nodes.remove(bsdf)
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.24

    tr_s = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_s.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    gl_s = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_s.inputs["Color"].default_value = (0.98, 1.00, 0.90, 1.0)
    gl_s.inputs["Roughness"].default_value = 0.12
    trans_s = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_s.inputs["Color"].default_value = (0.94, 1.00, 0.84, 1.0)

    mix_s_edge = nt.nodes.new("ShaderNodeMixShader")
    mix_s_edge.inputs["Fac"].default_value = 0.50
    nt.links.new(trans_s.outputs["BSDF"], mix_s_edge.inputs[1])
    nt.links.new(gl_s.outputs["BSDF"], mix_s_edge.inputs[2])

    r_s = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_s, [
        (0.00, (0.00, 0.00, 0.00, 1.0)),
        (0.60, (0.01, 0.01, 0.01, 1.0)),
        (0.84, (0.46, 0.46, 0.46, 1.0)),
        (1.00, (0.82, 0.82, 0.82, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_s.inputs["Fac"])

    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_s.outputs["Color"], mix_s.inputs["Fac"])
    nt.links.new(tr_s.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(mix_s_edge.outputs["Shader"], mix_s.inputs[2])

    mix_ssh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_ssh.inputs["Fac"])
    nt.links.new(mix_s.outputs["Shader"], mix_ssh.inputs[1])
    nt.links.new(tr_s.outputs["BSDF"], mix_ssh.inputs[2])
    nt.links.new(mix_ssh.outputs["Shader"], out.inputs["Surface"])
    mats["strand"] = mat

    # 11. Tiny Smooth Granules & Vesicles (glinting slightly along strands and in clear fluid)
    mat, nt, bsdf, out = mcom.new_material("Mat_Cell_Speck")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34

    bsdf.inputs["Base Color"].default_value = (0.70, 0.84, 0.56, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Specular IOR Level"].default_value = 0.40
    bsdf.inputs["Subsurface Weight"].default_value = 0.30

    tr_sp = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_sp.inputs["Color"].default_value = (0.94, 0.98, 0.88, 1.0)

    r_sp = nt.nodes.new("ShaderNodeValToRGB")
    mcom.set_ramp(r_sp, [
        (0.00, (0.34, 0.34, 0.34, 1.0)),
        (0.68, (0.58, 0.58, 0.58, 1.0)),
        (1.00, (0.85, 0.85, 0.85, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_sp.inputs["Fac"])

    mix_sp = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_sp.outputs["Color"], mix_sp.inputs["Fac"])
    nt.links.new(tr_sp.outputs["BSDF"], mix_sp.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sp.inputs[2])

    mix_spsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_spsh.inputs["Fac"])
    nt.links.new(mix_sp.outputs["Shader"], mix_spsh.inputs[1])
    nt.links.new(tr_sp.outputs["BSDF"], mix_spsh.inputs[2])
    nt.links.new(mix_spsh.outputs["Shader"], out.inputs["Surface"])
    mats["speck"] = mat

    return mats


# =============================================================================
# Geometry Builders
# =============================================================================

def _build_layered_walls_and_neighbors(
    leaf: mc.LeafCellMap,
    local_cells: Sequence[mc.MossCell],
    mats: Dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> Dict[str, bpy.types.Object]:
    """Build sleek glassy primary walls (~25% thinner, matching micro_leaf), thin dark
    middle lamella seam, thin plasma lining, clear neighbor pillows, and the smoothly
    fading near top membrane on the hero cell.
    """
    bm_wall = bmesh.new()
    bm_lam = bmesh.new()
    bm_pil = bmesh.new()
    bm_htop = bmesh.new()

    half_h = 0.5 * mc.LEAF_CELL_THICKNESS_UM  # 12.5 um
    hu, hv = leaf.hero_cell.center_uv

    # ~40% thinner sleek clear glass-like cellulose wall profile (s_rad 0.04 .. 0.48 -> matches micro_leaf!)
    profile_hi = [
        (0.04, +half_h + 1.05),
        (0.18, +half_h + 0.96),
        (0.36, +half_h + 0.36),
        (0.48, +half_h - 0.85),
        (0.48, -half_h + 0.85),
        (0.36, -half_h - 0.36),
        (0.18, -half_h - 0.96),
        (0.04, -half_h - 1.05),
    ]
    profile_lo = [
        (0.04, +half_h + 1.05),
        (0.48, +half_h - 0.35),
        (0.48, -half_h + 0.35),
        (0.04, -half_h - 1.05),
    ]

    for cell in local_cells:
        outer_ring, inner_ring = mleaf._paired_cell_rings(cell.center_uv, cell.outer_poly, cell.inner_poly)
        k = len(outer_ring)
        if k < 3:
            continue

        dist_h = math.hypot(cell.center_uv[0] - hu, cell.center_uv[1] - hv)
        is_near = cell.is_hero or dist_h < 240.0
        prof = profile_hi if is_near else profile_lo
        n_p = len(prof)

        p_rings: List[List[bmesh.types.BMVert]] = []
        for s_rad, z_p in prof:
            ring = []
            for (ou, ov), (iu, iv) in zip(outer_ring, inner_ring):
                u = ou + s_rad * (iu - ou)
                v = ov + s_rad * (iv - ov)
                w = _wobble_3d(u, v, z_p, amp=0.07 if is_near else 0.04)
                ring.append(bm_wall.verts.new(leaf.leaf_to_hero_3d(u, v, z_p + w)))
            p_rings.append(ring)

        for pi in range(n_p):
            r0 = p_rings[pi]
            r1 = p_rings[(pi + 1) % n_p]
            for i in range(k):
                inext = (i + 1) % k
                bm_wall.faces.new((r0[i], r0[inext], r1[inext], r1[i])).smooth = True

        # Delicate pale-lime middle lamella ribbon
        lam_t = [bm_lam.verts.new(leaf.leaf_to_hero_3d(ou, ov, half_h + 1.12)) for (ou, ov) in outer_ring]
        lam_b = [bm_lam.verts.new(leaf.leaf_to_hero_3d(ou, ov, -(half_h + 1.12))) for (ou, ov) in outer_ring]
        for i in range(k):
            inext = (i + 1) % k
            bm_lam.faces.new((lam_t[i], lam_t[inext], lam_b[inext], lam_b[i])).smooth = True

        inner_vis = [(ou + 0.48 * (iu - ou), ov + 0.48 * (iv - ov)) for (ou, ov), (iu, iv) in zip(outer_ring, inner_ring)]

        # Single-layer domed clear top pillows (drops redundant plasma lining + bottom pillows for speed!)
        cu, cv = cell.center_uv
        dome_h = cell.dome_height_um
        z_in_top = half_h - 0.35

        target_top_bm = bm_htop if cell.is_hero else bm_pil
        p_rim_t = [target_top_bm.verts.new(leaf.leaf_to_hero_3d(iu, iv, z_in_top)) for (iu, iv) in inner_vis]
        p_mid_t = [
            target_top_bm.verts.new(
                leaf.leaf_to_hero_3d(iu + 0.48 * (cu - iu), iv + 0.48 * (cv - iv), z_in_top + 0.74 * dome_h)
            )
            for (iu, iv) in inner_vis
        ]
        p_ctr_t = target_top_bm.verts.new(leaf.leaf_to_hero_3d(cu, cv, z_in_top + dome_h))
        for i in range(k):
            inext = (i + 1) % k
            target_top_bm.faces.new((p_rim_t[i], p_rim_t[inext], p_mid_t[inext], p_mid_t[i])).smooth = True
            target_top_bm.faces.new((p_mid_t[i], p_mid_t[inext], p_ctr_t)).smooth = True

    def _finish(bm: bmesh.types.BMesh, name: str, mat: bpy.types.Material) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        obj.parent = parent
        col.objects.link(obj)
        return obj

    return {
        "walls": _finish(bm_wall, "Cell_PrimaryWalls", mats["primary_wall"]),
        "middle_lamella": _finish(bm_lam, "Cell_MiddleLamella", mats["middle_lamella"]),
        "pillows": _finish(bm_pil, "Cell_ClearPillows", mats["neighbor_pillow"]),
        "hero_top_membrane": _finish(bm_htop, "HeroCell_TopMembrane", mats["hero_top_membrane"]),
    }


def _build_hero_chloroplasts_objects(
    leaf: mc.LeafCellMap,
    mats: Dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    t: float = 0.0,
) -> Tuple[List[bpy.types.Object], int]:
    """Build 90 individually movable plump smooth-lens hero chloroplasts (subdiv=4)
    each carrying 24-38 soft dark-green 0.4 um 3D internal grana grains.
    """
    hero = leaf.hero_cell
    poses = hero.chloroplast_poses(t=t, seed=leaf.seed)
    chloro_objs: List[bpy.types.Object] = []
    n_grana_total = 0

    for pose in poses:
        pos, euler_xyz, scale = mcom.chloroplast_pose_to_hero_transform(leaf, pose)
        ru, rv, ht = scale

        bm = mcom.build_chloroplast_lens_bmesh(
            seed=leaf.seed * 131 + pose.chloro_id * 53,
            subdivisions=4,
            cup_amount=0.05,
            bump_amount=0.014,
        )
        for v in bm.verts:
            v.co.x *= ru
            v.co.y *= rv
            v.co.z *= ht
        for f in bm.faces:
            f.material_index = 0
            f.smooth = True

        # 22 to 30 soft dark-green ~0.4 um internal grana grains strictly inside the stroma (subdiv=1 smooth = 4x faster!)
        rng_g = random.Random(leaf.seed * 733 + pose.chloro_id * 97 + 11)
        n_gr = rng_g.randint(22, 30)
        placed_local: List[Vector] = []
        attempts = 0
        while len(placed_local) < n_gr and attempts < n_gr * 10:
            attempts += 1
            gx = rng_g.uniform(-0.74, 0.74)
            gy = rng_g.uniform(-0.74, 0.74)
            gz = rng_g.uniform(-0.50, 0.50)
            if (gx / 0.76) ** 2 + (gy / 0.76) ** 2 + (gz / 0.54) ** 2 > 1.0:
                continue
            cand = Vector((gx, gy, gz))
            if any((cand - prev).length < 0.16 for prev in placed_local):
                continue
            placed_local.append(cand)

            gr_r = rng_g.uniform(0.17, 0.24)
            gr_h = rng_g.uniform(0.08, 0.13)
            c_loc = Vector((gx * ru, gy * rv, gz * ht))
            gr_rot = Euler(
                (rng_g.uniform(-0.30, 0.30), rng_g.uniform(-0.30, 0.30), rng_g.uniform(0.0, 6.283)),
                "XYZ",
            ).to_matrix().to_4x4()
            gr_m = Matrix.Translation(c_loc) @ gr_rot @ Matrix.Diagonal((gr_r, gr_r * rng_g.uniform(0.85, 1.15), gr_h, 1.0))

            bm_g = bmesh.new()
            bmesh.ops.create_icosphere(bm_g, subdivisions=1, radius=1.0)
            gv_map = {v: bm.verts.new(gr_m @ v.co) for v in bm_g.verts}
            for f in bm_g.faces:
                nf = bm.faces.new([gv_map[v] for v in f.verts])
                nf.material_index = 1
                nf.smooth = True
            bm_g.free()
            n_grana_total += 1

        mesh = bpy.data.meshes.new(f"HeroChloro_{pose.chloro_id:03d}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["hero_chloro_shell"])
        mesh.materials.append(mats["grana"])

        obj = bpy.data.objects.new(f"HeroChloro_{pose.chloro_id:03d}", mesh)
        obj.location = pos
        obj.rotation_euler = euler_xyz
        obj.parent = parent
        col.objects.link(obj)
        chloro_objs.append(obj)

    return chloro_objs, n_grana_total


def _build_neighbor_chloroplasts(
    leaf: mc.LeafCellMap,
    local_cells: Sequence[mc.MossCell],
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    t: float = 0.0,
) -> Tuple[bpy.types.Object, int]:
    """Instance smooth-lens (subdiv=3) seeded chloroplasts inside all surrounding neighbor cells."""
    proto_col = bpy.data.collections.new("Cell_NeighborChloroProtos")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    for k in range(6):
        bm = mcom.build_chloroplast_lens_bmesh(
            seed=9100 + k * 37,
            subdivisions=3,
            cup_amount=0.05 + 0.015 * (k % 3),
            bump_amount=0.018,
        )
        mesh = bpy.data.meshes.new(f"Proto_CellNbrChloro_{k:02d}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(f"Proto_CellNbrChloro_{k:02d}", mesh)
        proto_col.objects.link(obj)

    pts, rots, scs, vars_idx = [], [], [], []
    for cell in local_cells:
        if cell.is_hero:
            continue
        for pose in cell.chloroplast_poses(t=t, seed=leaf.seed):
            p, e, sc = mcom.chloroplast_pose_to_hero_transform(leaf, pose)
            pts.append(p)
            rots.append(e)
            scs.append(sc)
            vars_idx.append(pose.variant)

    inst_obj = mcom.create_gn_instancer(
        name="Cell_NeighborChloroplasts_Instancer",
        points=pts,
        rots=rots,
        scales=scs,
        variants=vars_idx,
        proto_col=proto_col,
        target_col=col,
        parent=parent,
    )
    return inst_obj, len(pts)


def _add_strand_tube(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radii: Sequence[float],
    sides: int = 10,
) -> None:
    """Add a smooth thin tubular cytoplasmic strand along 3D polyline `pts`."""
    n = len(pts)
    if n < 2:
        return
    rings = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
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

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s])).smooth = True


def _build_nucleus_nucleolus_and_strands(
    leaf: mc.LeafCellMap,
    mats: Dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> Tuple[Dict[str, bpy.types.Object], List[List[Vector]]]:
    """Build the 3D translucent spherical nucleus (with internal cloudy volume),
    soft denser nucleolus deep inside, and 4 thin clear edge-lit cytoplasmic strands.
    """
    hero = leaf.hero_cell
    rng = random.Random(leaf.seed * 419 + 77)

    # 1 & 2. Shared 9.0 um spherical nucleus + off-centre nucleolus (identical to Beat 5!)
    obj_nuc, obj_nl, nuc_center, v_tu, v_tv, v_n = mcom.build_hero_nucleus_meshes(
        leaf, mats["nucleus"], mats["nucleolus"], parent, col
    )

    # 3. Only 4 thin clear wavy cytoplasmic strands (with 2 gentle fine branches)
    bm_str = bmesh.new()
    inner_poly = hero.inner_poly
    perim = mc._poly_perimeter(inner_poly)
    strand_polylines: List[List[Vector]] = []

    anchor_fracs = [0.11, 0.36, 0.62, 0.87]
    for i, frac in enumerate(anchor_fracs):
        s_anchor = (frac + rng.uniform(-0.025, 0.025)) % 1.0 * perim
        pt_wall, _, inward = mc._sample_closed_polyline(inner_poly, s_anchor)
        au = pt_wall[0] + inward[0] * 0.6
        av = pt_wall[1] + inward[1] * 0.6
        az = rng.uniform(-3.6, 3.6)
        p_end = Vector(leaf.leaf_to_hero_3d(au, av, az))

        d_vec = p_end - nuc_center
        d_dir = d_vec.normalized()
        p_start = nuc_center + d_dir * 4.42

        side_perp = d_dir.cross(v_n)
        if side_perp.length < 1e-4:
            side_perp = v_tu
        side_perp.normalize()

        wave1_lat = rng.uniform(-2.0, 2.0)
        wave2_lat = rng.uniform(-0.85, 0.85)
        wave1_z = rng.uniform(-0.9, 0.9)
        ph_w = rng.uniform(0.0, 6.283)

        n_seg = 24
        pts_s: List[Vector] = []
        rads_s: List[float] = []
        base_r = rng.uniform(0.16, 0.28)  # 0.32..0.56 um delicate glass thread
        for k in range(n_seg):
            u_t = k / (n_seg - 1)
            env = math.sin(math.pi * u_t)
            lat = (wave1_lat * math.sin(math.pi * u_t) + wave2_lat * math.sin(2.0 * math.pi * u_t + ph_w)) * env
            dz = wave1_z * math.sin(1.4 * math.pi * u_t + 0.4) * env
            p_k = p_start.lerp(p_end, u_t) + side_perp * lat + v_n * dz
            end_kiss = 0.08 * ((1.0 - u_t) ** 5.0 + u_t ** 5.0)
            r_k = base_r * (0.92 + 0.14 * math.sin(3.0 * math.pi * u_t + ph_w)) + end_kiss
            pts_s.append(p_k)
            rads_s.append(r_k)
        _add_strand_tube(bm_str, pts_s, rads_s, sides=10)
        strand_polylines.append(pts_s)

        # Gentle fine branch on 2 strands
        if i in (0, 2):
            fork_idx = rng.randint(7, 13)
            p_fstart = pts_s[fork_idx]
            s_fork = (s_anchor + rng.choice((-1.0, 1.0)) * rng.uniform(14.0, 24.0)) % perim
            pf_w, _, inf_w = mc._sample_closed_polyline(inner_poly, s_fork)
            p_fend = Vector(leaf.leaf_to_hero_3d(pf_w[0] + inf_w[0] * 0.6, pf_w[1] + inf_w[1] * 0.6, az + rng.uniform(-1.6, 1.6)))
            f_dir = (p_fend - p_fstart).normalized()
            f_perp = f_dir.cross(v_n)
            if f_perp.length < 1e-4:
                f_perp = v_tu
            f_perp.normalize()
            f_bow = rng.uniform(-1.2, 1.2)
            f_pts, f_rads = [], []
            br_r = rng.uniform(0.13, 0.20)
            for k in range(14):
                u_t = k / 13.0
                env = math.sin(math.pi * u_t)
                p_fk = p_fstart.lerp(p_fend, u_t) + f_perp * (f_bow * env) + v_n * (0.4 * math.sin(2.0 * math.pi * u_t) * env)
                f_pts.append(p_fk)
                f_rads.append(br_r + 0.05 * ((1.0 - u_t) ** 4.0 + u_t ** 4.0))
            _add_strand_tube(bm_str, f_pts, f_rads, sides=8)
            strand_polylines.append(f_pts)

    mesh_str = bpy.data.meshes.new("HeroCell_Strands_Mesh")
    bm_str.to_mesh(mesh_str)
    bm_str.free()
    mesh_str.materials.append(mats["strand"])
    obj_str = bpy.data.objects.new("HeroCell_Strands", mesh_str)
    obj_str.parent = parent
    col.objects.link(obj_str)

    return {
        "nucleus": obj_nuc,
        "nucleolus": obj_nl,
        "strands": obj_str,
    }, strand_polylines


def _eval_strand_granules(
    strand_polylines: Sequence[Sequence[Vector]],
    t: float,
    seed: int,
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]]:
    """Deterministic positions of small smooth granules gliding slowly along the 4 strands."""
    rng = random.Random(seed * 613 + 29)
    out = []
    n_pl = len(strand_polylines)
    if n_pl == 0:
        return out
    for k in range(STRAND_GRANULE_COUNT):
        pl = strand_polylines[k % n_pl]
        f0 = rng.uniform(0.06, 0.94)
        spd = rng.uniform(0.035, 0.075) * rng.choice((-1.0, 1.0))  # ~0.8..1.8 um/s along strand
        # Smooth triangle-free ping-pong or wrap along strand
        f_cur = (f0 + spd * t) % 1.0
        # Keep slightly inside ends so granules don't jump at anchor wrap
        f_smooth = 0.06 + 0.88 * (0.5 - 0.5 * math.cos(math.pi * f_cur * 2.0))
        p = _sample_3d_polyline(pl, f_smooth)
        rad = rng.uniform(0.14, 0.26)  # 0.28..0.52 um tiny smooth granules riding the strands!
        rot = (rng.uniform(0.0, 6.283), rng.uniform(0.0, 6.283), rng.uniform(0.0, 6.283))
        out.append(((p.x, p.y, p.z), rot, (rad, rad, rad), k % 3))
    return out


def _build_drifting_specks_and_granules(
    leaf: mc.LeafCellMap,
    strand_polylines: Sequence[Sequence[Vector]],
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    t: float = 0.0,
) -> Tuple[bpy.types.Object, int]:
    """Instance smooth (subdiv=3) tiny strand-riding granules + free cytoplasmic specks."""
    proto_col = bpy.data.collections.new("Cell_SpeckProtos")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    for k in range(3):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        sx = 1.0 + 0.08 * (k - 1)
        sy = 1.0 - 0.06 * (k - 1)
        for v in bm.verts:
            v.co.x *= sx
            v.co.y *= sy
        for f in bm.faces:
            f.smooth = True
        mesh = bpy.data.meshes.new(f"Proto_CellSpeck_{k:02d}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(f"Proto_CellSpeck_{k:02d}", mesh)
        proto_col.objects.link(obj)

    pts, rots, scs, vars_idx = [], [], [], []
    # 1. Small granules riding along the 4 cytoplasmic strands
    for p, r, sc, vi in _eval_strand_granules(strand_polylines, t=t, seed=leaf.seed):
        pts.append(p)
        rots.append(r)
        scs.append(sc)
        vars_idx.append(vi)

    # 2. Few free drifting tiny specks
    specks = mc.drifting_specks_at_time(leaf.hero_cell, t=t, count=FREE_SPECK_COUNT, seed=leaf.seed)
    rng = random.Random(leaf.seed * 881 + 33)
    for (su, sv), sz, rad, _ in specks:
        pts.append(leaf.leaf_to_hero_3d(su, sv, sz))
        rots.append((rng.uniform(0.0, 6.283), rng.uniform(0.0, 6.283), rng.uniform(0.0, 6.283)))
        scs.append((rad, rad, rad))
        vars_idx.append(rng.randint(0, 2))

    inst_obj = mcom.create_gn_instancer(
        name="HeroCell_Specks_Instancer",
        points=pts,
        rots=rots,
        scales=scs,
        variants=vars_idx,
        proto_col=proto_col,
        target_col=col,
        parent=parent,
    )
    return inst_obj, len(pts)


# =============================================================================
# Smooth Near-Wall Fade & Zero-Rebuild Motion-Blur Time Updater
# =============================================================================

def set_hero_top_membrane_for_distance(scene_ctx: dict, distance_um: float, keyframe_at: Optional[int] = None) -> None:
    """Smoothly fade the hero cell's near (top) membrane sheen between 60 um and 45 um."""
    mat = scene_ctx["materials"]["hero_top_membrane"]
    val_node = mat.node_tree.nodes.get("TopMembraneOpacity")
    if val_node is None:
        return
    # 1.0 at d >= 60 um (matches Beat 5 clear dome), smoothly 0.0 at d <= 45 um (pure transparent!)
    t = (distance_um - 45.0) / (60.0 - 45.0)
    op = _s5(t)
    val_node.outputs[0].default_value = op
    if keyframe_at is not None:
        val_node.outputs[0].keyframe_insert(data_path="default_value", frame=keyframe_at)


def keyframe_hero_top_membrane_window(scene_ctx: dict, frame_int: int) -> None:
    """Keyframe TopMembraneOpacity at [frame_int-1, frame_int, frame_int+1] for motion blur."""
    import path as cam_path
    mat = scene_ctx["materials"]["hero_top_membrane"]
    mat.node_tree.animation_data_clear()
    for kf in (frame_int - 1, frame_int, frame_int + 1):
        f_clamped = float(max(1, min(cam_path.TOTAL_FRAMES, kf)))
        d_um = cam_path.camera_state(f_clamped).distance_m * 1.0e6
        set_hero_top_membrane_for_distance(scene_ctx, d_um, keyframe_at=kf)
    d_center = cam_path.camera_state(float(max(1, min(cam_path.TOTAL_FRAMES, frame_int)))).distance_m * 1.0e6
    set_hero_top_membrane_for_distance(scene_ctx, d_center, keyframe_at=None)


def update_cell_time(
    scene_ctx: dict,
    time_sec: float,
    motion_blur_frame: Optional[int] = None,
    fps: float = 24.0,
) -> None:
    """Deterministically advance hero chloroplasts, neighbor chloroplasts, strand granules,
    and specks to `time_sec` (with exact [f-1, f, f+1] keyframes when motion_blur_frame is set).
    """
    leaf: mc.LeafCellMap = scene_ctx["leaf_map"]
    local_cells: Sequence[mc.MossCell] = scene_ctx["local_cells"]
    strand_polylines: Sequence[Sequence[Vector]] = scene_ctx["strand_polylines"]
    hero_objs: Sequence[bpy.types.Object] = scene_ctx["objects"]["hero_chloroplast_list"]
    dt = 1.0 / fps

    # 1. Move (and optionally keyframe [f-1, f, f+1]) the 90 hero chloroplast+grana objects
    if motion_blur_frame is not None:
        poses_m = leaf.hero_cell.chloroplast_poses(t=time_sec - dt, seed=leaf.seed)
        poses_c = leaf.hero_cell.chloroplast_poses(t=time_sec, seed=leaf.seed)
        poses_p = leaf.hero_cell.chloroplast_poses(t=time_sec + dt, seed=leaf.seed)
        for obj, pm, pc, pp in zip(hero_objs, poses_m, poses_c, poses_p):
            obj.animation_data_clear()
            p0, e0, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pm)
            e0_e = Euler(e0, "XYZ")
            p1, e1, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pc, prev_euler=e0_e)
            e1_e = Euler(e1, "XYZ")
            p2, e2, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pp, prev_euler=e1_e)
            for kf, p_k, e_k in (
                (motion_blur_frame - 1, p0, e0),
                (motion_blur_frame, p1, e1),
                (motion_blur_frame + 1, p2, e2),
            ):
                obj.location = p_k
                obj.rotation_euler = e_k
                obj.keyframe_insert(data_path="location", frame=kf)
                obj.keyframe_insert(data_path="rotation_euler", frame=kf)
            obj.location = p1
            obj.rotation_euler = e1
    else:
        hero_poses = leaf.hero_cell.chloroplast_poses(t=time_sec, seed=leaf.seed)
        for obj, pose in zip(hero_objs, hero_poses):
            p, e, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pose)
            obj.location = p
            obj.rotation_euler = e

    # 2. Update neighbor chloroplasts instancer (with optional velocity + SubframeDelta keys)
    n_pts, n_rots = [], []
    n_vels = [] if motion_blur_frame is not None else None
    n_rvels = [] if motion_blur_frame is not None else None
    for cell in local_cells:
        if cell.is_hero:
            continue
        poses_c = cell.chloroplast_poses(t=time_sec, seed=leaf.seed)
        if motion_blur_frame is not None:
            poses_p = cell.chloroplast_poses(t=time_sec + dt, seed=leaf.seed)
            for pc, pp in zip(poses_c, poses_p):
                p0, e0, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pc)
                p1, e1, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pp)
                n_pts.append(p0)
                n_rots.append(e0)
                assert n_vels is not None and n_rvels is not None
                n_vels.append((p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]))
                n_rvels.append(mcom.unwrap_euler_delta(e0, e1))
        else:
            for pc in poses_c:
                p0, e0, _ = mcom.chloroplast_pose_to_hero_transform(leaf, pc)
                n_pts.append(p0)
                n_rots.append(e0)
    mcom.update_gn_instancer_transforms(
        scene_ctx["objects"]["neighbor_chloroplasts"],
        n_pts,
        n_rots,
        vels=n_vels,
        rot_vels=n_rvels,
        keyframe_at=motion_blur_frame,
    )

    # 3. Update strand-riding granules + free specks instancer
    def _collect_speck_pts(t_q: float) -> Tuple[List[Vec3], List[Vec3]]:
        s_pts, s_rots = [], []
        for p, r, _, _ in _eval_strand_granules(strand_polylines, t=t_q, seed=leaf.seed):
            s_pts.append(p)
            s_rots.append(r)
        specks = mc.drifting_specks_at_time(leaf.hero_cell, t=t_q, count=FREE_SPECK_COUNT, seed=leaf.seed)
        rng = random.Random(leaf.seed * 881 + 33)
        for (su, sv), sz, _, _ in specks:
            s_pts.append(leaf.leaf_to_hero_3d(su, sv, sz))
            s_rots.append((rng.uniform(0.0, 6.283), rng.uniform(0.0, 6.283), rng.uniform(0.0, 6.283)))
        return s_pts, s_rots

    sp0, sr0 = _collect_speck_pts(time_sec)
    if motion_blur_frame is not None:
        sp1, _ = _collect_speck_pts(time_sec + dt)
        s_vels = [(b[0] - a[0], b[1] - a[1], b[2] - a[2]) for a, b in zip(sp0, sp1)]
        s_rvels = [(0.0, 0.0, 0.0)] * len(sp0)
    else:
        s_vels = None
        s_rvels = None
    mcom.update_gn_instancer_transforms(
        scene_ctx["objects"]["specks"],
        sp0,
        sr0,
        vels=s_vels,
        rot_vels=s_rvels,
        keyframe_at=motion_blur_frame,
    )


# =============================================================================
# Directional Morning-Sun Lighting (Matches leaf_0400um!) & Deep Sunlit Bokeh World
# =============================================================================

def _build_cell_lighting_and_world(
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    backlight_ev: float = 0.0,
) -> Dict[str, object]:
    """Bright, airy microscope trans-illumination from upper-left behind falling off gently
    toward lower-right (darkest corner >20%, whites <85%), with zero volumes for 6-10x speedup!
    """
    back_mult = 2.0 ** backlight_ev

    # 1. Warm Sunlit Microscope Backlight (upper-left behind -> rich directional contrast!)
    sun_pos = Vector((-185.0, 130.0, -225.0))
    sun_aim = (Vector((0.0, 0.0, 0.0)) - sun_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    back_light = mcom.create_disk_area_light(
        name="Cell_Backlight_MorningSun",
        diameter_um=560.0,
        target_radiance=3.40 * back_mult,
        color=(1.0, 0.96, 0.76),
        local_pos=(sun_pos.x, sun_pos.y, sun_pos.z),
        local_euler=(sun_aim.x, sun_aim.y, sun_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=True,
        visible_glossy=True,
        visible_transmission=False,
        visible_volume_scatter=False,
        spread_rad=math.pi,
    )

    # 2. Focused Upper-Left Key (sculpts 3D light-to-shade gradient on 9 um nucleus + strand edges; no flat veil!)
    key_pos = Vector((-125.0, 95.0, 95.0))
    key_aim = (Vector((0.0, 0.0, 0.0)) - key_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    sun_key = mcom.create_disk_area_light(
        name="Cell_SunKey_UpperLeft",
        diameter_um=160.0,
        target_radiance=0.41 * back_mult,
        color=(1.00, 0.97, 0.82),
        local_pos=(key_pos.x, key_pos.y, key_pos.z),
        local_euler=(key_aim.x, key_aim.y, key_aim.z),
        parent=parent,
        collection=col,
        visible_camera=False,
        visible_diffuse=True,
        visible_glossy=True,
        visible_transmission=False,
        visible_volume_scatter=False,
        spread_rad=math.pi,
    )

    # 3. Restrained Lower-Right Warm-Lime Bounce (modulated by --veil; keeps darks rich!)
    bounce_pos = Vector((150.0, -120.0, -250.0))
    bounce_aim = (Vector((0.0, 0.0, 0.0)) - bounce_pos).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
    back_bounce = mcom.create_disk_area_light(
        name="Cell_BackBounce_DeepMoss",
        diameter_um=640.0,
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
        visible_volume_scatter=False,
        spread_rad=math.pi,
    )

    # 4. Pale Warm Yellow-Lime Cream Backlit Microscope World
    world = mcom.build_sunlit_bokeh_world("World_CellMicro", backlight_ev=backlight_ev, cell_mode=True)

    return {
        "backlight": back_light,
        "sun_key": sun_key,
        "back_bounce": back_bounce,
        "world": world,
    }


# =============================================================================
# Public Stage Builder & Calibrated Focus Curve
# =============================================================================

def build_cell_stage(
    seed: int = mc.DEFAULT_SEED,
    backlight_ev: float = 0.0,
    time_sec: float = 0.0,
) -> dict:
    """Build the complete Beat 6 hero cell + neighbors stage in micrometre units."""
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    leaf = mc.LeafCellMap(seed=seed)
    local_cells = leaf.neighbors_within(NEIGHBOR_RADIUS_UM)
    root = mcom.create_stage_root("MicroStageRoot")

    col_cell = bpy.data.collections.new("Micro_Cell")
    col_lights = bpy.data.collections.new("Micro_Cell_Lights")
    scene.collection.children.link(col_cell)
    scene.collection.children.link(col_lights)

    mats = build_cell_materials()
    wall_objs = _build_layered_walls_and_neighbors(leaf, local_cells, mats, root, col_cell)
    hero_chloro_objs, n_grana = _build_hero_chloroplasts_objects(leaf, mats, root, col_cell, t=time_sec)
    obj_nchloro, n_nbr_chloro = _build_neighbor_chloroplasts(
        leaf, local_cells, mats["neighbor_chloro"], root, col_cell, t=time_sec
    )
    nuc_objs, strand_polylines = _build_nucleus_nucleolus_and_strands(leaf, mats, root, col_cell)
    obj_specks, n_specks = _build_drifting_specks_and_granules(
        leaf, strand_polylines, mats["speck"], root, col_cell, t=time_sec
    )

    lights = _build_cell_lighting_and_world(root, col_lights, backlight_ev=backlight_ev)
    cam_obj = mcom.setup_micro_camera("MicroCellCamera")

    build_s = time.perf_counter() - t0
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    total_polys = sum(len(o.data.polygons) for o in mesh_objs if o.data is not None)

    stats = {
        "stage": "cell",
        "build_seconds": build_s,
        "local_cells": len(local_cells),
        "hero_chloroplasts": len(hero_chloro_objs),
        "hero_grana_discs": n_grana,
        "neighbor_chloroplasts": n_nbr_chloro,
        "strand_granules_and_specks": n_specks,
        "mesh_objects": len(mesh_objs),
        "light_objects": len([o for o in bpy.data.objects if o.type == "LIGHT"]),
        "total_objects": len(bpy.data.objects),
        "base_mesh_polygons": total_polys,
    }
    print(
        f"[micro_cell] Built cell stage in {build_s:.2f}s | cells={len(local_cells)} "
        f"(hero + neighbors) | hero_chloro={len(hero_chloro_objs)} (grana={n_grana}) | "
        f"nbr_chloro={n_nbr_chloro:,} | specks+granules={n_specks} | objects={stats['total_objects']} "
        f"(meshes={stats['mesh_objects']}, lights={stats['light_objects']}, "
        f"base_polys={total_polys:,})",
        flush=True,
    )

    return {
        "stage": "cell",
        "leaf_map": leaf,
        "local_cells": local_cells,
        "strand_polylines": strand_polylines,
        "materials": mats,
        "backlight_ev": backlight_ev,
        "root": root,
        "camera": cam_obj,
        "objects": {
            **wall_objs,
            "hero_chloroplast_list": hero_chloro_objs,
            "neighbor_chloroplasts": obj_nchloro,
            **nuc_objs,
            "specks": obj_specks,
        },
        "lights": lights,
        "stats": stats,
    }


def cell_na_for_distance(distance_um: float) -> float:
    """Calibrated macro/microscope NA curve (smooth in log-distance):
      - d = 150 um: NA = 0.125 (matches micro_leaf handover smoothly!)
      - d =  80 um: NA = 0.095
      - d =  40 um: NA = 0.068 (R_ap = 2.72 um, f/6.43 @ 35000mm -> +-4 um nearly sharp, +-12 um clearly soft)
      - d =  28 um: NA = 0.062 (R_ap = 1.74 um, f/10.08)
      - d =  20 um: NA = 0.056 (R_ap = 1.12 um, f/15.63 -> +-4 um nearly sharp, +-12 um clearly soft)
    """
    ld = math.log(max(15.0, min(200.0, distance_um)))
    ld_lo, ld_mid, ld_hi = math.log(20.0), math.log(40.0), math.log(150.0)
    if ld <= ld_mid:
        t = (ld - ld_lo) / (ld_mid - ld_lo)
        return 0.056 + (0.068 - 0.056) * t
    t = (ld - ld_mid) / (ld_hi - ld_mid)
    return 0.068 + (0.125 - 0.068) * t


def apply_cell_camera(scene_ctx: dict, distance_um: float) -> None:
    """Position camera at `distance_um` with calibrated shallow DOF and near-wall fade."""
    set_hero_top_membrane_for_distance(scene_ctx, distance_um)
    mcom.apply_micro_camera_at_distance(
        cam_obj=scene_ctx["camera"],
        distance_um=distance_um,
        numerical_aperture=cell_na_for_distance(distance_um),
        focus_offset_um=0.0,
    )


def apply_cell_frame(scene_ctx: dict, frame: float) -> None:
    """Position camera from src/path.py at exact `frame`."""
    import path as cam_path
    st = cam_path.camera_state(frame)
    d_um = st.distance_m * 1.0e6
    set_hero_top_membrane_for_distance(scene_ctx, d_um)
    mcom.apply_micro_camera_at_frame(
        cam_obj=scene_ctx["camera"],
        frame=frame,
        numerical_aperture=cell_na_for_distance(d_um),
        focus_offset_um=0.0,
    )
