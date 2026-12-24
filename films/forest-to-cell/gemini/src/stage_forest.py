"""Beats 1 to 3 unified world: aerial mountain forest, canopy dive, forest floor & mossy log.

World units are real metres. The hero moss target on top of the fallen log
sits at (0, 0, 0), giving sub-millimetre float32 precision at 25 cm while
spanning 5 km of mountain ridges in a single dissolve-free world.

Everything is 100% procedural mesh geometry (no hair curves, no external
assets). Randomness is strictly seeded and independent of frame number.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import conifer_bough
import look as look_mod
import moss_island
import path as cam_path

# =============================================================================
# Deterministic Terrain & River Math (pure Python, shared by mesh & scatter)
# =============================================================================

RIVER_WATER_Z = -8.5
FLOOR_ORIGIN_Z = -0.44


def _hash2(ix: int, iy: int) -> float:
    n = (ix * 374761393 + iy * 668265263) ^ 0x5BF03635
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0x7FFFFFFF) / 2147483647.0


def _vnoise2(x: float, y: float) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(ix, iy)
    b = _hash2(ix + 1, iy)
    c = _hash2(ix, iy + 1)
    d = _hash2(ix + 1, iy + 1)
    return (a + (b - a) * ux) + ((c - a) + (a - b - c + d) * ux) * uy


def _fbm2(x: float, y: float, octaves: int = 4) -> float:
    val = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        val += amp * (_vnoise2(x * freq, y * freq) * 2.0 - 1.0)
        norm += amp
        amp *= 0.5
        freq *= 2.07
    return val / norm


def _ridge2(x: float, y: float, octaves: int = 5) -> float:
    val = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        n = 1.0 - abs(_vnoise2(x * freq, y * freq) * 2.0 - 1.0)
        val += amp * (n * n)
        norm += amp
        amp *= 0.48
        freq *= 2.08
    return val / norm


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def river_center_y(x: float) -> float:
    """Winding river channel sweeping WSW -> ENE through the valley floor."""
    return (
        180.0
        + 0.22 * x
        + 82.0 * math.sin(x * 0.0038 + 0.35)
        + 32.0 * math.sin(x * 0.0105 - 0.8)
    )


def river_half_width(x: float) -> float:
    return 26.0 + 8.0 * math.sin(x * 0.0052 + 1.1)


def terrain_z(x: float, y: float) -> float:
    """Continuous deterministic ground height (metres) across the 5 km world."""
    r = math.hypot(x, y)

    # Local undulating forest floor around the fallen log
    local_h = FLOOR_ORIGIN_Z + 0.24 * _fbm2(x * 0.09 + 3.1, y * 0.09 - 1.7, 3)
    log_flat = _smoothstep(1.6, 6.8, r)
    local_h = FLOOR_ORIGIN_Z * (1.0 - log_flat) + local_h * log_flat

    ry = river_center_y(x)
    dy_river = y - ry

    valley_base = -2.0 + 16.0 * _fbm2(x * 0.0019 + 7.3, y * 0.0019 - 4.1, 4)

    # Flanking mountain slopes framing the valley left (-X) and right (+X)
    side_wall = 0.0
    if abs(x) > 230.0:
        sx = (abs(x) - 230.0) / 1350.0
        side_wall = 240.0 * (sx ** 1.42) * (0.60 + 0.72 * _ridge2(x * 0.0012, y * 0.0012, 5))

    # Rolling forested basin behind camera (y < -120)
    south_hills = 0.0
    if y < -120.0:
        sy = min(1.0, (-120.0 - y) / 1200.0)
        south_hills = 38.0 * sy * (0.5 + 0.5 * _fbm2(x * 0.0024, y * 0.0024, 3))

    # Sun corridor along NNW (-12 deg West of North: x_sun(y) ~ -0.2126 * y)
    # Carve a natural glacial valley pass so the 11 deg golden backlit sun pours unobstructed
    # between the two dark wooded ridges onto the valley mist and winding river!
    dx_sun_pass = x + 0.2126 * max(0.0, y)
    pass_notch = 1.0 - 0.78 * math.exp(-0.5 * (dx_sun_pass / 440.0) ** 2)

    # Layered craggy mountain ridges (distinct dark overlapping silhouettes framing the valley!)
    r1_y = (y - 960.0) / 380.0
    r1_env = math.exp(-0.5 * r1_y * r1_y)
    ridge1 = 275.0 * r1_env * pass_notch * (0.35 + 0.85 * _ridge2(x * 0.00145 + 2.0, y * 0.00145, 5))

    r2_y = (y - 2100.0) / 520.0
    r2_env = math.exp(-0.5 * r2_y * r2_y)
    pass_notch2 = 1.0 - 0.62 * math.exp(-0.5 * (dx_sun_pass / 560.0) ** 2)
    ridge2 = 490.0 * r2_env * pass_notch2 * (0.35 + 0.88 * _ridge2(x * 0.00105 - 5.2, y * 0.00105 + 1.4, 6))

    r3_y = (y - 3650.0) / 700.0
    r3_env = math.exp(-0.5 * r3_y * r3_y)
    pass_notch3 = 1.0 - 0.54 * math.exp(-0.5 * (dx_sun_pass / 680.0) ** 2)
    ridge3 = 760.0 * r3_env * pass_notch3 * (0.32 + 0.92 * _ridge2(x * 0.00080 + 11.1, y * 0.00080 - 3.7, 6))

    north_rise = 0.0
    if y > 280.0:
        north_rise = 75.0 * _smoothstep(280.0, 2400.0, y) * (0.55 + 0.45 * pass_notch)

    macro_h = valley_base + side_wall + south_hills + north_rise + ridge1 + ridge2 + ridge3

    # Carve river bed smoothly along y = river_center_y(x)
    hw = river_half_width(x)
    river_t = 1.0 - _smoothstep(hw * 0.7, hw * 3.4, abs(dy_river))
    river_bed_z = RIVER_WATER_Z - 3.0 * (1.0 - _smoothstep(0.0, hw * 1.15, abs(dy_river)))
    macro_h = macro_h * (1.0 - river_t) + river_bed_z * river_t

    # Medium-scale craggy ridge & valley folds
    macro_h += 7.5 * _fbm2(x * 0.012 + 1.3, y * 0.012 + 5.9, 4) * (1.0 - 0.85 * river_t)

    blend = _smoothstep(24.0, 78.0, r)
    return local_h * (1.0 - blend) + macro_h * blend


def terrain_slope_deg(x: float, y: float, eps: float = 2.0) -> float:
    zx = (terrain_z(x + eps, y) - terrain_z(x - eps, y)) / (2.0 * eps)
    zy = (terrain_z(x, y + eps) - terrain_z(x, y - eps)) / (2.0 * eps)
    return math.degrees(math.atan(math.hypot(zx, zy)))


# =============================================================================
# Camera Safety Corridor Helper
# =============================================================================

def sample_camera_corridor(f_start: int = 1, f_end: int | None = None, step: int = 2) -> List[Tuple[float, float, float, float]]:
    if f_end is None:
        f_end = int(math.ceil(cam_path.frame_for_distance(0.25)))
    pts = []
    for f in range(f_start, f_end + 1, step):
        st = cam_path.camera_state(float(f))
        pts.append((st.position[0], st.position[1], st.position[2], st.distance_m))
    return pts


def min_dist_to_path_xy_cylinder(
    x: float, y: float, z_base: float, height: float, crown_r: float,
    corridor: Sequence[Tuple[float, float, float, float]]
) -> float:
    best = 1e9
    z_top = z_base + height
    for cx, cy, cz, _ in corridor:
        tz = max(z_base, min(z_top, cz))
        dz = cz - tz
        frac = (tz - z_base) / max(1.0, height)
        if frac < 0.16:
            rad = max(0.8, crown_r * 0.35)
        else:
            rad = crown_r * max(0.15, 1.0 - 0.85 * ((frac - 0.16) / 0.84))
        d_xy = math.hypot(cx - x, cy - y) - rad
        dist = math.hypot(d_xy, dz) if d_xy > 0.0 else (abs(dz) if dz != 0.0 else d_xy)
        if dist < best:
            best = dist
    return best


def min_dist_point_to_corridor(pt: Vector, corridor: Sequence[Tuple[float, float, float, float]]) -> float:
    px, py, pz = pt.x, pt.y, pt.z
    best = 1e9
    for cx, cy, cz, _ in corridor:
        d = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
        if d < best:
            best = d
    return best


# =============================================================================
# Safe ColorRamp Helper (NEVER leaves stray white stop!) & Materials
# =============================================================================

def _set_ramp(ramp_node, stops: Sequence[Tuple[float, Tuple[float, float, float, float]]]) -> None:
    """Safely populate a ColorRamp with exact (pos, rgba) stops, clearing defaults cleanly."""
    cr = ramp_node.color_ramp
    # Configure first and last default elements before inserting intermediates
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = stops[-1][1]
    for pos, col in stops[1:-1]:
        el = cr.elements.new(pos)
        el.color = col


def _new_mat(name: str) -> Tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (250, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf


def build_materials() -> dict:
    mats = {}

    # 1. Terrain & Forest Floor (wet dark chocolate-brown forest humus — NEVER bare sand!
    # Forested ridges stay dark conifer floor below treeline; craggy granite only on steep cliffs/alpine crests.)
    mat, nt, bsdf = _new_mat("Mat_Terrain")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])

    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.022
    n_macro.inputs["Detail"].default_value = 7.0
    n_macro.inputs["Roughness"].default_value = 0.68
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    n_local = nt.nodes.new("ShaderNodeTexNoise")
    n_local.inputs["Scale"].default_value = 0.75
    n_local.inputs["Detail"].default_value = 9.0
    n_local.inputs["Roughness"].default_value = 0.74
    nt.links.new(tc.outputs["Object"], n_local.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 24.0
    n_fine.inputs["Detail"].default_value = 11.0
    n_fine.inputs["Roughness"].default_value = 0.78
    nt.links.new(tc.outputs["Object"], n_fine.inputs["Vector"])

    ramp_duff = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(ramp_duff, [
        (0.20, (0.007, 0.0065, 0.0035, 1.0)),  # deep wet dark mossy humus (never bare sand!)
        (0.50, (0.015, 0.016,  0.007,  1.0)),  # damp decomposed needle & moss duff
        (0.76, (0.014, 0.029,  0.008,  1.0)),  # dark olive woodland moss floor
    ])
    nt.links.new(n_local.outputs["Fac"], ramp_duff.inputs["Fac"])

    ramp_ridge = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(ramp_ridge, [
        (0.20, (0.011, 0.028, 0.008, 1.0)),    # rich dark woodland green undergrowth
        (0.80, (0.022, 0.044, 0.011, 1.0)),    # mossy fern mountain slope cover
    ])
    nt.links.new(n_macro.outputs["Fac"], ramp_ridge.inputs["Fac"])

    # Blend local dark humus (near floor z < 12 m) to rich green undergrowth on valley/mountain slopes
    mr_elev = nt.nodes.new("ShaderNodeMapRange")
    mr_elev.inputs["From Min"].default_value = 8.0
    mr_elev.inputs["From Max"].default_value = 55.0
    mr_elev.inputs["To Min"].default_value = 0.15
    mr_elev.inputs["To Max"].default_value = 0.90
    nt.links.new(sep_p.outputs["Z"], mr_elev.inputs["Value"])

    mix_floor = nt.nodes.new("ShaderNodeMix")
    mix_floor.data_type = "RGBA"
    nt.links.new(mr_elev.outputs["Result"], mix_floor.inputs["Factor"])
    nt.links.new(ramp_duff.outputs["Color"], mix_floor.inputs[6])
    nt.links.new(ramp_ridge.outputs["Color"], mix_floor.inputs[7])

    # Weathered grey-brown mountain rock on steep slopes (Normal.Z < 0.62) and alpine crests (Z > 470 m)
    mr_slope = nt.nodes.new("ShaderNodeMapRange")
    mr_slope.inputs["From Min"].default_value = 0.42
    mr_slope.inputs["From Max"].default_value = 0.64
    mr_slope.inputs["To Min"].default_value = 1.0
    mr_slope.inputs["To Max"].default_value = 0.0
    mr_slope.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sep_n.outputs["Z"], mr_slope.inputs["Value"])

    mr_alpine = nt.nodes.new("ShaderNodeMapRange")
    mr_alpine.inputs["From Min"].default_value = 465.0
    mr_alpine.inputs["From Max"].default_value = 580.0
    mr_alpine.inputs["To Min"].default_value = 0.0
    mr_alpine.inputs["To Max"].default_value = 0.92
    mr_alpine.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sep_p.outputs["Z"], mr_alpine.inputs["Value"])

    max_rock = nt.nodes.new("ShaderNodeMath")
    max_rock.operation = "MAXIMUM"
    nt.links.new(mr_slope.outputs["Result"], max_rock.inputs[0])
    nt.links.new(mr_alpine.outputs["Result"], max_rock.inputs[1])

    ramp_rock = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(ramp_rock, [
        (0.22, (0.022, 0.020, 0.017, 1.0)),  # dark weathered grey-brown mountain rock
        (0.78, (0.048, 0.043, 0.036, 1.0)),  # warm-grey granite cliff face
    ])
    nt.links.new(n_macro.outputs["Fac"], ramp_rock.inputs["Fac"])

    mix_rock = nt.nodes.new("ShaderNodeMix")
    mix_rock.data_type = "RGBA"
    nt.links.new(max_rock.outputs["Value"], mix_rock.inputs["Factor"])
    nt.links.new(mix_floor.outputs[2], mix_rock.inputs[6])
    nt.links.new(ramp_rock.outputs["Color"], mix_rock.inputs[7])

    # Far mountains: dark forested ridges & weathered granite WITHOUT snow!
    mix_snow = nt.nodes.new("ShaderNodeMix")
    mix_snow.data_type = "RGBA"
    mix_snow.inputs["Factor"].default_value = 0.0
    mix_snow.inputs[7].default_value = (0.048, 0.043, 0.036, 1.0)
    nt.links.new(mix_rock.outputs[2], mix_snow.inputs[6])

    mix_fine = nt.nodes.new("ShaderNodeMix")
    mix_fine.data_type = "RGBA"
    mix_fine.blend_type = "MULTIPLY"
    mix_fine.inputs["Factor"].default_value = 0.42
    nt.links.new(mix_snow.outputs[2], mix_fine.inputs[6])
    nt.links.new(n_fine.outputs["Fac"], mix_fine.inputs[7])
    nt.links.new(mix_fine.outputs[2], bsdf.inputs["Base Color"])

    mr_rough = nt.nodes.new("ShaderNodeMapRange")
    mr_rough.inputs["From Min"].default_value = 0.25
    mr_rough.inputs["From Max"].default_value = 0.80
    mr_rough.inputs["To Min"].default_value = 0.88
    mr_rough.inputs["To Max"].default_value = 0.98
    nt.links.new(n_local.outputs["Fac"], mr_rough.inputs["Value"])
    nt.links.new(mr_rough.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.04

    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value = 0.65
    bump1.inputs["Distance"].default_value = 0.06
    nt.links.new(n_fine.outputs["Fac"], bump1.inputs["Height"])
    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value = 0.40
    bump2.inputs["Distance"].default_value = 0.25
    nt.links.new(n_local.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    mats["terrain"] = mat

    # 2. Glossy Glinting Mountain River Water
    mat, nt, bsdf = _new_mat("Mat_RiverWater")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.name = "WaterFlowMapping"
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    n_rip1 = nt.nodes.new("ShaderNodeTexNoise")
    n_rip1.inputs["Scale"].default_value = 0.28
    n_rip1.inputs["Detail"].default_value = 6.0
    n_rip1.inputs["Roughness"].default_value = 0.52
    nt.links.new(mp.outputs["Vector"], n_rip1.inputs["Vector"])

    n_rip2 = nt.nodes.new("ShaderNodeTexNoise")
    n_rip2.inputs["Scale"].default_value = 1.9
    n_rip2.inputs["Detail"].default_value = 5.0
    n_rip2.inputs["Roughness"].default_value = 0.48
    nt.links.new(mp.outputs["Vector"], n_rip2.inputs["Vector"])

    bsdf.inputs["Base Color"].default_value = (0.002, 0.008, 0.014, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.030
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Specular IOR Level"].default_value = 0.96
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.014

    b_w1 = nt.nodes.new("ShaderNodeBump")
    b_w1.inputs["Strength"].default_value = 0.016
    b_w1.inputs["Distance"].default_value = 0.035
    nt.links.new(n_rip1.outputs["Fac"], b_w1.inputs["Height"])
    b_w2 = nt.nodes.new("ShaderNodeBump")
    b_w2.inputs["Strength"].default_value = 0.011
    b_w2.inputs["Distance"].default_value = 0.010
    nt.links.new(n_rip2.outputs["Fac"], b_w2.inputs["Height"])
    nt.links.new(b_w1.outputs["Normal"], b_w2.inputs["Normal"])
    nt.links.new(b_w2.outputs["Normal"], bsdf.inputs["Normal"])
    mats["river"] = mat

    # 3. Conifer Trunk Bark (darker grey-brown deeply furrowed Douglas-fir bark;
    # moss ONLY in broken irregular patches on lower shaded trunks & roots — never smooth green tubes!)
    mat, nt, bsdf = _new_mat("Mat_Bark")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (7.5, 7.5, 0.55)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    n_bark = nt.nodes.new("ShaderNodeTexNoise")
    n_bark.inputs["Scale"].default_value = 3.6
    n_bark.inputs["Detail"].default_value = 12.0
    n_bark.inputs["Roughness"].default_value = 0.80
    n_bark.inputs["Distortion"].default_value = 0.45
    nt.links.new(mp.outputs["Vector"], n_bark.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 5.6
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])

    # Warm reddish brown-grey deeply furrowed Douglas-fir bark (catches low golden rim light!)
    ramp_bark = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(ramp_bark, [
        (0.16, (0.011, 0.007, 0.005, 1.0)),   # deep charcoal-cinnamon bark furrow
        (0.50, (0.044, 0.027, 0.019, 1.0)),   # warm reddish-brown old-growth bark plate
        (0.84, (0.082, 0.058, 0.044, 1.0)),   # weathered warm grey-brown outer ridge
    ])
    nt.links.new(n_bark.outputs["Fac"], ramp_bark.inputs["Fac"])

    # Darken deep Voronoi vertical crevices so furrows read crisply even in direct sun
    mr_crev = nt.nodes.new("ShaderNodeMapRange")
    mr_crev.inputs["From Min"].default_value = 0.0
    mr_crev.inputs["From Max"].default_value = 0.28
    mr_crev.inputs["To Min"].default_value = 0.22
    mr_crev.inputs["To Max"].default_value = 1.0
    mr_crev.interpolation_type = "SMOOTHSTEP"
    nt.links.new(vor.outputs["Distance"], mr_crev.inputs["Value"])

    mix_crev = nt.nodes.new("ShaderNodeMix")
    mix_crev.data_type = "RGBA"
    mix_crev.blend_type = "MULTIPLY"
    mix_crev.inputs["Factor"].default_value = 0.85
    nt.links.new(ramp_bark.outputs["Color"], mix_crev.inputs[6])
    nt.links.new(mr_crev.outputs["Result"], mix_crev.inputs[7])

    # Patchy organic moss ONLY in broken clumps on lower shaded side & top of roots (never solid coating!)
    sep_obj = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep_obj.inputs["Vector"])
    n_moss = nt.nodes.new("ShaderNodeTexNoise")
    n_moss.inputs["Scale"].default_value = 3.8
    n_moss.inputs["Detail"].default_value = 9.0
    n_moss.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n_moss.inputs["Vector"])

    # High-contrast patchy moss-island mask (only ~30% area gets moss patches!)
    mr_mpatch = nt.nodes.new("ShaderNodeMapRange")
    mr_mpatch.inputs["From Min"].default_value = 0.50
    mr_mpatch.inputs["From Max"].default_value = 0.68
    mr_mpatch.inputs["To Min"].default_value = 0.0
    mr_mpatch.inputs["To Max"].default_value = 1.0
    mr_mpatch.interpolation_type = "SMOOTHSTEP"
    nt.links.new(n_moss.outputs["Fac"], mr_mpatch.inputs["Value"])

    # Lower 1.5 m height mask (ragged noisy upper border with mossy lower trunks!)
    mul_nz = nt.nodes.new("ShaderNodeMath")
    mul_nz.operation = "MULTIPLY"
    mul_nz.inputs[1].default_value = 0.95
    nt.links.new(n_moss.outputs["Fac"], mul_nz.inputs[0])
    sub_zh = nt.nodes.new("ShaderNodeMath")
    sub_zh.operation = "SUBTRACT"
    nt.links.new(sep_obj.outputs["Z"], sub_zh.inputs[0])
    nt.links.new(mul_nz.outputs["Value"], sub_zh.inputs[1])

    mr_low = nt.nodes.new("ShaderNodeMapRange")
    mr_low.inputs["From Min"].default_value = 0.35
    mr_low.inputs["From Max"].default_value = 1.55
    mr_low.inputs["To Min"].default_value = 1.0
    mr_low.inputs["To Max"].default_value = 0.0
    mr_low.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sub_zh.outputs["Value"], mr_low.inputs["Value"])

    # Shaded WSW side + upward root ridges: dot(Normal, (-0.78, -0.42, 0.55))
    dot_sh = nt.nodes.new("ShaderNodeVectorMath")
    dot_sh.operation = "DOT_PRODUCT"
    dot_sh.inputs[1].default_value = (-0.78, -0.42, 0.55)
    nt.links.new(geom.outputs["Normal"], dot_sh.inputs[0])

    mr_side = nt.nodes.new("ShaderNodeMapRange")
    mr_side.inputs["From Min"].default_value = 0.08
    mr_side.inputs["From Max"].default_value = 0.55
    mr_side.inputs["To Min"].default_value = 0.0
    mr_side.inputs["To Max"].default_value = 1.0
    mr_side.interpolation_type = "SMOOTHSTEP"
    nt.links.new(dot_sh.outputs["Value"], mr_side.inputs["Value"])

    mul_moss1 = nt.nodes.new("ShaderNodeMath")
    mul_moss1.operation = "MULTIPLY"
    nt.links.new(mr_low.outputs["Result"], mul_moss1.inputs[0])
    nt.links.new(mr_side.outputs["Result"], mul_moss1.inputs[1])

    mul_moss = nt.nodes.new("ShaderNodeMath")
    mul_moss.operation = "MULTIPLY"
    nt.links.new(mul_moss1.outputs["Value"], mul_moss.inputs[0])
    nt.links.new(mr_mpatch.outputs["Result"], mul_moss.inputs[1])

    mix_bm = nt.nodes.new("ShaderNodeMix")
    mix_bm.data_type = "RGBA"
    mix_bm.inputs[7].default_value = (0.028, 0.048, 0.010, 1.0)  # deep olive patchy bark moss
    nt.links.new(mul_moss.outputs["Value"], mix_bm.inputs["Factor"])
    nt.links.new(mix_crev.outputs[2], mix_bm.inputs[6])
    nt.links.new(mix_bm.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Specular IOR Level"].default_value = 0.12

    mix_bh = nt.nodes.new("ShaderNodeMath")
    mix_bh.operation = "MULTIPLY"
    nt.links.new(n_bark.outputs["Fac"], mix_bh.inputs[0])
    nt.links.new(vor.outputs["Distance"], mix_bh.inputs[1])
    b_bark = nt.nodes.new("ShaderNodeBump")
    b_bark.inputs["Strength"].default_value = 1.0
    b_bark.inputs["Distance"].default_value = 0.095
    nt.links.new(mix_bh.outputs["Value"], b_bark.inputs["Height"])
    nt.links.new(b_bark.outputs["Normal"], bsdf.inputs["Normal"])
    mats["bark"] = mat

    # 4. Dead Snag Weathered Silver-Grey Wood (subtle natural tone, never bright white)
    mat, nt, bsdf = _new_mat("Mat_Snag")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_snag = nt.nodes.new("ShaderNodeTexNoise")
    n_snag.inputs["Scale"].default_value = 5.0
    n_snag.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n_snag.inputs["Vector"])
    r_snag = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_snag, [
        (0.20, (0.055, 0.052, 0.048, 1.0)),
        (0.85, (0.145, 0.138, 0.128, 1.0)),
    ])
    nt.links.new(n_snag.outputs["Fac"], r_snag.inputs["Fac"])
    nt.links.new(r_snag.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    b_snag = nt.nodes.new("ShaderNodeBump")
    b_snag.inputs["Strength"].default_value = 0.55
    b_snag.inputs["Distance"].default_value = 0.02
    nt.links.new(n_snag.outputs["Fac"], b_snag.inputs["Height"])
    nt.links.new(b_snag.outputs["Normal"], bsdf.inputs["Normal"])
    mats["snag"] = mat

    # 5. Conifer Needles (dark PNW blue-green ~sRGB 45,62,42 lit; warmth ONLY from sunward side!
    # High roughness 0.62 & low specular 0.18 eliminate white needle glints at 250 m!)
    mat, nt, bsdf = _new_mat("Mat_Needles")
    out_n = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.attribute_name = "needle_fresh"

    r_tree = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_tree, [
        (0.00, (0.012, 0.028, 0.010, 1.0)),  # deep Pacific Northwest spruce green (less yellow, R ~ 0.85*G lit!)
        (0.36, (0.016, 0.034, 0.011, 1.0)),  # dark old-growth Douglas fir
        (0.74, (0.021, 0.041, 0.011, 1.0)),  # Western hemlock rich conifer green
        (1.00, (0.025, 0.046, 0.011, 1.0)),  # mature fir variant (no lime/yellow drift)
    ])
    nt.links.new(oinfo.outputs["Random"], r_tree.inputs["Fac"])

    r_fresh = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_fresh, [
        (0.00, (0.64, 0.70, 0.68, 1.0)),
        (0.60, (0.90, 0.94, 0.90, 1.0)),
        (1.00, (1.00, 1.05, 0.92, 1.0)),     # subtle tip freshness — zero pale dashes or lime!
    ])
    nt.links.new(vcol.outputs["Fac"], r_fresh.inputs["Fac"])

    mix_ned = nt.nodes.new("ShaderNodeMix")
    mix_ned.data_type = "RGBA"
    mix_ned.blend_type = "MULTIPLY"
    mix_ned.inputs["Factor"].default_value = 0.85
    nt.links.new(r_tree.outputs["Color"], mix_ned.inputs[6])
    nt.links.new(r_fresh.outputs["Color"], mix_ned.inputs[7])
    nt.links.new(mix_ned.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.76
    bsdf.inputs["Specular IOR Level"].default_value = 0.06

    # Natural conifer backlit translucency (slightly less yellow so 250 m keeps R ~ 0.85 * G)
    trans_n = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_tn = nt.nodes.new("ShaderNodeMix")
    mix_tn.data_type = "RGBA"
    mix_tn.blend_type = "MULTIPLY"
    mix_tn.inputs["Factor"].default_value = 1.0
    mix_tn.inputs[7].default_value = (1.25, 1.52, 0.50, 1.0)
    nt.links.new(mix_ned.outputs[2], mix_tn.inputs[6])
    nt.links.new(mix_tn.outputs[2], trans_n.inputs["Color"])

    sh_mix_n = nt.nodes.new("ShaderNodeMixShader")
    sh_mix_n.inputs["Fac"].default_value = 0.21
    nt.links.new(bsdf.outputs["BSDF"], sh_mix_n.inputs[1])
    nt.links.new(trans_n.outputs["BSDF"], sh_mix_n.inputs[2])
    nt.links.new(sh_mix_n.outputs["Shader"], out_n.inputs["Surface"])
    mats["needles"] = mat

    # 6. Fallen Log Damp Fissured Bark (multi-scale detail: coarse plates + 1-2 cm flaking
    #    cracks + 1-3 mm fibrous wood grain — crisp real bark at 1.5 m, NEVER smooth clay!)
    mat, nt, bsdf = _new_mat("Mat_LogBark")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.6, 8.5, 8.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    n_lb = nt.nodes.new("ShaderNodeTexNoise")
    n_lb.inputs["Scale"].default_value = 3.5
    n_lb.inputs["Detail"].default_value = 12.0
    n_lb.inputs["Roughness"].default_value = 0.78
    n_lb.inputs["Distortion"].default_value = 0.55
    nt.links.new(mp.outputs["Vector"], n_lb.inputs["Vector"])

    vor_lb = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_lb.feature = "DISTANCE_TO_EDGE"
    vor_lb.inputs["Scale"].default_value = 6.5
    nt.links.new(mp.outputs["Vector"], vor_lb.inputs["Vector"])

    # 1-2 cm bark flakes & peeling cracks
    mp_flk = nt.nodes.new("ShaderNodeMapping")
    mp_flk.inputs["Scale"].default_value = (3.0, 14.0, 14.0)
    nt.links.new(tc.outputs["Object"], mp_flk.inputs["Vector"])

    n_flk = nt.nodes.new("ShaderNodeTexNoise")
    n_flk.inputs["Scale"].default_value = 7.5
    n_flk.inputs["Detail"].default_value = 12.0
    n_flk.inputs["Roughness"].default_value = 0.80
    nt.links.new(mp_flk.outputs["Vector"], n_flk.inputs["Vector"])

    vor_flk = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_flk.feature = "DISTANCE_TO_EDGE"
    vor_flk.inputs["Scale"].default_value = 8.0
    nt.links.new(mp_flk.outputs["Vector"], vor_flk.inputs["Vector"])

    # 1-3 mm fine longitudinal bark grain & micro-fissures
    mp_grn = nt.nodes.new("ShaderNodeMapping")
    mp_grn.inputs["Scale"].default_value = (16.0, 95.0, 95.0)
    nt.links.new(tc.outputs["Object"], mp_grn.inputs["Vector"])

    n_grn = nt.nodes.new("ShaderNodeTexNoise")
    n_grn.inputs["Scale"].default_value = 5.0
    n_grn.inputs["Detail"].default_value = 10.0
    n_grn.inputs["Roughness"].default_value = 0.82
    nt.links.new(mp_grn.outputs["Vector"], n_grn.inputs["Vector"])

    r_lb = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_lb, [
        (0.18, (0.014, 0.008, 0.005, 1.0)),  # wet dark bark fissures & rot hollows
        (0.52, (0.048, 0.028, 0.016, 1.0)),  # damp cedar/Douglas-fir bark plates
        (0.84, (0.088, 0.058, 0.038, 1.0)),  # weathered outer bark ridges
    ])
    nt.links.new(n_lb.outputs["Fac"], r_lb.inputs["Fac"])

    # Darken 1-2 cm crack edges & blend fine 1-3 mm grain into color!
    mr_fcr = nt.nodes.new("ShaderNodeMapRange")
    mr_fcr.inputs["From Min"].default_value = 0.0
    mr_fcr.inputs["From Max"].default_value = 0.22
    mr_fcr.inputs["To Min"].default_value = 0.28
    mr_fcr.inputs["To Max"].default_value = 1.0
    mr_fcr.interpolation_type = "SMOOTHSTEP"
    nt.links.new(vor_flk.outputs["Distance"], mr_fcr.inputs["Value"])

    mix_lbc1 = nt.nodes.new("ShaderNodeMix")
    mix_lbc1.data_type = "RGBA"
    mix_lbc1.blend_type = "MULTIPLY"
    mix_lbc1.inputs["Factor"].default_value = 0.82
    nt.links.new(r_lb.outputs["Color"], mix_lbc1.inputs[6])
    nt.links.new(mr_fcr.outputs["Result"], mix_lbc1.inputs[7])

    mix_lbc2 = nt.nodes.new("ShaderNodeMix")
    mix_lbc2.data_type = "RGBA"
    mix_lbc2.blend_type = "MULTIPLY"
    mix_lbc2.inputs["Factor"].default_value = 0.45
    nt.links.new(mix_lbc1.outputs[2], mix_lbc2.inputs[6])
    nt.links.new(n_grn.outputs["Fac"], mix_lbc2.inputs[7])
    nt.links.new(mix_lbc2.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.14

    # 3-tier chained bump: coarse furrows (2.4 cm) -> 1-2 cm flakes/cracks (8 mm) -> 1-3 mm grain (2.2 mm)!
    mul_lb = nt.nodes.new("ShaderNodeMath")
    mul_lb.operation = "MULTIPLY"
    nt.links.new(n_lb.outputs["Fac"], mul_lb.inputs[0])
    nt.links.new(vor_lb.outputs["Distance"], mul_lb.inputs[1])
    b_lb1 = nt.nodes.new("ShaderNodeBump")
    b_lb1.inputs["Strength"].default_value = 0.90
    b_lb1.inputs["Distance"].default_value = 0.024
    nt.links.new(mul_lb.outputs["Value"], b_lb1.inputs["Height"])

    mul_flk = nt.nodes.new("ShaderNodeMath")
    mul_flk.operation = "MULTIPLY"
    nt.links.new(n_flk.outputs["Fac"], mul_flk.inputs[0])
    nt.links.new(vor_flk.outputs["Distance"], mul_flk.inputs[1])
    b_lb2 = nt.nodes.new("ShaderNodeBump")
    b_lb2.inputs["Strength"].default_value = 0.85
    b_lb2.inputs["Distance"].default_value = 0.008
    nt.links.new(mul_flk.outputs["Value"], b_lb2.inputs["Height"])
    nt.links.new(b_lb1.outputs["Normal"], b_lb2.inputs["Normal"])

    b_lb3 = nt.nodes.new("ShaderNodeBump")
    b_lb3.inputs["Strength"].default_value = 0.65
    b_lb3.inputs["Distance"].default_value = 0.0022
    nt.links.new(n_grn.outputs["Fac"], b_lb3.inputs["Height"])
    nt.links.new(b_lb2.outputs["Normal"], b_lb3.inputs["Normal"])
    nt.links.new(b_lb3.outputs["Normal"], bsdf.inputs["Normal"])
    mats["log_bark"] = mat

    # 6b. Splintered Exposed Rotting Heartwood (broken log ends)
    mat, nt, bsdf = _new_mat("Mat_LogHeartwood")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.5, 18.0, 18.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    n_hw = nt.nodes.new("ShaderNodeTexNoise")
    n_hw.inputs["Scale"].default_value = 6.0
    n_hw.inputs["Detail"].default_value = 10.0
    nt.links.new(mp.outputs["Vector"], n_hw.inputs["Vector"])
    r_hw = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_hw, [
        (0.20, (0.045, 0.026, 0.013, 1.0)),
        (0.75, (0.165, 0.112, 0.062, 1.0)),
    ])
    nt.links.new(n_hw.outputs["Fac"], r_hw.inputs["Fac"])
    nt.links.new(r_hw.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    b_hw = nt.nodes.new("ShaderNodeBump")
    b_hw.inputs["Strength"].default_value = 0.85
    b_hw.inputs["Distance"].default_value = 0.015
    nt.links.new(n_hw.outputs["Fac"], b_hw.inputs["Height"])
    nt.links.new(b_hw.outputs["Normal"], bsdf.inputs["Normal"])
    mats["log_heartwood"] = mat

    # 7. Moss Substrate Base (DARK wet brown-black humus ~3% albedo, NEVER painted green!
    #    All green comes from real 3D moss shoots & low carpet — zero green plastic floor at 12..1.5 cm!)
    mat, nt, bsdf = _new_mat("Mat_MossCushion")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_mc = nt.nodes.new("ShaderNodeTexNoise")
    n_mc.inputs["Scale"].default_value = 14.0
    n_mc.inputs["Detail"].default_value = 12.0
    n_mc.inputs["Roughness"].default_value = 0.86
    nt.links.new(tc.outputs["Object"], n_mc.inputs["Vector"])

    n_mc_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_mc_fine.inputs["Scale"].default_value = 120.0
    n_mc_fine.inputs["Detail"].default_value = 14.0
    n_mc_fine.inputs["Roughness"].default_value = 0.88
    nt.links.new(tc.outputs["Object"], n_mc_fine.inputs["Vector"])

    r_mc = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_mc, [
        (0.20, (0.006, 0.004, 0.0025, 1.0)),  # wet dark brown-black humus (~1.5% albedo)
        (0.55, (0.015, 0.010, 0.0055, 1.0)),  # damp peat / decomposed bark humus (~2.8% albedo)
        (0.86, (0.026, 0.018, 0.0090, 1.0)),  # dark organic earth grain (~4.5% albedo)
    ])
    nt.links.new(n_mc.outputs["Fac"], r_mc.inputs["Fac"])
    nt.links.new(r_mc.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Specular IOR Level"].default_value = 0.06
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    b_mc = nt.nodes.new("ShaderNodeBump")
    b_mc.inputs["Strength"].default_value = 1.0
    b_mc.inputs["Distance"].default_value = 0.012
    nt.links.new(n_mc_fine.outputs["Fac"], b_mc.inputs["Height"])
    nt.links.new(b_mc.outputs["Normal"], bsdf.inputs["Normal"])
    mats["moss_cushion"] = mat

    # 7b. Log Moss Blanket Material (shrunk smoothly inside outermost dense moss tufts via
    #     noisy procedural Alpha mask; blends into moss green on top & log bark at edge, while
    #     preserving dark wet humus inside r < 12 cm around hero leaf so 12..1.5 cm stays unchanged!)
    mat, nt, bsdf = _new_mat("Mat_LogMossBlanket")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom_mb = nt.nodes.new("ShaderNodeNewGeometry")
    attr_me = nt.nodes.new("ShaderNodeAttribute")
    attr_me.attribute_name = "moss_edge"

    n_mbe = nt.nodes.new("ShaderNodeTexNoise")
    n_mbe.inputs["Scale"].default_value = 44.0
    n_mbe.inputs["Detail"].default_value = 10.0
    n_mbe.inputs["Roughness"].default_value = 0.72
    nt.links.new(geom_mb.outputs["Position"], n_mbe.inputs["Vector"])

    n_mbf = nt.nodes.new("ShaderNodeTexNoise")
    n_mbf.inputs["Scale"].default_value = 120.0
    n_mbf.inputs["Detail"].default_value = 12.0
    nt.links.new(tc.outputs["Object"], n_mbf.inputs["Vector"])

    # Irregular smooth alpha fade from noise + moss_edge (eliminates ALL stair-stepped slab edges!)
    sub_n = nt.nodes.new("ShaderNodeMath")
    sub_n.operation = "SUBTRACT"
    sub_n.inputs[1].default_value = 0.50
    nt.links.new(n_mbe.outputs["Fac"], sub_n.inputs[0])

    mul_n = nt.nodes.new("ShaderNodeMath")
    mul_n.operation = "MULTIPLY"
    mul_n.inputs[1].default_value = 0.42
    nt.links.new(sub_n.outputs["Value"], mul_n.inputs[0])

    add_a = nt.nodes.new("ShaderNodeMath")
    add_a.operation = "ADD"
    nt.links.new(attr_me.outputs["Fac"], add_a.inputs[0])
    nt.links.new(mul_n.outputs["Value"], add_a.inputs[1])

    mr_alp = nt.nodes.new("ShaderNodeMapRange")
    mr_alp.inputs["From Min"].default_value = 0.14
    mr_alp.inputs["From Max"].default_value = 0.58
    mr_alp.inputs["To Min"].default_value = 0.0
    mr_alp.inputs["To Max"].default_value = 1.0
    mr_alp.interpolation_type = "SMOOTHSTEP"
    nt.links.new(add_a.outputs["Value"], mr_alp.inputs["Value"])

    # Keep micro island center (r < 12 cm) dark wet humus with Alpha=1.0
    vlen_mb = nt.nodes.new("ShaderNodeVectorMath")
    vlen_mb.operation = "LENGTH"
    nt.links.new(geom_mb.outputs["Position"], vlen_mb.inputs[0])

    mr_micro = nt.nodes.new("ShaderNodeMapRange")
    mr_micro.inputs["From Min"].default_value = 0.11
    mr_micro.inputs["From Max"].default_value = 0.18
    mr_micro.inputs["To Min"].default_value = 1.0
    mr_micro.inputs["To Max"].default_value = 0.0
    mr_micro.interpolation_type = "SMOOTHSTEP"
    nt.links.new(vlen_mb.outputs["Value"], mr_micro.inputs["Value"])

    max_alp = nt.nodes.new("ShaderNodeMath")
    max_alp.operation = "MAXIMUM"
    nt.links.new(mr_alp.outputs["Result"], max_alp.inputs[0])
    nt.links.new(mr_micro.outputs["Result"], max_alp.inputs[1])
    nt.links.new(max_alp.outputs["Value"], bsdf.inputs["Alpha"])

    # Color: bark brown at outer edge -> deep moss green on top -> dark humus inside r < 12 cm
    mix_eb = nt.nodes.new("ShaderNodeMix")
    mix_eb.data_type = "RGBA"
    mix_eb.inputs[6].default_value = (0.044, 0.026, 0.015, 1.0)  # damp log bark edge blend
    mix_eb.inputs[7].default_value = (0.016, 0.036, 0.007, 1.0)  # deep woodland moss green on top
    nt.links.new(mr_alp.outputs["Result"], mix_eb.inputs["Factor"])

    mix_mh = nt.nodes.new("ShaderNodeMix")
    mix_mh.data_type = "RGBA"
    mix_mh.inputs[7].default_value = (0.014, 0.009, 0.005, 1.0)  # dark wet humus under hero island
    nt.links.new(mr_micro.outputs["Result"], mix_mh.inputs["Factor"])
    nt.links.new(mix_eb.outputs[2], mix_mh.inputs[6])
    nt.links.new(mix_mh.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Specular IOR Level"].default_value = 0.05
    bsdf.inputs["Sheen Weight"].default_value = 0.0

    b_mb = nt.nodes.new("ShaderNodeBump")
    b_mb.inputs["Strength"].default_value = 0.90
    b_mb.inputs["Distance"].default_value = 0.009
    nt.links.new(n_mbf.outputs["Fac"], b_mb.inputs["Height"])
    nt.links.new(b_mb.outputs["Normal"], bsdf.inputs["Normal"])
    mats["log_moss_blanket"] = mat

    # 8. 3D Upright Moss Shoot Leaves (fresh olive green matched seamlessly to Mat_MossIsland_Leaf!
    #    Uses green-tinted shadow ray transparency so outer shoots & inner island have zero patch seam!)
    mat, nt, bsdf = _new_mat("Mat_MossShoot")
    out_m = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    lp_m = nt.nodes.new("ShaderNodeLightPath")
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep_z.inputs["Vector"])

    r_ms = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_ms, [
        (0.05, (0.022, 0.038, 0.008, 1.0)),  # damp fresh-olive lower shoot
        (0.50, (0.054, 0.090, 0.015, 1.0)),  # fresh woodland olive moss (pulled from yellow toward olive!)
        (0.94, (0.096, 0.138, 0.021, 1.0)),  # luminous olive tips matching moss island seamlessly
    ])
    nt.links.new(sep_z.outputs["Z"], r_ms.inputs["Fac"])

    r_rand = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_rand, [
        (0.00, (0.76, 0.80, 0.66, 1.0)),
        (0.75, (1.04, 1.05, 0.86, 1.0)),
        (1.00, (1.22, 1.20, 0.68, 1.0)),     # subtle occasional yellowing shoots
    ])
    nt.links.new(oinfo.outputs["Random"], r_rand.inputs["Fac"])

    mix_ms = nt.nodes.new("ShaderNodeMix")
    mix_ms.data_type = "RGBA"
    mix_ms.blend_type = "MULTIPLY"
    mix_ms.inputs["Factor"].default_value = 0.65
    nt.links.new(r_ms.outputs["Color"], mix_ms.inputs[6])
    nt.links.new(r_rand.outputs["Color"], mix_ms.inputs[7])
    nt.links.new(mix_ms.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.56
    bsdf.inputs["Specular IOR Level"].default_value = 0.10
    bsdf.inputs["Sheen Weight"].default_value = 0.10

    # Luminous single-cell backlit translucency (matched to moss island leaves!)
    trans_m = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_tm = nt.nodes.new("ShaderNodeMix")
    mix_tm.data_type = "RGBA"
    mix_tm.blend_type = "MULTIPLY"
    mix_tm.inputs["Factor"].default_value = 1.0
    mix_tm.inputs[7].default_value = (1.75, 2.05, 0.40, 1.0)
    nt.links.new(mix_ms.outputs[2], mix_tm.inputs[6])
    nt.links.new(mix_tm.outputs[2], trans_m.inputs["Color"])

    mr_mtip = nt.nodes.new("ShaderNodeMapRange")
    mr_mtip.inputs["From Min"].default_value = 0.25
    mr_mtip.inputs["From Max"].default_value = 0.92
    mr_mtip.inputs["To Min"].default_value = 0.28
    mr_mtip.inputs["To Max"].default_value = 0.60
    mr_mtip.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sep_z.outputs["Z"], mr_mtip.inputs["Value"])

    sh_mix_m = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr_mtip.outputs["Result"], sh_mix_m.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], sh_mix_m.inputs[1])
    nt.links.new(trans_m.outputs["BSDF"], sh_mix_m.inputs[2])

    # Let ~45% yellow-green sunlight filter through shadow rays (matches island -> zero dark seam!)
    tr_msh = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_msh.inputs["Color"].default_value = (0.44, 0.62, 0.15, 1.0)
    sh_msh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp_m.outputs["Is Shadow Ray"], sh_msh.inputs["Fac"])
    nt.links.new(sh_mix_m.outputs["Shader"], sh_msh.inputs[1])
    nt.links.new(tr_msh.outputs["BSDF"], sh_msh.inputs[2])
    nt.links.new(sh_msh.outputs["Shader"], out_m.inputs["Surface"])
    mats["moss_shoot"] = mat

    # 9. Moss Sporophyte Stalks & Spore Capsules (muted dark red-brown below -> paler tan-olive near capsule, no glow!)
    mat, nt, bsdf = _new_mat("Mat_Sporophyte")
    tc_sp = nt.nodes.new("ShaderNodeTexCoord")
    sep_sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc_sp.outputs["Generated"], sep_sp.inputs["Vector"])
    r_sp = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_sp, [
        (0.52, (0.068, 0.018, 0.008, 1.0)),  # deep muted red-brown lower seta
        (0.80, (0.115, 0.042, 0.016, 1.0)),  # muted russet upper stalk
        (0.92, (0.175, 0.135, 0.075, 1.0)),  # paler muted ochre neck & capsule
        (1.00, (0.215, 0.182, 0.108, 1.0)),  # pale straw-olive capsule tip
    ])
    nt.links.new(sep_sp.outputs["Z"], r_sp.inputs["Fac"])
    nt.links.new(r_sp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.60
    bsdf.inputs["Specular IOR Level"].default_value = 0.16
    bsdf.inputs["Subsurface Weight"].default_value = 0.12
    bsdf.inputs["Subsurface Radius"].default_value = (0.38, 0.22, 0.08)
    bsdf.inputs["Subsurface Scale"].default_value = 0.0018
    mats["sporophyte"] = mat

    # 10. Sword Fern Fronds (matte low-gloss, restrained translucency so sunlit leaflets stay
    #     rich green <= 70% luminance — NEVER white!)
    mat, nt, bsdf = _new_mat("Mat_Fern")
    out_f = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    n_f = nt.nodes.new("ShaderNodeTexNoise")
    n_f.inputs["Scale"].default_value = 6.0
    n_f.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], n_f.inputs["Vector"])

    r_f = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_f, [
        (0.20, (0.018, 0.046, 0.009, 1.0)),
        (0.85, (0.042, 0.084, 0.013, 1.0)),
    ])
    nt.links.new(n_f.outputs["Fac"], r_f.inputs["Fac"])

    r_frand = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_frand, [
        (0.00, (0.74, 0.78, 0.64, 1.0)),
        (1.00, (1.06, 1.10, 0.82, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_frand.inputs["Fac"])

    mix_f = nt.nodes.new("ShaderNodeMix")
    mix_f.data_type = "RGBA"
    mix_f.blend_type = "MULTIPLY"
    mix_f.inputs["Factor"].default_value = 0.55
    nt.links.new(r_f.outputs["Color"], mix_f.inputs[6])
    nt.links.new(r_frand.outputs["Color"], mix_f.inputs[7])
    nt.links.new(mix_f.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.025

    trans_f = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_tf = nt.nodes.new("ShaderNodeMix")
    mix_tf.data_type = "RGBA"
    mix_tf.blend_type = "MULTIPLY"
    mix_tf.inputs["Factor"].default_value = 1.0
    mix_tf.inputs[7].default_value = (0.90, 1.12, 0.30, 1.0)
    nt.links.new(mix_f.outputs[2], mix_tf.inputs[6])
    nt.links.new(mix_tf.outputs[2], trans_f.inputs["Color"])

    sh_mix_f = nt.nodes.new("ShaderNodeMixShader")
    sh_mix_f.inputs["Fac"].default_value = 0.14
    nt.links.new(bsdf.outputs["BSDF"], sh_mix_f.inputs[1])
    nt.links.new(trans_f.outputs["BSDF"], sh_mix_f.inputs[2])
    nt.links.new(sh_mix_f.outputs["Shader"], out_f.inputs["Surface"])
    mats["fern"] = mat

    # 10a. Dead Fern Fronds (matte mid-brown — NEVER shines white like bones!)
    mat, nt, bsdf = _new_mat("Mat_DeadFern")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_df = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_df, [
        (0.00, (0.020, 0.011, 0.005, 1.0)),
        (0.55, (0.036, 0.020, 0.008, 1.0)),
        (1.00, (0.052, 0.030, 0.012, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_df.inputs["Fac"])
    nt.links.new(r_df.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Specular IOR Level"].default_value = 0.02
    mats["dead_fern"] = mat

    # 10b. Redwood Sorrel / Oxalis (clover-like forest-floor ground plants)
    mat, nt, bsdf = _new_mat("Mat_Oxalis")
    out_ox = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_ox = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_ox, [
        (0.00, (0.022, 0.058, 0.012, 1.0)),
        (0.55, (0.040, 0.088, 0.015, 1.0)),
        (1.00, (0.062, 0.112, 0.018, 1.0)),
    ])
    nt.links.new(oinfo.outputs["Random"], r_ox.inputs["Fac"])
    nt.links.new(r_ox.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72
    bsdf.inputs["Specular IOR Level"].default_value = 0.08
    trans_ox = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_tox = nt.nodes.new("ShaderNodeMix")
    mix_tox.data_type = "RGBA"
    mix_tox.blend_type = "MULTIPLY"
    mix_tox.inputs["Factor"].default_value = 1.0
    mix_tox.inputs[7].default_value = (1.55, 1.85, 0.50, 1.0)
    nt.links.new(r_ox.outputs["Color"], mix_tox.inputs[6])
    nt.links.new(mix_tox.outputs[2], trans_ox.inputs["Color"])
    sh_mix_ox = nt.nodes.new("ShaderNodeMixShader")
    sh_mix_ox.inputs["Fac"].default_value = 0.35
    nt.links.new(bsdf.outputs["BSDF"], sh_mix_ox.inputs[1])
    nt.links.new(trans_ox.outputs["BSDF"], sh_mix_ox.inputs[2])
    nt.links.new(sh_mix_ox.outputs["Shader"], out_ox.inputs["Surface"])
    mats["oxalis"] = mat

    # 10c. Woodland Forest Mushrooms (earthy ochre/chestnut caps & pale cream stems)
    mat, nt, bsdf = _new_mat("Mat_MushroomCap")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_mc2 = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_mc2, [
        (0.00, (0.14, 0.075, 0.032, 1.0)),  # chestnut woodland cap
        (0.55, (0.26, 0.175, 0.092, 1.0)),  # honey-ochre bonnet cap
        (1.00, (0.38, 0.30,  0.19,  1.0)),  # pale cream-buff cap
    ])
    nt.links.new(oinfo.outputs["Random"], r_mc2.inputs["Fac"])
    nt.links.new(r_mc2.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.52
    bsdf.inputs["Subsurface Weight"].default_value = 0.35
    bsdf.inputs["Subsurface Radius"].default_value = (0.85, 0.55, 0.25)
    bsdf.inputs["Subsurface Scale"].default_value = 0.008
    mats["mushroom_cap"] = mat

    mat, nt, bsdf = _new_mat("Mat_MushroomStem")
    bsdf.inputs["Base Color"].default_value = (0.34, 0.29, 0.21, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.68
    bsdf.inputs["Subsurface Weight"].default_value = 0.30
    bsdf.inputs["Subsurface Scale"].default_value = 0.005
    mats["mushroom_stem"] = mat

    # 11. Leaf Litter / Brown Needle Mat / Broken Bark / Dry Fronds (darkened ~42% & warmed
    #     to rich damp red-brown so sunlit litter NEVER blows out white!)
    mat, nt, bsdf = _new_mat("Mat_Litter")
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    r_lit = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_lit, [
        (0.00, (0.011, 0.0055, 0.0025, 1.0)),  # wet dark humus needles & bark
        (0.45, (0.030, 0.0130, 0.0045, 1.0)),  # rich damp red-brown Douglas-fir needle mat
        (0.80, (0.048, 0.0210, 0.0070, 1.0)),  # warm russet-chestnut bark & dry frond
        (1.00, (0.066, 0.0300, 0.0090, 1.0)),  # warm red-brown fallen leaf
    ])
    nt.links.new(oinfo.outputs["Random"], r_lit.inputs["Fac"])
    nt.links.new(r_lit.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Specular IOR Level"].default_value = 0.05
    mats["litter"] = mat

    # 12. Shelf Fungi (bracket polypores on log)
    mat, nt, bsdf = _new_mat("Mat_Fungi")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_fu = nt.nodes.new("ShaderNodeTexWave")
    n_fu.wave_type = "RINGS"
    n_fu.rings_direction = "Z"
    n_fu.inputs["Scale"].default_value = 4.5
    n_fu.inputs["Distortion"].default_value = 3.0
    nt.links.new(tc.outputs["Generated"], n_fu.inputs["Vector"])
    r_fu = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_fu, [
        (0.15, (0.12, 0.072, 0.036, 1.0)),
        (0.85, (0.45, 0.39, 0.31, 1.0)),
    ])
    nt.links.new(n_fu.outputs["Fac"], r_fu.inputs["Fac"])
    nt.links.new(r_fu.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Subsurface Weight"].default_value = 0.25
    mats["fungi"] = mat

    # 13. Angular Fractured Mossy Forest Rock (broken wet dark granite, moss ONLY on top!)
    mat, nt, bsdf = _new_mat("Mat_MossRock")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    n_rk = nt.nodes.new("ShaderNodeTexNoise")
    n_rk.inputs["Scale"].default_value = 11.0
    n_rk.inputs["Detail"].default_value = 12.0
    n_rk.inputs["Roughness"].default_value = 0.80
    nt.links.new(tc.outputs["Object"], n_rk.inputs["Vector"])

    vor_rk = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_rk.feature = "DISTANCE_TO_EDGE"
    vor_rk.inputs["Scale"].default_value = 6.5
    nt.links.new(tc.outputs["Object"], vor_rk.inputs["Vector"])

    r_stone = nt.nodes.new("ShaderNodeValToRGB")
    _set_ramp(r_stone, [
        (0.18, (0.012, 0.011, 0.010, 1.0)),  # dark wet woodland granite crevice (no pale blue!)
        (0.55, (0.026, 0.024, 0.021, 1.0)),  # damp dark charcoal-brown forest stone
        (0.86, (0.042, 0.039, 0.034, 1.0)),
    ])
    nt.links.new(n_rk.outputs["Fac"], r_stone.inputs["Fac"])

    # Subtle dark olive moss in upper crevices only (never a bright pale green cap!)
    mul_rn = nt.nodes.new("ShaderNodeMath")
    mul_rn.operation = "MULTIPLY"
    mul_rn.inputs[1].default_value = 0.22
    nt.links.new(n_rk.outputs["Fac"], mul_rn.inputs[0])
    add_rm = nt.nodes.new("ShaderNodeMath")
    add_rm.operation = "ADD"
    nt.links.new(sep_n.outputs["Z"], add_rm.inputs[0])
    nt.links.new(mul_rn.outputs["Value"], add_rm.inputs[1])
    mr_rm = nt.nodes.new("ShaderNodeMapRange")
    mr_rm.inputs["From Min"].default_value = 0.88
    mr_rm.inputs["From Max"].default_value = 0.99
    mr_rm.interpolation_type = "SMOOTHSTEP"
    nt.links.new(add_rm.outputs["Value"], mr_rm.inputs["Value"])

    mix_rm = nt.nodes.new("ShaderNodeMix")
    mix_rm.data_type = "RGBA"
    mix_rm.inputs[7].default_value = (0.018, 0.028, 0.007, 1.0)
    nt.links.new(mr_rm.outputs["Result"], mix_rm.inputs["Factor"])
    nt.links.new(r_stone.outputs["Color"], mix_rm.inputs[6])
    nt.links.new(mix_rm.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    mul_rk = nt.nodes.new("ShaderNodeMath")
    mul_rk.operation = "MULTIPLY"
    nt.links.new(n_rk.outputs["Fac"], mul_rk.inputs[0])
    nt.links.new(vor_rk.outputs["Distance"], mul_rk.inputs[1])
    b_rk = nt.nodes.new("ShaderNodeBump")
    b_rk.inputs["Strength"].default_value = 0.95
    b_rk.inputs["Distance"].default_value = 0.045
    nt.links.new(mul_rk.outputs["Value"], b_rk.inputs["Height"])
    nt.links.new(b_rk.outputs["Normal"], bsdf.inputs["Normal"])
    mats["moss_rock"] = mat

    return mats


# =============================================================================
# Procedural Mesh Builders (Conifers, Hero Trunks+Boughs, Fallen Log, Moss, Ferns, Rocks)
# =============================================================================

def _add_tapered_tube(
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
            ang = 2.0 * math.pi * s / sides
            ring.append(bm.verts.new(p + (u * math.cos(ang) + v * math.sin(ang)) * r))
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


def build_canopy_conifer_mesh(
    name: str,
    seed: int,
    height: float,
    crown_radius: float,
    crown_start_frac: float,
    droop: float,
    snag: bool,
    mats: dict,
    dead_top: bool = False,
) -> bpy.types.Mesh:
    """Build a dense, dark green, feathery conifer cone prototype (>=80% side & 45-deg
    crown coverage verified in pure Python via `conifer_bough.generate_canopy_crown_tris`).
    Trunk stays hidden inside the top 75% of living crowns; ragged drooping tips + sharp leader!
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    color_layer = bm.loops.layers.color.new("needle_fresh")

    # Dense living conifer crown (generated first so trunk bend matches crown centerline 100%!)
    if snag:
        crown_tris = []
        bend_x = rng.uniform(-0.48, 0.48)
        bend_y = rng.uniform(-0.48, 0.48)
    else:
        crown_tris, bend_x, bend_y = conifer_bough.generate_canopy_crown_tris(
            seed=seed,
            height=height,
            crown_radius=crown_radius,
            crown_start_frac=crown_start_frac,
            droop=droop,
        )

    # Trunk hides cleanly inside the dense living crown (stops at 84% height on living trees!)
    trunk_h = height if (snag or dead_top) else height * 0.84
    n_t = 10
    trunk_pts = []
    trunk_rad = []
    base_r = max(0.24, height * 0.017)
    for i in range(n_t):
        t = i / (n_t - 1)
        z = -1.6 + t * (trunk_h + 1.6)
        sw = math.sin(math.pi * t)
        px = bend_x * sw + rng.uniform(-0.06, 0.06) * t
        py = bend_y * sw + rng.uniform(-0.06, 0.06) * t
        r = base_r * ((1.0 - 0.93 * t) ** 1.15)
        if i == 0:
            r *= 1.35
        trunk_pts.append(Vector((px, py, z)))
        trunk_rad.append(max(0.022, r))

    _add_tapered_tube(bm, trunk_pts, trunk_rad, sides=6, mat_idx=0, cap_top=not snag)

    if snag:
        # Weathered dead snag with irregular broken limbs (only 2-3% of trees!)
        for tier in range(8):
            frac = 0.25 + 0.70 * (tier / 7.0)
            z0 = frac * height
            for _ in range(rng.randint(2, 3)):
                ang = rng.uniform(0.0, 2.0 * math.pi)
                blen = crown_radius * rng.uniform(0.32, 0.80) * (1.1 - 0.65 * frac)
                p0 = Vector((bend_x * math.sin(math.pi * frac), bend_y * math.sin(math.pi * frac), z0))
                dir_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
                p1 = p0 + dir_xy * (blen * 0.55) + Vector((0, 0, -blen * 0.22 + rng.uniform(-0.3, 0.3)))
                p2 = p1 + dir_xy * (blen * 0.45) + Vector((0, 0, rng.uniform(-0.4, 0.5)))
                _add_tapered_tube(bm, [p0, p1, p2], [0.09, 0.055, 0.02], sides=4, mat_idx=0)
    else:
        # Dense overlapping conifer crown triangles (guaranteed >= 80% side & 45-deg coverage!)
        for p0, p1, p2, fresh in crown_tris:
            v0 = bm.verts.new(Vector(p0))
            v1 = bm.verts.new(Vector(p1))
            v2 = bm.verts.new(Vector(p2))
            try:
                f = bm.faces.new((v0, v1, v2))
                f.material_index = 1
                f.smooth = True
                for lp in f.loops:
                    lp[color_layer] = (fresh, fresh, fresh, 1.0)
            except ValueError:
                pass

    for f in bm.faces:
        if f.material_index == 0:
            for lp in f.loops:
                lp[color_layer] = (0.0, 0.0, 0.0, 1.0)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if snag:
        mesh.materials.append(mats["snag"])
    else:
        mesh.materials.append(mats["bark"])
        mesh.materials.append(mats["needles"])
    return mesh


def build_hero_trunk_and_bough_transforms(
    name: str,
    seed: int,
    height: float,
    crown_radius: float,
    crown_start_frac: float,
    world_pos: Vector,
    base_yaw: float,
    scale_xy: float,
    scale_z: float,
    corridor: Sequence[Tuple[float, float, float, float]],
    mats: dict,
    detailed_near: bool = False,
) -> Tuple[bpy.types.Mesh, List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]]]:
    """Build a detailed hero buttressed trunk (deep modelled bark furrows + radiating surface
    roots + thin dead stubs on near trunks), AND compute world transforms for instanced
    real-needle conifer boughs (from `conifer_bough.py`) in natural whorls.
    """
    rng = random.Random(seed)
    bm = bmesh.new()

    base_r = max(0.42, height * 0.0175)
    bend_x = rng.uniform(-0.35, 0.35)
    bend_y = rng.uniform(-0.35, 0.35)

    # Near-camera trunks (within ~22 m) get dense vertical rings, 64 radial segments,
    # deep sharp 3D furrowed bark plates (5.5-7.5 cm relief catching low morning sun),
    # flared root buttresses, and barked half-buried surface roots!
    if detailed_near:
        z_levels = [-0.9]
        # Dense 0.24 m vertical spacing in lower 12 m where camera sees close-up bark
        for k in range(51):
            z_levels.append(k * 0.24)
        for k in range(1, 16):
            z_levels.append(12.0 + (height * 0.96 - 12.0) * (k / 15.0))
        sides = 64
    else:
        n_rings_far = 24
        z_levels = [-1.2 + (i / (n_rings_far - 1)) * (height * 0.96 + 1.2) for i in range(n_rings_far)]
        sides = 14

    n_rings = len(z_levels)
    rings = []
    trunk_centers = []
    for i, z in enumerate(z_levels):
        t = max(0.0, min(1.0, z / max(1.0, height * 0.96)))
        cx = bend_x * math.sin(math.pi * t)
        cy = bend_y * math.sin(math.pi * t)
        trunk_centers.append(Vector((cx, cy, z)))
        r_base = base_r * ((1.0 - 0.93 * t) ** 1.08)
        # Above z = 18 m (strictly above floor view!), taper upper crown trunk slender to 1.5 cm
        # so zero thick pale pole shows through the upper canopy at 95 m!
        if z > 18.0:
            w_up = _smoothstep(18.0, height * 0.92, z)
            r_slim = max(0.014, base_r * ((1.0 - 0.985 * t) ** 1.45))
            r_base = r_base * (1.0 - w_up) + r_slim * w_up
        # Pronounced root flare over lower 2.8 m
        buttress = max(0.0, 1.0 - max(0.0, z) / 2.8) ** 2.2
        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            flute = 1.0 + buttress * (
                0.52 * (0.5 + 0.5 * math.cos(6.0 * ang + seed * 0.7))
                + 0.22 * (0.5 + 0.5 * math.sin(3.0 * ang - seed * 0.4))
            )
            if detailed_near and z < 19.0:
                # Deep sharp vertical Douglas-fir bark plates & V-grooves (9-12 cm real 3D relief!)
                # Catches backlit rim light crisply at 1080p — never smooth concrete columns!
                w_ang = ang + 0.052 * math.sin(z * 0.42 + seed) + 0.032 * _fbm2(ang * 2.2 + seed, z * 0.22, 2)
                v_groove = abs(math.sin(w_ang * 10.5 + z * 0.14 + seed)) ** 0.50
                f2 = _ridge2(w_ang * 4.6 + seed * 0.13, z * 0.24 + seed * 0.07, 4)
                plate = (v_groove - 0.50) * 0.112 + (f2 - 0.50) * 0.092
                d_fade = 1.0 - _smoothstep(12.5, 19.0, z)
                rr = max(0.04, r_base * flute + plate * d_fade)
            else:
                bark_disp = 1.0 + 0.068 * math.sin(ang * 7.0 + z * 0.45 + seed)
                rr = max(0.014, r_base * flute * bark_disp)
            ring.append(bm.verts.new(Vector((cx + rr * math.cos(ang), cy + rr * math.sin(ang), z))))
        rings.append(ring)

    for i in range(n_rings - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = 0
            f.smooth = True

    def trunk_pos_at_z(z_val: float) -> Vector:
        t = max(0.0, min(1.0, z_val / max(1.0, height * 0.96)))
        return Vector((bend_x * math.sin(math.pi * t), bend_y * math.sin(math.pi * t), z_val))

    def trunk_pos_at(frac: float) -> Vector:
        return trunk_pos_at_z(max(0.0, min(1.0, frac)) * height * 0.96)

    def _add_gnarled_barked_root(r_pts: Sequence[Vector], r_rads: Sequence[float], r_seed: int, r_sides: int = 14) -> None:
        """Build a half-buried furrowed-bark organic root (tall buttress cross-section near trunk,
        deep longitudinal bark ridges, organic taper — NEVER a smooth green tube!).
        """
        r_rings = []
        n_rp = len(r_pts)
        for i_p, (p, r_base_p) in enumerate(zip(r_pts, r_rads)):
            u_p = i_p / max(1, n_rp - 1)
            if i_p == 0:
                tang = (r_pts[1] - r_pts[0]).normalized()
            elif i_p == n_rp - 1:
                tang = (r_pts[-1] - r_pts[-2]).normalized()
            else:
                tang = (r_pts[i_p + 1] - r_pts[i_p - 1]).normalized()
            side_v = tang.cross(Vector((0.0, 0.0, 1.0)))
            if side_v.length < 1e-4:
                side_v = Vector((1.0, 0.0, 0.0))
            side_v.normalize()
            up_v = side_v.cross(tang).normalized()
            if up_v.z < 0.0:
                up_v = -up_v
            # Vertically taller flared root fin near trunk (u < 0.25), half-buried wider ridge mid-root
            h_stretch = 1.48 - 0.58 * min(1.0, u_p * 2.2)
            w_stretch = 0.85 + 0.30 * min(1.0, u_p * 1.8)
            r_ring = []
            for s in range(r_sides):
                ang = 2.0 * math.pi * s / r_sides
                ca, sa = math.cos(ang), math.sin(ang)
                # Real longitudinal bark furrows & gnarled root knots along the root surface
                furrow = 1.0 + 0.16 * (abs(math.sin(ang * 5.0 + u_p * 3.5 + r_seed)) ** 0.6 - 0.5)
                knot = 1.0 + 0.14 * _fbm2(u_p * 4.5 + r_seed * 0.3, ang * 1.6, 3)
                # Slightly flatten bottom half buried in soil
                vert_scale = h_stretch if sa >= 0.0 else 0.72
                offset = side_v * (ca * r_base_p * w_stretch * furrow * knot) + up_v * (sa * r_base_p * vert_scale * furrow * knot)
                r_ring.append(bm.verts.new(p + offset))
            r_rings.append(r_ring)
        for i_p in range(n_rp - 1):
            ra, rb = r_rings[i_p], r_rings[i_p + 1]
            for s in range(r_sides):
                sn = (s + 1) % r_sides
                f = bm.faces.new((ra[s], ra[sn], rb[sn], rb[s]))
                f.material_index = 0
                f.smooth = True
        tip = bm.verts.new(r_pts[-1] + (r_pts[-1] - r_pts[-2]).normalized() * (r_rads[-1] * 1.2))
        last = r_rings[-1]
        for s in range(r_sides):
            sn = (s + 1) % r_sides
            f = bm.faces.new((last[s], last[sn], tip))
            f.material_index = 0
            f.smooth = True

    # Radiating gnarled barked half-buried surface roots hugging real terrain_z(wx, wy) on near trunks!
    if detailed_near:
        cyaw, syaw = math.cos(base_yaw), math.sin(base_yaw)
        n_roots = 7
        for r_i in range(n_roots):
            r_ang = (2.0 * math.pi * r_i / n_roots) + rng.uniform(-0.28, 0.28)
            r_len = rng.uniform(2.0, 3.8)
            r_rad0 = base_r * rng.uniform(0.32, 0.46)
            wiggle_phase = rng.uniform(0.0, 6.283)
            r_pts = []
            r_rads = []
            n_rseg = 16
            for k in range(n_rseg):
                u = k / (n_rseg - 1)
                dist = base_r * 0.48 + r_len * u
                lat = 0.28 * math.sin(u * math.pi * 1.8 + wiggle_phase) * (u ** 0.8)
                lx = math.cos(r_ang) * dist - math.sin(r_ang) * lat
                ly = math.sin(r_ang) * dist + math.cos(r_ang) * lat
                wx = world_pos.x + (lx * cyaw - ly * syaw) * scale_xy
                wy = world_pos.y + (lx * syaw + ly * cyaw) * scale_xy
                gz = terrain_z(wx, wy)
                # Strong organic buttress taper -> slender diving rootlet
                rr = max(0.014, r_rad0 * ((1.0 - 0.92 * u) ** 1.45))
                if k == 0:
                    wz = world_pos.z + rng.uniform(0.55, 0.90) * scale_z
                elif k == n_rseg - 1:
                    wz = gz - 0.22
                else:
                    # Arch out of trunk flare, then stay HALF-BURIED along soil with low organic knuckles
                    butt_arch = (1.0 - u) ** 3.2 * 0.46
                    knuckle = 0.040 * math.sin(u * math.pi * 2.8 + r_i * 1.7) * (1.0 - u)
                    sink = -0.14 * _smoothstep(0.65, 1.0, u)
                    wz = gz + rr * 0.04 + butt_arch + knuckle + sink
                lz = (wz - world_pos.z) / max(0.1, scale_z)
                r_pts.append(Vector((lx, ly, lz)))
                r_rads.append(rr)
            _add_gnarled_barked_root(r_pts, r_rads, seed + r_i * 17, r_sides=14)

            # Organic forked secondary root diving into soil from mid-root
            if r_len > 2.3:
                f_idx = 6
                f_base = r_pts[f_idx]
                f_ang = r_ang + rng.choice((-1.0, 1.0)) * rng.uniform(0.45, 0.78)
                f_len = rng.uniform(0.85, 1.45)
                f_rad0 = r_rads[f_idx] * 0.72
                f_pts, f_rads = [f_base], [f_rad0]
                for fk in range(1, 8):
                    fu = fk / 7.0
                    fx_l = f_base.x + math.cos(f_ang) * f_len * fu
                    fy_l = f_base.y + math.sin(f_ang) * f_len * fu
                    fwx = world_pos.x + (fx_l * cyaw - fy_l * syaw) * scale_xy
                    fwy = world_pos.y + (fx_l * syaw + fy_l * cyaw) * scale_xy
                    fgz = terrain_z(fwx, fwy)
                    frr = max(0.010, f_rad0 * ((1.0 - 0.88 * fu) ** 1.3))
                    fwz = fgz + frr * 0.02 - 0.16 * (fu ** 1.6)
                    f_pts.append(Vector((fx_l, fy_l, (fwz - world_pos.z) / max(0.1, scale_z))))
                    f_rads.append(frr)
                _add_gnarled_barked_root(f_pts, f_rads, seed + r_i * 31 + 5, r_sides=10)

    # Thin crooked dead branch stubs along bare lower trunk (14-18 fine dead twigs, never blunt poles!)
    n_stubs = 16 if detailed_near else 8
    for _ in range(n_stubs):
        frac = rng.uniform(0.04, crown_start_frac * 0.96)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        p0 = trunk_pos_at(frac)
        d_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
        side_xy = Vector((-math.sin(ang), math.cos(ang), 0.0))
        slen = rng.uniform(0.35, 1.35)
        r_st = rng.uniform(0.014, 0.026)
        p1 = p0 + d_xy * (slen * 0.45) + side_xy * rng.uniform(-0.08, 0.08) + Vector((0, 0, -0.20 * slen))
        p2 = p0 + d_xy * slen + side_xy * rng.uniform(-0.14, 0.14) + Vector((0, 0, -0.42 * slen + rng.uniform(-0.15, 0.15)))
        _add_tapered_tube(bm, [p0, p1, p2], [r_st, r_st * 0.55, 0.004], sides=5, mat_idx=0)
        # Occasional fine secondary dead twig fork
        if slen > 0.65:
            fdir = (d_xy * 0.6 + side_xy * rng.choice((-0.8, 0.8)) + Vector((0, 0, rng.uniform(-0.35, 0.15)))).normalized()
            _add_tapered_tube(bm, [p1, p1 + fdir * (slen * 0.38)], [r_st * 0.45, 0.003], sides=4, mat_idx=0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["bark"])

    # Build instanced bough transforms in world space (base hero bough prototype is length = 2.6 m along +X)
    bough_proto_len = 2.6
    tree_mat = (
        Matrix.Translation(world_pos)
        @ Matrix.Rotation(base_yaw, 4, "Z")
        @ Matrix.Diagonal((scale_xy, scale_xy, scale_z, 1.0))
    )

    # Dense full-crown HeroBough layout matching upgraded conifers (covers upper 70%+ completely
    # from above at 95 m with continuous pearl-free top 25% spire, zero bare pale trunk!)
    boughs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], int]] = []
    hf_lo = crown_start_frac
    hf_hi = 0.968
    h_world = height * scale_z
    cr_world = crown_radius * scale_xy

    z_cur = hf_lo * h_world
    z_max = hf_hi * h_world
    tier_zs: List[Tuple[float, float]] = []
    while z_cur <= z_max:
        hf = z_cur / h_world
        ce = conifer_bough.crown_taper_profile(hf)
        if hf < 0.68:
            dz = max(0.85, min(1.45, h_world / 31.0)) * rng.uniform(0.84, 1.16)
        else:
            bl_nom = max(0.24, cr_world * max(0.04, ce))
            dz = max(0.18, min(0.46, bl_nom * 0.30)) * rng.uniform(0.84, 1.16)
        tier_zs.append((z_cur, dz))
        z_cur += dz

    for wt, (z_rel, dz_step) in enumerate(tier_zs):
        hf = min(0.975, z_rel / h_world)
        tf = max(0.0, min(1.0, (hf - hf_lo) / max(1e-4, hf_hi - hf_lo)))
        p_local = trunk_pos_at(min(1.0, hf / 0.96))
        p_w = tree_mat @ p_local
        ce = conifer_bough.crown_taper_profile(hf)
        eff_env = max(0.032, ce)
        if hf < 0.40:
            n_b = max(6, int(round(7.5 - 1.5 * tf)))
        elif hf < 0.70:
            n_b = 9
        else:
            n_b = 6 if hf < 0.86 else 5
        ang_base = wt * 2.39996323 + rng.uniform(-0.26, 0.26)

        for b in range(n_b):
            ang_local = ang_base + (2.0 * math.pi * b / n_b) + rng.uniform(-0.24, 0.24)
            ang_world = ang_local + base_yaw
            len_jit = rng.uniform(0.92, 1.07) if hf >= 0.72 else rng.uniform(0.84, 1.16)
            target_len = max(0.18, cr_world * eff_env * len_jit)
            pitch_y = math.radians(6.0 * (1.0 - tf) - 38.0 * (tf ** 1.35) + rng.uniform(-3.5, 3.5))
            dir_w = Vector((math.cos(ang_world) * math.cos(pitch_y), math.sin(ang_world) * math.cos(pitch_y), -math.sin(pitch_y)))
            z_stag = rng.uniform(-0.52 * dz_step, 0.52 * dz_step) if hf >= 0.68 else rng.uniform(-0.24, 0.24)
            p_att = p_w + Vector((0, 0, z_stag))

            safe_len = target_len
            for test_frac in (0.45, 0.72, 0.95):
                test_p = p_att + dir_w * (safe_len * test_frac)
                clr = min_dist_point_to_corridor(test_p, corridor)
                if clr < 2.2:
                    safe_len = min(safe_len, safe_len * max(0.25, (clr - 0.5) / 2.2))
            if safe_len < 0.18:
                continue

            sc = safe_len / bough_proto_len
            sc_lat = max(0.12, sc * (1.10 + 0.14 * (1.0 - tf))) if hf >= 0.72 else max(0.26, sc * (1.12 + 0.32 * tf))
            roll_x = math.radians(rng.uniform(-9.0, 9.0))
            boughs.append((
                (p_att.x, p_att.y, p_att.z),
                (roll_x, pitch_y, ang_world),
                (sc, sc_lat, sc_lat),
                (wt + b) % 2,
            ))

    return mesh, boughs


def _log_moss_cov(x: float, u: float, v: float) -> float:
    """Shared smooth moss coverage field on the fallen log (0..1).
    Blanket fades to Alpha=0 over cov in [0.38..0.74] (~4 cm inside the dense shoots),
    while individual moss tufts grow densely to cov=0.42 and feather onto bare bark down to cov=0.06.
    """
    end_fade = _smoothstep(0.0, 0.12, u) * _smoothstep(1.0, 0.86, u)
    edge_fade = _smoothstep(0.0, 0.14, v) * _smoothstep(1.0, 0.84, v)
    tongue_reach = (
        0.70
        + 0.16 * math.sin(x * 3.4 + 0.5)
        + 0.10 * math.cos(x * 7.2 - 1.1)
        + 0.10 * _fbm2(x * 1.8 - 2.4, 1.3, 3)
    )
    hero_keep = math.exp(-0.5 * (x / 0.52) ** 2) * math.exp(-0.5 * ((v - 0.48) / 0.24) ** 2)
    front_tongue = 1.0 - _smoothstep(tongue_reach - 0.08, tongue_reach + 0.06, v)
    patch_n = _fbm2(x * 1.1 + 1.4, v * 3.6 - 0.7, 4)
    return max(hero_keep, front_tongue * _smoothstep(-0.26, 0.18, patch_n + 0.14)) * end_fade * edge_fade


def build_fallen_log_and_moss(col: bpy.types.Collection, mats: dict) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Build a clearly cylindrical 54 cm-thick fallen conifer trunk rising proudly above the
    forest floor, with a jagged splintered broken left end visible at 5-3.5 m, deeply fissured
    bark showing clearly along the front flank, and thick cushion moss draped over the top in
    scalloped overhanging tongues (while keeping the 30 cm hero spot at (0,0) untouched at z=-0.016 m).
    """
    log_yaw = math.radians(24.0)
    log_len = 5.4
    log_x_off = 0.30   # left splintered broken end sits at x ~ -2.40 m (clearly visible at 5 m & 3.5 m!)
    base_rad = 0.27    # 54 cm diameter fallen trunk (clearly round 45-60 cm trunk, never a flat mat!)
    log_center_z = -0.36

    # 1. Hero Fallen Log Mesh (higher resolution 160x72 for crisp organic bark, zero smooth clay facets!)
    bm = bmesh.new()
    n_len = 160
    n_rad = 72
    rings = []
    for i in range(n_len):
        u = i / (n_len - 1)
        x = (u - 0.5) * log_len + log_x_off
        taper = 1.08 - 0.18 * u
        bow_y = 0.14 * math.sin(u * math.pi) - 0.06
        bow_z = 0.025 * math.sin(u * math.pi) - 0.07 * max(0.0, u - 0.62) ** 1.4
        r_u = base_rad * taper
        ring = []
        for j in range(n_rad):
            ang = 2.0 * math.pi * j / n_rad
            # Deep real-geometry bark plates & fissures catching side/back rim light
            ridge = (
                0.018 * math.sin(ang * 10.0 + x * 1.4)
                + 0.012 * math.sin(ang * 19.0 - x * 2.6)
                + 0.024 * _fbm2(x * 1.3 + 2.0, ang * 1.8, 4)
            )
            # Organic rot scoop on camera-facing flank near x = -1.20 m
            rot_d = math.hypot((x + 1.20) / 0.45, (ang - math.radians(195.0)) / 0.50)
            rot_cut = -0.055 * math.exp(-rot_d * rot_d)
            end_x = x
            if i == 0:
                # Dramatic splintered broken left end visible at 5-3.5 m!
                end_x -= 0.26 * (0.5 + 0.5 * math.sin(ang * 5.0 + 0.6)) + 0.14 * math.sin(ang * 11.0)
            elif i == n_len - 1:
                end_x += 0.20 * (0.5 + 0.5 * math.cos(ang * 4.0 - 0.4)) + 0.10 * math.sin(ang * 9.0)
            rr = max(0.14, r_u + ridge + rot_cut)
            cy = bow_y + rr * math.cos(ang)
            cz = bow_z + rr * math.sin(ang)
            ring.append(bm.verts.new(Vector((end_x, cy, cz))))
        rings.append(ring)

    for i in range(n_len - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            f.material_index = 0
            f.smooth = True

    # Closed multi-ring volumetric broken wood ends (stepped jagged splintered heartwood!)
    for end_idx, sign in ((0, -1.0), (n_len - 1, 1.0)):
        r_outer = rings[end_idx]
        c_end = sum((v.co for v in r_outer), Vector()) / n_rad
        inner_rings = [r_outer]
        for step_k, (rad_f, depth_off) in enumerate(((0.76, 0.06), (0.46, -0.05), (0.18, -0.13))):
            ir = []
            for j, vo in enumerate(r_outer):
                ang = 2.0 * math.pi * j / n_rad
                splinter = 0.09 * math.sin(ang * 7.0 + step_k * 1.9 + sign) + 0.05 * math.cos(ang * 13.0)
                p = c_end.lerp(vo.co, rad_f)
                p.x += sign * (depth_off + splinter)
                ir.append(bm.verts.new(p))
            inner_rings.append(ir)
        for rk in range(len(inner_rings) - 1):
            ra, rb = inner_rings[rk], inner_rings[rk + 1]
            for j in range(n_rad):
                jn = (j + 1) % n_rad
                verts = (ra[jn], ra[j], rb[j], rb[jn]) if sign < 0 else (ra[j], ra[jn], rb[jn], rb[j])
                f = bm.faces.new(verts)
                f.material_index = 1
                f.smooth = False
        # Close innermost hollow core cleanly
        cv = bm.verts.new(c_end + Vector((sign * -0.15, 0.0, 0.0)))
        r_in = inner_rings[-1]
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            verts = (r_in[jn], r_in[j], cv) if sign < 0 else (r_in[j], r_in[jn], cv)
            f = bm.faces.new(verts)
            f.material_index = 1
            f.smooth = False

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_log = bpy.data.meshes.new("Hero_FallenLog_Mesh")
    bm.to_mesh(mesh_log)
    bm.free()
    mesh_log.materials.append(mats["log_bark"])
    mesh_log.materials.append(mats["log_heartwood"])

    obj_log = bpy.data.objects.new("Hero_FallenLog", mesh_log)
    obj_log.location = (0.0, 0.0, log_center_z)
    obj_log.rotation_euler = (0.0, 0.0, log_yaw)
    col.objects.link(obj_log)

    # 2. High-res Moss Blanket (260x110) shrunk smoothly 4 cm INSIDE the outermost dense moss
    #    tufts via `moss_edge` procedural alpha + moss-green-to-bark blend (ZERO brown slab or
    #    stair-stepped edges on bark!). Hero 30 cm spot around (0,0) stays untouched at z=-0.016 m!
    bm_m = bmesh.new()
    edge_layer = bm_m.loops.layers.color.new("moss_edge")
    nu = 260
    nv = 110
    grid = []
    thick_grid = []
    edge_grid = []
    for i in range(nu):
        u = i / (nu - 1)
        x = (u - 0.5) * (log_len * 0.88) + log_x_off
        u_log = 0.06 + 0.88 * u
        taper = 1.08 - 0.18 * u_log
        bow_y = 0.14 * math.sin(u_log * math.pi) - 0.06
        bow_z = 0.025 * math.sin(u_log * math.pi) - 0.07 * max(0.0, u_log - 0.62) ** 1.4
        r_u = base_rad * taper
        row = []
        trow = []
        erow = []
        for j in range(nv):
            v = j / (nv - 1)
            ang = math.radians(16.0 + 154.0 * v)
            cov = _log_moss_cov(x, u, v)

            # Shrink visible blanket ~4 cm inside dense moss tufts (`edge_val` ramps 0->1 over cov 0.38..0.74)
            # while keeping full `cov` mesh footprint for moss shoot scatter onto the bare bark!
            edge_val = _smoothstep(0.38, 0.74, cov)
            bolster = (
                0.020
                + 0.014 * max(0.0, _fbm2(x * 2.1 + 4.1, v * 5.8 - 1.3, 4) + 0.35)
                + 0.006 * _fbm2(x * 8.5 - 2.3, v * 18.0, 3)
            )
            thick = bolster * edge_val
            # Flush with bark wherever edge_val -> 0 (zero raised dark brown step!)
            rr = r_u + thick + 0.0015 * cov
            cy = bow_y + rr * math.cos(ang)
            cz = bow_z + rr * math.sin(ang)
            row.append(bm_m.verts.new(Vector((x, cy, cz))))
            trow.append(cov)
            erow.append(edge_val)
        grid.append(row)
        thick_grid.append(trow)
        edge_grid.append(erow)

    # STRICT OUTWARD WINDING ORDER + populate smooth `moss_edge` attribute!
    for i in range(nu - 1):
        for j in range(nv - 1):
            cmax = max(
                thick_grid[i][j], thick_grid[i + 1][j],
                thick_grid[i + 1][j + 1], thick_grid[i][j + 1],
            )
            if cmax < 0.04:
                continue
            f = bm_m.faces.new((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]))
            f.smooth = True
            evals = (edge_grid[i][j], edge_grid[i][j + 1], edge_grid[i + 1][j + 1], edge_grid[i + 1][j])
            for lp, ev in zip(f.loops, evals):
                lp[edge_layer] = (ev, ev, ev, 1.0)

    loose_v = [v for v in bm_m.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm_m, geom=loose_v, context="VERTS")

    mesh_moss = bpy.data.meshes.new("Hero_MossBlanket_Mesh")
    bm_m.to_mesh(mesh_moss)
    bm_m.free()
    mesh_moss.materials.append(mats["log_moss_blanket"])

    obj_moss = bpy.data.objects.new("Hero_MossBlanket", mesh_moss)
    obj_moss.location = (0.0, 0.0, log_center_z)
    obj_moss.rotation_euler = (0.0, 0.0, log_yaw)
    col.objects.link(obj_moss)

    # Calibrate exact Z so hero moss substrate at (0,0) sits right at z = -0.016 m
    inv_mat = Matrix.Translation(Vector((0, 0, log_center_z))) @ Matrix.Rotation(log_yaw, 4, "Z")
    best_z = None
    best_d2 = 1e9
    for vert in mesh_moss.vertices:
        wp = inv_mat @ vert.co
        d2 = wp.x * wp.x + wp.y * wp.y
        if d2 < best_d2:
            best_d2 = d2
            best_z = wp.z
    if best_z is not None:
        dz_shift = -0.016 - best_z
        obj_log.location.z += dz_shift
        obj_moss.location.z += dz_shift

    # 2b. Subtle Organic Soil & Duff Berm tucking ONLY the very bottom of the round trunk into soil
    #     (low enough that 35-42 cm of cylindrical bark flank stays clearly visible at 5-3.5 m!)
    bm_b = bmesh.new()
    bu, bv = 64, 18
    cyaw, syaw = math.cos(log_yaw), math.sin(log_yaw)
    bgrid = []
    for i in range(bu):
        u = i / (bu - 1)
        lx = (u - 0.5) * (log_len * 1.06) + log_x_off
        u_c = max(0.0, min(1.0, ((lx - log_x_off) / log_len) + 0.5))
        bow_y = 0.14 * math.sin(u_c * math.pi) - 0.06
        end_env = _smoothstep(0.0, 0.14, u) * _smoothstep(1.0, 0.86, u)
        row = []
        for j in range(bv):
            v = -1.0 + 2.0 * (j / (bv - 1))
            ly = bow_y + v * 0.68
            wx = lx * cyaw - ly * syaw
            wy = lx * syaw + ly * cyaw
            gz = terrain_z(wx, wy)
            cross_env = math.exp(-0.5 * ((abs(v) - 0.34) / 0.28) ** 2) * (1.0 - _smoothstep(0.75, 1.0, abs(v)))
            lump = 0.042 + 0.036 * (_fbm2(wx * 2.1 + 5.2, wy * 2.1 - 3.1, 3) + 0.5)
            wz = gz - 0.025 + lump * cross_env * end_env
            row.append(bm_b.verts.new(Vector((wx, wy, wz))))
        bgrid.append(row)
    for i in range(bu - 1):
        for j in range(bv - 1):
            f = bm_b.faces.new((bgrid[i][j], bgrid[i + 1][j], bgrid[i + 1][j + 1], bgrid[i][j + 1]))
            f.smooth = True
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    mesh_berm = bpy.data.meshes.new("Hero_LogBaseBerm_Mesh")
    bm_b.to_mesh(mesh_berm)
    bm_b.free()
    mesh_berm.materials.append(mats["terrain"])
    obj_berm = bpy.data.objects.new("Hero_LogBaseBerm", mesh_berm)
    col.objects.link(obj_berm)

    # Shelf fungi removed (read as flat white paper rectangles along bottom of log)
    return obj_log, obj_moss


def build_moss_shoot_prototypes(mats: dict) -> bpy.types.Collection:
    """Create 6 miniature upright leafy moss gametophyte prototypes:
    00..02: Leafy moss gametophytes (2.0-3.6 cm tall)
    03..05: Leafy moss gametophytes + slender sporophyte stalks with 50%+ height variation
            (short, medium, tall — thin muted red-brown seta fading paler toward nodding capsule).
    """
    proto_col = bpy.data.collections.new("MossShootPrototypes")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    sporo_height_mults = {3: 1.32, 4: 1.85, 5: 2.48}

    for idx in range(6):
        rng = random.Random(9100 + idx * 37)
        bm = bmesh.new()
        h = rng.uniform(0.020, 0.036)  # 2.0 - 3.6 cm upright shoots (miniature trees!)
        lean_x = rng.uniform(-0.0045, 0.0045)
        lean_y = rng.uniform(-0.0045, 0.0045)

        stem_pts = [
            Vector((0.0, 0.0, -0.004)),
            Vector((lean_x * 0.45, lean_y * 0.45, h * 0.5)),
            Vector((lean_x, lean_y, h)),
        ]
        _add_tapered_tube(bm, stem_pts, [0.0011, 0.0008, 0.0004], sides=4, mat_idx=0)

        # Whorled pointed translucent moss leaves spiraling up the stem (star-moss!)
        n_leaves = 18 if idx < 3 else 20
        golden_angle = 2.399963
        for k in range(n_leaves):
            tf = 0.14 + 0.86 * (k / (n_leaves - 1))
            ang = k * golden_angle + rng.uniform(-0.14, 0.14)
            p_base = Vector((lean_x * tf, lean_y * tf, h * tf))
            elev = math.radians(12.0 + 58.0 * tf)
            llen = rng.uniform(0.0055, 0.0095) * (0.72 + 0.48 * math.sin(math.pi * tf))
            lwid = llen * 0.32
            ldir = Vector((math.cos(ang) * math.cos(elev), math.sin(ang) * math.cos(elev), math.sin(elev)))
            side = Vector((-math.sin(ang), math.cos(ang), 0.0))
            v0 = bm.verts.new(p_base)
            v1 = bm.verts.new(p_base + ldir * (llen * 0.45) + side * lwid)
            v2 = bm.verts.new(p_base + ldir * llen + Vector((0, 0, -llen * 0.14)))
            v3 = bm.verts.new(p_base + ldir * (llen * 0.45) - side * lwid)
            try:
                f = bm.faces.new((v0, v1, v2, v3))
                f.material_index = 0
                f.smooth = True
            except ValueError:
                pass

        # Variants 3..5: hair-thin sporophyte stalks of varied height (short/med/tall) + delicate nodding capsule!
        if idx in sporo_height_mults:
            sh = h * sporo_height_mults[idx]
            arc_x = rng.uniform(-0.004, 0.004)
            arc_y = rng.uniform(-0.004, 0.004)
            nod_ang = rng.uniform(0.0, 6.283)
            sp_pts = [
                Vector((lean_x * 0.6, lean_y * 0.6, h * 0.82)),
                Vector((lean_x * 1.1 + arc_x * 0.5, lean_y * 1.1 + arc_y * 0.5, sh * 0.62)),
                Vector((lean_x * 1.4 + arc_x, lean_y * 1.4 + arc_y, sh)),
                Vector((lean_x * 1.4 + arc_x + math.cos(nod_ang) * 0.0022, lean_y * 1.4 + arc_y + math.sin(nod_ang) * 0.0022, sh - 0.0026)),
            ]
            _add_tapered_tube(bm, sp_pts, [0.00042, 0.00032, 0.00028, 0.00120], sides=5, mat_idx=1)

        mesh = bpy.data.meshes.new(f"{idx:02d}_MossShootProto")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["moss_shoot"])
        mesh.materials.append(mats["sporophyte"])
        obj = bpy.data.objects.new(f"{idx:02d}_MossShootProto", mesh)
        proto_col.objects.link(obj)

    return proto_col


def scatter_moss_shoots_and_log_litter(
    obj_moss: bpy.types.Object,
    obj_log: bpy.types.Object,
    moss_proto_col: bpy.types.Collection,
    litter_proto_col: bpy.types.Collection,
    target_col: bpy.types.Collection,
) -> Tuple[int, int]:
    """Populate ~36,000 individual 3D upright moss shoots + ~500 tiny fallen needles/twigs caught in the moss!"""
    rng = random.Random(5511)
    mesh_m = obj_moss.data
    mat_w = Matrix.Translation(obj_moss.location) @ obj_moss.rotation_euler.to_matrix().to_4x4()
    log_center_w = obj_log.location

    polys = mesh_m.polygons
    verts = mesh_m.vertices

    points: List[Tuple[float, float, float]] = []
    rots: List[Tuple[float, float, float]] = []
    scales: List[Tuple[float, float, float]] = []
    variants: List[int] = []

    lit_pts: List[Tuple[float, float, float]] = []
    lit_rots: List[Tuple[float, float, float]] = []
    lit_scs: List[Tuple[float, float, float]] = []
    lit_vars: List[int] = []

    for poly in polys:
        v_ids = poly.vertices
        if len(v_ids) < 3:
            continue
        p0 = mat_w @ verts[v_ids[0]].co
        p1 = mat_w @ verts[v_ids[1]].co
        p2 = mat_w @ verts[v_ids[2]].co
        p3 = mat_w @ verts[v_ids[3]].co if len(v_ids) >= 4 else p2
        center = (p0 + p1 + p2 + p3) * 0.25

        # Exact coverage from shared `_log_moss_cov` (independent of bark furrow noise!)
        c_local = (verts[v_ids[0]].co + verts[v_ids[1]].co + verts[v_ids[2]].co) / 3.0
        u_m = max(0.0, min(1.0, ((c_local.x - 0.30) / (5.4 * 0.88)) + 0.5))
        u_log = 0.06 + 0.88 * u_m
        bow_y = 0.14 * math.sin(u_log * math.pi) - 0.06
        bow_z = 0.025 * math.sin(u_log * math.pi) - 0.07 * max(0.0, u_log - 0.62) ** 1.4
        ang_deg = math.degrees(math.atan2(c_local.z - bow_z, c_local.y - bow_y))
        v_m = max(0.0, min(1.0, (ang_deg - 16.0) / 154.0))
        cov_local = _log_moss_cov(c_local.x, u_m, v_m)
        if cov_local < 0.06:
            continue
        # Dense shoots extend ~4 cm PAST the shrunk blanket (which fades out at cov=0.38..0.74)
        # and feather as individual tufts right onto the bare log bark down to cov=0.06!
        edge_density = _smoothstep(0.06, 0.42, cov_local)

        # Compute outward normal (ensure pointing away from log centerline)
        normal = ((p1 - p0).cross(p2 - p0)).normalized()
        if normal.z < 0.0 and (center.z > log_center_w.z):
            normal = -normal
        if normal.z < 0.05:
            continue

        # Match exact moss island density (~42,000 shoots/m^2 near 20-65 cm) on 260x110 finer mesh
        # (~5.4x smaller quads -> divide per-quad count by 5.4 so total density stays identical!)
        dist_hero = math.hypot(center.x, center.y)
        if dist_hero < 0.65:
            base_count = 7
        elif dist_hero < 1.45:
            base_count = 3
        else:
            base_count = 1
        count = max(1, int(round(base_count * (0.25 + 0.75 * edge_density))))

        for _ in range(count):
            if edge_density < 0.95 and rng.random() > (0.10 + 0.90 * edge_density):
                continue
            a = rng.random()
            b = rng.random()
            pt = p0.lerp(p1, a).lerp(p3.lerp(p2, a), b)
            # Seamless handoff into the Beat 4 detailed moss island (exact same shoot shapes,
            # leaf size, material, density, group lean & height noise -> ONE unified carpet!):
            pt_r = math.hypot(pt.x, pt.y)
            if pt_r < moss_island.ISLAND_INNER_R_M:
                continue
            if pt_r < moss_island.ISLAND_OUTER_R_M:
                t_keep = (pt_r - moss_island.ISLAND_INNER_R_M) / (
                    moss_island.ISLAND_OUTER_R_M - moss_island.ISLAND_INNER_R_M
                )
                if rng.random() > t_keep:
                    continue
            # Match island sunlit FBM gap pattern so density flows continuously across r = 20..25 cm!
            gap_n = _fbm2(pt.x * 24.0 + 3.1, pt.y * 24.0 - 1.7, 3)
            if gap_n < -0.26 and rng.random() < 0.60:
                continue
            up_dir = (Vector((0, 0, 1)) * 0.78 + normal * 0.22).normalized()
            quat = Vector((0, 0, 1)).rotation_difference(up_dir)
            eul = quat.to_euler("XYZ")
            lean_gx = 0.24 * _fbm2(pt.x * 13.0 + 1.1, pt.y * 13.0 + 5.7, 2)
            lean_gy = 0.24 * _fbm2(pt.x * 13.0 - 6.3, pt.y * 13.0 - 2.4, 2)
            eul.z += rng.uniform(0.0, 2.0 * math.pi)
            eul.x += lean_gx + rng.uniform(-0.14, 0.14)
            eul.y += lean_gy + rng.uniform(-0.14, 0.14)

            # Same world-space height modulation & shoot scale range; shorter tufts at feathered edge!
            h_clump = 1.0 + 0.22 * _fbm2(pt.x * 16.0 - 4.2, pt.y * 16.0 + 2.8, 3)
            edge_h = 0.55 + 0.45 * edge_density
            sc_xy = rng.uniform(0.80, 1.14) * (0.72 + 0.28 * edge_density)
            sc_z = rng.uniform(0.62, 1.24) * h_clump * edge_h

            # Exact same 10 shoot shapes (0..4 star, 5..9 Plagiomnium) + sparse sporophytes (10..11)
            sporo_cluster = _fbm2(pt.x * 5.2 + 1.3, pt.y * 5.2 - 0.8, 3)
            if edge_density > 0.7 and sporo_cluster > 0.22 and rng.random() < 0.032:
                var = rng.randint(10, 11)
                sc_z *= rng.uniform(0.85, 1.25)
            else:
                var = rng.randint(0, 4) if rng.random() < 0.68 else rng.randint(5, 9)
            points.append((pt.x, pt.y, pt.z - 0.0012))
            rots.append((eul.x, eul.y, eul.z))
            scales.append((sc_xy, sc_xy, sc_z))
            variants.append(var)

        # Scatter tiny fallen conifer needles, dry leaf fragments, & miniature twigs caught IN the moss!
        # Scaled by 1/5.4 to match 260x110 finer quads (~500 total pieces).
        # Leave r <= ISLAND_INNER_R_M (20 cm) to moss_island.py so its own needles/crumbs respect the Beat 4 corridor.
        lit_prob = 0.045 if dist_hero < 0.8 else 0.015
        if rng.random() < lit_prob and dist_hero > moss_island.ISLAND_INNER_R_M:
            a = rng.random()
            b = rng.random()
            pt = p0.lerp(p1, a).lerp(p3.lerp(p2, a), b)
            quat = Vector((0, 0, 1)).rotation_difference(normal)
            eul = quat.to_euler("XYZ")
            eul.z += rng.uniform(0.0, 2.0 * math.pi)
            eul.x += rng.uniform(-0.25, 0.25)
            eul.y += rng.uniform(-0.25, 0.25)
            # Tiny natural debris scale (fallen fir needles & small twigs caught among moss shoots)
            lsc = rng.uniform(0.32, 0.62)
            lv = 0 if rng.random() < 0.58 else (2 if rng.random() < 0.78 else 1)
            lit_pts.append((pt.x, pt.y, pt.z + 0.012))
            lit_rots.append((eul.x, eul.y, eul.z))
            lit_scs.append((lsc, lsc, lsc))
            lit_vars.append(lv)

    # Stray single moss tufts & small colonies on bare bark 2-10 cm beyond the moss blanket edge
    # (completely dissolves any felt-like patch border on the log flank!)
    log_mat_w = Matrix.Translation(obj_log.location) @ obj_log.rotation_euler.to_matrix().to_4x4()
    for _ in range(280):
        lx_t = rng.uniform(-2.15, 2.45)
        u_t = max(0.0, min(1.0, ((lx_t - 0.30) / 5.4) + 0.5))
        taper_t = 1.08 - 0.18 * u_t
        bow_yt = 0.14 * math.sin(u_t * math.pi) - 0.06
        bow_zt = 0.025 * math.sin(u_t * math.pi) - 0.07 * max(0.0, u_t - 0.62) ** 1.4
        r_ut = 0.27 * taper_t + 0.003
        # Camera-facing front-upper bark flank just beyond overhanging moss tongues (ang 115..195 deg)
        ang_t = math.radians(rng.uniform(118.0, 192.0))
        p_loc_t = Vector((lx_t, bow_yt + r_ut * math.cos(ang_t), bow_zt + r_ut * math.sin(ang_t)))
        pt_w = log_mat_w @ p_loc_t
        if math.hypot(pt_w.x, pt_w.y) < moss_island.ISLAND_OUTER_R_M:
            continue
        n_loc_t = Vector((0.0, math.cos(ang_t), math.sin(ang_t)))
        n_w = (obj_log.rotation_euler.to_matrix() @ n_loc_t).normalized()
        up_t = (Vector((0, 0, 1)) * 0.55 + n_w * 0.45).normalized()
        eul_t = Vector((0, 0, 1)).rotation_difference(up_t).to_euler("XYZ")
        # Cluster 1-3 stray tufts per colony site
        for _ in range(rng.randint(1, 3)):
            jx = rng.uniform(-0.014, 0.014)
            jy = rng.uniform(-0.010, 0.010)
            jz = rng.uniform(-0.008, 0.008)
            sc_t = rng.uniform(0.45, 0.88)
            points.append((pt_w.x + jx, pt_w.y + jy, pt_w.z + jz))
            rots.append((eul_t.x + rng.uniform(-0.2, 0.2), eul_t.y + rng.uniform(-0.2, 0.2), rng.uniform(0.0, 6.283)))
            scales.append((sc_t, sc_t, sc_t * rng.uniform(0.55, 0.90)))
            variants.append(rng.randint(0, 9))

    print(f"[stage_forest] Scattered {len(points)} 3D upright moss shoots + {len(lit_pts)} log-caught needles/twigs")
    _create_instancer_object(
        "Hero_MossShoots_Instancer",
        points, rots, scales, variants,
        moss_proto_col, target_col,
    )
    if lit_pts:
        _create_instancer_object(
            "Hero_LogMossLitter_Instancer",
            lit_pts, lit_rots, lit_scs, lit_vars,
            litter_proto_col, target_col,
        )
    return len(points), len(lit_pts)


def build_angular_mossy_boulder(name: str, seed: int, sx: float, sy: float, sz: float, mat: bpy.types.Material) -> bpy.types.Mesh:
    """Build a broken, angular, craggy forest boulder (subdiv 4 + 13 geological fracture planes
    + multi-octave crag displacement, half-buried with moss strictly on top).
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)

    # Slice with 13 sharp geological fracture planes for broken angular granite ledges
    for _ in range(13):
        n = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.65, 1.0))).normalized()
        dist = rng.uniform(0.50, 0.84)
        for v in bm.verts:
            proj = v.co.dot(n)
            if proj > dist:
                v.co -= n * (proj - dist) * rng.uniform(0.86, 0.98)

    for v in bm.verts:
        crag = 1.0 + 0.14 * (_ridge2(v.co.x * 3.6 + seed, v.co.y * 3.6 + v.co.z * 2.8, 4) - 0.5)
        chip = 0.045 * _fbm2(v.co.x * 8.5 - seed, v.co.y * 8.5 + v.co.z * 7.0, 3)
        v.co = Vector((
            v.co.x * sx * (crag + chip),
            v.co.y * sy * (crag + chip),
            v.co.z * sz * (crag + chip),
        ))

    for f in bm.faces:
        f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    return mesh


def build_sword_fern_prototypes(mats: dict) -> List[bpy.types.Mesh]:
    """Build 4 age-varied sword-fern clumps with real rachis stems and botanically accurate pinnae:
    every leaflet has a central midrib V-fold, slightly toothed edge, and natural downward curl!
    """
    # (name, n_fronds, len_min, len_max, arch_min, arch_max, n_dead_outer)
    specs = [
        ("SwordFern_Young",    9,  0.42, 0.68, 0.52, 0.72, 0),
        ("SwordFern_Mature",  16,  0.84, 1.28, 0.42, 0.62, 1),
        ("SwordFern_Old",     19,  0.96, 1.44, 0.36, 0.56, 3),
        ("SwordFern_Seedling", 7,  0.24, 0.44, 0.48, 0.68, 0),
    ]
    meshes = []
    for idx, (pname, n_fronds, lmin, lmax, amin, amax, n_dead) in enumerate(specs):
        rng = random.Random(6200 + idx * 53)
        bm = bmesh.new()
        for f_i in range(n_fronds):
            is_dead = f_i < n_dead
            az = (2.0 * math.pi * f_i / n_fronds) + rng.uniform(-0.24, 0.24)
            flen = rng.uniform(lmin, lmax)
            arch_h = flen * (rng.uniform(0.14, 0.24) if is_dead else rng.uniform(amin, amax))
            d_xy = Vector((math.cos(az), math.sin(az), 0.0))
            side = Vector((-math.sin(az), math.cos(az), 0.0))

            n_seg = 18
            pts = []
            rads = []
            for k in range(n_seg + 1):
                t = k / n_seg
                r_dist = flen * (t ** 0.92)
                z = arch_h * math.sin(math.pi * 0.78 * t) + (0.015 if is_dead else 0.05) * t
                pts.append(d_xy * r_dist + Vector((0.0, 0.0, z)))
                rads.append(max(0.0014, 0.0042 * (1.0 - 0.72 * t)))

            # Slender 3D rachis central stem
            mat_i = 1 if is_dead else 0
            _add_tapered_tube(bm, pts, rads, sides=4, mat_idx=mat_i, cap_top=True)

            # Pinnae leaflets with: (1) midrib V-fold, (2) toothed margin, (3) downward tip curl!
            for k in range(2, n_seg):
                t = k / n_seg
                p_cur = pts[k]
                tang = (pts[k + 1] - pts[k - 1]).normalized()
                f_up = side.cross(tang).normalized()
                pin_len = flen * 0.148 * (math.sin(math.pi * ((t - 0.05) / 0.97)) ** 0.70)
                if pin_len < 0.014:
                    continue
                pin_w = max(0.0085, (flen / n_seg) * 0.42)

                for sgn in (-1.0, 1.0):
                    pdir = (side * sgn * 0.92 + tang * 0.26 + f_up * 0.16).normalized()
                    # Midrib ridge axis (slight upward V-fold along center vein!)
                    fold_up = f_up * (pin_w * 0.34)
                    # Build 3 longitudinal segments along leaflet with toothed edge & downward curl!
                    u_steps = (0.0, 0.32, 0.66, 1.0)
                    w_prof = (0.48, 0.56, 0.40, 0.0)
                    tooth = (0.0, 0.10, -0.07, 0.0)  # subtle serrated leaflet edge wave!
                    mid_vs = []
                    lead_vs = []
                    trail_vs = []
                    for si, (u, wf, tw) in enumerate(zip(u_steps, w_prof, tooth)):
                        curl_drop = -f_up * (pin_len * 0.17 * (u * u))
                        base_c = p_cur + pdir * (pin_len * u) + curl_drop
                        if si == len(u_steps) - 1:
                            tip_v = bm.verts.new(base_c)
                            mid_vs.append(tip_v)
                            lead_vs.append(tip_v)
                            trail_vs.append(tip_v)
                        else:
                            hw = pin_w * (wf + tw)
                            # Midrib sits slightly lower/creased than folded outer blade edges -> crisp V-fold!
                            mid_vs.append(bm.verts.new(base_c - fold_up * (0.45 * (1.0 - 0.5 * u))))
                            lead_vs.append(bm.verts.new(base_c + tang * hw + fold_up * (0.55 * (1.0 - 0.3 * u))))
                            trail_vs.append(bm.verts.new(base_c - tang * hw + fold_up * (0.55 * (1.0 - 0.3 * u))))

                    for si in range(len(u_steps) - 1):
                        if si == len(u_steps) - 2:
                            # Pointed tip triangles
                            for tri in ((mid_vs[si], lead_vs[si], mid_vs[si + 1]), (mid_vs[si], mid_vs[si + 1], trail_vs[si])):
                                try:
                                    f = bm.faces.new(tri)
                                    f.material_index = mat_i
                                    f.smooth = True
                                except ValueError:
                                    pass
                        else:
                            for quad in (
                                (mid_vs[si], lead_vs[si], lead_vs[si + 1], mid_vs[si + 1]),
                                (mid_vs[si], mid_vs[si + 1], trail_vs[si + 1], trail_vs[si]),
                            ):
                                try:
                                    f = bm.faces.new(quad)
                                    f.material_index = mat_i
                                    f.smooth = True
                                except ValueError:
                                    pass

        mesh = bpy.data.meshes.new(pname)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["fern"])
        mesh.materials.append(mats["dead_fern"])
        meshes.append(mesh)
    return meshes


def build_litter_prototypes(mats: dict) -> bpy.types.Collection:
    """Create 8 rich forest-floor litter variants (dense needle mats, wide tangled mats,
    broken bark chunks, curled leaves, branched twigs, fallen branches, cones, dead fern fronds).
    """
    proto_col = bpy.data.collections.new("LitterPrototypes")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    # 00: Dense fallen conifer needle mat (14 criss-crossed needles covering ~12 cm patch!)
    bm = bmesh.new()
    rng = random.Random(7701)
    for _ in range(14):
        ang = rng.uniform(0, 2.0 * math.pi)
        dx, dy = math.cos(ang), math.sin(ang)
        sx, sy = -dy * 0.0028, dx * 0.0028
        L = rng.uniform(0.032, 0.068)
        ox, oy = rng.uniform(-0.045, 0.045), rng.uniform(-0.045, 0.045)
        z0 = rng.uniform(0.001, 0.007)
        v0 = bm.verts.new(Vector((ox - sx, oy - sy, z0)))
        v1 = bm.verts.new(Vector((ox + sx, oy + sy, z0)))
        v2 = bm.verts.new(Vector((ox + dx * L, oy + dy * L, z0 + rng.uniform(0.002, 0.010))))
        bm.faces.new((v0, v1, v2))
    m0 = bpy.data.meshes.new("00_LitterNeedleMat")
    bm.to_mesh(m0)
    bm.free()
    m0.materials.append(mats["litter"])
    proto_col.objects.link(bpy.data.objects.new("00_LitterNeedleMat", m0))

    # 01: Curled, veined fallen broadleaf
    bm = bmesh.new()
    pts = [
        Vector((0.0, 0.0, 0.004)),
        Vector((0.026, 0.022, 0.014)),
        Vector((0.066, 0.016, 0.010)),
        Vector((0.090, 0.0, 0.022)),
        Vector((0.066, -0.018, 0.009)),
        Vector((0.026, -0.023, 0.015)),
    ]
    vs = [bm.verts.new(p) for p in pts]
    vc = bm.verts.new(Vector((0.044, 0.0, 0.004)))
    for k in range(len(vs)):
        bm.faces.new((vc, vs[k], vs[(k + 1) % len(vs)]))
    m1 = bpy.data.meshes.new("01_LitterLeaf")
    bm.to_mesh(m1)
    bm.free()
    m1.materials.append(mats["litter"])
    proto_col.objects.link(bpy.data.objects.new("01_LitterLeaf", m1))

    # 02: Branched crooked fallen twig
    bm = bmesh.new()
    _add_tapered_tube(
        bm,
        [Vector((-0.14, 0.0, 0.007)), Vector((-0.02, 0.018, 0.014)), Vector((0.14, -0.012, 0.008))],
        [0.006, 0.0048, 0.0025], sides=5, mat_idx=0,
    )
    _add_tapered_tube(
        bm,
        [Vector((-0.02, 0.018, 0.014)), Vector((0.06, 0.075, 0.019))],
        [0.0035, 0.0018], sides=4, mat_idx=0,
    )
    m2 = bpy.data.meshes.new("02_LitterTwig")
    bm.to_mesh(m2)
    bm.free()
    m2.materials.append(mats["bark"])
    proto_col.objects.link(bpy.data.objects.new("02_LitterTwig", m2))

    # 03: Fallen conifer cone
    bm = bmesh.new()
    _add_tapered_tube(
        bm,
        [Vector((0, 0, 0.014)), Vector((0.022, 0, 0.017)), Vector((0.058, 0, 0.015)), Vector((0.078, 0, 0.010))],
        [0.007, 0.018, 0.015, 0.005], sides=7, mat_idx=0,
    )
    m3 = bpy.data.meshes.new("03_LitterCone")
    bm.to_mesh(m3)
    bm.free()
    m3.materials.append(mats["litter"])
    proto_col.objects.link(bpy.data.objects.new("03_LitterCone", m3))

    # 04: Wide tangled needle & twig forest-duff mat (~22 cm coverage!)
    bm = bmesh.new()
    rng4 = random.Random(7704)
    for _ in range(22):
        ang = rng4.uniform(0, 6.283)
        dx, dy = math.cos(ang), math.sin(ang)
        sx, sy = -dy * 0.0036, dx * 0.0036
        L = rng4.uniform(0.045, 0.095)
        ox, oy = rng4.uniform(-0.085, 0.085), rng4.uniform(-0.085, 0.085)
        z0 = rng4.uniform(0.002, 0.010)
        v0 = bm.verts.new(Vector((ox - sx, oy - sy, z0)))
        v1 = bm.verts.new(Vector((ox + sx, oy + sy, z0)))
        v2 = bm.verts.new(Vector((ox + dx * L, oy + dy * L, z0 + rng4.uniform(0.001, 0.012))))
        bm.faces.new((v0, v1, v2))
    m4 = bpy.data.meshes.new("04_LitterWideMat")
    bm.to_mesh(m4)
    bm.free()
    m4.materials.append(mats["litter"])
    proto_col.objects.link(bpy.data.objects.new("04_LitterWideMat", m4))

    # 05: Broken curved slab of fallen Douglas-fir bark
    bm = bmesh.new()
    b_rows = []
    for iu in range(5):
        u = iu / 4.0
        x = (u - 0.5) * 0.14
        w = 0.048 * (0.65 + 0.50 * math.sin(math.pi * u))
        r_t = []
        r_b = []
        for iv in range(4):
            v = -1.0 + 2.0 * (iv / 3.0)
            y = v * w
            arch = 0.014 * (1.0 - v * v) + 0.004 * math.sin(iu * 2.1 + iv)
            r_t.append(bm.verts.new(Vector((x, y, arch + 0.010))))
            r_b.append(bm.verts.new(Vector((x, y, arch))))
        b_rows.append((r_t, r_b))
    for iu in range(4):
        rt0, rb0 = b_rows[iu]
        rt1, rb1 = b_rows[iu + 1]
        for iv in range(3):
            bm.faces.new((rt0[iv], rt1[iv], rt1[iv + 1], rt0[iv + 1]))
            bm.faces.new((rb0[iv + 1], rb1[iv + 1], rb1[iv], rb0[iv]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m5 = bpy.data.meshes.new("05_LitterBarkChunk")
    bm.to_mesh(m5)
    bm.free()
    m5.materials.append(mats["log_bark"])
    proto_col.objects.link(bpy.data.objects.new("05_LitterBarkChunk", m5))

    # 06: Gnarled fallen branch (~48 cm)
    bm = bmesh.new()
    _add_tapered_tube(
        bm,
        [
            Vector((-0.24, -0.02, 0.016)),
            Vector((-0.06, 0.025, 0.024)),
            Vector((0.10, -0.015, 0.020)),
            Vector((0.24, 0.032, 0.012)),
        ],
        [0.018, 0.014, 0.010, 0.005], sides=6, mat_idx=0,
    )
    _add_tapered_tube(
        bm,
        [Vector((-0.06, 0.025, 0.024)), Vector((0.08, 0.13, 0.028))],
        [0.009, 0.003], sides=5, mat_idx=0,
    )
    m6 = bpy.data.meshes.new("06_LitterBranch")
    bm.to_mesh(m6)
    bm.free()
    m6.materials.append(mats["bark"])
    proto_col.objects.link(bpy.data.objects.new("06_LitterBranch", m6))

    # 07: Weathered dry brown fern frond lying on forest floor
    bm = bmesh.new()
    fpts = [Vector((k * 0.055, 0.012 * math.sin(k * 0.8), 0.006 + 0.014 * math.sin(math.pi * k / 7.0))) for k in range(8)]
    _add_tapered_tube(bm, fpts, [0.0028 * (1.0 - 0.1 * k) for k in range(8)], sides=3, mat_idx=0)
    for k in range(1, 7):
        pl = 0.065 * math.sin(math.pi * k / 7.0)
        for sgn in (-1.0, 1.0):
            v0 = bm.verts.new(fpts[k] - Vector((0.008, 0, 0)))
            v1 = bm.verts.new(fpts[k] + Vector((0.008, 0, 0)))
            v2 = bm.verts.new(fpts[k] + Vector((0.014, sgn * pl, -0.004)))
            bm.faces.new((v0, v1, v2))
    m7 = bpy.data.meshes.new("07_LitterDeadFrond")
    bm.to_mesh(m7)
    bm.free()
    m7.materials.append(mats["litter"])
    proto_col.objects.link(bpy.data.objects.new("07_LitterDeadFrond", m7))

    return proto_col


def build_ground_moss_prototypes(mats: dict) -> bpy.types.Collection:
    """Create 4 ragged, organically broken lumpy forest-floor moss cushions (irregular lobed
    outlines & multi-mound relief — NEVER flat rounded cloth discs!).
    """
    proto_col = bpy.data.collections.new("GroundMossPrototypes")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    for idx in range(4):
        rng = random.Random(8100 + idx * 41)
        bm = bmesh.new()
        n_rad = 32
        n_ring = 7
        rx = rng.uniform(0.24, 0.44)
        ry = rng.uniform(0.20, 0.38)
        h_peak = rng.uniform(0.026, 0.052)
        ph1, ph2, ph3 = rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        center_v = bm.verts.new(Vector((0.0, 0.0, h_peak * 0.92)))
        rings = []
        for rk in range(1, n_ring + 1):
            t = rk / n_ring
            ring = []
            for s in range(n_rad):
                ang = 2.0 * math.pi * s / n_rad
                # Deep irregular bays & organic fingers breaking up the outline completely
                lobe = (
                    0.82
                    + 0.32 * math.sin(ang * 3.0 + ph1)
                    + 0.22 * math.cos(ang * 5.0 + ph2)
                    + 0.16 * math.sin(ang * 8.0 + ph3)
                    + 0.20 * _fbm2(math.cos(ang) * 2.2 + idx * 3.7, math.sin(ang) * 2.2 - idx * 2.1, 3)
                )
                lobe = max(0.32, lobe)
                px = math.cos(ang) * rx * t * lobe
                py = math.sin(ang) * ry * t * lobe
                dome = (math.cos(t * math.pi * 0.5) ** 1.35)
                lump = 0.022 * _ridge2(px * 6.5 + idx * 3.1, py * 6.5 - idx * 2.3, 3)
                micro = 0.010 * _fbm2(px * 16.0 - idx, py * 16.0 + idx * 1.9, 3)
                pz = (h_peak * dome + lump * (1.0 - 0.75 * t) + micro) * (1.0 - _smoothstep(0.75, 1.0, t)) - 0.022 * (t * t)
                ring.append(bm.verts.new(Vector((px, py, pz))))
            rings.append(ring)
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            f = bm.faces.new((center_v, rings[0][s], rings[0][sn]))
            f.smooth = True
        for rk in range(n_ring - 1):
            r0, r1 = rings[rk], rings[rk + 1]
            for s in range(n_rad):
                sn = (s + 1) % n_rad
                f = bm.faces.new((r0[s], r1[s], r1[sn], r0[sn]))
                f.smooth = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{idx:02d}_GroundMossPatch")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["moss_cushion"])
        proto_col.objects.link(bpy.data.objects.new(f"{idx:02d}_GroundMossPatch", mesh))

    return proto_col


def build_undergrowth_prototypes(mats: dict, fern_meshes: Sequence[bpy.types.Mesh]) -> bpy.types.Collection:
    """Create 4 midground & 60 m clearing woodland undergrowth prototypes:
    00: Mature sword-fern clump (reused mesh)
    01: Old-growth sword-fern clump (reused mesh)
    02: Low Pacific Northwest salal / huckleberry evergreen woodland shrub (0.8-1.4 m)
    03: Understory young hemlock / Douglas-fir sapling (1.8-3.4 m)
    """
    proto_col = bpy.data.collections.new("UndergrowthPrototypes")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    proto_col.objects.link(bpy.data.objects.new("00_UnderFernA", fern_meshes[1]))
    proto_col.objects.link(bpy.data.objects.new("01_UnderFernB", fern_meshes[2]))

    # 02: Low woodland salal/huckleberry evergreen shrub cluster
    rng_s = random.Random(8710)
    bm = bmesh.new()
    for _ in range(11):
        ang = rng_s.uniform(0.0, 6.283)
        slen = rng_s.uniform(0.55, 1.15)
        h_s = rng_s.uniform(0.45, 0.95)
        d_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
        p0 = Vector((rng_s.uniform(-0.18, 0.18), rng_s.uniform(-0.18, 0.18), -0.04))
        p1 = p0 + d_xy * (slen * 0.55) + Vector((0, 0, h_s * 0.70))
        p2 = p0 + d_xy * slen + Vector((0, 0, h_s * 0.95))
        _add_tapered_tube(bm, [p0, p1, p2], [0.011, 0.007, 0.003], sides=4, mat_idx=0)
        for k in range(14):
            u = 0.20 + 0.80 * (k / 13.0)
            bp = p0.lerp(p1, u * 2.0) if u < 0.5 else p1.lerp(p2, (u - 0.5) * 2.0)
            for sgn in (-1.0, 1.0):
                la = ang + sgn * rng_s.uniform(0.5, 1.3)
                ld = Vector((math.cos(la), math.sin(la), rng_s.uniform(-0.15, 0.35))).normalized()
                ls = Vector((-math.sin(la), math.cos(la), 0.0))
                ll = rng_s.uniform(0.065, 0.115)
                lw = ll * 0.42
                v0 = bm.verts.new(bp)
                v1 = bm.verts.new(bp + ld * (ll * 0.48) + ls * lw + Vector((0, 0, 0.008)))
                v2 = bm.verts.new(bp + ld * ll - Vector((0, 0, 0.010)))
                v3 = bm.verts.new(bp + ld * (ll * 0.48) - ls * lw + Vector((0, 0, 0.008)))
                try:
                    f = bm.faces.new((v0, v1, v2, v3))
                    f.material_index = 1
                    f.smooth = True
                except ValueError:
                    pass
    m_sh = bpy.data.meshes.new("02_WoodlandShrub")
    bm.to_mesh(m_sh)
    bm.free()
    m_sh.materials.append(mats["bark"])
    m_sh.materials.append(mats["fern"])
    proto_col.objects.link(bpy.data.objects.new("02_WoodlandShrub", m_sh))

    # 03: Understory young conifer sapling (2.6 m tall, feathery boughs)
    m_sap = build_canopy_conifer_mesh("03_UnderstorySapling", 8799, 2.8, 1.15, 0.18, 0.22, False, mats, dead_top=False)
    proto_col.objects.link(bpy.data.objects.new("03_UnderstorySapling", m_sap))

    return proto_col


def build_ground_plants_prototypes(mats: dict) -> bpy.types.Collection:
    """Create 5 forest-floor understory plant variants:
    00-02: Redwood Sorrel / Oxalis (clover-like 3-leaflet folded heart clusters!)
    03-04: Small young conifer seedlings (15-28 cm saplings with tiny needle whorls!)
    """
    proto_col = bpy.data.collections.new("GroundPlantPrototypes")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    # 00-02: Wood Sorrel / Oxalis clover-like ground clusters
    for idx, n_stems in enumerate((4, 7, 10)):
        rng = random.Random(8300 + idx * 29)
        bm = bmesh.new()
        for _ in range(n_stems):
            ang = rng.uniform(0.0, 6.283)
            ox = rng.uniform(-0.06, 0.06)
            oy = rng.uniform(-0.06, 0.06)
            sh = rng.uniform(0.045, 0.115)
            lean = rng.uniform(0.012, 0.038)
            p_top = Vector((ox + math.cos(ang) * lean, oy + math.sin(ang) * lean, sh))
            _add_tapered_tube(bm, [Vector((ox, oy, -0.008)), p_top], [0.0014, 0.0009], sides=3, mat_idx=0)
            # 3 heart-shaped clover leaflets folded gently along their midrib!
            yaw0 = rng.uniform(0.0, 6.283)
            leaf_r = rng.uniform(0.016, 0.028)
            for l_i in range(3):
                la = yaw0 + l_i * (2.0 * math.pi / 3.0) + rng.uniform(-0.15, 0.15)
                ld = Vector((math.cos(la), math.sin(la), -0.14)).normalized()
                ls = Vector((-math.sin(la), math.cos(la), 0.0))
                up = Vector((0.0, 0.0, 1.0))
                v_base = bm.verts.new(p_top)
                v_mid = bm.verts.new(p_top + ld * (leaf_r * 0.78) - up * 0.0025)
                v_lobe1 = bm.verts.new(p_top + ld * (leaf_r * 0.96) + ls * (leaf_r * 0.56) + up * 0.002)
                v_lobe2 = bm.verts.new(p_top + ld * (leaf_r * 0.96) - ls * (leaf_r * 0.56) + up * 0.002)
                v_s1 = bm.verts.new(p_top + ld * (leaf_r * 0.42) + ls * (leaf_r * 0.44) + up * 0.0015)
                v_s2 = bm.verts.new(p_top + ld * (leaf_r * 0.42) - ls * (leaf_r * 0.44) + up * 0.0015)
                try:
                    f1 = bm.faces.new((v_base, v_s1, v_lobe1, v_mid))
                    f2 = bm.faces.new((v_base, v_mid, v_lobe2, v_s2))
                    f1.smooth = True
                    f2.smooth = True
                except ValueError:
                    pass
        mesh = bpy.data.meshes.new(f"{idx:02d}_OxalisCluster")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["oxalis"])
        proto_col.objects.link(bpy.data.objects.new(f"{idx:02d}_OxalisCluster", mesh))

    # 03-04: Small young conifer seedlings (16-28 cm saplings with tiny radiating needles)
    for idx in range(2):
        rng = random.Random(8400 + idx * 31)
        bm = bmesh.new()
        color_layer = bm.loops.layers.color.new("needle_fresh")
        sh = rng.uniform(0.16, 0.28)
        s_pts = [Vector((0, 0, -0.015)), Vector((0.008, -0.005, sh * 0.5)), Vector((0.012, 0.006, sh))]
        _add_tapered_tube(bm, s_pts, [0.0045, 0.0028, 0.0012], sides=4, mat_idx=0)
        # 4 tiny whorls of young twigs with miniature 1.5 cm needles
        for tier in range(4):
            tf = 0.28 + 0.68 * (tier / 3.0)
            p0 = s_pts[0].lerp(s_pts[2], tf)
            n_tw = 4 if tier < 3 else 3
            for k in range(n_tw):
                a = tier * 1.1 + k * (2.0 * math.pi / n_tw) + rng.uniform(-0.3, 0.3)
                tl = sh * 0.38 * (1.15 - 0.65 * tf)
                tdir = Vector((math.cos(a) * 0.88, math.sin(a) * 0.88, 0.25 + 0.35 * tf)).normalized()
                tp1 = p0 + tdir * tl
                _add_tapered_tube(bm, [p0, tp1], [0.0016, 0.0007], sides=3, mat_idx=0)
                tside = Vector((-math.sin(a), math.cos(a), 0.0))
                for nk in range(10):
                    u = (nk + 0.3) / 10.0
                    nb = p0.lerp(tp1, u)
                    for sgn in (-1.0, 1.0):
                        nd = (tdir * 0.55 + tside * (sgn * 0.78) + Vector((0, 0, 0.28))).normalized()
                        v0 = bm.verts.new(nb - tdir * 0.0015)
                        v1 = bm.verts.new(nb + tdir * 0.0015)
                        v2 = bm.verts.new(nb + nd * 0.018)
                        try:
                            f = bm.faces.new((v0, v1, v2))
                            f.material_index = 1
                            for lp in f.loops:
                                lp[color_layer] = (0.85, 0.85, 0.85, 1.0)
                        except ValueError:
                            pass
        for f in bm.faces:
            if f.material_index == 0:
                for lp in f.loops:
                    lp[color_layer] = (0.0, 0.0, 0.0, 1.0)
        mesh = bpy.data.meshes.new(f"{idx + 3:02d}_ConiferSeedling")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["bark"])
        mesh.materials.append(mats["needles"])
        proto_col.objects.link(bpy.data.objects.new(f"{idx + 3:02d}_ConiferSeedling", mesh))

    return proto_col


def build_mushroom_prototypes(mats: dict) -> bpy.types.Collection:
    """Create 2 realistic small woodland mushroom cluster prototypes (earthy bonnet & chestnut caps)."""
    proto_col = bpy.data.collections.new("MushroomPrototypes")
    bpy.context.scene.collection.children.link(proto_col)
    proto_col.hide_render = True
    proto_col.hide_viewport = True

    for idx, n_mush in enumerate((4, 3)):
        rng = random.Random(8600 + idx * 17)
        bm = bmesh.new()
        for m_i in range(n_mush):
            ox = rng.uniform(-0.045, 0.045)
            oy = rng.uniform(-0.045, 0.045)
            h = rng.uniform(0.032, 0.072) if idx == 0 else rng.uniform(0.025, 0.052)
            cap_r = rng.uniform(0.011, 0.022) if idx == 0 else rng.uniform(0.018, 0.036)
            lx = rng.uniform(-0.014, 0.014)
            ly = rng.uniform(-0.014, 0.014)
            # Slender curved stem
            st_pts = [Vector((ox, oy, -0.008)), Vector((ox + lx * 0.5, oy + ly * 0.5, h * 0.55)), Vector((ox + lx, oy + ly, h))]
            sr = cap_r * (0.14 if idx == 0 else 0.22)
            _add_tapered_tube(bm, st_pts, [sr * 1.25, sr, sr * 0.85], sides=6, mat_idx=1, cap_top=False)
            # Sculpted dome/bell cap
            c_top = st_pts[-1]
            n_s = 12
            r_top = bm.verts.new(c_top + Vector((0, 0, cap_r * 0.52)))
            ring_mid = []
            ring_rim = []
            for s in range(n_s):
                a = 2.0 * math.pi * s / n_s
                wav = 1.0 + 0.08 * math.sin(a * 3.0 + m_i)
                ring_mid.append(bm.verts.new(c_top + Vector((math.cos(a) * cap_r * 0.62 * wav, math.sin(a) * cap_r * 0.62 * wav, cap_r * 0.34))))
                ring_rim.append(bm.verts.new(c_top + Vector((math.cos(a) * cap_r * wav, math.sin(a) * cap_r * wav, -cap_r * 0.05))))
            c_under = bm.verts.new(c_top + Vector((0, 0, -0.002)))
            for s in range(n_s):
                sn = (s + 1) % n_s
                f1 = bm.faces.new((r_top, ring_mid[s], ring_mid[sn]))
                f2 = bm.faces.new((ring_mid[s], ring_rim[s], ring_rim[sn], ring_mid[sn]))
                f3 = bm.faces.new((ring_rim[sn], ring_rim[s], c_under))
                f1.material_index = 0
                f2.material_index = 0
                f3.material_index = 1
                f1.smooth = True
                f2.smooth = True
                f3.smooth = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{idx:02d}_WoodlandMushrooms")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["mushroom_cap"])
        mesh.materials.append(mats["mushroom_stem"])
        proto_col.objects.link(bpy.data.objects.new(f"{idx:02d}_WoodlandMushrooms", mesh))

    return proto_col


# =============================================================================
# Geometry Nodes High-Speed Instancer Helper
# =============================================================================

def _create_instancer_object(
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
    att_var.data.foreach_set("value", variants)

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
# Terrain, River, Sky & Localized Volumes
# =============================================================================

def build_terrain_and_river(col: bpy.types.Collection, mats: dict) -> Tuple[bpy.types.Object, bpy.types.Object]:
    nx, ny = 240, 240
    xs = []
    ys = []
    for i in range(nx):
        u = -1.0 + 2.0 * (i / (nx - 1))
        xs.append(32.0 * u + 3800.0 * (u ** 3))
    for j in range(ny):
        v = -1.0 + 2.0 * (j / (ny - 1))
        if v < 0.0:
            ys.append(32.0 * v + 1750.0 * (v ** 3))
        else:
            ys.append(32.0 * v + 4750.0 * (v ** 3))

    verts = [(x, y, terrain_z(x, y)) for y in ys for x in xs]
    faces = []
    for j in range(ny - 1):
        row0 = j * nx
        row1 = (j + 1) * nx
        for i in range(nx - 1):
            faces.append((row0 + i, row0 + i + 1, row1 + i + 1, row1 + i))

    mesh_t = bpy.data.meshes.new("MountainTerrain_Mesh")
    mesh_t.from_pydata(verts, [], faces)
    mesh_t.polygons.foreach_set("use_smooth", [True] * len(mesh_t.polygons))
    mesh_t.update()
    mesh_t.materials.append(mats["terrain"])
    obj_t = bpy.data.objects.new("MountainTerrain", mesh_t)
    col.objects.link(obj_t)

    # Winding River Water Ribbon
    r_nx, r_ny = 200, 6
    r_verts = []
    r_faces = []
    for i in range(r_nx):
        x = -2400.0 + 4800.0 * (i / (r_nx - 1))
        cy = river_center_y(x)
        hw = river_half_width(x) * 1.65
        for j in range(r_ny):
            v = -1.0 + 2.0 * (j / (r_ny - 1))
            r_verts.append((x, cy + v * hw, RIVER_WATER_Z))
    for i in range(r_nx - 1):
        for j in range(r_ny - 1):
            a = i * r_ny + j
            b = (i + 1) * r_ny + j
            r_faces.append((a, b, b + 1, a + 1))

    mesh_r = bpy.data.meshes.new("ValleyRiver_Mesh")
    mesh_r.from_pydata(r_verts, [], r_faces)
    mesh_r.polygons.foreach_set("use_smooth", [True] * len(mesh_r.polygons))
    mesh_r.update()
    mesh_r.materials.append(mats["river"])
    obj_r = bpy.data.objects.new("ValleyRiver", mesh_r)
    col.objects.link(obj_r)

    return obj_t, obj_r


def build_sky_and_volumes(col: bpy.types.Collection) -> Tuple[dict, dict]:
    """Configure backlit low golden MorningSun (ahead-left -12 deg, 11 deg aerial -> 24 deg floor,
    3750 K -> 4500 K) + pale-gold aerial Sky with exact solar aureole & cool shaded fill +
    reduced ClearingSkyFill + camera-distance-faded valley mist (golden backlit wisps + warm
    grey-violet far ridge haze) + forward-scattered floor sunbeam shafts fading before the ground.
    """
    scene = bpy.context.scene
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("MorningWorld")
        scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    # Initial backlit sun direction (-12 deg West of North, 11 deg aerial elevation; updated per frame!)
    sun_elev_rad = math.radians(11.0)
    sun_azim_rad = math.radians(cam_path.SUN_AZIMUTH_DEG)
    sun_dir = Vector((
        math.sin(sun_azim_rad) * math.cos(sun_elev_rad),
        math.cos(sun_azim_rad) * math.cos(sun_elev_rad),
        math.sin(sun_elev_rad),
    )).normalized()

    # 1. Explicit Backlit Golden Sun Lamp (3750 K aerial -> 4500 K floor, real 0.53 deg solar disc)
    sun_data = bpy.data.lights.new("MorningSun", type="SUN")
    sun_data.energy = 1.0  # driven by Emission strength in node tree
    sun_data.angle = math.radians(0.53)
    sun_data.use_nodes = True
    snt = sun_data.node_tree
    snt.nodes.clear()
    s_out = snt.nodes.new("ShaderNodeOutputLight")
    s_em = snt.nodes.new("ShaderNodeEmission")
    s_bb = snt.nodes.new("ShaderNodeBlackbody")
    s_bb.inputs["Temperature"].default_value = 3760.0
    s_em.inputs["Strength"].default_value = 58.0
    snt.links.new(s_bb.outputs["Color"], s_em.inputs["Color"])
    snt.links.new(s_em.outputs["Emission"], s_out.inputs["Surface"])

    sun_obj = bpy.data.objects.new("MorningSun", sun_data)
    sun_obj.location = (0.0, 0.0, 200.0)
    sun_obj.rotation_euler = (-sun_dir).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(sun_obj)

    # 2. Split World Sky (sun_disc OFF on TexSky; exact solar aureole aligned with sun_dir in bg_cam!):
    #    - Lighting rays (bg_light): desaturated slightly cool-neutral morning sky so shade between
    #      tree tops turns cool blue-grey while backlit golden sun warms rim edges & shafts!
    #    - Visible & glossy rays (bg_cam): pale golden aerial sky (NOT blue!) + exact solar aureole
    #      and soft disc edge sitting at top-left of aerial frame & glinting as gold ribbon on river!
    out = nt.nodes.new("ShaderNodeOutputWorld")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = sun_elev_rad
    sky.sun_rotation = math.pi + sun_azim_rad
    sky.altitude = 900.0
    sky.air_density = 1.25
    sky.aerosol_density = 1.75
    sky.ozone_density = 1.00

    # Slightly cool-neutral desaturated lighting sky (cool blue-grey shade in treetops & floor!)
    sky_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(sky.outputs["Color"], sky_bw.inputs["Color"])

    sky_cool_tint = nt.nodes.new("ShaderNodeMix")
    sky_cool_tint.data_type = "RGBA"
    sky_cool_tint.blend_type = "MULTIPLY"
    sky_cool_tint.inputs["Factor"].default_value = 1.0
    sky_cool_tint.inputs[7].default_value = (0.86, 0.91, 1.02, 1.0)
    nt.links.new(sky_bw.outputs["Val"], sky_cool_tint.inputs[6])

    sky_desat = nt.nodes.new("ShaderNodeMix")
    sky_desat.data_type = "RGBA"
    sky_desat.blend_type = "MIX"
    sky_desat.inputs["Factor"].default_value = 0.65
    nt.links.new(sky.outputs["Color"], sky_desat.inputs[6])
    nt.links.new(sky_cool_tint.outputs[2], sky_desat.inputs[7])

    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.inputs["Strength"].default_value = 0.55
    nt.links.new(sky_desat.outputs[2], bg_light.inputs["Color"])

    # Visible/glossy pale golden aerial sky + exact dot(WorldDir, sun_dir) golden solar aureole & disc edge!
    tc_w = nt.nodes.new("ShaderNodeTexCoord")
    sun_dir_node = nt.nodes.new("ShaderNodeCombineXYZ")
    sun_dir_node.inputs["X"].default_value = sun_dir.x
    sun_dir_node.inputs["Y"].default_value = sun_dir.y
    sun_dir_node.inputs["Z"].default_value = sun_dir.z

    dot_sun = nt.nodes.new("ShaderNodeVectorMath")
    dot_sun.operation = "DOT_PRODUCT"
    nt.links.new(tc_w.outputs["Generated"], dot_sun.inputs[0])
    nt.links.new(sun_dir_node.outputs["Vector"], dot_sun.inputs[1])

    clamp_dot = nt.nodes.new("ShaderNodeMapRange")
    clamp_dot.inputs["From Min"].default_value = 0.0
    clamp_dot.inputs["From Max"].default_value = 1.0
    clamp_dot.inputs["To Min"].default_value = 0.0
    clamp_dot.inputs["To Max"].default_value = 1.0
    clamp_dot.clamp = True
    nt.links.new(dot_sun.outputs["Value"], clamp_dot.inputs["Value"])

    # Pure C-infinity blinding soft golden solar glow (NO visible hard circular disc edge!):
    # Broad warm glow (pow 6) + mid solar bloom (pow 24) + intense smooth blinding core (pow 110)
    pow_wide = nt.nodes.new("ShaderNodeMath")
    pow_wide.operation = "POWER"
    pow_wide.inputs[1].default_value = 6.0
    nt.links.new(clamp_dot.outputs["Result"], pow_wide.inputs[0])

    pow_halo = nt.nodes.new("ShaderNodeMath")
    pow_halo.operation = "POWER"
    pow_halo.inputs[1].default_value = 24.0
    nt.links.new(clamp_dot.outputs["Result"], pow_halo.inputs[0])

    pow_core = nt.nodes.new("ShaderNodeMath")
    pow_core.operation = "POWER"
    pow_core.inputs[1].default_value = 110.0
    nt.links.new(clamp_dot.outputs["Result"], pow_core.inputs[0])

    # Sky gradient: pale warm gold near the sun -> soft clear sky blue at upper sky (NOT flat white!)
    sep_sky_dir = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc_w.outputs["Generated"], sep_sky_dir.inputs["Vector"])

    mr_sky_z = nt.nodes.new("ShaderNodeMapRange")
    mr_sky_z.inputs["From Min"].default_value = 0.03
    mr_sky_z.inputs["From Max"].default_value = 0.34
    mr_sky_z.inputs["To Min"].default_value = 0.0
    mr_sky_z.inputs["To Max"].default_value = 1.0
    mr_sky_z.interpolation_type = "SMOOTHSTEP"
    nt.links.new(sep_sky_dir.outputs["Z"], mr_sky_z.inputs["Value"])

    mix_sky_grad = nt.nodes.new("ShaderNodeMix")
    mix_sky_grad.data_type = "RGBA"
    mix_sky_grad.blend_type = "MIX"
    mix_sky_grad.inputs[6].default_value = (1.00, 0.84, 0.52, 1.0)  # pale golden horizon near sun
    mix_sky_grad.inputs[7].default_value = (0.42, 0.58, 0.82, 1.0)  # soft sky blue at upper frame
    nt.links.new(mr_sky_z.outputs["Result"], mix_sky_grad.inputs["Factor"])

    mix_gold_sky = nt.nodes.new("ShaderNodeMix")
    mix_gold_sky.data_type = "RGBA"
    mix_gold_sky.blend_type = "MIX"
    mix_gold_sky.inputs["Factor"].default_value = 0.65
    nt.links.new(sky.outputs["Color"], mix_gold_sky.inputs[6])
    nt.links.new(mix_sky_grad.outputs[2], mix_gold_sky.inputs[7])

    mul_wide = nt.nodes.new("ShaderNodeVectorMath")
    mul_wide.operation = "SCALE"
    mul_wide.inputs[0].default_value = (0.72, 0.54, 0.26)
    nt.links.new(pow_wide.outputs["Value"], mul_wide.inputs["Scale"])

    mul_halo = nt.nodes.new("ShaderNodeVectorMath")
    mul_halo.operation = "SCALE"
    mul_halo.inputs[0].default_value = (1.85, 1.42, 0.72)
    nt.links.new(pow_halo.outputs["Value"], mul_halo.inputs["Scale"])

    mul_disc = nt.nodes.new("ShaderNodeVectorMath")
    mul_disc.operation = "SCALE"
    mul_disc.inputs[0].default_value = (4.20, 3.45, 1.95)
    nt.links.new(pow_core.outputs["Value"], mul_disc.inputs["Scale"])

    add_g1 = nt.nodes.new("ShaderNodeVectorMath")
    add_g1.operation = "ADD"
    nt.links.new(mul_wide.outputs["Vector"], add_g1.inputs[0])
    nt.links.new(mul_halo.outputs["Vector"], add_g1.inputs[1])

    add_g2 = nt.nodes.new("ShaderNodeVectorMath")
    add_g2.operation = "ADD"
    nt.links.new(add_g1.outputs["Vector"], add_g2.inputs[0])
    nt.links.new(mul_disc.outputs["Vector"], add_g2.inputs[1])

    aerial_sun_fade = nt.nodes.new("ShaderNodeVectorMath")
    aerial_sun_fade.operation = "SCALE"
    aerial_sun_fade.inputs["Scale"].default_value = 1.0
    nt.links.new(add_g2.outputs["Vector"], aerial_sun_fade.inputs[0])

    add_sky_glow = nt.nodes.new("ShaderNodeMix")
    add_sky_glow.data_type = "RGBA"
    add_sky_glow.blend_type = "ADD"
    add_sky_glow.inputs["Factor"].default_value = 1.0
    nt.links.new(mix_gold_sky.outputs[2], add_sky_glow.inputs[6])
    nt.links.new(aerial_sun_fade.outputs["Vector"], add_sky_glow.inputs[7])

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 0.56
    nt.links.new(add_sky_glow.outputs[2], bg_cam.inputs["Color"])

    lp = nt.nodes.new("ShaderNodeLightPath")
    cam_or_gloss = nt.nodes.new("ShaderNodeMath")
    cam_or_gloss.operation = "MAXIMUM"
    nt.links.new(lp.outputs["Is Camera Ray"], cam_or_gloss.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], cam_or_gloss.inputs[1])

    bg_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(cam_or_gloss.outputs["Value"], bg_mix.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], bg_mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], bg_mix.inputs[2])
    nt.links.new(bg_mix.outputs["Shader"], out.inputs["Surface"])

    # 2b. Reduced soft cool-neutral ClearingSkyFill (1050 W peak on floor, 300 W in moss —
    #     keeps shadows readable without flattening backlit trunks or volumetric shafts!)
    fill_data = bpy.data.lights.new("ClearingSkyFill", type="AREA")
    fill_data.shape = "DISK"
    fill_data.size = 42.0
    fill_data.spread = math.radians(180.0)
    fill_data.color = (0.86, 0.91, 0.98)
    fill_data.energy = 0.0
    fill_obj = bpy.data.objects.new("ClearingSkyFill", fill_data)
    fill_obj.location = (0.0, 10.0, 10.5)
    fill_obj.rotation_euler = (0.0, 0.0, 0.0)
    fill_obj.visible_camera = False
    fill_obj.visible_glossy = False
    fill_obj.visible_transmission = False
    fill_obj.visible_volume_scatter = False
    fill_obj.visible_diffuse = True
    col.objects.link(fill_obj)

    # 3. Volume 1: Broken Low Valley Mist (lit gold from behind by -12 deg / 11 deg sun,
    #    cool blue-grey in treetop shade, fades with camera View Z so NEVER a white-out!)
    #    + Warm Grey-Violet Far Ridge Haze!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1800.0, 220.0))
    vol_valley = bpy.context.active_object
    vol_valley.name = "Volume_ValleyMist"
    vol_valley.scale = (6400.0, 6400.0, 680.0)
    bpy.ops.object.transform_apply(scale=True)
    for c in list(vol_valley.users_collection):
        c.objects.unlink(vol_valley)
    col.objects.link(vol_valley)

    mat_vm = bpy.data.materials.new("Mat_Vol_ValleyMist")
    vnt = mat_vm.node_tree
    vnt.nodes.clear()
    v_out = vnt.nodes.new("ShaderNodeOutputMaterial")
    v_sc = vnt.nodes.new("ShaderNodeVolumeScatter")
    v_sc.inputs["Anisotropy"].default_value = 0.56  # strong warm backlit glow from -12 deg sun!

    geom = vnt.nodes.new("ShaderNodeNewGeometry")
    sep = vnt.nodes.new("ShaderNodeSeparateXYZ")
    vnt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    # Scatter color:
    # - Near shaded dive gaps (r < 220 m): pale cool blue-grey (0.86, 0.90, 0.96)
    # - Low sunlit valley mist (220 m < r, y < 1450 m): warm golden R:G:B = 1.00 : 0.78 : 0.52!
    # - Distant ridges (> 1.5 km): soft warm grey-violet haze (0.80, 0.75, 0.82)
    vec_len_col = vnt.nodes.new("ShaderNodeVectorMath")
    vec_len_col.operation = "LENGTH"
    vnt.links.new(geom.outputs["Position"], vec_len_col.inputs[0])

    mr_nearcol = vnt.nodes.new("ShaderNodeMapRange")
    mr_nearcol.inputs["From Min"].default_value = 140.0
    mr_nearcol.inputs["From Max"].default_value = 280.0
    mr_nearcol.inputs["To Min"].default_value = 0.0
    mr_nearcol.inputs["To Max"].default_value = 1.0
    mr_nearcol.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(vec_len_col.outputs["Value"], mr_nearcol.inputs["Value"])

    mix_vcol0 = vnt.nodes.new("ShaderNodeMix")
    mix_vcol0.data_type = "RGBA"
    mix_vcol0.inputs[6].default_value = (0.84, 0.90, 0.97, 1.0)  # cool blue-grey mist in shaded crown gaps
    mix_vcol0.inputs[7].default_value = (1.00, 0.78, 0.52, 1.0)  # golden low valley mist (R>G>B!)
    vnt.links.new(mr_nearcol.outputs["Result"], mix_vcol0.inputs["Factor"])

    mr_farcol = vnt.nodes.new("ShaderNodeMapRange")
    mr_farcol.inputs["From Min"].default_value = 950.0
    mr_farcol.inputs["From Max"].default_value = 2800.0
    mr_farcol.inputs["To Min"].default_value = 0.0
    mr_farcol.inputs["To Max"].default_value = 1.0
    mr_farcol.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(sep.outputs["Y"], mr_farcol.inputs["Value"])

    mix_vcol = vnt.nodes.new("ShaderNodeMix")
    mix_vcol.data_type = "RGBA"
    mix_vcol.inputs[7].default_value = (0.90, 0.76, 0.62, 1.0)  # warm golden-peach far ridge sunrise haze
    vnt.links.new(mr_farcol.outputs["Result"], mix_vcol.inputs["Factor"])
    vnt.links.new(mix_vcol0.outputs[2], mix_vcol.inputs[6])
    vnt.links.new(mix_vcol.outputs[2], v_sc.inputs["Color"])

    # Layered low sunrise mist (~45% of ref1's haze): lies between the tree rows (z = 4..26 m)
    # so dark sharp conifer tips (26..42 m) poke clearly out of glowing golden valley mist!
    mr_z = vnt.nodes.new("ShaderNodeMapRange")
    mr_z.inputs["From Min"].default_value = 4.0
    mr_z.inputs["From Max"].default_value = 26.0
    mr_z.inputs["To Min"].default_value = 1.0
    mr_z.inputs["To Max"].default_value = 0.0
    mr_z.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(sep.outputs["Z"], mr_z.inputs["Value"])

    mr_y_lo = vnt.nodes.new("ShaderNodeMapRange")
    mr_y_lo.inputs["From Min"].default_value = -360.0
    mr_y_lo.inputs["From Max"].default_value = -60.0
    mr_y_lo.inputs["To Min"].default_value = 0.0
    mr_y_lo.inputs["To Max"].default_value = 1.0
    mr_y_lo.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(sep.outputs["Y"], mr_y_lo.inputs["Value"])

    mr_y_hi = vnt.nodes.new("ShaderNodeMapRange")
    mr_y_hi.inputs["From Min"].default_value = 880.0
    mr_y_hi.inputs["From Max"].default_value = 1500.0
    mr_y_hi.inputs["To Min"].default_value = 1.0
    mr_y_hi.inputs["To Max"].default_value = 0.0
    mr_y_hi.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(sep.outputs["Y"], mr_y_hi.inputs["Value"])

    mul_riv_band = vnt.nodes.new("ShaderNodeMath")
    mul_riv_band.operation = "MULTIPLY"
    vnt.links.new(mr_y_lo.outputs["Result"], mul_riv_band.inputs[0])
    vnt.links.new(mr_y_hi.outputs["Result"], mul_riv_band.inputs[1])

    vec_len = vnt.nodes.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"
    vnt.links.new(geom.outputs["Position"], vec_len.inputs[0])
    mr_r = vnt.nodes.new("ShaderNodeMapRange")
    mr_r.inputs["From Min"].default_value = 55.0
    mr_r.inputs["From Max"].default_value = 115.0
    mr_r.inputs["To Min"].default_value = 0.0
    mr_r.inputs["To Max"].default_value = 1.0
    vnt.links.new(vec_len.outputs["Value"], mr_r.inputs["Value"])

    cam_pos_node = vnt.nodes.new("ShaderNodeCombineXYZ")
    cam_pos_node.inputs["X"].default_value = 0.0
    cam_pos_node.inputs["Y"].default_value = -875.0
    cam_pos_node.inputs["Z"].default_value = 210.0
    cam_dist = vnt.nodes.new("ShaderNodeVectorMath")
    cam_dist.operation = "DISTANCE"
    vnt.links.new(geom.outputs["Position"], cam_dist.inputs[0])
    vnt.links.new(cam_pos_node.outputs["Vector"], cam_dist.inputs[1])

    mr_camz = vnt.nodes.new("ShaderNodeMapRange")
    mr_camz.inputs["From Min"].default_value = 65.0
    mr_camz.inputs["From Max"].default_value = 220.0
    mr_camz.inputs["To Min"].default_value = 0.0
    mr_camz.inputs["To Max"].default_value = 1.0
    mr_camz.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(cam_dist.outputs["Value"], mr_camz.inputs["Value"])

    # Layered broken golden sunrise mist between tree rows (~45% of ref1 haze!)
    mp_v = vnt.nodes.new("ShaderNodeMapping")
    mp_v.name = "ValleyMistDrift"
    mp_v.inputs["Scale"].default_value = (0.0040, 0.0072, 0.050)
    vnt.links.new(geom.outputs["Position"], mp_v.inputs["Vector"])

    n_v = vnt.nodes.new("ShaderNodeTexNoise")
    n_v.inputs["Scale"].default_value = 1.0
    n_v.inputs["Detail"].default_value = 6.0
    n_v.inputs["Roughness"].default_value = 0.60
    n_v.inputs["Distortion"].default_value = 0.70
    vnt.links.new(mp_v.outputs["Vector"], n_v.inputs["Vector"])

    mr_cloud = vnt.nodes.new("ShaderNodeMapRange")
    mr_cloud.inputs["From Min"].default_value = 0.38
    mr_cloud.inputs["From Max"].default_value = 0.80
    mr_cloud.inputs["To Min"].default_value = 0.00022
    mr_cloud.inputs["To Max"].default_value = 0.00185
    mr_cloud.interpolation_type = "SMOOTHSTEP"
    vnt.links.new(n_v.outputs["Fac"], mr_cloud.inputs["Value"])

    mul_vc1 = vnt.nodes.new("ShaderNodeMath")
    mul_vc1.operation = "MULTIPLY"
    vnt.links.new(mr_cloud.outputs["Result"], mul_vc1.inputs[0])
    vnt.links.new(mr_z.outputs["Result"], mul_vc1.inputs[1])

    mul_vc2 = vnt.nodes.new("ShaderNodeMath")
    mul_vc2.operation = "MULTIPLY"
    vnt.links.new(mul_vc1.outputs["Value"], mul_vc2.inputs[0])
    vnt.links.new(mul_riv_band.outputs["Value"], mul_vc2.inputs[1])

    # Smooth golden sunrise aerial perspective fading distant ridges & rock peaks (y = 800..3500 m)
    mr_yfar = vnt.nodes.new("ShaderNodeMapRange")
    mr_yfar.inputs["From Min"].default_value = 800.0
    mr_yfar.inputs["From Max"].default_value = 3500.0
    mr_yfar.inputs["To Min"].default_value = 0.000022
    mr_yfar.inputs["To Max"].default_value = 0.000090
    vnt.links.new(sep.outputs["Y"], mr_yfar.inputs["Value"])

    add_haze = vnt.nodes.new("ShaderNodeMath")
    add_haze.operation = "ADD"
    vnt.links.new(mul_vc2.outputs["Value"], add_haze.inputs[0])
    vnt.links.new(mr_yfar.outputs["Result"], add_haze.inputs[1])

    mul_mask1 = vnt.nodes.new("ShaderNodeMath")
    mul_mask1.operation = "MULTIPLY"
    vnt.links.new(add_haze.outputs["Value"], mul_mask1.inputs[0])
    vnt.links.new(mr_r.outputs["Result"], mul_mask1.inputs[1])

    mul_mask = vnt.nodes.new("ShaderNodeMath")
    mul_mask.operation = "MULTIPLY"
    vnt.links.new(mul_mask1.outputs["Value"], mul_mask.inputs[0])
    vnt.links.new(mr_camz.outputs["Result"], mul_mask.inputs[1])

    # Per-frame look.json `fog` density multiplier (zero rebuild!)
    valley_fog_mult = vnt.nodes.new("ShaderNodeMath")
    valley_fog_mult.operation = "MULTIPLY"
    valley_fog_mult.inputs[1].default_value = 1.0
    vnt.links.new(mul_mask.outputs["Value"], valley_fog_mult.inputs[0])

    vnt.links.new(valley_fog_mult.outputs["Value"], v_sc.inputs["Density"])
    vnt.links.new(v_sc.outputs["Volume"], v_out.inputs["Volume"])
    vol_valley.data.materials.append(mat_vm)

    # 4. Volume 2: Forest Floor Backlit Sunbeam Shafts + Deep Warm Golden Misty Glade Backdrop
    #    (extends across y = 0..115 m so visible slanted shafts slice between 4-6 dark trunk
    #     layers in front of a rich warm golden glow peaking at 75-80%, NEVER blown white!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-4.0, 46.0, 14.0))
    vol_floor = bpy.context.active_object
    vol_floor.name = "Volume_ForestSunbeams"
    vol_floor.scale = (116.0, 150.0, 36.0)
    bpy.ops.object.transform_apply(scale=True)
    for c in list(vol_floor.users_collection):
        c.objects.unlink(vol_floor)
    col.objects.link(vol_floor)

    mat_vf = bpy.data.materials.new("Mat_Vol_ForestSunbeams")
    fnt = mat_vf.node_tree
    fnt.nodes.clear()
    f_out = fnt.nodes.new("ShaderNodeOutputMaterial")
    f_sc = fnt.nodes.new("ShaderNodeVolumeScatter")
    f_sc.inputs["Color"].default_value = (1.00, 0.83, 0.50, 1.0)  # deep warm golden sunrise woodland air
    f_sc.inputs["Anisotropy"].default_value = 0.66

    f_geom = fnt.nodes.new("ShaderNodeNewGeometry")
    f_sep = fnt.nodes.new("ShaderNodeSeparateXYZ")
    fnt.links.new(f_geom.outputs["Position"], f_sep.inputs["Vector"])

    f_sub = fnt.nodes.new("ShaderNodeVectorMath")
    f_sub.operation = "SUBTRACT"
    f_sub.inputs[1].default_value = (-4.0, 46.0, 10.0)
    fnt.links.new(f_geom.outputs["Position"], f_sub.inputs[0])
    f_len = fnt.nodes.new("ShaderNodeVectorMath")
    f_len.operation = "LENGTH"
    fnt.links.new(f_sub.outputs["Vector"], f_len.inputs[0])

    f_edge = fnt.nodes.new("ShaderNodeMapRange")
    f_edge.inputs["From Min"].default_value = 46.0
    f_edge.inputs["From Max"].default_value = 72.0
    f_edge.inputs["To Min"].default_value = 1.0
    f_edge.inputs["To Max"].default_value = 0.0
    f_edge.interpolation_type = "SMOOTHSTEP"
    fnt.links.new(f_len.outputs["Value"], f_edge.inputs["Value"])

    # Keep immediate foreground crisp; build slanted shafts & deep golden misty glade behind y > 3 m!
    f_yfade = fnt.nodes.new("ShaderNodeMapRange")
    f_yfade.inputs["From Min"].default_value = 1.8
    f_yfade.inputs["From Max"].default_value = 10.0
    f_yfade.inputs["To Min"].default_value = 0.14
    f_yfade.inputs["To Max"].default_value = 1.0
    f_yfade.interpolation_type = "SMOOTHSTEP"
    fnt.links.new(f_sep.outputs["Y"], f_yfade.inputs["Value"])

    # Soft vertical fade so shafts soften and fade gently before hitting the forest floor!
    f_zfade = fnt.nodes.new("ShaderNodeMapRange")
    f_zfade.inputs["From Min"].default_value = -0.15
    f_zfade.inputs["From Max"].default_value = 2.4
    f_zfade.inputs["To Min"].default_value = 0.20
    f_zfade.inputs["To Max"].default_value = 1.0
    f_zfade.interpolation_type = "SMOOTHSTEP"
    fnt.links.new(f_sep.outputs["Z"], f_zfade.inputs["Value"])

    mp_f = fnt.nodes.new("ShaderNodeMapping")
    mp_f.name = "FloorMistDrift"
    mp_f.inputs["Scale"].default_value = (0.048, 0.048, 0.09)
    fnt.links.new(f_geom.outputs["Position"], mp_f.inputs["Vector"])

    n_fm = fnt.nodes.new("ShaderNodeTexNoise")
    n_fm.inputs["Scale"].default_value = 1.0
    n_fm.inputs["Detail"].default_value = 3.0
    fnt.links.new(mp_f.outputs["Vector"], n_fm.inputs["Vector"])

    mr_fm = fnt.nodes.new("ShaderNodeMapRange")
    mr_fm.inputs["From Min"].default_value = 0.22
    mr_fm.inputs["From Max"].default_value = 0.82
    mr_fm.inputs["To Min"].default_value = 0.0052
    mr_fm.inputs["To Max"].default_value = 0.0112
    fnt.links.new(n_fm.outputs["Fac"], mr_fm.inputs["Value"])

    f_mul1 = fnt.nodes.new("ShaderNodeMath")
    f_mul1.operation = "MULTIPLY"
    fnt.links.new(mr_fm.outputs["Result"], f_mul1.inputs[0])
    fnt.links.new(f_edge.outputs["Result"], f_mul1.inputs[1])

    f_mul2 = fnt.nodes.new("ShaderNodeMath")
    f_mul2.operation = "MULTIPLY"
    fnt.links.new(f_mul1.outputs["Value"], f_mul2.inputs[0])
    fnt.links.new(f_yfade.outputs["Result"], f_mul2.inputs[1])

    f_mul = fnt.nodes.new("ShaderNodeMath")
    f_mul.operation = "MULTIPLY"
    fnt.links.new(f_mul2.outputs["Value"], f_mul.inputs[0])
    fnt.links.new(f_zfade.outputs["Result"], f_mul.inputs[1])

    # Distance-driven fade: zero in aerial/treetops (no glowing mist ball!), full on floor!
    f_fade = fnt.nodes.new("ShaderNodeMath")
    f_fade.operation = "MULTIPLY"
    f_fade.inputs[1].default_value = 1.0
    fnt.links.new(f_mul.outputs["Value"], f_fade.inputs[0])

    fnt.links.new(f_fade.outputs["Value"], f_sc.inputs["Density"])
    fnt.links.new(f_sc.outputs["Volume"], f_out.inputs["Volume"])
    vol_floor.data.materials.append(mat_vf)

    anim_handles = {
        "valley_mist_mapping": mp_v,
        "floor_mist_mapping": mp_f,
        "water_mapping": bpy.data.materials["Mat_RiverWater"].node_tree.nodes.get("WaterFlowMapping"),
    }
    light_handles = {
        "sun_obj": sun_obj,
        "sun_blackbody_node": s_bb,
        "sky_tex_node": sky,
        "sun_dir_node": sun_dir_node,
        "mix_gold_sky_node": mix_gold_sky,
        "aerial_sun_fade_node": aerial_sun_fade,
        "sky_light_node": bg_light,
        "sky_cam_node": bg_cam,
        "sun_emission_node": s_em,
        "clearing_fill_light": fill_data,
        "clearing_fill_obj": fill_obj,
        "floor_vol_fade_node": f_fade,
        "valley_fog_mult_node": valley_fog_mult,
        "valley_cam_pos_node": cam_pos_node,
        "sky_mult": 1.0,
        "sun_mult": 1.0,
        "look_curve": look_mod.LookCurve([], source="<neutral>"),
    }
    return anim_handles, light_handles


# =============================================================================
# Full Scene Assembly for Beats 1 to 3
# =============================================================================

def build_forest_stage() -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    col_env = bpy.data.collections.new("Environment")
    col_trees = bpy.data.collections.new("ForestCanopy")
    col_hero = bpy.data.collections.new("HeroSet")
    col_vol = bpy.data.collections.new("Volumes")
    for c in (col_env, col_trees, col_hero, col_vol):
        scene.collection.children.link(c)

    mats = build_materials()
    build_terrain_and_river(col_env, mats)
    anim_handles, light_handles = build_sky_and_volumes(col_vol)
    corridor = sample_camera_corridor(1, None, step=2)

    # -------------------------------------------------------------------------
    # 1. Mid/Far Canopy Conifer Prototypes (strictly 00..07 alphabetical indexing!
    #    7 dense dark-green conifer cones verified >= 80% crown coverage + 1 snag.)
    # -------------------------------------------------------------------------
    tree_proto_col = bpy.data.collections.new("CanopyTreePrototypes")
    scene.collection.children.link(tree_proto_col)
    tree_proto_col.hide_render = True
    tree_proto_col.hide_viewport = True

    proto_specs = [
        (pname, pseed, ph, pr, pcs, pdr, psnag, False)
        for (pname, pseed, ph, pr, pcs, pdr, psnag) in conifer_bough.CANOPY_PROTO_SPECS
    ]
    for pname, pseed, ph, pr, pcs, pdr, psnag, pdtop in proto_specs:
        m = build_canopy_conifer_mesh(pname, pseed, ph, pr, pcs, pdr, psnag, mats, dead_top=pdtop)
        obj = bpy.data.objects.new(pname, m)
        tree_proto_col.objects.link(obj)

    # Dense mixed conifer forest in natural clustered groves with small gaps & taller emergent veterans!
    rng_sc = random.Random(2026)
    t_pts: List[Tuple[float, float, float]] = []
    t_rots: List[Tuple[float, float, float]] = []
    t_scs: List[Tuple[float, float, float]] = []
    t_vars: List[int] = []

    bands = [
        # Ultra-dense foreground & valley floor
        (34000, -520.0,   520.0,  -620.0,   540.0,  26.0),
        # Dense Ridge 1 & valley side walls visible in 900 m
        (98000, -1750.0, 1750.0,   120.0,  1750.0, 220.0),
        # Dense Ridge 2 & 3 camera-facing slopes up to high mountain crests (no bare brown peaks!)
        (115000, -2850.0, 2850.0, 1400.0,  3750.0, 900.0),
        # Southern flanking slopes behind camera
        (16000, -1800.0, 1800.0, -1200.0,   150.0, 420.0),
    ]
    # Exact 3D floor sun ray direction (-12 deg West of North, 24 deg elevation)
    _se, _sa = math.radians(24.0), math.radians(cam_path.SUN_AZIMUTH_DEG)
    _sun_v = Vector((math.sin(_sa) * math.cos(_se), math.cos(_sa) * math.cos(_se), math.sin(_se))).normalized()

    # Exact camera positions over frames 150..330: NO simplified aerial tree may sit within
    # 60 m (or project > 13.5 px spray width at 1920x1080) of the dive camera! Near trees are
    # seamlessly upgraded to instanced real-needle HeroBough conifers (beautiful like 45 m!).
    dive_check_pts = [cam_path.camera_state(float(f)).position for f in range(150, 331)]
    near_dive_trees: List[Tuple[float, float, float, float, float, float, float]] = []

    # 6 generous NNW backlit sun-shaft corridors so real golden shafts pierce between the
    # dark trunks AND a bright sun patch lands squarely on top of the hero mossy log!
    sun_shaft_targets = [
        (Vector(( 0.0,  0.0,  0.0)),  2.85),  # wide backlit sun patch on hero mossy log top!
        (Vector((-2.8,  7.5,  1.6)),  2.40),  # upper-left foreground shaft between near trunks
        (Vector((-0.4, 15.0,  2.2)),  2.55),  # center-left cathedral shaft through midground trunks
        (Vector((-6.0, 22.5,  2.6)),  2.80),  # wide dramatic left backlit beam
        (Vector(( 2.8, 19.0,  2.2)),  2.40),  # right-of-center shaft framing the log
        (Vector((-3.0, 34.0,  3.0)),  3.20),  # deep background sunlit forest corridor
    ]

    def _blocks_sun_shaft(tx: float, ty: float, tz: float, th: float, tcr: float) -> bool:
        if tx < -65.0 or tx > 35.0 or ty < 2.0 or ty > 165.0:
            return False
        for target_p, shaft_r in sun_shaft_targets:
            dx = tx - target_p.x
            dy = ty - target_p.y
            s = (dx * _sun_v.x + dy * _sun_v.y) / (_sun_v.x ** 2 + _sun_v.y ** 2)
            if s < 3.0 or s > 155.0:
                continue
            rp = target_p + _sun_v * s
            if rp.z > tz + th + 2.5 or rp.z < tz:
                continue
            if math.hypot(rp.x - tx, rp.y - ty) < (tcr * 0.85 + shaft_r):
                return True
        return False

    for n_att, xmin, xmax, ymin, ymax, r_min in bands:
        for _ in range(n_att):
            x = rng_sc.uniform(xmin, xmax)
            y = rng_sc.uniform(ymin, ymax)
            r = math.hypot(x, y)
            if r < r_min:
                continue
            dy_riv = y - river_center_y(x)
            hw_riv = river_half_width(x)
            if -hw_riv - 16.0 < dy_riv < hw_riv + 3.5:
                continue
            south_bank_scale = 1.0
            if -hw_riv - 40.0 < dy_riv <= -hw_riv - 16.0:
                t_bank = (-dy_riv - (hw_riv + 16.0)) / 24.0
                south_bank_scale = 0.34 + 0.66 * t_bank

            # Restored sunlit backlit glade behind the 4-6 layers of dark trunks (light source of floor shot!):
            if -24.0 < x < 26.0 and 45.0 < y < 130.0:
                if rng_sc.random() < 0.85:
                    continue

            grove = _fbm2(x * 0.0052 + 4.2, y * 0.0052 - 1.9, 3)
            micro_var = _fbm2(x * 0.017 - 2.7, y * 0.017 + 5.1, 3)
            if r > 180.0 and grove < -0.56 and rng_sc.random() < 0.55:
                continue

            z = terrain_z(x, y)
            if z < RIVER_WATER_Z + 0.8 or z > 860.0:
                continue
            if terrain_slope_deg(x, y, eps=4.0) > 60.0:
                continue

            # At most 0.8% (<= 1%) white dead snags within 150 m of camera path; 2.5% beyond!
            near_snag_zone = (r < 200.0) or ((-180.0 < x < 180.0) and (-560.0 < y < 150.0))
            snag_p = 0.008 if near_snag_zone else 0.025
            rv = rng_sc.random()
            if rv < snag_p:
                var = 7  # DeadSnag
            elif rv < 0.19:
                var = 0
            elif rv < 0.35:
                var = 1
            elif rv < 0.50:
                var = 2
            elif rv < 0.64:
                var = 3
            elif rv < 0.76:
                var = 4
            elif rv < 0.88:
                var = 5
            else:
                var = 6

            alt_scale = 1.0 - 0.42 * _smoothstep(320.0, 860.0, z)
            grove_h_mod = 0.84 + 0.28 * max(-1.0, min(1.0, grove)) + 0.12 * max(-1.0, min(1.0, micro_var))
            sc_h = rng_sc.uniform(0.70, 1.28) * grove_h_mod * alt_scale * south_bank_scale
            if var not in (4, 7) and south_bank_scale > 0.85 and rng_sc.random() < 0.055:
                sc_h *= rng_sc.uniform(1.32, 1.62)
            sc_xy = sc_h * rng_sc.uniform(0.84, 1.18)
            h_est = proto_specs[var][2] * sc_h
            cr_est = proto_specs[var][3] * sc_xy

            if _blocks_sun_shaft(x, y, z, h_est, cr_est):
                continue

            if r < 250.0:
                clr = min_dist_to_path_xy_cylinder(x, y, z, h_est, cr_est, corridor)
                if clr < 4.5:
                    continue

            # Point D: ZERO simplified aerial sprays within 60 m (or > 13.5 px @ 1080p) of frames 150..330!
            # Upgrade those near-dive trees seamlessly to real-needle HeroBough conifers (no bare hole!).
            if var != 7 and (-190.0 < x < 190.0) and (-560.0 < y < 120.0):
                d_dive, px_dive = conifer_bough.tree_crown_min_dist_and_max_px(
                    x, y, z - 0.35, h_est, cr_est, sc_xy, dive_check_pts, proto_specs[var][4]
                )
                if d_dive < conifer_bough.DIVE_SPRAY_MIN_DIST_M or px_dive > 13.5:
                    near_dive_trees.append((x, y, z - 0.35, h_est, cr_est, rng_sc.uniform(0.0, 6.283), proto_specs[var][4]))
                    continue

            t_pts.append((x, y, z - 0.35))
            t_rots.append((rng_sc.uniform(-0.065, 0.065), rng_sc.uniform(-0.065, 0.065), rng_sc.uniform(0.0, 6.283)))
            t_scs.append((sc_xy, sc_xy, sc_h))
            t_vars.append(var)

    _create_instancer_object(
        "ForestCanopy_Instancer",
        t_pts, t_rots, t_scs, t_vars,
        tree_proto_col, col_trees,
    )
    print(f"[stage_forest] Instanced {len(t_pts)} varied canopy conifers (natural groves, dead tops & emergents)")

    # -------------------------------------------------------------------------
    # 2. Hero Close-Up Conifers (furrowed buttressed trunks + INSTANCED real-needle boughs!)
    #    Includes receding depth trunks behind the log (y=9..56 m) so 4 m view has deep
    #    layered forest trunks fading into pale morning haze with bright sunlit gaps!
    # -------------------------------------------------------------------------
    hero_bough_col = bpy.data.collections.new("HeroBoughPrototypes")
    scene.collection.children.link(hero_bough_col)
    hero_bough_col.hide_render = True
    hero_bough_col.hide_viewport = True

    hb0 = conifer_bough.build_hero_conifer_bough_mesh(
        "00_HeroBough_A", seed=7001, length=2.6, droop_frac=0.24,
        mat_bark=mats["bark"], mat_needle=mats["needles"], density_mult=0.65,
    )
    hb1 = conifer_bough.build_hero_conifer_bough_mesh(
        "01_HeroBough_B", seed=7042, length=2.6, droop_frac=0.28,
        mat_bark=mats["bark"], mat_needle=mats["needles"], density_mult=0.65,
    )
    hero_bough_col.objects.link(bpy.data.objects.new("00_HeroBough_A", hb0))
    hero_bough_col.objects.link(bpy.data.objects.new("01_HeroBough_B", hb1))

    hero_placements = [
        # Dive corridor sentinel giants (flanking left & right of 60m -> 15m plunge!)
        (-7.4, -22.5, 52.0, 5.8, 0.16, 1.05, 1.10,  25.0),
        (14.0, -24.5, 49.0, 6.0, 0.18, 1.05, 1.08, 140.0),
        (-9.2, -33.5, 50.0, 5.8, 0.18, 1.08, 1.12,  80.0),
        (16.2, -35.5, 54.0, 5.6, 0.15, 1.06, 1.10, 210.0),
        (-5.8, -11.8, 43.0, 5.2, 0.22, 0.96, 1.00,  55.0),
        (11.0, -12.8, 46.0, 5.5, 0.20, 0.98, 1.04, 195.0),
        (-13.5, -18.5, 50.0, 5.6, 0.16, 1.02, 1.08, 310.0),
        (19.0, -16.5, 44.0, 5.4, 0.20, 1.00, 1.04, 115.0),

        # Forest floor foreground & ENE shade-casting trunks (~65-75% floor in soft shade!)
        (-4.8,  -2.2, 42.0, 5.2, 0.26, 0.94, 0.98,  40.0),
        ( 6.2,  -3.5, 45.0, 5.6, 0.24, 0.98, 1.02, 230.0),
        (-6.8,   4.8, 46.0, 5.5, 0.28, 1.00, 1.04, 120.0),
        ( 8.8,   1.8, 46.0, 5.6, 0.24, 1.00, 1.05, 285.0),   # casts broad dappled canopy shade over front-right floor!
        (12.2,  -1.8, 46.0, 5.4, 0.24, 0.98, 1.04, 160.0),
        (14.6,   9.6, 48.0, 5.6, 0.24, 1.02, 1.06, 195.0),   # splits sunbeams + shades right-rear ground!
        (18.5,  16.8, 48.0, 5.4, 0.26, 1.00, 1.05, 110.0),

        # Northern & receding depth trunk colonnade behind the mossy log (y = 10..70 m):
        # 4-6 layers of tall dark cathedral trunks (crown_start 0.42..0.48) flanking the NNW
        # sun shafts cleanly — ZERO trunks sit on the -12 deg sun ray hitting (0, 0, 0)!
        (-4.2,  10.8, 45.0, 5.0, 0.42, 1.00, 1.04,  15.0),
        ( 2.6,  13.8, 42.0, 4.6, 0.44, 0.92, 0.98, 170.0),
        ( 7.4,  12.8, 45.0, 5.0, 0.42, 0.96, 1.02, 240.0),
        (12.2,  14.8, 48.0, 5.2, 0.40, 1.02, 1.06,  90.0),
        (-10.2, 13.8, 46.0, 5.2, 0.38, 1.04, 1.06, 260.0),
        (-7.2,  19.5, 48.0, 5.0, 0.44, 1.05, 1.08,  45.0),
        (-1.4,  21.0, 45.0, 4.6, 0.46, 0.96, 1.02, 315.0),
        ( 5.2,  23.2, 46.0, 4.8, 0.44, 0.98, 1.02, 200.0),
        (10.0,  22.5, 46.0, 5.2, 0.42, 1.02, 1.06,  60.0),
        (15.2,  25.0, 48.0, 5.4, 0.40, 1.06, 1.10, 310.0),
        (-14.2, 22.5, 44.0, 5.2, 0.36, 1.02, 1.04, 130.0),
        (-9.8,  29.5, 47.0, 5.0, 0.45, 1.04, 1.06,  75.0),
        ( 1.2,  32.5, 48.0, 4.8, 0.46, 1.02, 1.06, 145.0),
        ( 7.8,  33.0, 46.0, 5.0, 0.44, 1.04, 1.08, 280.0),
        (13.0,  30.5, 48.0, 5.2, 0.42, 1.05, 1.08, 245.0),
        (-14.5, 32.0, 48.0, 5.4, 0.40, 1.08, 1.10, 190.0),
        (-14.2, 41.0, 48.0, 5.2, 0.44, 1.05, 1.08,  35.0),
        (-2.2,  43.5, 50.0, 5.0, 0.46, 1.06, 1.10, 185.0),
        ( 4.6,  44.0, 48.0, 5.0, 0.46, 1.04, 1.08,  95.0),
        (10.8,  46.0, 48.0, 5.2, 0.44, 1.05, 1.08, 250.0),
        (-4.5,  56.0, 50.0, 5.2, 0.46, 1.08, 1.12, 120.0),
        ( 2.8,  58.0, 50.0, 5.2, 0.46, 1.06, 1.10, 290.0),
        ( 9.5,  60.0, 48.0, 5.2, 0.44, 1.05, 1.08,  15.0),

        # Additional deep receding dark trunk layers flanking the sunlit glade (all kept clear
        # of the primary -12 deg sun ray x = -0.2126*y so bright sun shafts pour through!)
        ( 4.0,  29.0, 47.0, 4.8, 0.44, 1.02, 1.06, 225.0),
        ( 0.4,  38.5, 49.0, 4.8, 0.46, 1.04, 1.08, 305.0),
        ( 6.8,  39.0, 47.0, 5.0, 0.44, 1.02, 1.06, 160.0),
        (-16.2, 49.5, 49.0, 5.2, 0.44, 1.06, 1.10,  20.0),
        (-0.8,  50.5, 50.0, 5.0, 0.46, 1.06, 1.10, 200.0),
        ( 6.0,  52.0, 49.0, 5.0, 0.46, 1.05, 1.08,  85.0),
        (13.5,  54.0, 48.0, 5.2, 0.42, 1.05, 1.08, 270.0),
        (-19.5, 64.0, 50.0, 5.4, 0.42, 1.08, 1.12, 140.0),
        (-2.6,  66.0, 52.0, 5.2, 0.46, 1.08, 1.12,  40.0),
        ( 5.0,  68.0, 50.0, 5.2, 0.46, 1.06, 1.10, 255.0),
        (12.2,  70.0, 50.0, 5.4, 0.44, 1.08, 1.12, 175.0),

        # Outer clearing crown ring
        (-18.5, -5.0, 48.0, 5.8, 0.20, 1.05, 1.08,  65.0),
        (-21.0, 12.0, 48.0, 5.8, 0.20, 1.06, 1.10, 155.0),
    ]

    sway_trees: List[Tuple[bpy.types.Object, float, float, float]] = []
    all_b_pts: List[Tuple[float, float, float]] = []
    all_b_rots: List[Tuple[float, float, float]] = []
    all_b_scs: List[Tuple[float, float, float]] = []
    all_b_vars: List[int] = []

    def _bough_blocks_hero_sun(bp_t: Tuple[float, float, float]) -> bool:
        """Keep a focused 1.85 m sun tunnel along the -12 deg / 24 deg ray onto (0,0,0)
        so the hero leaf & hero moss patch stay 100% sunlit without carving a wide straight road!
        """
        v = Vector(bp_t)
        s = v.dot(_sun_v)
        if 3.0 <= s <= 125.0:
            if (v - _sun_v * s).length < 1.85:
                return True
        return False

    # Build ONE real-needle slim continuous green leader spire prototype (last ~2.20 m of every hero & upgraded tree!)
    leader_proto_col = bpy.data.collections.new("HeroSpireLeaderProto")
    scene.collection.children.link(leader_proto_col)
    leader_proto_col.hide_render = True
    leader_proto_col.hide_viewport = True
    m_leader = conifer_bough.build_hero_spire_leader_mesh(
        "00_HeroSpireLeader", seed=7099, height=2.20,
        mat_bark=mats["bark"], mat_needle=mats["needles"],
    )
    leader_proto_col.objects.link(bpy.data.objects.new("00_HeroSpireLeader", m_leader))
    ld_pts: List[Tuple[float, float, float]] = []
    ld_rots: List[Tuple[float, float, float]] = []
    ld_scs: List[Tuple[float, float, float]] = []
    ld_vars: List[int] = []

    for idx, (hx, hy, hh, hcr, hcs, sxy, sz, yaw_d) in enumerate(hero_placements):
        hz = terrain_z(hx, hy)
        is_near = math.hypot(hx, hy) < 36.0
        t_mesh, t_boughs = build_hero_trunk_and_bough_transforms(
            f"HeroTrunkMesh_{idx:02d}", 3001 + idx * 19,
            hh, hcr, hcs, Vector((hx, hy, hz)), math.radians(yaw_d),
            sxy, sz, corridor, mats, detailed_near=is_near,
        )
        obj = bpy.data.objects.new(f"HeroTree_{idx:02d}", t_mesh)
        obj.location = (hx, hy, hz)
        obj.rotation_euler = (0.0, 0.0, math.radians(yaw_d))
        obj.scale = (sxy, sxy, sz)
        col_hero.objects.link(obj)
        sway_trees.append((obj, 0.0, 0.0, idx * 0.91))

        # Cap every HeroTree apex with a continuous real-needle green leader matched to crown width!
        l_sc_z = max(0.75, min(1.35, (hh * sz) / 36.0))
        hf_j = max(0.86, 1.0 - (2.05 * l_sc_z) / max(1.0, hh * sz))
        w_j = max(0.08, (hcr * sxy) * max(0.025, conifer_bough.crown_taper_profile(hf_j)) * 0.78)
        l_sc_xy = max(0.38, min(1.25, w_j / 0.20))
        ld_pts.append((hx, hy, hz + hh * sz * 0.968 - 2.05 * l_sc_z))
        ld_rots.append((0.0, 0.0, math.radians(yaw_d)))
        ld_scs.append((l_sc_xy, l_sc_xy, l_sc_z))
        ld_vars.append(0)

        for bp, br, bs, bv in t_boughs:
            if _bough_blocks_hero_sun(bp):
                continue
            all_b_pts.append(bp)
            all_b_rots.append(br)
            all_b_scs.append(bs)
            all_b_vars.append(bv)

    # Upgrade every near-dive tree (< 60 m from frames 150..330) to a full-height conical
    # real-needle HeroBough conifer + slim green leader (ZERO bare poles sticking out!)
    if near_dive_trees:
        dive_trunk_col = bpy.data.collections.new("HeroDiveTrunkProto")
        scene.collection.children.link(dive_trunk_col)
        dive_trunk_col.hide_render = True
        dive_trunk_col.hide_viewport = True
        bm_dt = bmesh.new()
        # Slender tapering conifer trunk: base r=1.6%H -> mid -> 2 cm diameter (r=0.00028*H) at 93%H,
        # completely hidden behind needles over the top 75%!
        _add_tapered_tube(
            bm_dt,
            [
                Vector((0.0, 0.0, -0.04)),
                Vector((0.0, 0.0, 0.30)),
                Vector((0.0, 0.0, 0.65)),
                Vector((0.0, 0.0, 0.93)),
            ],
            [0.016, 0.0075, 0.0025, 0.00028], sides=7, mat_idx=0, cap_top=True,
        )
        m_dt = bpy.data.meshes.new("00_HeroDiveTrunk_Mesh")
        bm_dt.to_mesh(m_dt)
        bm_dt.free()
        m_dt.materials.append(mats["bark"])
        dive_trunk_col.objects.link(bpy.data.objects.new("00_HeroDiveTrunk", m_dt))

        dt_pts, dt_rots, dt_scs, dt_vars = [], [], [], []
        for idx_nd, (dx_t, dy_t, dz_t, dh_t, dcr_t, dyaw_t, dcs_t) in enumerate(near_dive_trees):
            dt_pts.append((dx_t, dy_t, dz_t))
            dt_rots.append((0.0, 0.0, dyaw_t))
            dt_scs.append((dh_t, dh_t, dh_t))
            dt_vars.append(0)
            nd_boughs, (lp_ld, lr_ld, ls_ld) = conifer_bough.generate_upgraded_tree_bough_transforms(
                dx_t, dy_t, dz_t, dh_t, dcr_t, dyaw_t, dcs_t, seed=7419 + idx_nd * 13
            )
            ld_pts.append(lp_ld)
            ld_rots.append(lr_ld)
            ld_scs.append(ls_ld)
            ld_vars.append(0)
            for bp, br, bs, bv in nd_boughs:
                if _bough_blocks_hero_sun(bp):
                    continue
                all_b_pts.append(bp)
                all_b_rots.append(br)
                all_b_scs.append(bs)
                all_b_vars.append(bv)
        _create_instancer_object(
            "HeroDiveTrunks_Instancer",
            dt_pts, dt_rots, dt_scs, dt_vars,
            dive_trunk_col, col_hero,
        )
        print(f"[stage_forest] Upgraded {len(near_dive_trees)} near-dive trees (<60m of f150..330) to full-crown HeroBoughs + slim green leaders")

    # Point 2: Add high-canopy dappling boughs (z=14..33 m) breaking the straight 95/45 m sun
    # road into irregular dappled patches (55-65% lit), keeping hero leaf, hero moss & shafts clear!
    dapple_boughs = conifer_bough.generate_dapple_boughs((_sun_v.x, _sun_v.y, _sun_v.z))
    for bp, br, bs, bv in dapple_boughs:
        all_b_pts.append(bp)
        all_b_rots.append(br)
        all_b_scs.append(bs)
        all_b_vars.append(bv)
    print(f"[stage_forest] Added {len(dapple_boughs)} high-canopy dappling boughs into sun corridors")

    if ld_pts:
        _create_instancer_object(
            "HeroSpireLeaders_Instancer",
            ld_pts, ld_rots, ld_scs, ld_vars,
            leader_proto_col, col_hero,
        )

    _create_instancer_object(
        "HeroTreeBoughs_Instancer",
        all_b_pts, all_b_rots, all_b_scs, all_b_vars,
        hero_bough_col, col_hero,
    )
    print(f"[stage_forest] Instanced {len(all_b_pts)} real-needle hero conifer boughs across {len(hero_placements)} hero + {len(near_dive_trees)} near-dive trees")

    # -------------------------------------------------------------------------
    # 3. Hero Fallen Mossy Log + Beat 4 Moss Island + Unified Moss Carpet across whole log!
    #    Uses moss_island's exact shoot shapes & material across the ENTIRE visible log top
    #    (NO lime diamond shoots on the log -> ZERO dark square / island border at 60 cm!).
    # -------------------------------------------------------------------------
    obj_log, obj_moss = build_fallen_log_and_moss(col_hero, mats)
    litter_proto_col = build_litter_prototypes(mats)
    moss_island_ctx = moss_island.build_moss_island(obj_moss, col_hero)
    moss_proto_col = moss_island_ctx["outer_proto_col"]
    n_log_moss_shoots, n_log_caught_litter = scatter_moss_shoots_and_log_litter(
        obj_moss, obj_log, moss_proto_col, litter_proto_col, col_hero
    )

    # -------------------------------------------------------------------------
    # 4. Rich Old-Growth Forest Floor Dressing (<15% plain soil within 12 m!)
    #    - 145 age-varied sword-fern clumps (folded, toothed, downward-curled leaflets)
    #    - 24 broken angular half-buried boulders (moss strictly on top)
    #    - 78,000 dense multi-variant litter pieces (needle mats, bark chunks, twigs, leaves, cones, dead fronds)
    #    - 380 lumpy ground-moss patches + 14,000 upright 3D shoots on nearest ground moss
    #    - 3,600 wood sorrel / oxalis clover-like ground plants & conifer seedlings
    #    - 72 small woodland mushroom clusters
    # -------------------------------------------------------------------------
    fern_meshes = build_sword_fern_prototypes(mats)
    rng_fl = random.Random(8842)
    sway_ferns: List[Tuple[bpy.types.Object, float, float, float]] = []

    log_yaw = math.radians(24.0)
    cyaw_l, syaw_l = math.cos(log_yaw), math.sin(log_yaw)

    def _on_log_footprint(wx: float, wy: float, pad: float = 0.45) -> bool:
        # Rotate into log local space (centered at lx = +0.30, length 5.4 m)
        lx = wx * cyaw_l + wy * syaw_l - 0.30
        ly = -wx * syaw_l + wy * cyaw_l
        return abs(lx) < 2.85 and abs(ly) < pad

    # Exact XY track of the low knee-height floor glide (d = 22 m -> 0.5 m) so NO fern,
    # boulder, tall seedling, undergrowth bush or branch blocks the new low path or covers
    # >15% of the frame between 9 m and 1.5 m!
    floor_glide_xy = [
        (cx, cy, dm) for (cx, cy, _cz, dm) in corridor if 0.45 <= dm <= 22.0
    ]

    def _in_floor_glide_corridor(wx: float, wy: float, pad_r: float, max_d: float = 16.5) -> bool:
        for cx, cy, dm in floor_glide_xy:
            if dm > max_d:
                continue
            if (wx - cx) ** 2 + (wy - cy) ** 2 < pad_r * pad_r:
                return True
        return False

    # 4a. Age-varied Sword Ferns in natural organic clusters (young, mature, old, seedling!)
    # Clear >= 2.2 m around the low knee-height floor glide (9 m -> 1.5 m) so no frond blocks view!
    fern_count = 0
    for _ in range(440):
        if fern_count >= 145:
            break
        ang = rng_fl.uniform(0.0, 6.283)
        # Denser near log & midground (r = 1.1..28 m)
        rad = (rng_fl.random() ** 0.72) * 28.0
        if rad < 1.1:
            continue
        fx = rad * math.cos(ang)
        fy = rad * math.sin(ang)
        if _in_floor_glide_corridor(fx, fy, pad_r=2.25, max_d=16.5):
            continue
        if _on_log_footprint(fx, fy, pad=0.72):
            continue
        fz = terrain_z(fx, fy)
        # Mix ages naturally: mature/old clumps + younger/seedling ferns tucked around them!
        rv = rng_fl.random()
        f_idx = 1 if rv < 0.36 else (2 if rv < 0.62 else (0 if rv < 0.85 else 3))
        fobj = bpy.data.objects.new(f"SwordFern_{fern_count:03d}", fern_meshes[f_idx])
        fobj.location = (fx, fy, fz - 0.04)
        sc = rng_fl.uniform(0.75, 1.28)
        fobj.scale = (sc, sc, sc * rng_fl.uniform(0.85, 1.15))
        fobj.rotation_euler = (0.0, 0.0, rng_fl.uniform(0.0, 6.283))
        col_hero.objects.link(fobj)
        sway_ferns.append((fobj, 0.0, 0.0, fern_count * 1.37))
        fern_count += 1

    # Intimate age-varied ferns hugging the fallen log ends & tucked right behind the log berm!
    # Left broken splintered end (-2.19, -0.98) stays cleanly framed and unobstructed at 5-3.5 m!
    for idx_f, (fx, fy, f_idx, fsc) in enumerate([
        (-2.75,  0.25, 2, 1.05),
        (-2.85, -0.75, 0, 0.92),
        ( 2.35,  0.75, 2, 1.12),
        ( 2.85,  1.45, 1, 1.18),  # frames & hides far buried end of log!
        ( 1.85, -0.95, 0, 0.92),
        (-1.15,  1.25, 3, 1.00),
        ( 1.10,  1.35, 0, 0.88),
    ]):
        fz = terrain_z(fx, fy)
        fobj = bpy.data.objects.new(f"HeroLogFern_{idx_f}", fern_meshes[f_idx])
        fobj.location = (fx, fy, fz - 0.04)
        fobj.scale = (fsc, fsc, fsc)
        fobj.rotation_euler = (0.0, 0.0, idx_f * 1.7)
        col_hero.objects.link(fobj)
        sway_ferns.append((fobj, 0.0, 0.0, 10.0 + idx_f * 1.1))

    # 4 small epiphytic ferns growing directly on top of the fallen log (>= 0.90 m from hero origin!)
    log_mat_w = Matrix.Translation(obj_log.location) @ Matrix.Rotation(log_yaw, 4, "Z")
    for idx_ef, (lx_ef, ly_off, sc_ef, yaw_ef) in enumerate([
        (-1.62,  0.03, 0.54, 0.45),
        (-0.96,  0.04, 0.46, 2.10),
        ( 0.92,  0.05, 0.48, 3.85),
        ( 1.58,  0.02, 0.62, 5.20),
    ]):
        u_ef = max(0.0, min(1.0, ((lx_ef - 0.30) / 5.4) + 0.5))
        taper_ef = 1.08 - 0.18 * u_ef
        bow_y_ef = 0.14 * math.sin(u_ef * math.pi) - 0.06
        bow_z_ef = 0.025 * math.sin(u_ef * math.pi) - 0.07 * max(0.0, u_ef - 0.62) ** 1.4
        p_ef_w = log_mat_w @ Vector((lx_ef, bow_y_ef + ly_off, bow_z_ef + 0.27 * taper_ef + 0.02))
        ef_obj = bpy.data.objects.new(f"LogTopFern_{idx_ef}", fern_meshes[3])
        ef_obj.location = p_ef_w
        ef_obj.scale = (sc_ef, sc_ef, sc_ef)
        ef_obj.rotation_euler = (0.0, 0.0, yaw_ef)
        col_hero.objects.link(ef_obj)
        sway_ferns.append((ef_obj, 0.0, 0.0, 22.0 + idx_ef * 1.3))

    # 4b. Broken, angular, craggy dark boulders (kept strictly outside r >= 15 m and far clear
    #     of 45 m & 20 m sightlines so ZERO pale blue-green stones appear at 20 m or 45 m!)
    boulder_count = 0
    for idx_r in range(24):
        ang = rng_fl.uniform(0.0, 6.283)
        rad = rng_fl.uniform(15.0, 28.0)
        rx, ry = rad * math.cos(ang), rad * math.sin(ang)
        if abs(rx) < 9.0 and -22.0 < ry < 14.0:
            continue
        if _in_floor_glide_corridor(rx, ry, pad_r=7.0, max_d=22.0):
            continue
        if _on_log_footprint(rx, ry, pad=0.95):
            continue
        rz = terrain_z(rx, ry)
        sx = rng_fl.uniform(0.30, 0.82)
        sy = rng_fl.uniform(0.26, 0.70)
        sz = rng_fl.uniform(0.22, 0.46)
        mr = build_angular_mossy_boulder(f"AngularBoulder_{idx_r:02d}", 9400 + idx_r * 31, sx, sy, sz, mats["moss_rock"])
        ro = bpy.data.objects.new(f"AngularBoulder_{idx_r:02d}", mr)
        # Half-buried firmly into dark soil
        ro.location = (rx, ry, rz - sz * 0.04)
        ro.rotation_euler = (rng_fl.uniform(-0.22, 0.22), rng_fl.uniform(-0.22, 0.22), rng_fl.uniform(0, 6.283))
        col_hero.objects.link(ro)
        boulder_count += 1

    # 4c. Ground Moss Patches (340 ragged lobed cushions within 14 m, ALL dressed with short
    #     3D moss shoots on top & edges PLUS fallen needles/twigs/leaves lying ON TOP of them!)
    gmoss_proto_col = build_ground_moss_prototypes(mats)
    gm_pts, gm_rots, gm_scs, gm_vars = [], [], [], []
    gm_shoot_pts, gm_shoot_rots, gm_shoot_scs, gm_shoot_vars = [], [], [], []
    gm_top_lit_pts, gm_top_lit_rots, gm_top_lit_scs, gm_top_lit_vars = [], [], [], []

    for _ in range(340):
        rad = (rng_fl.random() ** 0.72) * 14.0
        ang = rng_fl.uniform(0.0, 6.283)
        gx, gy = rad * math.cos(ang), rad * math.sin(ang)
        if _on_log_footprint(gx, gy, pad=0.52):
            continue
        gz = terrain_z(gx, gy)
        sc = rng_fl.uniform(0.65, 1.45)
        sc_y = sc * rng_fl.uniform(0.78, 1.22)
        sc_z = sc * rng_fl.uniform(0.70, 1.12)
        gm_pts.append((gx, gy, gz + 0.001))
        gm_rots.append((rng_fl.uniform(-0.08, 0.08), rng_fl.uniform(-0.08, 0.08), rng_fl.uniform(0.0, 6.283)))
        gm_scs.append((sc, sc_y, sc_z))
        gm_vars.append(rng_fl.randint(0, 3))

        # Scatter short 3D upright leafy moss shoots (variants 0..2 ONLY) BOTH on top AND densely
        # around the irregular edges of EVERY ground moss patch within 13.5 m!
        if rad < 13.5:
            n_top = 80 if rad < 4.5 else (48 if rad < 9.0 else 28)
            n_edge = 50 if rad < 4.5 else (32 if rad < 9.0 else 18)
            r_eff = 0.30 * sc
            for _ in range(n_top):
                sr = math.sqrt(rng_fl.random()) * r_eff * 0.92
                sa = rng_fl.uniform(0.0, 6.283)
                sx_p = gx + sr * math.cos(sa)
                sy_p = gy + sr * math.sin(sa) * (sc_y / max(0.1, sc))
                dome_h = 0.032 * sc_z * max(0.0, 1.0 - (sr / max(0.06, r_eff)) ** 2)
                sz_p = terrain_z(sx_p, sy_p) + dome_h
                ssc = rng_fl.uniform(0.55, 1.05)
                gm_shoot_pts.append((sx_p, sy_p, sz_p))
                gm_shoot_rots.append((rng_fl.uniform(-0.22, 0.22), rng_fl.uniform(-0.22, 0.22), rng_fl.uniform(0.0, 6.283)))
                gm_shoot_scs.append((ssc, ssc, ssc * rng_fl.uniform(0.65, 0.95)))
                gm_shoot_vars.append(rng_fl.randint(0, 9))
            for _ in range(n_edge):
                # Feather & dissolve patch borders with short tufted shoots ringing the perimeter!
                sr = r_eff * rng_fl.uniform(0.75, 1.28)
                sa = rng_fl.uniform(0.0, 6.283)
                sx_p = gx + sr * math.cos(sa)
                sy_p = gy + sr * math.sin(sa) * (sc_y / max(0.1, sc))
                sz_p = terrain_z(sx_p, sy_p) + 0.004
                ssc = rng_fl.uniform(0.48, 0.90)
                gm_shoot_pts.append((sx_p, sy_p, sz_p))
                gm_shoot_rots.append((rng_fl.uniform(-0.30, 0.30), rng_fl.uniform(-0.30, 0.30), rng_fl.uniform(0.0, 6.283)))
                gm_shoot_scs.append((ssc, ssc, ssc * rng_fl.uniform(0.55, 0.85)))
                gm_shoot_vars.append(rng_fl.randint(0, 9))

            # Scatter fallen needles, twigs, dry leaves & bark flakes ON TOP of the moss patch!
            n_lit_top = rng_fl.randint(10, 16)
            for _ in range(n_lit_top):
                sr = math.sqrt(rng_fl.random()) * r_eff * 1.05
                sa = rng_fl.uniform(0.0, 6.283)
                lx_p = gx + sr * math.cos(sa)
                ly_p = gy + sr * math.sin(sa) * (sc_y / max(0.1, sc))
                dome_h = 0.036 * sc_z * max(0.0, 1.0 - (sr / max(0.06, r_eff * 1.1)) ** 2)
                lz_p = terrain_z(lx_p, ly_p) + dome_h + 0.006
                gm_top_lit_pts.append((lx_p, ly_p, lz_p))
                gm_top_lit_rots.append((rng_fl.uniform(-0.22, 0.22), rng_fl.uniform(-0.22, 0.22), rng_fl.uniform(0.0, 6.283)))
                rv_l = rng_fl.random()
                lv = 0 if rv_l < 0.45 else (2 if rv_l < 0.68 else (1 if rv_l < 0.86 else 5))
                lsc = rng_fl.uniform(0.60, 1.18)
                gm_top_lit_scs.append((lsc, lsc, lsc))
                gm_top_lit_vars.append(lv)

    _create_instancer_object("GroundMossPatches_Instancer", gm_pts, gm_rots, gm_scs, gm_vars, gmoss_proto_col, col_hero)
    if gm_shoot_pts:
        _create_instancer_object("GroundMossShoots_Instancer", gm_shoot_pts, gm_shoot_rots, gm_shoot_scs, gm_shoot_vars, moss_proto_col, col_hero)

    # 4d. Dense Multi-Variant Forest Floor Litter Mat (<15% plain soil within 12 m; extended to 48 m!)
    l_pts = list(gm_top_lit_pts)
    l_rots = list(gm_top_lit_rots)
    l_scs = list(gm_top_lit_scs)
    l_vars = list(gm_top_lit_vars)
    # Band 1: Ultra-dense carpet within 13.5 m (58,000 overlapping needle mats, bark chunks, twigs, leaves, dead fronds!)
    for _ in range(58000):
        rad = math.sqrt(rng_fl.random()) * 13.5
        ang = rng_fl.uniform(0.0, 6.283)
        lx, ly = rad * math.cos(ang), rad * math.sin(ang)
        if _on_log_footprint(lx, ly, pad=0.42):
            continue
        lz = terrain_z(lx, ly)
        l_pts.append((lx, ly, lz + 0.004))
        l_rots.append((rng_fl.uniform(-0.18, 0.18), rng_fl.uniform(-0.18, 0.18), rng_fl.uniform(0.0, 6.283)))
        rv = rng_fl.random()
        if rv < 0.34:
            var, s = 0, rng_fl.uniform(0.95, 1.85)  # dense needle mat
        elif rv < 0.62:
            var, s = 4, rng_fl.uniform(0.95, 1.95)  # wide tangled needle mat (covers soil thoroughly!)
        elif rv < 0.74:
            var, s = 5, rng_fl.uniform(0.75, 1.55)  # broken bark chunk
        elif rv < 0.84:
            var, s = 1, rng_fl.uniform(0.80, 1.45)  # curled dry leaf
        elif rv < 0.91:
            var, s = 2, rng_fl.uniform(0.80, 1.50)  # branched twig
        elif rv < 0.95:
            var, s = 7, rng_fl.uniform(0.85, 1.45)  # weathered dead fern frond
        elif rv < 0.98:
            var, s = 3, rng_fl.uniform(0.85, 1.35)  # conifer cone
        else:
            var, s = 6, rng_fl.uniform(0.75, 1.45)  # medium fallen branch
            if _in_floor_glide_corridor(lx, ly, pad_r=1.35, max_d=15.0):
                var, s = 0, rng_fl.uniform(0.95, 1.65)  # swap tall branch for flat needle mat in glide path!
        l_scs.append((s, s, s))
        l_vars.append(var)

    # Band 2: Extended floor litter from 13.5 m out to 48 m (covers 60 m clearing & midground floor!)
    for _ in range(32000):
        rad = 13.5 + (rng_fl.random() ** 0.80) * 34.5
        ang = rng_fl.uniform(0.0, 6.283)
        lx, ly = rad * math.cos(ang), rad * math.sin(ang)
        lz = terrain_z(lx, ly)
        l_pts.append((lx, ly, lz + 0.006))
        l_rots.append((rng_fl.uniform(-0.18, 0.18), rng_fl.uniform(-0.18, 0.18), rng_fl.uniform(0.0, 6.283)))
        rv = rng_fl.random()
        var = 4 if rv < 0.55 else (0 if rv < 0.78 else (5 if rv < 0.90 else 6))
        s = rng_fl.uniform(1.45, 2.75)
        l_scs.append((s, s, s))
        l_vars.append(var)

    # Band 3: 2,200 needles, bark flakes, leaves & twigs piled tightly along the fallen log's base berm!
    for _ in range(2200):
        lx_l = rng_fl.uniform(-2.55, 3.15)
        u_c = max(0.0, min(1.0, ((lx_l - 0.30) / 5.4) + 0.5))
        bow_y = 0.14 * math.sin(u_c * math.pi) - 0.06
        side_s = rng_fl.choice((-1.0, 1.0))
        ly_l = bow_y + side_s * rng_fl.uniform(0.24, 0.62)
        wx = lx_l * cyaw_l - ly_l * syaw_l
        wy = lx_l * syaw_l + ly_l * cyaw_l
        wz = terrain_z(wx, wy) + rng_fl.uniform(0.02, 0.06)
        l_pts.append((wx, wy, wz))
        l_rots.append((rng_fl.uniform(-0.35, 0.35), rng_fl.uniform(-0.35, 0.35), rng_fl.uniform(0.0, 6.283)))
        rv = rng_fl.random()
        var = 0 if rv < 0.40 else (4 if rv < 0.65 else (5 if rv < 0.80 else (1 if rv < 0.92 else 2)))
        s = rng_fl.uniform(0.75, 1.45)
        l_scs.append((s, s, s))
        l_vars.append(var)

    _create_instancer_object(
        "ForestFloorLitter_Instancer",
        l_pts, l_rots, l_scs, l_vars,
        litter_proto_col, col_hero,
    )

    # 4d-2. Midground & 60 m Clearing Woodland Undergrowth:
    #       - NO saplings (var=3 removed from glade/corridor) & NO tall shrubs in the shaft
    #         corridor (-18 < x < 20, y < 60) or near the 20 m camera (fixes both shaft-blocking
    #         dark conifer blobs AND the giant spiky plant at lower right of 20 m!)
    under_proto_col = build_undergrowth_prototypes(mats, fern_meshes)
    ug_pts, ug_rots, ug_scs, ug_vars = [], [], [], []
    # Zone A: Low lush ferns behind the log (y = 5..48 m, x = -18..+22 m) — shafts stay 100% open!
    for _ in range(440):
        ux = rng_fl.uniform(-18.0, 22.0)
        uy = rng_fl.uniform(5.0, 48.0)
        if _on_log_footprint(ux, uy, pad=1.2):
            continue
        uz = terrain_z(ux, uy)
        rv_u = rng_fl.random()
        if rv_u < 0.55:
            uv, usc = 0, rng_fl.uniform(0.95, 1.50)
        else:
            uv, usc = 1, rng_fl.uniform(0.95, 1.50)
        ug_pts.append((ux, uy, uz - 0.04))
        ug_rots.append((rng_fl.uniform(-0.08, 0.08), rng_fl.uniform(-0.08, 0.08), rng_fl.uniform(0.0, 6.283)))
        ug_scs.append((usc, usc, usc * rng_fl.uniform(0.85, 1.18)))
        ug_vars.append(uv)
    # Zone B: 60 m open clearing & outer ring (strictly >= 6.0 m from 20 m camera corridor!)
    for _ in range(950):
        if rng_fl.random() < 0.62:
            ux = rng_fl.uniform(6.0, 56.0)
            uy = rng_fl.uniform(-16.0, 54.0)
        else:
            rad_u = rng_fl.uniform(14.0, 52.0)
            ang_u = rng_fl.uniform(0.0, 6.283)
            ux, uy = rad_u * math.cos(ang_u), rad_u * math.sin(ang_u)
        if math.hypot(ux, uy) < 9.5:
            continue
        if _in_floor_glide_corridor(ux, uy, pad_r=6.0, max_d=22.0):
            continue
        uz = terrain_z(ux, uy)
        in_glade_corridor = (-20.0 < ux < 22.0 and -2.0 < uy < 65.0)
        rv_u = rng_fl.random()
        if rv_u < 0.48 or in_glade_corridor:
            uv, usc = (0 if rv_u < 0.50 else 1), rng_fl.uniform(1.00, 1.75)
        else:
            uv, usc = 2, rng_fl.uniform(0.95, 1.55)
        ug_pts.append((ux, uy, uz - 0.05))
        ug_rots.append((rng_fl.uniform(-0.08, 0.08), rng_fl.uniform(-0.08, 0.08), rng_fl.uniform(0.0, 6.283)))
        ug_scs.append((usc, usc, usc * rng_fl.uniform(0.85, 1.20)))
        ug_vars.append(uv)
    _create_instancer_object("MidgroundUndergrowth_Instancer", ug_pts, ug_rots, ug_scs, ug_vars, under_proto_col, col_hero)

    # 4e. Redwood Sorrel / Oxalis Clover-like Ground Plants + Tiny Conifer Seedlings (3,600 instances!)
    gplant_proto_col = build_ground_plants_prototypes(mats)
    gp_pts, gp_rots, gp_scs, gp_vars = [], [], [], []
    for _ in range(3600):
        # Clustered organically via FBM noise so clover carpets form real woodland drifts!
        rad = (rng_fl.random() ** 0.75) * 16.0
        ang = rng_fl.uniform(0.0, 6.283)
        px, py = rad * math.cos(ang), rad * math.sin(ang)
        if _on_log_footprint(px, py, pad=0.52):
            continue
        if _fbm2(px * 0.35 + 2.1, py * 0.35 - 1.4, 3) < -0.22 and rad > 3.5:
            continue
        pz = terrain_z(px, py)
        rv = rng_fl.random()
        # ~88% wood sorrel/oxalis clover clusters, ~12% young conifer seedlings!
        if rv < 0.32:
            var = 0
        elif rv < 0.64:
            var = 1
        elif rv < 0.88:
            var = 2
        elif rv < 0.94:
            var = 3 if not _in_floor_glide_corridor(px, py, pad_r=1.35, max_d=15.0) else 0
        else:
            var = 4 if not _in_floor_glide_corridor(px, py, pad_r=1.35, max_d=15.0) else 1
        sc = rng_fl.uniform(0.72, 1.42)
        gp_pts.append((px, py, pz + 0.002))
        gp_rots.append((rng_fl.uniform(-0.15, 0.15), rng_fl.uniform(-0.15, 0.15), rng_fl.uniform(0.0, 6.283)))
        gp_scs.append((sc, sc, sc * rng_fl.uniform(0.85, 1.25)))
        gp_vars.append(var)
    _create_instancer_object("GroundPlants_Instancer", gp_pts, gp_rots, gp_scs, gp_vars, gplant_proto_col, col_hero)

    # 4f. Woodland Mushrooms (72 small natural clusters near log base, roots, and mossy patches!)
    mush_proto_col = build_mushroom_prototypes(mats)
    mu_pts, mu_rots, mu_scs, mu_vars = [], [], [], []
    for m_i in range(72):
        if m_i < 24:
            # Nestle right along the fallen log's damp soil berm!
            lx_l = rng_fl.uniform(-2.2, 2.6)
            u_c = max(0.0, min(1.0, ((lx_l - 0.30) / 5.4) + 0.5))
            bow_y = 0.14 * math.sin(u_c * math.pi) - 0.06
            ly_l = bow_y + rng_fl.choice((-1.0, 1.0)) * rng_fl.uniform(0.28, 0.65)
            mx = lx_l * cyaw_l - ly_l * syaw_l
            my = lx_l * syaw_l + ly_l * cyaw_l
            mz = terrain_z(mx, my) + 0.02
        else:
            rad = rng_fl.uniform(1.6, 11.5)
            ang = rng_fl.uniform(0.0, 6.283)
            mx, my = rad * math.cos(ang), rad * math.sin(ang)
            if _on_log_footprint(mx, my, pad=0.60):
                continue
            mz = terrain_z(mx, my)
        sc = rng_fl.uniform(0.75, 1.45)
        mu_pts.append((mx, my, mz))
        mu_rots.append((rng_fl.uniform(-0.18, 0.18), rng_fl.uniform(-0.18, 0.18), rng_fl.uniform(0.0, 6.283)))
        mu_scs.append((sc, sc, sc))
        mu_vars.append(0 if rng_fl.random() < 0.65 else 1)
    _create_instancer_object("WoodlandMushrooms_Instancer", mu_pts, mu_rots, mu_scs, mu_vars, mush_proto_col, col_hero)

    instance_counts = {
        "canopy_conifers": len(t_pts),
        "hero_trunks": len(hero_placements),
        "hero_real_needle_boughs": len(all_b_pts),
        "log_moss_shoots": n_log_moss_shoots,
        "log_caught_litter": n_log_caught_litter,
        "moss_island_shoots": moss_island_ctx["counts"]["moss_island_shoots"],
        "moss_island_low_carpet": moss_island_ctx["counts"]["moss_island_low_carpet"],
        "moss_island_dew_drops": moss_island_ctx["counts"]["moss_island_dew_drops"],
        "moss_island_detail": moss_island_ctx["counts"]["moss_island_detail"],
        "moss_island_stalks": moss_island_ctx["counts"]["moss_island_stalks"],
        "sword_ferns": len(sway_ferns),
        "midground_undergrowth": len(ug_pts),
        "angular_boulders": boulder_count,
        "ground_moss_patches": len(gm_pts),
        "ground_moss_shoots": len(gm_shoot_pts),
        "floor_and_log_litter": len(l_pts),
        "oxalis_and_seedlings": len(gp_pts),
        "woodland_mushrooms": len(mu_pts),
    }
    print("[stage_forest] Floor dressing counts:", instance_counts)

    # -------------------------------------------------------------------------
    # 5. Camera Object
    # -------------------------------------------------------------------------
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = cam_path.FOCAL_LENGTH_MM
    cam_data.sensor_width = cam_path.SENSOR_WIDTH_MM
    cam_data.dof.use_dof = True
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    return {
        "camera": cam_obj,
        "sway_trees": sway_trees,
        "sway_ferns": sway_ferns,
        "moss_island": moss_island_ctx,
        "anim_handles": anim_handles,
        "light_handles": light_handles,
        "instance_counts": instance_counts,
    }


def apply_light_multipliers(scene_ctx: dict, sky_mult: float = 1.0, sun_mult: float = 1.0) -> Tuple[float, float]:
    """Store --sky-mult and --sun-mult post-build without rebuilding the scene.

    Applied smoothly on top of the distance-keyed curves in `apply_non_keyframed_frame_state`.
    """
    lh = scene_ctx["light_handles"]
    lh["sky_mult"] = sky_mult
    lh["sun_mult"] = sun_mult
    return sky_mult, sun_mult


def apply_look_curve(scene_ctx: dict, look_curve: look_mod.LookCurve) -> None:
    """Install a LookCurve (`src/look.json` or `--look-sweep`) post-build without rebuilding."""
    scene_ctx["light_handles"]["look_curve"] = look_curve


def apply_non_keyframed_frame_state(
    scene_ctx: dict, frame: float, exposure_offset: float = 0.0
) -> cam_path.CameraState:
    """Update exposure, white balance, smooth distance-keyed sky/sun/fill lights, look.json
    overrides (ev, sun, sky, fog, glow, fill), and volume/water drift without rebuilding.

    Strictly deterministic (ZERO random calls). Safe to call on every frame during both
    stills and motion-blurred animation renders.
    """
    st = cam_path.camera_state(frame)
    lh = scene_ctx["light_handles"]
    look_curve: look_mod.LookCurve = lh["look_curve"]
    lk = look_curve.eval_at_L(st.log_distance)

    vs = bpy.context.scene.view_settings
    vs.exposure = st.exposure_ev + exposure_offset + lk.ev
    vs.use_white_balance = True
    vs.white_balance_temperature = st.wb_temperature_k
    vs.white_balance_tint = st.wb_tint

    sky_m = lh["sky_mult"] * lk.sky
    sun_m = lh["sun_mult"] * lk.sun
    fill_m = lh["sky_mult"] * lk.fill
    fog_m = lk.fog
    glow_m = lk.glow

    # Update backlit MorningSun angle (11 deg aerial -> 24 deg floor, -12 deg azim),
    # color temperature (3750 K -> 4500 K), Sky texture sun orientation, and golden solar aureole!
    se_r = math.radians(st.sun_elevation_deg)
    sa_r = math.radians(st.sun_azimuth_deg)
    s_dir = Vector((
        math.sin(sa_r) * math.cos(se_r),
        math.cos(sa_r) * math.cos(se_r),
        math.sin(se_r),
    )).normalized()
    lh["sun_obj"].rotation_euler = (-s_dir).to_track_quat("-Z", "Y").to_euler()
    lh["sun_blackbody_node"].inputs["Temperature"].default_value = st.sun_temperature_k
    lh["sky_tex_node"].sun_elevation = se_r
    lh["sky_tex_node"].sun_rotation = math.pi + sa_r
    lh["sun_dir_node"].inputs["X"].default_value = s_dir.x
    lh["sun_dir_node"].inputs["Y"].default_value = s_dir.y
    lh["sun_dir_node"].inputs["Z"].default_value = s_dir.z

    # Pale-gold aerial sky + soft blinding sun glow; warm golden backdrop glow on floor!
    aerial_w = cam_path._sigmoid(st.log_distance, 5.20, 0.45)
    lh["mix_gold_sky_node"].inputs["Factor"].default_value = 0.42 + 0.25 * aerial_w
    lh["aerial_sun_fade_node"].inputs["Scale"].default_value = aerial_w * glow_m

    lh["sky_light_node"].inputs["Strength"].default_value = st.sky_light_strength * sky_m
    lh["sky_cam_node"].inputs["Strength"].default_value = st.sky_cam_strength * glow_m
    lh["sun_emission_node"].inputs["Strength"].default_value = st.sun_strength * sun_m
    lh["clearing_fill_light"].energy = st.clearing_fill_w * fill_m
    if lh.get("floor_vol_fade_node") is not None:
        lh["floor_vol_fade_node"].inputs[1].default_value = st.floor_vol_fade * fog_m
    if lh.get("valley_fog_mult_node") is not None:
        lh["valley_fog_mult_node"].inputs[1].default_value = fog_m
    if lh.get("valley_cam_pos_node") is not None:
        lh["valley_cam_pos_node"].inputs["X"].default_value = st.position[0]
        lh["valley_cam_pos_node"].inputs["Y"].default_value = st.position[1]
        lh["valley_cam_pos_node"].inputs["Z"].default_value = st.position[2]

    t = st.time_sec
    ah = scene_ctx["anim_handles"]
    if ah.get("valley_mist_mapping") is not None:
        ah["valley_mist_mapping"].inputs["Location"].default_value = (t * 0.012, t * 0.005, 0.0)
    if ah.get("floor_mist_mapping") is not None:
        ah["floor_mist_mapping"].inputs["Location"].default_value = (t * 0.05, t * 0.02, t * 0.01)
    if ah.get("water_mapping") is not None:
        ah["water_mapping"].inputs["Location"].default_value = (t * 0.35, t * 0.08, 0.0)

    if scene_ctx.get("moss_island") is not None:
        moss_island.update_moss_island_sway(scene_ctx["moss_island"], t, st.distance_m)
        moss_island.update_moss_island_lights(
            scene_ctx["moss_island"],
            st.moss_backlight_w * sun_m * lk.fill,
            st.moss_subfill_w * fill_m,
        )

    return st


def apply_frame_state(scene_ctx: dict, frame: float, exposure_offset: float = 0.0) -> cam_path.CameraState:
    """Apply exact camera pose, smooth camera-operator exposure (+ optional EV offset),
    keyed white balance, smooth ClearingSkyFill fade, and deterministic living motion.
    """
    st = apply_non_keyframed_frame_state(scene_ctx, frame, exposure_offset=exposure_offset)
    cam_obj: bpy.types.Object = scene_ctx["camera"]
    cam_data: bpy.types.Camera = cam_obj.data

    mat4 = cam_path.camera_matrix_4x4(st, scale=1.0)
    cam_obj.matrix_world = Matrix(mat4)
    cam_data.lens = st.focal_length_mm
    cam_data.sensor_width = st.sensor_width_mm
    cam_data.clip_start = st.clip_start_m
    cam_data.clip_end = st.clip_end_m
    cam_data.dof.focus_distance = st.focus_distance_m
    cam_data.dof.aperture_fstop = st.fstop

    t = st.time_sec
    for obj, brx, bry, phase in scene_ctx["sway_trees"]:
        obj.rotation_euler.x = brx + 0.004 * math.sin(t * 0.85 + phase)
        obj.rotation_euler.y = bry + 0.003 * math.cos(t * 0.72 + phase * 1.3)

    for obj, brx, bry, phase in scene_ctx["sway_ferns"]:
        obj.rotation_euler.x = brx + 0.022 * math.sin(t * 1.45 + phase)
        obj.rotation_euler.y = bry + 0.018 * math.cos(t * 1.15 + phase * 0.8)

    return st


# =============================================================================
# Exact 3D Solid-Geometry Clearance Verification (BVH on Evaluated Depsgraph)
# =============================================================================

def check_geometry_clearance(scene_ctx: dict, f_start: int = 1, f_end: int | None = None) -> dict:
    """Measure exact minimum distance from camera to ALL solid meshes across Beats 1-4
    (frames 1..frame_of_2.5mm), including the moss island's real evaluated triangles.
    """
    if f_end is None:
        f_end = int(math.ceil(cam_path.frame_for_distance(0.0025)))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh_cache = {}
    inst_entries: List[Tuple[str, BVHTree, Matrix, Matrix, Vector, float, bool]] = []

    cam_pts = [Vector(cam_path.camera_state(float(f)).position) for f in range(f_start, f_end + 1)]
    c_min_x = min(p.x for p in cam_pts) - 45.0
    c_max_x = max(p.x for p in cam_pts) + 45.0
    c_min_y = min(p.y for p in cam_pts) - 45.0
    c_max_y = max(p.y for p in cam_pts) + 45.0

    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "MESH" or obj.name.startswith("Volume_"):
            continue
        if obj.name.endswith("_Instancer"):
            continue
        if "_Litter" in obj.name or "OxalisCluster" in obj.name or "WoodlandMushrooms" in obj.name:
            continue
        if len(obj.data.polygons) == 0:
            continue
        mw = inst.matrix_world.copy()
        loc = mw.translation
        is_island_mesh = (
            ("MossIsland" in obj.name and "MossIsland_Outer" not in obj.name)
            or obj.name.startswith("HeroLeaf_")
            or obj.name.startswith("HeroShoot")
        )
        if not is_island_mesh and obj.name != "MountainTerrain" and not obj.name.startswith("Hero_"):
            if loc.x < c_min_x or loc.x > c_max_x or loc.y < c_min_y or loc.y > c_max_y:
                continue
        if ("MossShootProto" in obj.name or "MossIsland_Outer" in obj.name) and (loc.x * loc.x + loc.y * loc.y) > 0.36:
            continue
        bb = [mw @ Vector(c) for c in obj.bound_box]
        center = sum(bb, Vector()) / 8.0
        radius = max((p - center).length for p in bb)
        if center.length - radius > 950.0:
            continue
        key = obj.data.name
        if key not in bvh_cache:
            bvh_cache[key] = BVHTree.FromObject(obj, depsgraph)
        is_hero_leaf = obj.name.startswith("HeroLeaf_")
        inst_entries.append((obj.name, bvh_cache[key], mw, mw.inverted(), center, radius, is_hero_leaf))

    min_overall = 1e9
    min_overall_info = (0, "", 0.0)
    beat_mins = {
        "Beat 1 Aerial (900m-120m) ": [1e9, 0, ""],
        "Beat 2 Dive   (120m-6m)   ": [1e9, 0, ""],
        "Beat 3 Floor  (6m-25cm)   ": [1e9, 0, ""],
        "Beat 4 Moss   (25cm-2.5mm)": [1e9, 0, ""],
    }
    b4_min_ratio = 1e9
    b4_ratio_info = (0, "", 0.0, 0.0)  # (frame, obj, dist_m, clr_m)

    for f in range(f_start, f_end + 1):
        st = cam_path.camera_state(float(f))
        p = Vector(st.position)
        fwd = Vector(st.forward)
        d_m = st.distance_m
        best_f = 1e9
        best_obj = ""
        best_nonhero_f = 1e9
        best_nonhero_obj = ""
        for name, bvh, mw, inv, center, rad, is_hero_leaf in inst_entries:
            d_lb = (p - center).length - rad
            if d_lb >= best_f and (is_hero_leaf or d_lb >= best_nonhero_f):
                continue
            p_local = inv @ p
            loc_l, _norm, _idx, _dist_l = bvh.find_nearest(p_local)
            if loc_l is not None:
                hit_w = mw @ loc_l
                d_w = (hit_w - p).length
                if d_w < best_f:
                    best_f = d_w
                    best_obj = name
                # Beat 4 rule: nothing within 25% of current distance except hero leaf & what is beyond it
                if not is_hero_leaf and (hit_w - p).dot(fwd) <= d_m + 0.0015:
                    if d_w < best_nonhero_f:
                        best_nonhero_f = d_w
                        best_nonhero_obj = name

        if best_f < min_overall:
            min_overall = best_f
            min_overall_info = (f, best_obj, d_m)
        if d_m >= 120.0:
            bkey = "Beat 1 Aerial (900m-120m) "
        elif d_m >= 6.0:
            bkey = "Beat 2 Dive   (120m-6m)   "
        elif d_m >= 0.25:
            bkey = "Beat 3 Floor  (6m-25cm)   "
        else:
            bkey = "Beat 4 Moss   (25cm-2.5mm)"
            if best_nonhero_f < 1e8:
                ratio = best_nonhero_f / max(1e-6, d_m)
                if ratio < b4_min_ratio:
                    b4_min_ratio = ratio
                    b4_ratio_info = (f, best_nonhero_obj, d_m, best_nonhero_f)
        if best_f < beat_mins[bkey][0]:
            beat_mins[bkey] = [best_f, f, best_obj]

    print("=" * 76)
    print(f"GEOMETRY CLEARANCE CHECK (frames {f_start}..{f_end}, {len(inst_entries)} mesh instances)")
    print("=" * 76)
    for bkey, (md, mf, mobj) in beat_mins.items():
        md_str = f"{md:.3f} m" if md >= 0.05 else f"{md * 1000.0:.2f} mm"
        print(f"  {bkey}: min clearance = {md_str:>9} at frame {mf:3d} (nearest: {mobj})")
    if b4_min_ratio < 1e8:
        rf, robj, rd, rc = b4_ratio_info
        status = "PASS (>=25%)" if b4_min_ratio >= 0.25 else "WARN (<25%)"
        print(
            f"  Beat 4 Non-Hero Ratio    : {b4_min_ratio * 100.0:.1f}% of d ({rc * 1000.0:.2f} mm at d={rd * 1000.0:.2f} mm, "
            f"f={rf}, nearest: {robj}) [{status}]"
        )
    print(f"  OVERALL MINIMUM          : {min_overall * 1000.0:.2f} mm at frame {min_overall_info[0]} "
          f"(d={min_overall_info[2] * 1000.0:.2f} mm, nearest: {min_overall_info[1]})")
    print("=" * 76)
    return {
        "min_clearance_m": min_overall,
        "min_frame": min_overall_info[0],
        "nearest_object": min_overall_info[1],
        "beat4_min_nonhero_ratio": b4_min_ratio,
        "beats": beat_mins,
    }
