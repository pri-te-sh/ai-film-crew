"""Shared Blender 5.2 utilities for Beats 5 & 6 (micro_leaf.py and micro_cell.py).

Ensures both stages share:
  - Identical rigid stage orientation aligning hero-centered leaf space to src/path.py
  - Rich out-of-focus sunlit forest bokeh World (deep green to warm gold, NO white background)
  - Smooth organic biconvex lens chloroplast meshes
  - Geometry Nodes instancer with native Cycles subframe motion blur (180 deg shutter)
  - Microscope/macro-calibrated shallow DOF camera & radiometric disk area lights
"""

from __future__ import annotations

import math
import random
from typing import Callable, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

import micro_cells as mc
import path as cam_path

# =============================================================================
# Shared Stage Orientation (aligns hero-centered leaf to path.py at 12 deg tilt)
# =============================================================================

STAGE_TILT_X_DEG: float = 48.0
STAGE_ROT_MATRIX: Matrix = Matrix.Rotation(math.radians(STAGE_TILT_X_DEG), 4, "X")


def create_stage_root(name: str = "MicroStageRoot") -> bpy.types.Object:
    """Create the shared stage root Empty oriented identically for Beat 5 and Beat 6."""
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 20.0
    root.matrix_world = STAGE_ROT_MATRIX.copy()
    bpy.context.scene.collection.objects.link(root)
    return root


# =============================================================================
# Safe Blender 5.2 Shader Helpers
# =============================================================================

def set_ramp(ramp_node, stops: Sequence[Tuple[float, Tuple[float, float, float, float]]]) -> None:
    """Safely populate a ColorRamp with exact (pos, rgba) stops (no stray white stop)."""
    cr = ramp_node.color_ramp
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = stops[-1][1]
    for pos, col in stops[1:-1]:
        el = cr.elements.new(pos)
        el.color = col


def new_material(name: str) -> Tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    """Create a fresh material with Principled BSDF connected to Material Output."""
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (800, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def create_disk_area_light(
    name: str,
    diameter_um: float,
    target_radiance: float,
    color: Tuple[float, float, float],
    local_pos: Tuple[float, float, float],
    local_euler: Tuple[float, float, float],
    parent: bpy.types.Object,
    collection: bpy.types.Collection,
    visible_camera: bool = False,
    visible_diffuse: bool = True,
    visible_glossy: bool = True,
    visible_transmission: bool = False,
    visible_volume_scatter: bool = True,
    spread_rad: float = math.pi,
) -> bpy.types.Object:
    """Create a radiometrically calibrated Cycles DISK area light in um units."""
    radius = 0.5 * diameter_um
    energy = target_radiance * (math.pi * math.pi) * (radius * radius)
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.shape = "DISK"
    ldata.size = diameter_um
    ldata.energy = energy
    ldata.color = color
    ldata.spread = spread_rad

    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = local_pos
    lobj.rotation_euler = local_euler
    lobj.parent = parent
    lobj.visible_camera = visible_camera
    lobj.visible_diffuse = visible_diffuse
    lobj.visible_glossy = visible_glossy
    lobj.visible_transmission = visible_transmission
    if hasattr(lobj, "visible_volume_scatter"):
        lobj.visible_volume_scatter = visible_volume_scatter
    collection.objects.link(lobj)
    return lobj


def set_disk_light_radiance(lobj: bpy.types.Object, target_radiance: float) -> None:
    """Update a DISK area light's Cycles energy cleanly from target radiance (zero rebuild)."""
    ldata = lobj.data
    radius = 0.5 * float(ldata.size)
    ldata.energy = max(0.0, float(target_radiance)) * (math.pi * math.pi) * (radius * radius)


def add_warmth_tint(nt: bpy.types.NodeTree, color_socket, node_name: str = "Warmth"):
    """Insert a zero-rebuild green->yellow warmth tint node (`Warmth`, default 0.0).

    At w = 0.0 -> identity (1, 1, 1). Positive w lifts Red and trims Blue cleanly
    so greens shift smoothly toward warm golden yellow-green without changing brightness.
    """
    val_w = nt.nodes.get(node_name)
    if val_w is None:
        val_w = nt.nodes.new("ShaderNodeValue")
        val_w.name = node_name
        val_w.outputs[0].default_value = 0.0

    m_r = nt.nodes.new("ShaderNodeMath")
    m_r.operation = "MULTIPLY_ADD"
    m_r.inputs[1].default_value = 0.48
    m_r.inputs[2].default_value = 1.0
    nt.links.new(val_w.outputs[0], m_r.inputs[0])

    m_g = nt.nodes.new("ShaderNodeMath")
    m_g.operation = "MULTIPLY_ADD"
    m_g.inputs[1].default_value = -0.04
    m_g.inputs[2].default_value = 1.0
    nt.links.new(val_w.outputs[0], m_g.inputs[0])

    m_b = nt.nodes.new("ShaderNodeMath")
    m_b.operation = "MULTIPLY_ADD"
    m_b.inputs[1].default_value = -0.60
    m_b.inputs[2].default_value = 1.0
    nt.links.new(val_w.outputs[0], m_b.inputs[0])

    m_bcl = nt.nodes.new("ShaderNodeMath")
    m_bcl.operation = "MAXIMUM"
    m_bcl.inputs[1].default_value = 0.22
    nt.links.new(m_b.outputs["Value"], m_bcl.inputs[0])

    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(m_r.outputs["Value"], comb.inputs["Red"])
    nt.links.new(m_g.outputs["Value"], comb.inputs["Green"])
    nt.links.new(m_bcl.outputs["Value"], comb.inputs["Blue"])

    mix_t = nt.nodes.new("ShaderNodeMix")
    mix_t.data_type = "RGBA"
    mix_t.blend_type = "MULTIPLY"
    mix_t.inputs["Factor"].default_value = 1.0
    nt.links.new(color_socket, mix_t.inputs[6])
    nt.links.new(comb.outputs["Color"], mix_t.inputs[7])
    return mix_t.outputs[2]


def add_scalar_color_gain(
    nt: bpy.types.NodeTree,
    color_socket,
    node_name: str = "ChlDark",
    default_val: float = 1.0,
):
    """Multiply an RGB socket by a named zero-rebuild scalar Value node (e.g. ChlDark)."""
    val_g = nt.nodes.get(node_name)
    if val_g is None:
        val_g = nt.nodes.new("ShaderNodeValue")
        val_g.name = node_name
        val_g.outputs[0].default_value = default_val

    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(val_g.outputs[0], comb.inputs["Red"])
    nt.links.new(val_g.outputs[0], comb.inputs["Green"])
    nt.links.new(val_g.outputs[0], comb.inputs["Blue"])

    mix_g = nt.nodes.new("ShaderNodeMix")
    mix_g.data_type = "RGBA"
    mix_g.blend_type = "MULTIPLY"
    mix_g.inputs["Factor"].default_value = 1.0
    nt.links.new(color_socket, mix_g.inputs[6])
    nt.links.new(comb.outputs["Color"], mix_g.inputs[7])
    return mix_g.outputs[2]


def apply_look_controls(
    scene_ctx: dict,
    bg_gain: float = 1.0,
    chl_dark: float = 1.0,
    veil: float = 0.15,
    warmth: float = 0.0,
    leaf_gain: float = 1.0,
) -> None:
    """Update live look controls across World, materials, and fill lights WITHOUT rebuilding."""
    look = {
        "bg_gain": float(bg_gain),
        "chl_dark": float(chl_dark),
        "veil": max(0.0, min(1.0, float(veil))),
        "warmth": float(warmth),
        "leaf_gain": float(leaf_gain),
    }
    scene_ctx["look"] = look
    back_ev = float(scene_ctx.get("backlight_ev", 0.0))
    back_mult = 2.0 ** back_ev
    ev_cam = 2.0 ** (0.85 * back_ev)
    ev_amb = 2.0 ** (0.70 * back_ev)

    # 1. World nodes (Warmth, WorldAmbStrength from veil, WorldCamStrength for cell stage)
    world = scene_ctx["lights"]["world"]
    w_nt = world.node_tree
    n_w = w_nt.nodes.get("Warmth")
    if n_w is not None:
        n_w.outputs[0].default_value = look["warmth"]
    n_amb = w_nt.nodes.get("WorldAmbStrength")
    if n_amb is not None:
        n_amb.outputs[0].default_value = 0.48 * look["veil"] * ev_amb
    if scene_ctx.get("stage") == "cell":
        n_cam = w_nt.nodes.get("WorldCamStrength")
        if n_cam is not None:
            n_cam.outputs[0].default_value = look["bg_gain"] * ev_cam

    # 2. Material live nodes (ChlDark, Warmth, LeafGain)
    for mat in scene_ctx.get("materials", {}).values():
        nt = mat.node_tree
        if nt is None:
            continue
        nd = nt.nodes.get("ChlDark")
        if nd is not None:
            nd.outputs[0].default_value = look["chl_dark"]
        nw = nt.nodes.get("Warmth")
        if nw is not None:
            nw.outputs[0].default_value = look["warmth"]

    # 3. Fill & bounce lights driven smoothly by veil (0 -> crisp directional, 1 -> airy fill)
    lights = scene_ctx.get("lights", {})
    if "back_bounce" in lights:
        set_disk_light_radiance(lights["back_bounce"], (0.14 + 0.86 * look["veil"]) * back_mult)
    if "top_cool" in lights:
        set_disk_light_radiance(lights["top_cool"], (0.04 + 0.28 * look["veil"]) * back_mult)
    if "sun_key" in lights:
        # Keep sculpted directional key on the 9 um nucleus even when veil=0, lifting softly with veil
        set_disk_light_radiance(lights["sun_key"], (0.36 + 0.34 * look["veil"]) * back_mult)


# =============================================================================
# Pale Warm Yellow-Lime Cream Microscope World & Deep Forest Handover World
# =============================================================================

def build_sunlit_bokeh_world(
    name: str,
    backlight_ev: float = 0.0,
    cell_mode: bool = False,
) -> bpy.types.World:
    """Build a warm, pale yellow-lime cream backlit microscope world (and deep soft
    forest handover backdrop at 4.0-2.5 mm for Beat 5).

    Target microscope background (cell 150-20 um & leaf 400 um):
      - Pale warm yellow-lime cream: ~78% upper-left falling to ~45% lower-right,
        R:G:B ~ 0.95 : 1.00 : 0.62 (warm cream-lime, NEVER minty, grey, or beige).
    Target macro forest background (leaf 4.0-2.5 mm, matching d_05mm.png & d_2p5mm.png):
      - Deep dark soft forest bokeh (~7-9% P05).
    """
    world = bpy.data.worlds.new(name)
    bpy.context.scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    lp = nt.nodes.new("ShaderNodeLightPath")

    # Gentle upper-left to lower-right directional falloff in camera plane
    dot_sun = nt.nodes.new("ShaderNodeVectorMath")
    dot_sun.operation = "DOT_PRODUCT"
    dot_sun.inputs[1].default_value = (-0.64, 0.385, 0.667)
    nt.links.new(tc.outputs["Generated"], dot_sun.inputs[0])

    n_bok = nt.nodes.new("ShaderNodeTexNoise")
    n_bok.inputs["Scale"].default_value = 3.0
    n_bok.inputs["Detail"].default_value = 2.0
    n_bok.inputs["Roughness"].default_value = 0.45
    nt.links.new(tc.outputs["Generated"], n_bok.inputs["Vector"])

    mr_n = nt.nodes.new("ShaderNodeMapRange")
    mr_n.inputs["From Min"].default_value = 0.25
    mr_n.inputs["From Max"].default_value = 0.75
    mr_n.inputs["To Min"].default_value = -0.10
    mr_n.inputs["To Max"].default_value = +0.10
    nt.links.new(n_bok.outputs["Fac"], mr_n.inputs["Value"])

    add_g = nt.nodes.new("ShaderNodeMath")
    add_g.operation = "ADD"
    nt.links.new(dot_sun.outputs["Value"], add_g.inputs[0])
    nt.links.new(mr_n.outputs["Result"], add_g.inputs[1])

    mr_grad = nt.nodes.new("ShaderNodeMapRange")
    mr_grad.inputs["From Min"].default_value = -0.46
    mr_grad.inputs["From Max"].default_value = +0.46
    mr_grad.inputs["To Min"].default_value = 0.0
    mr_grad.inputs["To Max"].default_value = 1.0
    mr_grad.interpolation_type = "SMOOTHSTEP"
    nt.links.new(add_g.outputs["Value"], mr_grad.inputs["Value"])

    # Microscope pale warm yellow-lime cream (~78% upper-left -> ~45% lower-right, R:G:B ~ 0.95:1.0:0.62)
    r_micro = nt.nodes.new("ShaderNodeValToRGB")
    set_ramp(r_micro, [
        (0.00, (0.24, 0.29, 0.080, 1.0)),  # ~45% lower-right warm sage-lime (never black!)
        (0.38, (0.58, 0.66, 0.200, 1.0)),  # ~62% warm yellow-lime cream mid
        (0.72, (0.96, 1.06, 0.340, 1.0)),  # ~72% luminous warm cream-lime
        (1.00, (1.26, 1.38, 0.460, 1.0)),  # ~78% upper-left pale warm yellow-lime cream!
    ])
    nt.links.new(mr_grad.outputs["Result"], r_micro.inputs["Fac"])

    # Subtle warm-cream bokeh orbs on upper-left of microscope backdrop
    fwd = Vector((0.0, 0.8660254, -0.5))
    right = Vector((1.0, 0.0, 0.0))
    up = Vector((0.0, 0.5, 0.8660254))
    micro_bokeh = [
        (-0.28, +0.16, 0.055, 0.150, (0.36, 0.38, 0.14, 1.0)),
        (-0.10, +0.20, 0.045, 0.130, (0.26, 0.30, 0.10, 1.0)),
        (+0.14, +0.14, 0.048, 0.135, (0.20, 0.24, 0.08, 1.0)),
    ]
    micro_col = r_micro.outputs["Color"]
    for u_b, v_b, r_in, r_out, b_col in micro_bokeh:
        d_orb = (fwd + right * u_b + up * v_b).normalized()
        v_dist = nt.nodes.new("ShaderNodeVectorMath")
        v_dist.operation = "DISTANCE"
        v_dist.inputs[1].default_value = (d_orb.x, d_orb.y, d_orb.z)
        nt.links.new(tc.outputs["Generated"], v_dist.inputs[0])

        mr_orb = nt.nodes.new("ShaderNodeMapRange")
        mr_orb.inputs["From Min"].default_value = r_in
        mr_orb.inputs["From Max"].default_value = r_out
        mr_orb.inputs["To Min"].default_value = 0.20
        mr_orb.inputs["To Max"].default_value = 0.0
        mr_orb.interpolation_type = "SMOOTHSTEP"
        nt.links.new(v_dist.outputs["Value"], mr_orb.inputs["Value"])

        mix_add = nt.nodes.new("ShaderNodeMix")
        mix_add.data_type = "RGBA"
        mix_add.blend_type = "ADD"
        mix_add.inputs[7].default_value = b_col
        nt.links.new(mr_orb.outputs["Result"], mix_add.inputs["Factor"])
        nt.links.new(micro_col, mix_add.inputs[6])
        micro_col = mix_add.outputs[2]

    if cell_mode:
        cur_col_socket = micro_col
    else:
        # Deep dark soft forest bokeh matching renders/m1/ref1/d_05mm.png & round6/d_2p5mm.png (P05 ~7-9%)
        r_macro = nt.nodes.new("ShaderNodeValToRGB")
        set_ramp(r_macro, [
            (0.00, (0.007, 0.015, 0.004, 1.0)),  # deep soft shadowed forest (P05 ~7-9%!)
            (0.42, (0.020, 0.038, 0.011, 1.0)),  # dark mossy forest green bokeh
            (0.78, (0.052, 0.076, 0.024, 1.0)),  # soft sunlit olive forest bokeh
            (1.00, (0.110, 0.140, 0.046, 1.0)),  # subtle warm canopy highlight
        ])
        nt.links.new(mr_grad.outputs["Result"], r_macro.inputs["Fac"])

        val_mix = nt.nodes.new("ShaderNodeValue")
        val_mix.name = "MicroBackMix"
        val_mix.outputs[0].default_value = 1.0

        mix_bm = nt.nodes.new("ShaderNodeMix")
        mix_bm.data_type = "RGBA"
        mix_bm.blend_type = "MIX"
        nt.links.new(val_mix.outputs[0], mix_bm.inputs["Factor"])
        nt.links.new(r_macro.outputs["Color"], mix_bm.inputs[6])
        nt.links.new(micro_col, mix_bm.inputs[7])
        cur_col_socket = mix_bm.outputs[2]

    # Live --warmth control on World backdrop
    cur_col_socket = add_warmth_tint(nt, cur_col_socket, node_name="Warmth")

    ev_cam = 2.0 ** (0.85 * backlight_ev)
    ev_amb = 2.0 ** (0.70 * backlight_ev)

    val_cam_str = nt.nodes.new("ShaderNodeValue")
    val_cam_str.name = "WorldCamStrength"
    val_cam_str.outputs[0].default_value = 1.00 * ev_cam

    val_amb_str = nt.nodes.new("ShaderNodeValue")
    val_amb_str.name = "WorldAmbStrength"
    val_amb_str.outputs[0].default_value = 0.072 * ev_amb  # crisp default veil=0.15 (zero minty fog!)

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(cur_col_socket, bg_cam.inputs["Color"])
    nt.links.new(val_cam_str.outputs[0], bg_cam.inputs["Strength"])

    bg_amb = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(cur_col_socket, bg_amb.inputs["Color"])
    nt.links.new(val_amb_str.outputs[0], bg_amb.inputs["Strength"])

    max_ct = nt.nodes.new("ShaderNodeMath")
    max_ct.operation = "MAXIMUM"
    nt.links.new(lp.outputs["Is Camera Ray"], max_ct.inputs[0])
    nt.links.new(lp.outputs["Is Transmission Ray"], max_ct.inputs[1])

    max_ctg = nt.nodes.new("ShaderNodeMath")
    max_ctg.operation = "MAXIMUM"
    nt.links.new(max_ct.outputs["Value"], max_ctg.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], max_ctg.inputs[1])

    mix_w = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(max_ctg.outputs["Value"], mix_w.inputs["Fac"])
    nt.links.new(bg_amb.outputs["Background"], mix_w.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
    nt.links.new(mix_w.outputs["Shader"], w_out.inputs["Surface"])

    return world


# =============================================================================
# Shared Geometry Nodes Instancer + Native Subframe Motion-Blur Updater
# =============================================================================

def create_gn_instancer(
    name: str,
    points: Sequence[Tuple[float, float, float]],
    rots: Sequence[Tuple[float, float, float]],
    scales: Sequence[Tuple[float, float, float]],
    variants: Sequence[int],
    proto_col: bpy.types.Collection,
    target_col: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Instance a prototype collection onto a point cloud via Geometry Nodes, with
    built-in `inst_vel` / `inst_rot_vel` + keyframable `SubframeDelta` for Cycles motion blur.
    """
    n_pts = len(points)
    mesh = bpy.data.meshes.new(f"{name}_Pts")
    mesh.from_pydata(points, [], [])
    mesh.update()

    zeros = [0.0] * (n_pts * 3)

    att_rot = mesh.attributes.new(name="inst_rot", type="FLOAT_VECTOR", domain="POINT")
    att_rot.data.foreach_set("vector", [c for r in rots for c in r])

    att_sc = mesh.attributes.new(name="inst_scale", type="FLOAT_VECTOR", domain="POINT")
    att_sc.data.foreach_set("vector", [c for s in scales for c in s])

    att_var = mesh.attributes.new(name="inst_variant", type="INT", domain="POINT")
    att_var.data.foreach_set("value", list(variants))

    att_vel = mesh.attributes.new(name="inst_vel", type="FLOAT_VECTOR", domain="POINT")
    att_vel.data.foreach_set("vector", zeros)

    att_rvel = mesh.attributes.new(name="inst_rot_vel", type="FLOAT_VECTOR", domain="POINT")
    att_rvel.data.foreach_set("vector", zeros)

    obj = bpy.data.objects.new(name, mesh)
    if parent is not None:
        obj.parent = parent
    target_col.objects.link(obj)

    mod = obj.modifiers.new(name="Instancer", type="NODES")
    ng = bpy.data.node_groups.new(name=f"{name}_GN", type="GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")

    # Keyframed subframe offset (-1 at f-1, 0 at f, +1 at f+1) for exact Cycles motion blur
    n_dt = ng.nodes.new("ShaderNodeValue")
    n_dt.name = "SubframeDelta"
    n_dt.outputs[0].default_value = 0.0

    n_vel = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_vel.data_type = "FLOAT_VECTOR"
    n_vel.inputs["Name"].default_value = "inst_vel"

    n_vscale = ng.nodes.new("ShaderNodeVectorMath")
    n_vscale.operation = "SCALE"
    ng.links.new(n_vel.outputs["Attribute"], n_vscale.inputs[0])
    ng.links.new(n_dt.outputs[0], n_vscale.inputs["Scale"])

    n_setpos = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(n_in.outputs["Geometry"], n_setpos.inputs["Geometry"])
    ng.links.new(n_vscale.outputs["Vector"], n_setpos.inputs["Offset"])

    n_ci = ng.nodes.new("GeometryNodeCollectionInfo")
    n_ci.inputs["Collection"].default_value = proto_col
    n_ci.inputs["Separate Children"].default_value = True
    n_ci.inputs["Reset Children"].default_value = True

    n_iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    n_iop.inputs["Pick Instance"].default_value = True

    n_rot = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_rot.data_type = "FLOAT_VECTOR"
    n_rot.inputs["Name"].default_value = "inst_rot"

    n_rvel = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_rvel.data_type = "FLOAT_VECTOR"
    n_rvel.inputs["Name"].default_value = "inst_rot_vel"

    n_rvscale = ng.nodes.new("ShaderNodeVectorMath")
    n_rvscale.operation = "SCALE"
    ng.links.new(n_rvel.outputs["Attribute"], n_rvscale.inputs[0])
    ng.links.new(n_dt.outputs[0], n_rvscale.inputs["Scale"])

    n_radd = ng.nodes.new("ShaderNodeVectorMath")
    n_radd.operation = "ADD"
    ng.links.new(n_rot.outputs["Attribute"], n_radd.inputs[0])
    ng.links.new(n_rvscale.outputs["Vector"], n_radd.inputs[1])

    n_sc = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_sc.data_type = "FLOAT_VECTOR"
    n_sc.inputs["Name"].default_value = "inst_scale"

    n_var = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_var.data_type = "INT"
    n_var.inputs["Name"].default_value = "inst_variant"

    ng.links.new(n_setpos.outputs["Geometry"], n_iop.inputs["Points"])
    ng.links.new(n_ci.outputs["Instances"], n_iop.inputs["Instance"])
    ng.links.new(n_var.outputs["Attribute"], n_iop.inputs["Instance Index"])
    ng.links.new(n_radd.outputs["Vector"], n_iop.inputs["Rotation"])
    ng.links.new(n_sc.outputs["Attribute"], n_iop.inputs["Scale"])
    ng.links.new(n_iop.outputs["Instances"], n_out.inputs["Geometry"])

    mod.node_group = ng
    return obj


def update_gn_instancer_transforms(
    inst_obj: bpy.types.Object,
    points: Sequence[Tuple[float, float, float]],
    rots: Sequence[Tuple[float, float, float]],
    vels: Optional[Sequence[Tuple[float, float, float]]] = None,
    rot_vels: Optional[Sequence[Tuple[float, float, float]]] = None,
    keyframe_at: Optional[int] = None,
) -> None:
    """Update instancer positions/rotations (and optional per-frame velocities + subframe keys)."""
    mesh: bpy.types.Mesh = inst_obj.data
    if len(mesh.vertices) != len(points):
        raise ValueError(f"Point count mismatch on {inst_obj.name}: {len(mesh.vertices)} vs {len(points)}")
    mesh.vertices.foreach_set("co", [c for p in points for c in p])
    att_rot = mesh.attributes.get("inst_rot")
    if att_rot is not None:
        att_rot.data.foreach_set("vector", [c for r in rots for c in r])

    att_vel = mesh.attributes.get("inst_vel")
    if att_vel is not None and vels is not None:
        att_vel.data.foreach_set("vector", [c for v in vels for c in v])
    att_rvel = mesh.attributes.get("inst_rot_vel")
    if att_rvel is not None and rot_vels is not None:
        att_rvel.data.foreach_set("vector", [c for rv in rot_vels for c in rv])
    mesh.update()

    mod = inst_obj.modifiers.get("Instancer")
    if mod is not None and mod.node_group is not None:
        ng = mod.node_group
        n_dt = ng.nodes.get("SubframeDelta")
        if n_dt is not None:
            ng.animation_data_clear()
            if keyframe_at is not None and vels is not None:
                for kf, val in ((keyframe_at - 1, -1.0), (keyframe_at, 0.0), (keyframe_at + 1, +1.0)):
                    n_dt.outputs[0].default_value = val
                    n_dt.outputs[0].keyframe_insert(data_path="default_value", frame=kf)
                n_dt.outputs[0].default_value = 0.0
            else:
                n_dt.outputs[0].default_value = 0.0


def unwrap_euler_delta(e0: Tuple[float, float, float], e1: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Shortest angular difference (e1 - e0) per Euler component in [-pi, +pi]."""
    out = []
    for a, b in zip(e0, e1):
        d = (b - a + math.pi) % (2.0 * math.pi) - math.pi
        out.append(d)
    return (out[0], out[1], out[2])


# =============================================================================
# Smooth Organic Biconvex Lens Chloroplast Mesh & Pose Math
# =============================================================================

def build_chloroplast_lens_bmesh(
    seed: int,
    subdivisions: int = 3,
    cup_amount: float = 0.055,
    bump_amount: float = 0.018,
) -> bmesh.types.BMesh:
    """Build a smooth, plump, organic biconvex lens chloroplast BMesh."""
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=1.0)

    p1 = rng.uniform(0.0, 6.283)
    p2 = rng.uniform(0.0, 6.283)
    cup_sgn = rng.choice((-1.0, 1.0))

    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        r_xy = math.hypot(x, y)
        ang = math.atan2(y, x)

        rim_soft = 1.0 + 0.045 * math.sin(2.0 * ang + p1) + 0.020 * math.cos(3.0 * ang + p2)
        lump = bump_amount * math.sin(2.2 * x + 1.8 * y + p1) * math.cos(2.0 * z + p2)
        cup_z = cup_sgn * cup_amount * (r_xy * r_xy - 0.35)

        v.co.x = x * rim_soft * (1.0 + lump)
        v.co.y = y * rim_soft * (1.0 + lump)
        v.co.z = z * (1.0 + 0.5 * lump) + cup_z

    for f in bm.faces:
        f.smooth = True
    return bm


def chloroplast_pose_to_hero_transform(
    leaf: mc.LeafCellMap,
    pose: mc.ChloroplastPose,
    prev_euler: Optional[Euler] = None,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Convert a leaf-local ChloroplastPose into hero-centered (location, euler_xyz, scale)."""
    u, v = pose.uv
    pos = leaf.leaf_to_hero_3d(u, v, pose.local_z_um)
    tu, tv, n = leaf.leaf_frame_in_hero_3d(u, v)

    t2x, t2y = pose.tangent_2d
    axis_x = Vector((
        tu[0] * t2x + tv[0] * t2y,
        tu[1] * t2x + tv[1] * t2y,
        tu[2] * t2x + tv[2] * t2y,
    ))
    if axis_x.length < 1e-6:
        axis_x = Vector(tu)
    axis_x.normalize()

    axis_z = Vector(n).normalized()
    axis_y = axis_z.cross(axis_x)
    if axis_y.length < 1e-6:
        axis_y = Vector(tv)
    axis_y.normalize()
    axis_x = axis_y.cross(axis_z).normalized()

    rot_base = Matrix((
        (axis_x.x, axis_y.x, axis_z.x),
        (axis_x.y, axis_y.y, axis_z.y),
        (axis_x.z, axis_y.z, axis_z.z),
    ))
    rx, ry, rz = pose.euler_local
    rot_local = Euler((rx, ry, rz), "XYZ").to_matrix()
    rot_final = rot_base @ rot_local
    euler_xyz = rot_final.to_euler("XYZ", prev_euler) if prev_euler is not None else rot_final.to_euler("XYZ")

    scale = (pose.radius_u_um, pose.radius_v_um, pose.half_thick_um)
    return pos, (euler_xyz.x, euler_xyz.y, euler_xyz.z), scale


# =============================================================================
# Shared Camera & Macro/Microscope Shallow DOF (micrometre units)
# =============================================================================

def setup_micro_camera(name: str = "MicroCamera") -> bpy.types.Object:
    """Create camera configured for micrometre-scale scenes (1 BU = 1 um)."""
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = cam_path.FOCAL_LENGTH_MM
    cam_data.sensor_width = cam_path.SENSOR_WIDTH_MM
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_blades = 9
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def apply_micro_camera_at_frame(
    cam_obj: bpy.types.Object,
    frame: float,
    numerical_aperture: float,
    focus_offset_um: float = 0.0,
    verbose: bool = True,
) -> cam_path.CameraState:
    """Place camera directly from src/path.py at `frame` in micrometre units."""
    st = cam_path.camera_state(frame)
    distance_um = st.distance_m * 1.0e6

    cam_data: bpy.types.Camera = cam_obj.data
    mat4 = cam_path.camera_matrix_4x4(st, scale=1.0e6)
    cam_obj.matrix_world = Matrix(mat4)

    base_ratio = st.focal_length_mm / st.sensor_width_mm
    chosen_scale = 1.0
    for cand_scale in (1000.0, 100.0, 10.0, 1.0):
        cam_data.lens = st.focal_length_mm * cand_scale
        cam_data.sensor_width = st.sensor_width_mm * cand_scale
        actual_ratio = cam_data.lens / max(1e-9, cam_data.sensor_width)
        if (
            abs(cam_data.lens - st.focal_length_mm * cand_scale) < 1e-2
            and abs(actual_ratio - base_ratio) < 1e-5
        ):
            chosen_scale = cand_scale
            break

    target_r_ap = max(1e-3, numerical_aperture * distance_um)
    lens_bu = cam_data.lens * 1.0e-3
    fstop = (0.5 * lens_bu) / target_r_ap
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = max(3.0, distance_um + focus_offset_um)
    cam_data.dof.aperture_fstop = fstop

    cam_data.clip_start = max(0.35, distance_um * 0.02)
    cam_data.clip_end = max(12000.0, distance_um * 25.0)

    vs = bpy.context.scene.view_settings
    vs.use_white_balance = True
    vs.white_balance_temperature = st.wb_temperature_k
    vs.white_balance_tint = st.wb_tint

    if verbose:
        eff_r_ap = (0.5 * lens_bu) / max(1e-9, cam_data.dof.aperture_fstop)
        print(
            f"[micro_cam] f={frame:.2f} d={distance_um:.1f} um | opt_scale={chosen_scale:g} "
            f"lens={cam_data.lens:.1f}mm fstop={cam_data.dof.aperture_fstop:.4f} "
            f"R_ap={eff_r_ap:.2f} um (NA={eff_r_ap/distance_um:.3f}) "
            f"focus={cam_data.dof.focus_distance:.1f} um",
            flush=True,
        )
    return st


def keyframe_micro_camera_window(
    cam_obj: bpy.types.Object,
    frame_int: int,
    na_for_dist: Callable[[float], float],
) -> cam_path.CameraState:
    """Keyframe camera pose & optics at [frame_int-1, frame_int, frame_int+1] for Cycles motion blur."""
    cam_data: bpy.types.Camera = cam_obj.data
    cam_obj.animation_data_clear()
    cam_data.animation_data_clear()

    prev_eul: Optional[Euler] = None
    center_st: Optional[cam_path.CameraState] = None

    for kf in (frame_int - 1, frame_int, frame_int + 1):
        f_clamped = float(max(1, min(cam_path.TOTAL_FRAMES, kf)))
        st = cam_path.camera_state(f_clamped)
        d_um = st.distance_m * 1.0e6
        apply_micro_camera_at_frame(cam_obj, f_clamped, na_for_dist(d_um), verbose=False)
        # Decompose cleanly to location + continuous Euler so shutter interpolation never wraps
        loc, rot_q, _ = cam_obj.matrix_world.decompose()
        eul = rot_q.to_euler("XYZ", prev_eul) if prev_eul is not None else rot_q.to_euler("XYZ")
        prev_eul = eul
        cam_obj.location = loc
        cam_obj.rotation_euler = eul

        cam_obj.keyframe_insert(data_path="location", frame=kf)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=kf)
        cam_data.keyframe_insert(data_path="clip_start", frame=kf)
        cam_data.keyframe_insert(data_path="clip_end", frame=kf)
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=kf)
        cam_data.dof.keyframe_insert(data_path="aperture_fstop", frame=kf)
        if kf == frame_int:
            center_st = st

    assert center_st is not None
    vs = bpy.context.scene.view_settings
    vs.use_white_balance = True
    vs.white_balance_temperature = center_st.wb_temperature_k
    vs.white_balance_tint = center_st.wb_tint
    return center_st


def apply_micro_camera_at_distance(
    cam_obj: bpy.types.Object,
    distance_um: float,
    numerical_aperture: float,
    focus_offset_um: float = 0.0,
) -> cam_path.CameraState:
    """Place camera using src/path.py at `distance_um` (in um units) with calibrated shallow DOF."""
    f_val = cam_path.frame_for_distance(distance_um * 1.0e-6)
    return apply_micro_camera_at_frame(
        cam_obj=cam_obj,
        frame=f_val,
        numerical_aperture=numerical_aperture,
        focus_offset_um=focus_offset_um,
    )


# =============================================================================
# Shared Hero Cell Nucleus & Off-Centre Nucleolus (Identical in Leaf & Cell!)
# =============================================================================

def build_hero_nucleus_materials() -> Tuple[bpy.types.Material, bpy.types.Material]:
    """Build the exact 9.0 um 3D translucent spherical nucleus + off-centre nucleolus
    materials shared bit-for-bit between Beat 5 (micro_leaf.py) and Beat 6 (micro_cell.py).
    """
    # 1. Translucent 9.0 um spherical nucleus
    mat_nuc, nt, bsdf, out = new_material("Mat_Cell_Nucleus")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30

    n_cloud = nt.nodes.new("ShaderNodeTexNoise")
    n_cloud.inputs["Scale"].default_value = 3.8
    n_cloud.inputs["Detail"].default_value = 6.0
    n_cloud.inputs["Roughness"].default_value = 0.68
    nt.links.new(tc.outputs["Object"], n_cloud.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 12.5
    n_fine.inputs["Detail"].default_value = 5.0
    n_fine.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n_fine.inputs["Vector"])

    mix_grain = nt.nodes.new("ShaderNodeMix")
    mix_grain.data_type = "FLOAT"
    mix_grain.inputs["Factor"].default_value = 0.48
    nt.links.new(n_cloud.outputs["Fac"], mix_grain.inputs[2])
    nt.links.new(n_fine.outputs["Fac"], mix_grain.inputs[3])

    r_nuc = nt.nodes.new("ShaderNodeValToRGB")
    set_ramp(r_nuc, [
        (0.28, (0.26, 0.33, 0.21, 1.0)),
        (0.54, (0.54, 0.62, 0.44, 1.0)),
        (0.80, (0.86, 0.90, 0.70, 1.0)),
    ])
    nt.links.new(mix_grain.outputs[0], r_nuc.inputs["Fac"])

    dot_nl = nt.nodes.new("ShaderNodeVectorMath")
    dot_nl.operation = "DOT_PRODUCT"
    dot_nl.inputs[1].default_value = (-0.579, -0.285, 0.764)
    nt.links.new(geom.outputs["Normal"], dot_nl.inputs[0])

    mr_shade = nt.nodes.new("ShaderNodeMapRange")
    mr_shade.inputs["From Min"].default_value = -0.60
    mr_shade.inputs["From Max"].default_value = +0.85
    mr_shade.inputs["To Min"].default_value = 0.22
    mr_shade.inputs["To Max"].default_value = 1.28
    mr_shade.interpolation_type = "SMOOTHSTEP"
    nt.links.new(dot_nl.outputs["Value"], mr_shade.inputs["Value"])

    comb_sh = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(mr_shade.outputs["Result"], comb_sh.inputs["Red"])
    nt.links.new(mr_shade.outputs["Result"], comb_sh.inputs["Green"])
    nt.links.new(mr_shade.outputs["Result"], comb_sh.inputs["Blue"])

    mix_nshade = nt.nodes.new("ShaderNodeMix")
    mix_nshade.data_type = "RGBA"
    mix_nshade.blend_type = "MULTIPLY"
    mix_nshade.inputs["Factor"].default_value = 1.0
    nt.links.new(r_nuc.outputs["Color"], mix_nshade.inputs[6])
    nt.links.new(comb_sh.outputs["Color"], mix_nshade.inputs[7])
    nuc_warm = add_warmth_tint(nt, mix_nshade.outputs[2], node_name="Warmth")
    nt.links.new(nuc_warm, bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    bsdf.inputs["Coat Weight"].default_value = 0.20
    bsdf.inputs["Coat Roughness"].default_value = 0.14
    bsdf.inputs["Subsurface Weight"].default_value = 0.26
    bsdf.inputs["Subsurface Radius"].default_value = (0.55, 0.65, 0.45)
    bsdf.inputs["Subsurface Scale"].default_value = 1.2

    r_rim_m = nt.nodes.new("ShaderNodeValToRGB")
    set_ramp(r_rim_m, [
        (0.00, (0.00, 0.00, 0.00, 1.0)),
        (0.78, (0.03, 0.03, 0.03, 1.0)),
        (0.93, (0.58, 0.58, 0.58, 1.0)),
        (1.00, (0.86, 0.86, 0.86, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_rim_m.inputs["Fac"])

    rim_gl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    rim_gl.inputs["Color"].default_value = (0.94, 0.98, 0.82, 1.0)
    mix_nrim = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_rim_m.outputs["Color"], mix_nrim.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_nrim.inputs[1])
    nt.links.new(rim_gl.outputs["BSDF"], mix_nrim.inputs[2])

    r_ntr = nt.nodes.new("ShaderNodeValToRGB")
    set_ramp(r_ntr, [
        (0.00, (0.44, 0.44, 0.44, 1.0)),
        (0.55, (0.22, 0.22, 0.22, 1.0)),
        (0.84, (0.03, 0.03, 0.03, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_ntr.inputs["Fac"])

    tr_n = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_n.inputs["Color"].default_value = (0.88, 0.92, 0.80, 1.0)
    mix_n2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_ntr.outputs["Color"], mix_n2.inputs["Fac"])
    nt.links.new(mix_nrim.outputs["Shader"], mix_n2.inputs[1])
    nt.links.new(tr_n.outputs["BSDF"], mix_n2.inputs[2])

    mix_nsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_nsh.inputs["Fac"])
    nt.links.new(mix_n2.outputs["Shader"], mix_nsh.inputs[1])
    nt.links.new(tr_n.outputs["BSDF"], mix_nsh.inputs[2])
    nt.links.new(mix_nsh.outputs["Shader"], out.inputs["Surface"])

    # 2. Darker round off-centre nucleolus
    mat_nl, nt, bsdf, out = new_material("Mat_Cell_Nucleolus")
    lp = nt.nodes.new("ShaderNodeLightPath")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42

    bsdf.inputs["Base Color"].default_value = (0.075, 0.115, 0.065, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Specular IOR Level"].default_value = 0.06
    bsdf.inputs["Subsurface Weight"].default_value = 0.22

    trans_nl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_nl.inputs["Color"].default_value = (0.14, 0.20, 0.11, 1.0)
    mix_nl1 = nt.nodes.new("ShaderNodeMixShader")
    mix_nl1.inputs["Fac"].default_value = 0.20
    nt.links.new(bsdf.outputs["BSDF"], mix_nl1.inputs[1])
    nt.links.new(trans_nl.outputs["BSDF"], mix_nl1.inputs[2])

    r_nltr = nt.nodes.new("ShaderNodeValToRGB")
    set_ramp(r_nltr, [
        (0.00, (0.06, 0.06, 0.06, 1.0)),
        (0.62, (0.28, 0.28, 0.28, 1.0)),
        (1.00, (0.86, 0.86, 0.86, 1.0)),
    ])
    nt.links.new(lw.outputs["Facing"], r_nltr.inputs["Fac"])

    tr_nl = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_nl.inputs["Color"].default_value = (0.66, 0.74, 0.58, 1.0)
    mix_nl2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(r_nltr.outputs["Color"], mix_nl2.inputs["Fac"])
    nt.links.new(mix_nl1.outputs["Shader"], mix_nl2.inputs[1])
    nt.links.new(tr_nl.outputs["BSDF"], mix_nl2.inputs[2])

    mix_nlsh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_nlsh.inputs["Fac"])
    nt.links.new(mix_nl2.outputs["Shader"], mix_nlsh.inputs[1])
    nt.links.new(tr_nl.outputs["BSDF"], mix_nlsh.inputs[2])
    nt.links.new(mix_nlsh.outputs["Shader"], out.inputs["Surface"])

    return mat_nuc, mat_nl


def build_hero_nucleus_meshes(
    leaf: mc.LeafCellMap,
    mat_nuc: bpy.types.Material,
    mat_nl: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, bpy.types.Object, Vector, Vector, Vector, Vector]:
    """Build identical 9.0 um hero nucleus + off-centre nucleolus meshes for both Beat 5 & 6."""
    hero = leaf.hero_cell
    nu = hero.center_uv[0] + (hero.nucleus_local_uv[0] if hero.nucleus_local_uv else 0.0)
    nv = hero.center_uv[1] + (hero.nucleus_local_uv[1] if hero.nucleus_local_uv else 0.0)
    nz = hero.nucleus_local_z
    nuc_center = Vector(leaf.leaf_to_hero_3d(nu, nv, nz))
    tu, tv, n_vec = leaf.leaf_frame_in_hero_3d(nu, nv)
    v_tu, v_tv, v_n = Vector(tu), Vector(tv), Vector(n_vec)

    bm_nuc = bmesh.new()
    bmesh.ops.create_icosphere(bm_nuc, subdivisions=4, radius=1.0)
    rx, ry, rz = 4.55, 4.48, 4.42
    for v in bm_nuc.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        org = 1.0 + 0.015 * math.sin(2.2 * x + 1.8 * y + 0.6) * math.cos(2.0 * z - 0.5)
        v.co = nuc_center + v_tu * (x * rx * org) + v_tv * (y * ry * org) + v_n * (z * rz * org)
    for f in bm_nuc.faces:
        f.smooth = True

    mesh_nuc = bpy.data.meshes.new("HeroCell_Nucleus_Mesh")
    bm_nuc.to_mesh(mesh_nuc)
    bm_nuc.free()
    mesh_nuc.materials.append(mat_nuc)
    obj_nuc = bpy.data.objects.new("HeroCell_Nucleus", mesh_nuc)
    obj_nuc.parent = parent
    col.objects.link(obj_nuc)

    bm_nl = bmesh.new()
    nl_center = nuc_center + v_tu * 1.45 + v_tv * 0.95 + v_n * (-0.65)
    bmesh.ops.create_icosphere(bm_nl, subdivisions=3, radius=1.42)
    for v in bm_nl.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        org = 1.0 + 0.018 * math.sin(2.8 * x - 2.2 * y + 0.4)
        v.co = nl_center + Vector((x * 1.02 * org, y * 0.98 * org, z * 0.98 * org))
    for f in bm_nl.faces:
        f.smooth = True

    mesh_nl = bpy.data.meshes.new("HeroCell_Nucleolus_Mesh")
    bm_nl.to_mesh(mesh_nl)
    bm_nl.free()
    mesh_nl.materials.append(mat_nl)
    obj_nl = bpy.data.objects.new("HeroCell_Nucleolus", mesh_nl)
    obj_nl.parent = parent
    col.objects.link(obj_nl)

    return obj_nuc, obj_nl, nuc_center, v_tu, v_tv, v_n
