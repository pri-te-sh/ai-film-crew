"""Materials for the moss leaf and hero cell (Blender 5.2, Cycles).

Colours are authored in display sRGB (0-255) and converted to scene-linear
with the sRGB transfer function; the Standard view transform then reproduces
the authored display colour for an emission of strength 1.0.

No volumes and no stacks of refracting layers: single surfaces with shading
tricks (emission/transparent/Fresnel cores, procedural grana, normal-driven
gradients).  Wall materials are view-specific (bright backlit yellow-green
core in the leaf view; clear greenish glass with bright edge lines and a
dark middle line in the cell view) but use the same geometry from the map.
"""

from __future__ import annotations

import math

import bpy
import numpy as np

# ----------------------------------------------------------------------------
# Palette (display sRGB, 0-255)
# ----------------------------------------------------------------------------
BG_UL_SRGB = (196, 210, 96)       # luma 78.0 %
BG_LR_SRGB = (112, 122, 48)       # luma 44.9 %
BG_CELL_EDGE_SRGB = (210, 218, 138)
BG_CELL_BODY_SRGB = (146, 160, 78)

# Chloroplast: backlit lens, rim brighter yellow-green, middle deeper green.
CHL_RIM_SRGB = (74, 108, 42)      # ~37.6 % luma
CHL_BODY_SRGB = (56, 94, 34)      # ~32.0 %
CHL_DEEP_SRGB = (40, 76, 28)      # ~25.4 %
CHL_CORE_SRGB = (34, 64, 26)      # ~21.5 %
CHL_GRANA_SRGB = (24, 48, 20)     # soft darker grana, ~15 % contrast

# Leaf walls: bright yellow-green soft core, thin darker edges.
WALL_LEAF_CORE_SRGB = (206, 212, 104)
WALL_LEAF_MID_SRGB = (188, 198, 96)
WALL_LEAF_BASE_SRGB = (150, 166, 82)
WALL_LEAF_EDGE_SRGB = (36, 54, 20)
WALL_LEAF_SEAM_SRGB = (216, 220, 118)

# Cell walls: clear slightly green glass, bright edge line, dark middle line.
WALL_CELL_TRANSPARENT_SRGB = (212, 226, 188)
WALL_CELL_EMIT_SRGB = (192, 212, 162)
WALL_CELL_EDGE_SRGB = (230, 240, 200)
WALL_CELL_SEAM_SRGB = (52, 74, 36)

PILLOW_TRANSPARENT_LINEAR = (0.74, 0.75, 0.99)
PILLOW_GLOSS_SRGB = (232, 242, 210)

# Nucleus: pale grey-green, soft translucent, never brightest thing in frame.
NUC_DARK_SRGB = (98, 116, 98)
NUC_MID_SRGB = (130, 146, 122)
NUC_LIGHT_SRGB = (158, 174, 146)
NUC_RIM_SRGB = (176, 190, 164)
NUCLEOLUS_SRGB = (104, 122, 104)

# Strands: soft semi-transparent pale tone, no hard rim.
STRAND_TRANSPARENT_SRGB = (230, 235, 216)
STRAND_TONE_SRGB = (192, 204, 164)

SPECK_SRGB = (205, 198, 158)
DEW_CRESCENT_SRGB = (240, 246, 220)
DEW_DARK_EDGE_SRGB = (44, 62, 38)


def s2l(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def srgb(r, g, b):
    return (s2l(r), s2l(g), s2l(b))


def rgba(rgb, a=1.0):
    return (rgb[0], rgb[1], rgb[2], a)


# ----------------------------------------------------------------------------
# Node helpers
# ----------------------------------------------------------------------------
def _join_val(nt, loc=(-2100, 820), name="MICRO_JOIN", default=1.0):
    n = _node(nt, "ShaderNodeValue", loc)
    n.name = name
    n.label = name
    n.outputs[0].default_value = default
    return n.outputs[0]


def _wrap_join_transparent(nt, shader_sock, out, loc=(760, 120),
                            node_name="MICRO_WALL"):
    jv = _join_val(nt, name=node_name)
    inv = _math(nt, "SUBTRACT", 1.0, jv, loc=(loc[0] - 360, loc[1] + 180),
                clamp=True)
    tr0 = _node(nt, "ShaderNodeBsdfTransparent", (loc[0] - 160, loc[1] - 120))
    _set_input(nt, tr0, ("Color",), (1.0, 1.0, 1.0))
    jm = _mix_shader(nt, inv, shader_sock, _out(tr0, ("BSDF",)),
                     loc=(loc[0] + 60, loc[1]))
    nt.links.new(_out(jm, ("Shader",)), out.inputs["Surface"])


def _new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    return mat, nt, out


def _node(nt, kind, loc=(0, 0), **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def _set_input(nt, node, names, value):
    if isinstance(names, str):
        names = (names,)
    sock = None
    for nm in names:
        sock = node.inputs.get(nm)
        if sock is not None:
            break
    if sock is None:
        raise KeyError(f"{node.bl_idname}: none of inputs {names} found; have "
                       f"{[s.name for s in node.inputs]}")
    if isinstance(value, (int, float)):
        sock.default_value = float(value)
    elif isinstance(value, (tuple, list)):
        if len(value) == 3 and len(sock.default_value) == 4:
            sock.default_value = (value[0], value[1], value[2], 1.0)
        else:
            sock.default_value = value
    else:
        nt.links.new(value, sock)
    return sock


def _out(node, names):
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        sock = node.outputs.get(nm)
        if sock is not None:
            return sock
    if len(node.outputs) == 1:
        return node.outputs[0]
    raise KeyError(f"{node.bl_idname}: none of outputs {names} found; have "
                   f"{[s.name for s in node.outputs]}")


def _math(nt, op, a=None, b=None, c=None, loc=(0, 0), clamp=False):
    n = _node(nt, "ShaderNodeMath", loc, operation=op, use_clamp=clamp)
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = float(v)
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def _map_range(nt, value, fmin, fmax, tmin, tmax, loc=(0, 0), clamp=True):
    n = _node(nt, "ShaderNodeMapRange", loc)
    n.clamp = clamp
    n.interpolation_type = "LINEAR"
    if isinstance(value, (int, float)):
        n.inputs[0].default_value = float(value)
    else:
        nt.links.new(value, n.inputs[0])
    for i, v in enumerate((fmin, fmax, tmin, tmax), start=1):
        n.inputs[i].default_value = float(v)
    return _out(n, ("Result", "Vector"))


def _ramp(nt, fac_socket, stops, loc=(0, 0), interp="LINEAR"):
    n = _node(nt, "ShaderNodeValToRGB", loc)
    cr = n.color_ramp
    cr.interpolation = interp
    while len(cr.elements) > 1:
        cr.elements.remove(cr.elements[-1])
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = rgba(stops[0][1])
    for pos, col in stops[1:]:
        el = cr.elements.new(pos)
        el.color = rgba(col)
    if fac_socket is not None:
        nt.links.new(fac_socket, n.inputs[0])
    return n


def _mixrgb(nt, blend, fac, c1, c2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMixRGB", loc, blend_type=blend)
    for idx, val in ((0, fac), (1, c1), (2, c2)):
        if isinstance(val, (int, float)):
            n.inputs[idx].default_value = float(val)
        elif isinstance(val, (tuple, list)):
            n.inputs[idx].default_value = rgba(val) if len(val) == 3 else val
        else:
            nt.links.new(val, n.inputs[idx])
    return n


def _mix_shader(nt, fac, sh1, sh2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMixShader", loc)
    for idx, val in ((0, fac), (1, sh1), (2, sh2)):
        if isinstance(val, (int, float)):
            n.inputs[idx].default_value = float(val)
        else:
            nt.links.new(val, n.inputs[idx])
    return n


def _add_shader(nt, sh1, sh2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeAddShader", loc)
    nt.links.new(sh1, n.inputs[0])
    nt.links.new(sh2, n.inputs[1])
    return n


def _emission(nt, color, strength, loc=(0, 0)):
    n = _node(nt, "ShaderNodeEmission", loc)
    _set_input(nt, n, ("Color",), color)
    _set_input(nt, n, ("Strength",), strength)
    return n


def _fresnel(nt, ior, loc=(0, 0)):
    n = _node(nt, "ShaderNodeFresnel", loc)
    _set_input(nt, n, ("IOR",), ior)
    return n.outputs[0]


def _attr(nt, name, loc=(0, 0)):
    n = _node(nt, "ShaderNodeAttribute", loc)
    n.attribute_type = "GEOMETRY"
    n.attribute_name = name
    return n


def _sep(nt, vector, loc=(0, 0)):
    n = _node(nt, "ShaderNodeSeparateXYZ", loc)
    nt.links.new(vector, n.inputs[0])
    return n.outputs[0], n.outputs[1], n.outputs[2]


# ----------------------------------------------------------------------------
# Materials
# ----------------------------------------------------------------------------
def make_bg_gradient():
    """Screen-space warm yellow-lime gradient plus faint out-of-focus cells."""
    mat, nt, out = _new_material("micro_bg_gradient")
    tc = _node(nt, "ShaderNodeTexCoord", (-1400, 100))
    x, y, _z = _sep(nt, _out(tc, ("Window",)), (-1220, 140))
    inv_y = _math(nt, "SUBTRACT", 1.0, y, loc=(-1040, 40))
    s = _math(nt, "ADD", x, inv_y, loc=(-880, 100))
    f = _math(nt, "MULTIPLY", s, 0.5, loc=(-720, 100))
    base = _ramp(nt, f, [(0.0, srgb(*BG_UL_SRGB)),
                         (1.0, srgb(*BG_LR_SRGB))], loc=(-540, 140))

    # faint ghost cells of a leaf behind (out-of-focus in cell views)
    obj = _out(tc, ("Object",))
    vor = _node(nt, "ShaderNodeTexVoronoi", (-1220, -260),
                voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE",
                distance="EUCLIDEAN")
    nt.links.new(obj, vor.inputs["Vector"])
    _set_input(nt, vor, ("Scale",), 1.0 / 28.0)   # ~28 um ghost cells
    try:
        _set_input(nt, vor, ("Randomness",), 0.85)
    except KeyError:
        pass
    vdist = _out(vor, ("Distance",))
    edge_fac = _map_range(nt, vdist, 0.0, 0.055, 1.0, 0.0, loc=(-960, -180))
    edge_fac = _math(nt, "MULTIPLY", edge_fac, 0.085, loc=(-780, -180), clamp=True)
    interior_fac = _map_range(nt, vdist, 0.04, 0.24, 0.0, 1.0, loc=(-960, -380))
    interior_fac = _math(nt, "MULTIPLY", interior_fac, 0.060, loc=(-780, -380), clamp=True)
    m1 = _mixrgb(nt, "MIX", interior_fac, _out(base, ("Color",)),
                 srgb(*BG_CELL_BODY_SRGB), loc=(-300, 120))
    m2 = _mixrgb(nt, "MIX", edge_fac, _out(m1, ("Color",)),
                 srgb(*BG_CELL_EDGE_SRGB), loc=(-80, 120))
    em = _emission(nt, _out(m2, ("Color",)), 1.0, loc=(320, 120))
    nt.links.new(_out(em, ("Emission",)), out.inputs["Surface"])
    return mat


def make_pillow():
    """Clear, very slightly green domed pillow membrane of each leaf cell."""
    mat, nt, out = _new_material("micro_pillow")
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-200, 120))
    _set_input(nt, tr, ("Color",), PILLOW_TRANSPARENT_LINEAR)
    gloss = _node(nt, "ShaderNodeBsdfAnisotropic", (-200, -80))
    _set_input(nt, gloss, ("Color",), srgb(*PILLOW_GLOSS_SRGB))
    _set_input(nt, gloss, ("Roughness",), 0.20)
    fr = _fresnel(nt, 1.45, loc=(-560, -240))
    fac = _math(nt, "MULTIPLY", fr, 0.20, loc=(-360, -240), clamp=True)
    mix = _mix_shader(nt, fac, _out(tr, ("BSDF",)), _out(gloss, ("BSDF",)),
                      loc=(80, 40))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_wall_body(view):
    """Wall body.  leaf: bright yellow-green soft core (vertex wall_t).
    cell: clear slightly green cellulose glass, no noisy glints."""
    mat, nt, out = _new_material("micro_wall_body_" + view)
    if view == "leaf":
        attr = _attr(nt, "wall_t", loc=(-900, 120))
        wt, _wy, _wz = _sep(nt, _out(attr, ("Color",)), (-720, 120))
        ramp = _ramp(nt, wt, [
            (0.0, srgb(*WALL_LEAF_CORE_SRGB)),
            (0.55, srgb(*WALL_LEAF_MID_SRGB)),
            (1.0, srgb(*WALL_LEAF_BASE_SRGB)),
        ], loc=(-520, 120))
        tr = _node(nt, "ShaderNodeBsdfTransparent", (-520, -180))
        _set_input(nt, tr, ("Color",), srgb(214, 224, 170))
        em = _emission(nt, _out(ramp, ("Color",)), 0.85, loc=(-200, 140))
        mix = _mix_shader(nt, 0.92, _out(tr, ("BSDF",)),
                          _out(em, ("Emission",)), loc=(220, 80))
        nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
        return mat

    # cell view: clear greenish glass with a soft Fresnel edge, no glossy
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-360, 140))
    _set_input(nt, tr, ("Color",), srgb(*WALL_CELL_TRANSPARENT_SRGB))
    em = _emission(nt, srgb(*WALL_CELL_EMIT_SRGB), 0.34, loc=(-360, -120))
    fr = _fresnel(nt, 1.45, loc=(-700, -20))
    fac = _math(nt, "MULTIPLY", fr, 0.40, loc=(-500, 20))
    fac2 = _math(nt, "ADD", fac, 0.16, loc=(-320, 20), clamp=True)
    mix = _mix_shader(nt, fac2, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(120, 20))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_wall_edge(view):
    mat, nt, out = _new_material("micro_wall_edge_" + view)
    if view == "leaf":
        em = _emission(nt, srgb(*WALL_LEAF_EDGE_SRGB), 0.55, loc=(0, 0))
    else:
        em = _emission(nt, srgb(*WALL_CELL_EDGE_SRGB), 0.62, loc=(0, 0))
    nt.links.new(_out(em, ("Emission",)), out.inputs["Surface"])
    return mat


def make_wall_seam(view):
    mat, nt, out = _new_material("micro_wall_seam_" + view)
    if view == "leaf":
        em = _emission(nt, srgb(*WALL_LEAF_SEAM_SRGB), 0.90, loc=(0, 0))
    else:
        em = _emission(nt, srgb(*WALL_CELL_SEAM_SRGB), 0.58, loc=(0, 0))
    nt.links.new(_out(em, ("Emission",)), out.inputs["Surface"])
    return mat


def make_chloroplast_leaf():
    """Leaf-view backlit lens (kept from pass 2): bright rim, deeper middle, local grana,
    per-plastid tint attribute (about 12 % variation), soft no-dot spec."""
    mat, nt, out = _new_material("micro_chloroplast")

    # 1. base gradient: nz=0 rim (bright yellow-green), nz=1 middle (deep)
    geo = _node(nt, "ShaderNodeNewGeometry", (-1500, 300))
    nx, ny, nz = _sep(nt, _out(geo, ("Normal",)), (-1320, 300))
    base_ramp = _ramp(nt, nz, [
        (0.0, srgb(*CHL_RIM_SRGB)),
        (0.30, srgb(*CHL_BODY_SRGB)),
        (0.72, srgb(*CHL_DEEP_SRGB)),
        (1.0, srgb(*CHL_CORE_SRGB)),
    ], loc=(-1080, 320))

    # 2. grana: many small soft discs (0.3-0.5 um), slightly regular stacks,
    #    computed in each plastid's local coordinates (loco attribute)
    attr_l = _attr(nt, "loco", loc=(-1900, -260))
    lr, lg, lb = _sep(nt, _out(attr_l, ("Color",)), (-1720, -200))
    la = _out(attr_l, ("Alpha",))
    ux = _math(nt, "SUBTRACT", lr, 0.5, loc=(-1540, -140))
    uy = _math(nt, "SUBTRACT", lg, 0.5, loc=(-1540, -240))
    ux = _math(nt, "MULTIPLY", ux, 6.0, loc=(-1380, -140))       # -3..3 um
    uy = _math(nt, "MULTIPLY", uy, 6.0, loc=(-1380, -240))
    su = _math(nt, "SUBTRACT", la, 0.5, loc=(-1540, -340))
    su = _math(nt, "MULTIPLY", su, 17.3, loc=(-1380, -340))
    sv = _math(nt, "SUBTRACT", la, 0.5, loc=(-1540, -440))
    sv = _math(nt, "MULTIPLY", sv, 9.7, loc=(-1380, -440))
    ux = _math(nt, "ADD", ux, su, loc=(-1220, -180))
    uy = _math(nt, "ADD", uy, sv, loc=(-1220, -280))
    comb = _node(nt, "ShaderNodeCombineXYZ", (-1060, -220))
    nt.links.new(ux, comb.inputs[0])
    nt.links.new(uy, comb.inputs[1])
    comb.inputs[2].default_value = 0.0
    vor = _node(nt, "ShaderNodeTexVoronoi", (-880, -220),
                voronoi_dimensions="2D", feature="F1", distance="EUCLIDEAN")
    nt.links.new(_out(comb, ("Vector",)), vor.inputs["Vector"])
    _set_input(nt, vor, ("Scale",), 1.0 / 0.74)   # ~0.74 um cell / grana stack
    try:
        _set_input(nt, vor, ("Randomness",), 0.82)
    except KeyError:
        pass
    vdist = _out(vor, ("Distance",))
    gmask = _map_range(nt, vdist, 0.06, 0.33, 1.0, 0.0, loc=(-660, -220))
    gfac = _math(nt, "MULTIPLY", gmask, 0.33, loc=(-480, -220), clamp=True)
    with_grana = _mixrgb(nt, "MIX", gfac, _out(base_ramp, ("Color",)),
                         srgb(*CHL_GRANA_SRGB), loc=(-260, 240))

    # 3. per-plastid tint (~12 % variation)
    attr_t = _attr(nt, "tint", loc=(-480, 40))
    tinted = _mixrgb(nt, "MULTIPLY", 1.0, _out(with_grana, ("Color",)),
                     _out(attr_t, ("Color",)), loc=(-20, 240))

    # 4. shader: emission lift + translucent backlight + soft principled
    em = _emission(nt, _out(tinted, ("Color",)), 0.30, loc=(240, 420))
    trans = _node(nt, "ShaderNodeBsdfTranslucent", (240, -260))
    _set_input(nt, trans, ("Color",), _out(tinted, ("Color",)))
    pr = _node(nt, "ShaderNodeBsdfPrincipled", (240, 0))
    _set_input(nt, pr, ("Base Color",), _out(tinted, ("Color",)))
    _set_input(nt, pr, ("Roughness",), 0.42)
    _set_input(nt, pr, ("IOR",), 1.42)
    _set_input(nt, pr, ("Metallic",), 0.0)
    _set_input(nt, pr, ("Specular IOR Level", "Specular"), 0.16)
    _set_input(nt, pr, ("Coat Weight", "Clearcoat"), 0.0)
    _set_input(nt, pr, ("Emission Color", "Emission"), _out(tinted, ("Color",)))
    _set_input(nt, pr, ("Emission Strength",), 0.30)
    mix_pr = _mix_shader(nt, 0.38, _out(pr, ("BSDF",)),
                         _out(trans, ("BSDF",)), loc=(520, 60))
    add_em = _add_shader(nt, _out(mix_pr, ("Shader",)),
                         _out(em, ("Emission",)), loc=(700, 140))
    out.location = (900, 0)
    nt.links.new(_out(add_em, ("Shader",)), out.inputs["Surface"])
    return mat


def make_nucleus():
    """Soft translucent body, slightly flattened/lumpy, pale grey-green,
    fine chromatin mottling, soft thin membrane edge, faint nucleolus patch.
    No specular dot; stays below the background glow in brightness."""
    mat, nt, out = _new_material("micro_nucleus")
    geo = _node(nt, "ShaderNodeNewGeometry", (-1600, 300))
    nx, ny, nz = _sep(nt, _out(geo, ("Normal",)), (-1420, 300))
    # dot(N, L), light from upper-left/front: L = normalize(-0.45, 0.55, 0.70)
    d1 = _math(nt, "MULTIPLY", nx, -0.45, loc=(-1240, 360))
    d2 = _math(nt, "MULTIPLY", ny, 0.55, loc=(-1240, 260))
    d3 = _math(nt, "MULTIPLY", nz, 0.70, loc=(-1240, 160))
    dotl = _math(nt, "ADD", _math(nt, "ADD", d1, d2, loc=(-1080, 320)), d3,
                 loc=(-920, 260))
    f = _map_range(nt, dotl, -0.8, 1.0, 0.0, 1.0, loc=(-760, 260))
    base_ramp = _ramp(nt, f, [
        (0.0, srgb(*NUC_DARK_SRGB)),
        (0.50, srgb(*NUC_MID_SRGB)),
        (1.0, srgb(*NUC_LIGHT_SRGB)),
    ], loc=(-560, 280))

    # chromatin: faint fine mottling
    tc = _node(nt, "ShaderNodeTexCoord", (-1600, -240))
    objco = _out(tc, ("Object",))
    noise = _node(nt, "ShaderNodeTexNoise", (-1400, -240),
                  noise_dimensions="3D")
    nt.links.new(objco, noise.inputs["Vector"])
    _set_input(nt, noise, ("Scale",), 2.2)
    _set_input(nt, noise, ("Detail",), 3.0)
    _set_input(nt, noise, ("Roughness",), 0.55)
    _set_input(nt, noise, ("Distortion",), 0.15)
    nfac = _out(noise, ("Factor", "Fac"))
    gf = _map_range(nt, nfac, 0.25, 0.80, 0.0, 0.55, loc=(-1160, -240))
    grainy = _mixrgb(nt, "MULTIPLY", gf, _out(base_ramp, ("Color",)),
                     (0.86, 0.89, 0.86), loc=(-300, 260))

    # nucleolus: small faint denser patch, off-centre
    ox, oy, _oz = _sep(nt, objco, (-1400, -600))
    dx = _math(nt, "SUBTRACT", ox, 0.95, loc=(-1220, -560))
    dy = _math(nt, "SUBTRACT", oy, -0.68, loc=(-1220, -660))
    d2xy = _math(nt, "ADD", _math(nt, "MULTIPLY", dx, dx, loc=(-1060, -560)),
                 _math(nt, "MULTIPLY", dy, dy, loc=(-1060, -660)),
                 loc=(-900, -600))
    dxy = _math(nt, "POWER", d2xy, 0.5, loc=(-740, -600))
    nuc_mask = _map_range(nt, dxy, 0.85, 1.75, 1.0, 0.0, loc=(-560, -600))
    nuc_fac = _math(nt, "MULTIPLY", nuc_mask, 0.32, loc=(-380, -600), clamp=True)
    with_nucleolus = _mixrgb(nt, "MIX", nuc_fac, _out(grainy, ("Color",)),
                             srgb(*NUCLEOLUS_SRGB), loc=(40, 200))

    # soft thin membrane edge: mild Fresnel, pale grey-green, not white
    fr = _fresnel(nt, 1.34, loc=(-560, -40))
    fr2 = _math(nt, "POWER", fr, 2.2, loc=(-400, -40))
    rim_fac = _math(nt, "MULTIPLY", fr2, 0.22, loc=(-240, -40), clamp=True)
    rimmed = _mixrgb(nt, "ADD", rim_fac, _out(with_nucleolus, ("Color",)),
                     srgb(*NUC_RIM_SRGB), loc=(240, 160))

    # shader: no specular, mostly emission + translucent softness
    pr = _node(nt, "ShaderNodeBsdfPrincipled", (500, 0))
    _set_input(nt, pr, ("Base Color",), _out(rimmed, ("Color",)))
    _set_input(nt, pr, ("Roughness",), 0.9)
    _set_input(nt, pr, ("IOR",), 1.36)
    _set_input(nt, pr, ("Metallic",), 0.0)
    _set_input(nt, pr, ("Specular IOR Level", "Specular"), 0.0)
    _set_input(nt, pr, ("Coat Weight", "Clearcoat"), 0.0)
    _set_input(nt, pr, ("Emission Color", "Emission"), _out(rimmed, ("Color",)))
    _set_input(nt, pr, ("Emission Strength",), 0.78)
    tl = _node(nt, "ShaderNodeBsdfTranslucent", (500, -260))
    _set_input(nt, tl, ("Color",), _out(rimmed, ("Color",)))
    mix1 = _mix_shader(nt, 0.22, _out(pr, ("BSDF",)), _out(tl, ("BSDF",)),
                       loc=(680, 60))
    nt.links.new(_out(mix1, ("Shader",)), out.inputs["Surface"])
    return mat


def make_strand():
    """Soft semi-transparent thread in one pale tone, no hard Fresnel rims."""
    mat, nt, out = _new_material("micro_strand")
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-240, 120))
    _set_input(nt, tr, ("Color",), srgb(*STRAND_TRANSPARENT_SRGB))
    em = _emission(nt, srgb(*STRAND_TONE_SRGB), 0.85, loc=(-240, -120))
    mix = _mix_shader(nt, 0.40, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(80, 0))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_speck():
    mat, nt, out = _new_material("micro_speck")
    em = _emission(nt, srgb(*SPECK_SRGB), 0.55, loc=(-160, 0))
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-160, 140))
    _set_input(nt, tr, ("Color",), (0.92, 0.93, 0.88))
    mix = _mix_shader(nt, 0.65, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(80, 0))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_dew():
    """Clear water drop IOR 1.333: glass, thin bright crescent on the side
    away from the light, fine dark edge on the light side, small sun glint."""
    mat, nt, out = _new_material("micro_dew")
    glass = _node(nt, "ShaderNodeBsdfGlass", (-420, 180))
    _set_input(nt, glass, ("Color",), (0.985, 1.0, 0.992))
    _set_input(nt, glass, ("Roughness",), 0.0)
    _set_input(nt, glass, ("IOR",), 1.333)

    geo = _node(nt, "ShaderNodeNewGeometry", (-1500, -160))
    nx, ny, nz = _sep(nt, _out(geo, ("Normal",)), (-1320, -160))
    # away from the upper-left light: lower-right in the picture
    away = _math(nt, "ADD", _math(nt, "MULTIPLY", nx, 0.55, loc=(-1140, -120)),
                 _math(nt, "MULTIPLY", ny, -0.835, loc=(-1140, -220)),
                 loc=(-980, -160))
    away_mask = _map_range(nt, away, 0.12, 0.82, 0.0, 1.0, loc=(-820, -120))
    light_mask = _map_range(nt, away, -0.75, -0.08, 1.0, 0.0, loc=(-820, -360))
    fr = _fresnel(nt, 1.333, loc=(-1120, -520))
    fr2 = _math(nt, "POWER", fr, 2.4, loc=(-960, -520))
    cres_fac = _math(nt, "MULTIPLY",
                     _math(nt, "MULTIPLY", fr2, away_mask, loc=(-640, -140)),
                     0.70, loc=(-480, -140), clamp=True)
    dark_fac = _math(nt, "MULTIPLY",
                     _math(nt, "MULTIPLY", _math(nt, "POWER", fr, 3.2, loc=(-800, -460)),
                           light_mask, loc=(-620, -400)),
                     0.55, loc=(-460, -400), clamp=True)
    cres_em = _emission(nt, srgb(*DEW_CRESCENT_SRGB), 1.05, loc=(-220, 60))
    dark_em = _emission(nt, srgb(*DEW_DARK_EDGE_SRGB), 0.35, loc=(-220, -300))
    mix1 = _mix_shader(nt, cres_fac, _out(glass, ("BSDF",)),
                       _out(cres_em, ("Emission",)), loc=(120, 100))
    mix2 = _mix_shader(nt, dark_fac, _out(mix1, ("Shader",)),
                       _out(dark_em, ("Emission",)), loc=(360, 60))
    nt.links.new(_out(mix2, ("Shader",)), out.inputs["Surface"])
    return mat


# ============================================================================
# Cell-view pass-3 materials (leaf-view materials above stay unchanged)
# ============================================================================
# Fresh leaf-green / sat+12% palette for cell walls + background falloff
WALLC_TRANSPARENT_SRGB = (206, 228, 185)
WALLC_EMIT_SRGB = (180, 210, 155)
WALLC_EDGE_SRGB = (218, 242, 197)
WALLC_MID_SRGB = (190, 222, 160)
WALLC_SEAM_SRGB = (52, 75, 33)

BG_GLOW_SRGB = (235, 240, 150)        # soft bright glow, up-left of middle
BG_GHOST_LIGHT_SRGB = (240, 248, 170)
BG_GHOST_DARK_SRGB = (55, 85, 40)

# Cell chloroplast emission colours solved against the average backdrop:
# final single-layer display ~ rim (110,164,43), centre (46,101,32),
# grana ~ (44,83,28); two overlapping lenses darken through the 20 %
# green-tinted transparent layer.  Never below (28,62,20) single-layer.
CHLC_RIM_SRGB = (131, 194, 47)
CHLC_BODY_SRGB = (82, 165, 40)
CHLC_MID_SRGB = (38, 128, 30)
CHLC_CENTER_SRGB = (5, 94, 24)
CHLC_GRANA_SRGB = (0, 55, 15)
CHLC_TINT_LINEAR = (0.35, 0.75, 0.45)

# Nucleus: flat-lit, 15 % darker & greyer than the glow, 55 % opaque.
NUC_BODY_EMISSION_SRGB = (150, 152, 130)
NUC_CHROMA_DARK = (0.86, 0.88, 0.86)
NUC_CHROMA_LIGHT = (1.10, 1.10, 1.10)
NUC_NUCLEOLUS_MULT = 0.80
NUC_NUCLEOLUS_XY = (1.00, -0.72)
NUC_MEMBRANE_DARK_SRGB = (104, 120, 112)
NUC_MEMBRANE_LIGHT_SRGB = (206, 212, 190)
NUC_TRANSPARENT_SRGB = (240, 241, 234)

STRAND_JELLY_TRANSPARENT = (0.97, 0.99, 0.95)
STRAND_JELLY_TONE_SRGB = (246, 250, 208)
SPECK_RING_SRGB = (235, 242, 200)

BG_OUTSIDE_DARK_SRGB = (66, 84, 42)
BG_OUTSIDE_LIGHT_SRGB = (96, 110, 56)


# ============================================================================
# Pass-4 unified micro look (one palette for leaf + cell)
# ============================================================================
BG4_GLOW_SRGB = (235, 240, 150)
BG4_STOPS = [
    (0.00, (235, 240, 150)),
    (0.12, (208, 228, 130)),
    (0.28, (165, 200, 105)),
    (0.50, (112, 158, 78)),
    (0.75, (68, 118, 54)),
    (1.00, (46, 82, 34)),
]
BG4_GHOST_LIGHT_SRGB = (230, 244, 170)
BG4_GHOST_DARK_SRGB = (42, 70, 32)

# Unified chloroplast palette (rim light, centre deeper; grana 18 % darker)
CHL4_RIM_SRGB = (131, 194, 47)
CHL4_BODY_SRGB = (82, 165, 40)
CHL4_MID_SRGB = (38, 128, 30)
CHL4_CENTER_SRGB = (5, 94, 24)
CHL4_GRANA_SRGB = (0, 50, 14)
CHL4_TINT_LINEAR = (0.35, 0.75, 0.45)

# Unified pale green-gold walls; seam is a soft darker green line ~25 %
WALL4_TRANSPARENT_SRGB = (214, 230, 190)
WALL4_BODY_SRGB = (190, 220, 150)
WALL4_MID_SRGB = (215, 235, 172)
WALL4_EDGE_SRGB = (228, 240, 198)
WALL4_SEAM_SRGB = (168, 192, 130)

# Near-clear leaf pillow so leaf windows match the cell ground
PILLOW4_TRANSPARENT = (0.995, 0.997, 0.992)

# Nucleus: pale cool green luminous body (final solve against glow)
NUC4_RIM_EMIT_SRGB = (118, 148, 132)
NUC4_MID_EMIT_SRGB = (160, 185, 158)
NUC4_CENTER_EMIT_SRGB = (218, 229, 194)
NUC4_HILITE_EMIT_SRGB = (228, 236, 208)
NUC4_EDGE_SRGB = (100, 135, 95)
NUC4_TRANSPARENT_SRGB = (250, 252, 242)
NUC4_NUCLEOLUS_MULT = 0.38

STRAND4_TRANSPARENT = (0.99, 1.00, 0.98)
STRAND4_TONE_SRGB = (215, 228, 155)
SPECK4_RING_SRGB = (226, 236, 180)
BG_OUTSIDE_DARK_SRGB = (62, 86, 42)
BG_OUTSIDE_LIGHT_SRGB = (94, 114, 58)


def _inside_grid_poly(poly, pts):
    """Vectorised inside test for convex CCW polygon and (N,2) points."""
    p = np.asarray(poly, dtype=float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) -
                        np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    inside = np.ones(len(pts), dtype=bool)
    for i in range(len(p)):
        a = p[i]
        b = p[(i + 1) % len(p)]
        inside &= ((b[0] - a[0]) * (pts[:, 1] - a[1]) -
                   (b[1] - a[1]) * (pts[:, 0] - a[0]) >= 0.0)
    return inside


def _build_ext_net(cmap=None):
    """Extended sheet net image drawn from ONE continuous Voronoi cell sheet
    (micro_cells.build_sheet_net): old interior centres preserved, rows
    continued outside, calm midrib rows, no old outline mask/fans."""
    try:
        import micro_cells as _mc
        cells = _mc.build_sheet_net(cmap) if cmap is not None else []
    except Exception:
        cells = []
    if not cells:
        return np.ones((4, 4, 4), dtype=np.float32)
    outw = cmap["leaf_outline"]
    x_lo, x_hi = float(outw[:, 0].min()), float(outw[:, 0].max())
    y_lo, y_hi = float(outw[:, 1].min()), float(outw[:, 1].max())
    hx, hy = 0.5 * (x_hi - x_lo), 0.5 * (y_hi - y_lo)
    cx, cy = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    x_min, x_max = cx - 2.0 * hx, cx + 2.0 * hx
    y_min, y_max = cy - 2.0 * hy, cy + 2.0 * hy
    W, H = 3072, 1536
    dark = np.zeros((H, W), dtype=np.float32)
    pts_x = []
    pts_y = []
    for c in cells:
        p = c["outline"]
        n = len(p)
        for k in range(n):
            a = p[k]
            b = p[(k + 1) % n]
            L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            m = max(2, int(L / 1.6) + 1)
            ts = np.linspace(0.0, 1.0, m, endpoint=False)
            pts_x.append(a[0] + (b[0] - a[0]) * ts)
            pts_y.append(a[1] + (b[1] - a[1]) * ts)
    if not pts_x:
        return np.ones((H, W, 4), dtype=np.float32)
    xs = np.concatenate(pts_x)
    ys = np.concatenate(pts_y)
    px = np.clip(((xs - x_min) / (x_max - x_min) * W).astype(np.int32), 0, W - 1)
    py = np.clip(((ys - y_min) / (y_max - y_min) * H).astype(np.int32), 0, H - 1)
    for ox, oy, wt in ((0, 0, 0.85), (1, 0, 0.35), (0, 1, 0.35), (1, 1, 0.35)):
        jx = np.clip(px + ox, 0, W - 1)
        jy = np.clip(py + oy, 0, H - 1)
        np.maximum.at(dark, (jy, jx), wt)
    net = np.clip(1.0 - dark * 1.35, 0.0, 1.0)
    pix = np.ones((H, W, 4), dtype=np.float32)
    pix[:, :, 0] = net
    pix[:, :, 1] = net
    pix[:, :, 2] = net
    return pix


def _make_net_image(cmap=None):
    pix = _build_ext_net(cmap)
    h, w = pix.shape[0], pix.shape[1]
    img = bpy.data.images.new("micro_hero_cell_net", width=w, height=h,
                              alpha=True, float_buffer=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    img.pixels.foreach_set(
        np.ascontiguousarray(pix, dtype=np.float32).reshape(-1))
    try:
        img.update()
    except Exception:
        pass
    return img


def light_dir_uv():
    """In-plane light direction in UV from moss light: low sun (path.SUN_DIR)
    plus overhead cool sky fill at world (0, 0.55, 2.0) in moss_render.py."""
    try:
        import path as _cp
        S = np.asarray(_cp.SUN_DIR, dtype=float)
        inv = 1.0 / math.sqrt(2.0)
        sun = np.array([S[0], inv * (S[1] + S[2])])
        sky = np.array([0.0, inv * (0.55 + 2.0)])
        sun = sun / max(np.linalg.norm(sun), 1e-9)
        sky = sky / max(np.linalg.norm(sky), 1e-9)
        v = 11.0 * sun + 62.0 * sky
        v = v / max(np.linalg.norm(v), 1e-9)
        return float(v[0]), float(v[1])
    except Exception:
        return -0.176, 0.984


def make_leaf_sheet(cmap=None):
    """Outer leaf sheet: staged look.  MICRO_SPOT/GREEN/WALL/CHLORO values
    (0..1) come from renderer.  At all zero: new moss hero leaf (uniform
    olive yellow-green, faint net, broad soft lighter rib same width mm,
    slightly brownish lower edge).  Spot glow appears, then walls, then
    fresh green, then chloroplasts; all one by frame 894."""
    mat, nt, out = _new_material("micro_leaf_sheet")
    spot_v = _join_val(nt, name="MICRO_SPOT")
    green_v = _join_val(nt, name="MICRO_GREEN")
    wall_v = _join_val(nt, name="MICRO_WALL")
    tc = _node(nt, "ShaderNodeTexCoord", (-2350, 300))
    uv = _out(tc, ("UV",))
    uu, vv, _uvb = _sep(nt, uv, (-2150, 380))
    gfac = _math(nt, "ADD", _math(nt, "MULTIPLY", uu, 0.45, loc=(-1950, 460)),
                 0.35, loc=(-1790, 460), clamp=True)
    base_ramp = _ramp(nt, gfac, [
        (0.10, srgb(136, 149, 66)),
        (0.48, srgb(141, 151, 68)),
        (0.82, srgb(148, 155, 72)),
        (1.00, srgb(156, 161, 78)),
    ], loc=(-1610, 460))
    # subtle light direction from path.SUN_DIR + moss sky fill
    ldx, ldy = light_dir_uv()
    du = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", uu, 0.5, loc=(-2150, 180)),
               2.0, loc=(-1990, 180))
    dv = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", vv, 0.5, loc=(-2150, 60)),
               2.0, loc=(-1990, 60))
    ld = _math(nt, "ADD", _math(nt, "MULTIPLY", du, ldx, loc=(-1830, 180)),
               _math(nt, "MULTIPLY", dv, ldy, loc=(-1830, 60)),
               loc=(-1670, 120))
    shade = _math(nt, "ADD", 1.0,
                  _math(nt, "MULTIPLY", ld, 0.030, loc=(-1510, 120)),
                  loc=(-1350, 120))
    shade = _math(nt, "ADD", shade, 0.0, loc=(-1190, 120), clamp=True)
    shade_col = _node(nt, "ShaderNodeCombineXYZ", (-1350, -80))
    nt.links.new(shade, shade_col.inputs[0])
    nt.links.new(shade, shade_col.inputs[1])
    nt.links.new(shade, shade_col.inputs[2])
    litcol = _mixrgb(nt, "MULTIPLY", 1.0, _out(base_ramp, ("Color",)),
                     _out(shade_col, ("Vector",)), loc=(-1050, 380))
    # broad soft lighter centre rib: same mask/width in mm as moss; slight
    # brownish lower edge on the vv<0.5 side
    md = _math(nt, "MULTIPLY", _math(nt, "ABSOLUTE",
                                      _math(nt, "SUBTRACT", vv, 0.5, loc=(-2150, -180)),
                                      loc=(-1990, -180)),
               2.0, loc=(-1830, -180))
    mid_mask = _map_range(nt, md, 0.04, 0.19, 1.0, 0.0, loc=(-1670, -180))
    mid_fac = _math(nt, "MULTIPLY", mid_mask, 0.78, loc=(-1490, -180), clamp=True)
    moss_mid = _mixrgb(nt, "MIX", mid_fac, _out(litcol, ("Color",)),
                       srgb(166, 168, 98), loc=(-900, 380))
    # slightly brownish lower edge just below the rib
    low_side = _map_range(nt, vv, 0.505, 0.470, 0.0, 1.0, loc=(-1830, -360))
    edge_hi = _map_range(nt, md, 0.12, 0.20, 0.0, 1.0, loc=(-1670, -420))
    edge_lo = _map_range(nt, md, 0.22, 0.32, 1.0, 0.0, loc=(-1670, -560))
    edge_b = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", low_side, edge_hi,
                                        loc=(-1490, -360)),
                   edge_lo, loc=(-1310, -360))
    brown_fac = _math(nt, "MULTIPLY", edge_b, 0.30, loc=(-1130, -360), clamp=True)
    moss_edge = _mixrgb(nt, "MIX", brown_fac, _out(moss_mid, ("Color",)),
                        srgb(148, 140, 72), loc=(-700, 380))
    # faint cell net from micro_cells (same positions as moss hero leaf)
    tex = _node(nt, "ShaderNodeTexImage", (-1500, -760))
    tex.image = _make_net_image(cmap)
    try:
        tex.interpolation = "Linear"
        tex.extension = "EXTEND"
    except Exception:
        pass
    nu = _math(nt, "ADD", _math(nt, "MULTIPLY", uu, 0.5, loc=(-1420, -860)),
               0.25, loc=(-1260, -860))
    nv = _math(nt, "ADD", _math(nt, "MULTIPLY", vv, 0.5, loc=(-1420, -960)),
               0.25, loc=(-1260, -960))
    nvec = _node(nt, "ShaderNodeCombineXYZ", (-1100, -900))
    nt.links.new(nu, nvec.inputs[0])
    nt.links.new(nv, nvec.inputs[1])
    nvec.inputs[2].default_value = 0.0
    nt.links.new(_out(nvec, ("Vector",)), tex.inputs["Vector"])
    ncol = _out(tex, ("Color",))
    nr, _ng, _nb = _sep(nt, ncol, (-1280, -760))
    net_inv = _math(nt, "SUBTRACT", 1.0, nr, loc=(-1100, -760))
    net_strength = _math(nt, "ADD", 0.30,
                         _math(nt, "MULTIPLY", wall_v, 0.60, loc=(-1100, -900)),
                         loc=(-940, -900), clamp=True)
    net_fac = _math(nt, "MULTIPLY", net_inv, net_strength, loc=(-940, -760), clamp=True)
    moss_net = _mixrgb(nt, "MIX", net_fac, _out(moss_edge, ("Color",)),
                       srgb(122, 130, 60), loc=(-480, 360))

    # ---- Window glow profile / fresh micro ground ----
    x, y, _z = _sep(nt, _out(tc, ("Window",)), (-2100, -1080))
    cx, cy = 0.36, 0.68
    dx = _math(nt, "DIVIDE", _math(nt, "SUBTRACT", x, cx, loc=(-1920, -1080)),
               0.56, loc=(-1760, -1080))
    dy = _math(nt, "DIVIDE", _math(nt, "SUBTRACT", y, cy, loc=(-1920, -1200)),
               0.62, loc=(-1760, -1200))
    d2 = _math(nt, "ADD", _math(nt, "MULTIPLY", dx, dx, loc=(-1600, -1080)),
               _math(nt, "MULTIPLY", dy, dy, loc=(-1600, -1200)), loc=(-1440, -1140))
    dd = _math(nt, "POWER", d2, 0.5, loc=(-1280, -1140))
    f = _map_range(nt, dd, 0.0, 1.45, 0.0, 1.0, loc=(-1120, -1140))
    ground = _ramp(nt, f, [(p, srgb(*c)) for p, c in BG4_STOPS], loc=(-920, -1140))
    # light spot stage: warm glow profile at the upper-left of middle
    spot_prof = _map_range(nt, dd, 0.0, 1.05, 1.0, 0.0, loc=(-1120, -940))
    spot_fac = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", spot_v, spot_prof,
                                          loc=(-940, -940)),
                     0.405, loc=(-760, -940), clamp=True)
    after_spot = _mixrgb(nt, "MIX", spot_fac, _out(moss_net, ("Color",)),
                         srgb(224, 233, 162), loc=(-480, 280))
    # fresh green stage: blend spotted moss look to full glowing ground
    mixed = _mixrgb(nt, "MIX", green_v, _out(after_spot, ("Color",)),
                    _out(ground, ("Color",)), loc=(-120, 120))
    em = _emission(nt, _out(mixed, ("Color",)), 1.0, loc=(220, 160))
    nt.links.new(_out(em, ("Emission",)), out.inputs["Surface"])
    return mat


def _wall_glow_factor(nt, loc=(-1700, 220)):
    tc = _node(nt, "ShaderNodeTexCoord", (loc[0], loc[1]))
    x, y, _z = _sep(nt, _out(tc, ("Window",)), (loc[0] + 180, loc[1] + 60))
    cx, cy = 0.36, 0.68
    dx = _math(nt, "DIVIDE", _math(nt, "SUBTRACT", x, cx, loc=(loc[0] + 360, loc[1] + 120)),
               0.56, loc=(loc[0] + 520, loc[1] + 120))
    dy = _math(nt, "DIVIDE", _math(nt, "SUBTRACT", y, cy, loc=(loc[0] + 360, loc[1] + 0)),
               0.62, loc=(loc[0] + 520, loc[1] + 0))
    d2 = _math(nt, "ADD", _math(nt, "MULTIPLY", dx, dx, loc=(loc[0] + 680, loc[1] + 120)),
               _math(nt, "MULTIPLY", dy, dy, loc=(loc[0] + 680, loc[1] + 0)),
               loc=(loc[0] + 840, loc[1] + 60))
    dd = _math(nt, "POWER", d2, 0.5, loc=(loc[0] + 1000, loc[1] + 60))
    return _map_range(nt, dd, 0.0, 1.45, 0.0, 1.0, loc=(loc[0] + 1160, loc[1] + 60))


def make_bg_cell():
    """Unified ground: keep the soft glow, deepen the falloff; faint ghost
    rings/blobs for parallax (plane z differs leaf/cell)."""
    mat, nt, out = _new_material("micro_bg_unified")
    tc = _node(nt, "ShaderNodeTexCoord", (-1700, 120))
    x, y, _z = _sep(nt, _out(tc, ("Window",)), (-1520, 180))
    cx, cy = 0.36, 0.68
    dx = _math(nt, "SUBTRACT", x, cx, loc=(-1340, 260))
    dy = _math(nt, "SUBTRACT", y, cy, loc=(-1340, 160))
    dx = _math(nt, "DIVIDE", dx, 0.56, loc=(-1180, 260))
    dy = _math(nt, "DIVIDE", dy, 0.62, loc=(-1180, 160))
    d2 = _math(nt, "ADD", _math(nt, "MULTIPLY", dx, dx, loc=(-1020, 260)),
               _math(nt, "MULTIPLY", dy, dy, loc=(-1020, 160)), loc=(-860, 220))
    dd = _math(nt, "POWER", d2, 0.5, loc=(-700, 220))
    f = _map_range(nt, dd, 0.0, 1.45, 0.0, 1.0, loc=(-540, 220))
    ramp = _ramp(nt, f, [(p, srgb(*c)) for p, c in BG4_STOPS], loc=(-320, 220))

    obj = _out(tc, ("Object",))
    vor = _node(nt, "ShaderNodeTexVoronoi", (-1520, -260),
                voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE",
                distance="EUCLIDEAN")
    nt.links.new(obj, vor.inputs["Vector"])
    _set_input(nt, vor, ("Scale",), 1.0 / 70.0)
    try:
        _set_input(nt, vor, ("Randomness",), 0.85)
    except KeyError:
        pass
    vd = _out(vor, ("Distance",))
    ring_raw = _map_range(nt, vd, 0.0, 0.10, 1.0, 0.0, loc=(-1240, -180))
    ring_fac = _math(nt, "MULTIPLY", ring_raw, 0.10, loc=(-1060, -180), clamp=True)
    noise = _node(nt, "ShaderNodeTexNoise", (-1520, -520), noise_dimensions="3D")
    nt.links.new(obj, noise.inputs["Vector"])
    _set_input(nt, noise, ("Scale",), 1.0 / 58.0)
    _set_input(nt, noise, ("Detail",), 2.0)
    _set_input(nt, noise, ("Roughness",), 0.45)
    _set_input(nt, noise, ("Distortion",), 0.2)
    nfac = _out(noise, ("Factor", "Fac"))
    blob_raw = _map_range(nt, nfac, 0.34, 0.68, 0.0, 1.0, loc=(-1240, -520))
    blob_fac = _math(nt, "MULTIPLY", blob_raw, 0.075, loc=(-1060, -520), clamp=True)
    m1 = _mixrgb(nt, "MIX", blob_fac, _out(ramp, ("Color",)),
                 srgb(*BG4_GHOST_DARK_SRGB), loc=(-60, 200))
    m2 = _mixrgb(nt, "MIX", ring_fac, _out(m1, ("Color",)),
                 srgb(*BG4_GHOST_LIGHT_SRGB), loc=(160, 200))
    em = _emission(nt, _out(m2, ("Color",)), 1.0, loc=(420, 200))
    nt.links.new(_out(em, ("Emission",)), out.inputs["Surface"])
    return mat


def make_pillow_unified():
    """Near-clear pillow membrane so leaf windows match the cell ground."""
    mat, nt, out = _new_material("micro_pillow_clear")
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-320, 120))
    _set_input(nt, tr, ("Color",), PILLOW4_TRANSPARENT)
    em = _emission(nt, srgb(214, 228, 180), 0.02, loc=(-320, -100))
    fr = _fresnel(nt, 1.33, loc=(-680, -40))
    fr2 = _math(nt, "POWER", fr, 2.5, loc=(-520, -40))
    fac = _math(nt, "ADD", _math(nt, "MULTIPLY", fr2, 0.16, loc=(-360, -40)),
                0.02, loc=(-200, -40), clamp=True)
    mix = _mix_shader(nt, fac, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(120, 20))
    _wrap_join_transparent(nt, _out(mix, ("Shader",)), out, loc=(760, 20),
                            node_name="MICRO_WALL")
    return mat


def make_wall_body_cell():
    """Translucent pale yellow-green wall body: colour follows the glow
    (190,215,130 near glow -> 120,160,90 away), 28 % transparent so
    chloroplasts show faintly, inner edge fades over ~0.4 um (wall_t)."""
    mat, nt, out = _new_material("micro_wall_body")
    gf = _wall_glow_factor(nt)
    ramp = _ramp(nt, gf, [
        (0.00, srgb(190, 215, 130)),
        (0.45, srgb(160, 195, 115)),
        (1.00, srgb(120, 160, 90)),
    ], loc=(-360, 280))
    attr = _attr(nt, "wall_t", loc=(-900, -160))
    wt, _wy, _wz = _sep(nt, _out(attr, ("Color",)), (-720, -160))
    fade = _map_range(nt, wt, 0.72, 1.0, 1.0, 0.0, loc=(-540, -160))
    em = _emission(nt, _out(ramp, ("Color",)), 0.88, loc=(-120, 200))
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-120, -40))
    _set_input(nt, tr, ("Color",), (0.90, 0.95, 0.86))
    fac = _math(nt, "SUBTRACT", 1.0,
                _math(nt, "MULTIPLY", fade, 0.72, loc=(-360, -160)),
                loc=(-180, -160), clamp=True)
    mix = _mix_shader(nt, fac, _out(em, ("Emission",)),
                      _out(tr, ("BSDF",)), loc=(180, 80))
    _wrap_join_transparent(nt, _out(mix, ("Shader",)), out, loc=(760, 80))
    return mat


def make_wall_edge_cell():
    mat, nt, out = _new_material("micro_wall_edge")
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-260, 120))
    _set_input(nt, tr, ("Color",), (1.0, 1.0, 1.0))
    nt.links.new(_out(tr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_wall_seam_cell():
    """Soft bright line in the middle of the wall, fading over 0.22 um each
    side (wall_t 0 at crest -> 1 at outer seam edge)."""
    mat, nt, out = _new_material("micro_wall_seam")
    gf = _wall_glow_factor(nt)
    ramp = _ramp(nt, gf, [
        (0.00, srgb(228, 240, 178)),
        (0.45, srgb(195, 218, 145)),
        (1.00, srgb(158, 192, 122)),
    ], loc=(-360, 280))
    attr = _attr(nt, "wall_t", loc=(-900, -160))
    wt, _wy, _wz = _sep(nt, _out(attr, ("Color",)), (-720, -160))
    em = _emission(nt, _out(ramp, ("Color",)), 0.92, loc=(-120, 200))
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-120, -40))
    _set_input(nt, tr, ("Color",), (0.95, 0.98, 0.92))
    mix = _mix_shader(nt, wt, _out(em, ("Emission",)),
                      _out(tr, ("BSDF",)), loc=(180, 80))
    _wrap_join_transparent(nt, _out(mix, ("Shader",)), out, loc=(760, 80),
                            node_name="MICRO_WALL")
    return mat


def make_chloroplast_cell():
    """Unified backlit lens: luminous rim, deeper core, 20-30 regular soft
    grana discs, 4 % outline wobble, faint broad sheen, no white patches,
    20 % green transparent layer so thick overlaps deepen."""
    mat, nt, out = _new_material("micro_chloroplast_unified")
    geo = _node(nt, "ShaderNodeNewGeometry", (-1900, 420))
    _gx, _gy, nz = _sep(nt, _out(geo, ("Normal",)), (-1720, 420))
    nz_abs = _math(nt, "ABSOLUTE", nz, loc=(-1560, 460))
    attr_l = _attr(nt, "loco", loc=(-2100, 120))
    ur, ug, ub = _sep(nt, _out(attr_l, ("Color",)), (-1920, 160))
    la = _out(attr_l, ("Alpha",))
    u = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", ur, 0.5, loc=(-1740, 200)),
              2.0, loc=(-1580, 200))
    v = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", ug, 0.5, loc=(-1740, 80)),
              2.0, loc=(-1580, 80))
    r2 = _math(nt, "ADD", _math(nt, "MULTIPLY", u, u, loc=(-1420, 200)),
               _math(nt, "MULTIPLY", v, v, loc=(-1420, 80)), loc=(-1260, 140))
    omr2 = _math(nt, "SUBTRACT", 1.0, r2, loc=(-1100, 140), clamp=True)
    thick = _math(nt, "POWER", omr2, 0.5, loc=(-940, 140), clamp=True)
    tilt_f = _math(nt, "ADD", _math(nt, "MULTIPLY", nz_abs, 0.45, loc=(-1100, 420)),
                   0.55, loc=(-940, 420), clamp=True)
    path = _math(nt, "MULTIPLY", thick, tilt_f, loc=(-780, 260), clamp=True)
    ramp = _ramp(nt, path, [
        (0.0, srgb(*CHL4_RIM_SRGB)),
        (0.35, srgb(*CHL4_BODY_SRGB)),
        (0.70, srgb(*CHL4_MID_SRGB)),
        (1.0, srgb(*CHL4_CENTER_SRGB)),
    ], loc=(-600, 320))

    # regular soft grana: 20-30 discs across the lens face
    sx = _math(nt, "SUBTRACT", la, 0.5, loc=(-1920, -160))
    sx = _math(nt, "MULTIPLY", sx, 17.3, loc=(-1760, -160))
    sy = _math(nt, "MULTIPLY", la, 9.7, loc=(-1760, -260))
    gu = _math(nt, "ADD", _math(nt, "MULTIPLY", u, 3.0, loc=(-1420, -120)), sx, loc=(-1260, -120))
    gv = _math(nt, "ADD", _math(nt, "MULTIPLY", v, 3.0, loc=(-1420, -260)), sy, loc=(-1260, -260))
    comb = _node(nt, "ShaderNodeCombineXYZ", (-1100, -200))
    nt.links.new(gu, comb.inputs[0])
    nt.links.new(gv, comb.inputs[1])
    comb.inputs[2].default_value = 0.0
    vor = _node(nt, "ShaderNodeTexVoronoi", (-920, -200),
                voronoi_dimensions="2D", feature="F1", distance="EUCLIDEAN")
    nt.links.new(_out(comb, ("Vector",)), vor.inputs["Vector"])
    # 40-60 irregular soft grana per lens: ~0.63 um spacing, 0.4-0.6 um
    # soft discs, 12 % darker than the body (multiplicative, never black).
    _set_input(nt, vor, ("Scale",), 1.0 / 0.66)
    try:
        _set_input(nt, vor, ("Randomness",), 1.0)
    except KeyError:
        pass
    vdist = _out(vor, ("Distance",))
    gmask = _map_range(nt, vdist, 0.06, 0.42, 1.0, 0.0, loc=(-700, -200))
    gn = _node(nt, "ShaderNodeTexNoise", (-920, -480), noise_dimensions="3D")
    nt.links.new(_out(attr_l, ("Color",)), gn.inputs["Vector"])
    _set_input(nt, gn, ("Scale",), 0.55)
    _set_input(nt, gn, ("Detail",), 2.0)
    gnf = _map_range(nt, _out(gn, ("Factor", "Fac")), 0.3, 0.7, 0.82, 1.0, loc=(-700, -480))
    gfac = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", gmask, gnf, loc=(-520, -240)),
                 0.96, loc=(-360, -240), clamp=True)
    with_grana = _mixrgb(nt, "MULTIPLY", gfac, _out(ramp, ("Color",)),
                         (0.62, 0.66, 0.62), loc=(-140, 280))

    attr_t = _attr(nt, "tint", loc=(-360, 40))
    tinted = _mixrgb(nt, "MULTIPLY", 1.0, _out(with_grana, ("Color",)),
                     _out(attr_t, ("Color",)), loc=(100, 280))

    # emission 0.72 + faint broad sheen (specular cut 85 %, rough 0.5)
    em = _emission(nt, _out(tinted, ("Color",)), 0.72, loc=(360, 380))
    gl = _node(nt, "ShaderNodeBsdfAnisotropic", (360, 140))
    _set_input(nt, gl, ("Color",), (0.069, 0.084, 0.054))
    _set_input(nt, gl, ("Roughness",), 0.50)
    S = _add_shader(nt, _out(em, ("Emission",)), _out(gl, ("BSDF",)),
                    loc=(560, 300))
    tr = _node(nt, "ShaderNodeBsdfTransparent", (560, 40))
    _set_input(nt, tr, ("Color",), CHL4_TINT_LINEAR)
    mix = _mix_shader(nt, 0.20, _out(S, ("Shader",)),
                      _out(tr, ("BSDF",)), loc=(760, 200))
    _wrap_join_transparent(nt, _out(mix, ("Shader",)), out, loc=(1180, 200),
                            node_name="MICRO_CHLORO")
    out.location = (1380, 0)
    return mat


def make_nucleus_flat():
    """Softly luminous pale cool-green nucleus: centre ~205,218,160,
    rim ~175,195,135, gentle dome toward upper-left, clouds 8 %,
    thin darker-green edge, 15 % denser soft nucleolus, no grey/brown."""
    mat, nt, out = _new_material("micro_nucleus_luminous")
    tc = _node(nt, "ShaderNodeTexCoord", (-1800, 200))
    objco = _out(tc, ("Object",))
    ox, oy, _oz = _sep(nt, objco, (-1620, 200))
    R = 4.35
    nx = _math(nt, "DIVIDE", ox, R, loc=(-1440, 260))
    ny = _math(nt, "DIVIDE", oy, R, loc=(-1440, 160))
    rr = _math(nt, "POWER",
               _math(nt, "ADD", _math(nt, "MULTIPLY", nx, nx, loc=(-1260, 260)),
                     _math(nt, "MULTIPLY", ny, ny, loc=(-1260, 160)),
                     loc=(-1100, 220)), 0.5, loc=(-940, 220))
    dome = _math(nt, "SUBTRACT", 1.0, rr, loc=(-780, 220), clamp=True)
    light = _math(nt, "ADD",
                  _math(nt, "MULTIPLY", nx, -0.55, loc=(-1260, 20)),
                  _math(nt, "MULTIPLY", ny, 0.65, loc=(-1260, -80)),
                  loc=(-1100, -20))
    # rounded shading: light side toward the glow (-x,+y), opposite limb
    # ~20 % darker; center sits at lf=0.60.
    light01 = _math(nt, "ADD", _math(nt, "MULTIPLY", light, 0.5952, loc=(-1100, -20)),
                    0.5, loc=(-940, -20))
    lf = _math(nt, "ADD", _math(nt, "MULTIPLY", dome, 0.22, loc=(-620, 220)),
               _math(nt, "MULTIPLY", light01, 0.60, loc=(-620, -20)), loc=(-460, 120))
    lf = _math(nt, "ADD", lf, 0.08, loc=(-300, 120), clamp=True)
    ramp = _ramp(nt, lf, [
        (0.0, srgb(*NUC4_RIM_EMIT_SRGB)),
        (0.30, srgb(*NUC4_MID_EMIT_SRGB)),
        (0.60, srgb(*NUC4_CENTER_EMIT_SRGB)),
        (0.85, srgb(*NUC4_HILITE_EMIT_SRGB)),
    ], loc=(-80, 240))

    # clouds inside: 0.3-0.8 um, ~8 % contrast
    noise = _node(nt, "ShaderNodeTexNoise", (-1440, -300), noise_dimensions="3D")
    nt.links.new(objco, noise.inputs["Vector"])
    _set_input(nt, noise, ("Scale",), 3.0)
    _set_input(nt, noise, ("Detail",), 4.0)
    _set_input(nt, noise, ("Roughness",), 0.55)
    _set_input(nt, noise, ("Distortion",), 0.2)
    nf = _out(noise, ("Factor", "Fac"))
    cf = _map_range(nt, nf, 0.28, 0.78, 0.0, 1.0, loc=(-1200, -300))
    base_c = _out(ramp, ("Color",))
    dark_c = _mixrgb(nt, "MULTIPLY", 1.0, base_c, (0.86, 0.86, 0.86), loc=(-600, 120))
    light_c = _mixrgb(nt, "MULTIPLY", 1.0, base_c, (1.12, 1.12, 1.12), loc=(-600, -80))
    cloudy = _mixrgb(nt, "MIX", cf, _out(dark_c, ("Color",)),
                     _out(light_c, ("Color",)), loc=(-340, 180))

    # nucleolus: soft denser spot, 15 % contrast
    dx = _math(nt, "SUBTRACT", ox, 1.00, loc=(-1240, -440))
    dy = _math(nt, "SUBTRACT", oy, -0.72, loc=(-1240, -540))
    d2 = _math(nt, "ADD", _math(nt, "MULTIPLY", dx, dx, loc=(-1080, -440)),
               _math(nt, "MULTIPLY", dy, dy, loc=(-1080, -540)), loc=(-920, -480))
    dxy = _math(nt, "POWER", d2, 0.5, loc=(-760, -480))
    nmask = _map_range(nt, dxy, 0.15, 1.42, 1.0, 0.0, loc=(-600, -480))
    nm = _math(nt, "MULTIPLY", nmask, 0.98, loc=(-440, -480), clamp=True)
    nuc_dark = _mixrgb(nt, "MULTIPLY", nm, _out(cloudy, ("Color",)),
                       (NUC4_NUCLEOLUS_MULT, NUC4_NUCLEOLUS_MULT, NUC4_NUCLEOLUS_MULT),
                       loc=(-100, 200))

    # one soft edge only: no dark ring, no inner second circle
    em = _emission(nt, _out(nuc_dark, ("Color",)), 1.0, loc=(380, 260))
    tr = _node(nt, "ShaderNodeBsdfTransparent", (380, 40))
    _set_input(nt, tr, ("Color",), srgb(*NUC4_TRANSPARENT_SRGB))
    mix = _mix_shader(nt, 0.45, _out(em, ("Emission",)),
                      _out(tr, ("BSDF",)), loc=(640, 160))
    out.location = (900, 0)
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_sleeve():
    """Nearly invisible clear cytoplasm sleeve (~3 % contrast)."""
    mat, nt, out = _new_material("micro_cyto_sleeve")
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-260, 120))
    _set_input(nt, tr, ("Color",), (0.98, 0.99, 0.96))
    em = _emission(nt, srgb(205, 220, 160), 0.12, loc=(-260, -100))
    fr = _fresnel(nt, 1.34, loc=(-620, -40))
    fr2 = _math(nt, "POWER", fr, 2.0, loc=(-460, -40))
    fac = _math(nt, "ADD", _math(nt, "MULTIPLY", fr2, 0.04, loc=(-300, -40)),
                0.02, loc=(-140, -40), clamp=True)
    mix = _mix_shader(nt, fac, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(120, 20))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_strand_jelly():
    """Solid soft thread: brightest along the middle (|N.V|^2), fading to
    nothing at the silhouette sides and at both dissolving ends; <=8 %."""
    mat, nt, out = _new_material("micro_strand_jelly")
    geo = _node(nt, "ShaderNodeNewGeometry", (-1200, 240))
    nrm = _out(geo, ("Normal",))
    inc = _out(geo, ("Incoming",))
    dot = _node(nt, "ShaderNodeVectorMath", (-980, 240), operation="DOT_PRODUCT")
    nt.links.new(nrm, dot.inputs[0])
    nt.links.new(inc, dot.inputs[1])
    ndv = _math(nt, "ABSOLUTE", _out(dot, ("Value",)), loc=(-800, 240))
    p2 = _math(nt, "POWER", ndv, 2.0, loc=(-640, 240))
    fade_attr = _attr(nt, "strand_fade", loc=(-980, 420))
    fr_r, _fr_g, _fr_b = _sep(nt, _out(fade_attr, ("Color",)), (-800, 420))
    fac = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", p2, 0.28, loc=(-480, 240)),
                fr_r, loc=(-320, 240), clamp=True)
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-320, 80))
    _set_input(nt, tr, ("Color",), STRAND4_TRANSPARENT)
    em = _emission(nt, srgb(*STRAND4_TONE_SRGB), 0.95, loc=(-320, -120))
    mix = _mix_shader(nt, fac, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(120, 0))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_speck_ring():
    mat, nt, out = _new_material("micro_speck_ring")
    tr = _node(nt, "ShaderNodeBsdfTransparent", (-260, 120))
    _set_input(nt, tr, ("Color",), (0.94, 0.96, 0.90))
    em = _emission(nt, srgb(*SPECK4_RING_SRGB), 0.55, loc=(-260, -100))
    fr = _fresnel(nt, 1.33, loc=(-620, -40))
    fr2 = _math(nt, "POWER", fr, 2.0, loc=(-460, -40))
    fac = _math(nt, "ADD", _math(nt, "MULTIPLY", fr2, 0.58, loc=(-300, -40)),
                0.08, loc=(-140, -40), clamp=True)
    mix = _mix_shader(nt, fac, _out(tr, ("BSDF",)),
                      _out(em, ("Emission",)), loc=(120, 20))
    nt.links.new(_out(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_bg_outside():
    """Leaf view only: darker warm blurred green outside the leaf edge."""
    mat, nt, out = _new_material("micro_bg_outside")
    tc = _node(nt, "ShaderNodeTexCoord", (-900, 0))
    obj = _out(tc, ("Object",))
    noise = _node(nt, "ShaderNodeTexNoise", (-700, 0), noise_dimensions="3D")
    nt.links.new(obj, noise.inputs["Vector"])
    _set_input(nt, noise, ("Scale",), 1.0 / 260.0)
    _set_input(nt, noise, ("Detail",), 2.0)
    _set_input(nt, noise, ("Roughness",), 0.5)
    _set_input(nt, noise, ("Distortion",), 0.2)
    nf = _out(noise, ("Factor", "Fac"))
    ramp = _ramp(nt, nf, [
        (0.25, srgb(*BG_OUTSIDE_DARK_SRGB)),
        (0.75, srgb(*BG_OUTSIDE_LIGHT_SRGB)),
    ], loc=(-420, 0))
    em = _emission(nt, _out(ramp, ("Color",)), 0.92, loc=(100, 0))
    nt.links.new(_out(em, ("Emission",)), out.inputs["Surface"])
    return mat


def build_materials(view="leaf", cmap=None):
    """One unified palette for leaf and cell; view only selects extras."""
    base = {
        "leaf_body": make_leaf_sheet(cmap) if view == "leaf" else None,
        "bg": make_bg_cell(),
        "pillow": make_pillow_unified(),
        "wall_body": make_wall_body_cell(),
        "wall_edge": make_wall_edge_cell(),
        "wall_seam": make_wall_seam_cell(),
        "chloroplast": make_chloroplast_cell(),
        "nucleus": make_nucleus_flat(),
        "sleeve": make_sleeve(),
        "strand": make_strand_jelly(),
        "speck": make_speck_ring(),
        "dew": make_dew(),
        "bg_outside": make_bg_outside(),
    }
    return base
