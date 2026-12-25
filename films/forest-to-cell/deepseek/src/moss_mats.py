"""Materials and world for beat 4 moss (Blender 5.2 Cycles).

Pass 2 updates:
  * leaves: softer sheen (roughness 0.55, weight 0.12), less specular glare;
    translucency 0.60; shadow rays through leaves 45 % transparent tinted
    green; world-space lemon/deep-green colour patches; older leaves olive
    to brown; 15 % per-shoot variation.
  * hero leaf: extra material with baked micro_cells cell-map net texture
    (UV mapped), net contrast 10 % at 12 mm growing to 25 % at 5 mm; darker
    midrib; same translucent/backlit shading.
  * dew: Glass IOR 1.333 + bright Fresnel core + dark rim.
  * smooth screen-space world backdrop (dark green, warm gold low-left,
    a few large soft light discs) — no repeating geometry/pattern.
All colours are scene-linear RGB.
"""

from __future__ import annotations

import bpy

# ----------------------------------------------------------------------------
# Palette (scene-linear)
# ----------------------------------------------------------------------------
LEAF_GREEN_DARK = (0.014, 0.045, 0.009)
LEAF_GREEN_LIGHT = (0.035, 0.100, 0.018)
LEAF_OLIVE = (0.072, 0.105, 0.026)
LEAF_BROWN = (0.095, 0.070, 0.024)
LEAF_MIDRIB_DARK = (0.010, 0.026, 0.006)
LEAF_LEMON = (0.085, 0.145, 0.022)
LEAF_DEEP = (0.007, 0.026, 0.006)

TRANS_GREEN = (0.25, 0.42, 0.06)       # brief: translucent yellow-green
TRANS_OLIVE = (0.20, 0.16, 0.035)
TRANS_BROWN = (0.13, 0.070, 0.022)
TRANS_MIDRIB = (0.055, 0.085, 0.018)
TRANS_LEMON = (0.32, 0.40, 0.055)
TRANS_DEEP = (0.11, 0.24, 0.038)
SHADOW_TRANS = (0.25, 0.42, 0.06)      # green shadow rays through leaves

STEM_GREEN = (0.095, 0.125, 0.032)
STEM_BROWN = (0.210, 0.090, 0.038)
STALK_BROWN = (0.095, 0.040, 0.016)
STALK_TRANS = (0.18, 0.085, 0.028)
CAPSULE_GREEN = (0.14, 0.13, 0.035)
CAPSULE_BROWN = (0.115, 0.070, 0.028)

GROUND_MOSS = (0.050, 0.100, 0.030)
GROUND_MOSS2 = (0.095, 0.160, 0.050)
BARK_BROWN = (0.075, 0.040, 0.018)
BARK_DARK = (0.028, 0.017, 0.009)
NEEDLE_TAN = (0.125, 0.072, 0.028)
DRY_TAN = (0.165, 0.100, 0.042)
DRY_BROWN = (0.065, 0.036, 0.016)
TWIG_BROWN = (0.085, 0.060, 0.036)
TWIG_DARK = (0.030, 0.021, 0.012)

BG_DARK = (0.018, 0.035, 0.012)
BG_GREEN = (0.060, 0.095, 0.035)
BG_GREEN2 = (0.16, 0.24, 0.08)
BG_GOLD = (0.50, 0.40, 0.14)
BG_HORIZON = (0.46, 0.47, 0.17)
BG_SKY = (0.15, 0.23, 0.26)

TRUNK_DARK = (0.012, 0.010, 0.008)
TRUNK_BROWN = (0.060, 0.048, 0.032)
FLOOR_DARK = (0.022, 0.040, 0.014)
FLOOR_MID = (0.060, 0.100, 0.034)
FLOOR_WARM = (0.17, 0.19, 0.065)

CELL_BUMP_SCALE = 20000.0     # ~50 um cells in object coordinates (metres)
CELL_BUMP_DIST = 0.00004


# ----------------------------------------------------------------------------
# Node helpers
# ----------------------------------------------------------------------------
def _new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1100, 0)
    return mat, nt, out


def _node(nt, kind, loc=(0, 0), **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def _sock(node, names):
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        try:
            s = node.inputs.get(nm)
        except Exception:
            s = None
        if s is not None:
            return s
    return None


def _out_sock(node, names):
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        try:
            s = node.outputs.get(nm)
        except Exception:
            s = None
        if s is not None:
            return s
    if len(node.outputs) == 1:
        return node.outputs[0]
    return None


def _set(node, names, value):
    s = _sock(node, names)
    if s is None:
        return False
    if isinstance(value, (int, float)):
        s.default_value = float(value)
    elif isinstance(value, (tuple, list)):
        if len(value) == 3 and len(s.default_value) == 4:
            s.default_value = (value[0], value[1], value[2], 1.0)
        else:
            s.default_value = value
    return True


def _try_set(node, names, value):
    try:
        return _set(node, names, value)
    except Exception:
        return False


def _link(nt, value, sock):
    if sock is None or value is None:
        return
    if isinstance(value, (int, float)):
        sock.default_value = float(value)
    elif isinstance(value, (tuple, list)):
        if len(value) == 3 and len(sock.default_value) == 4:
            sock.default_value = (value[0], value[1], value[2], 1.0)
        else:
            sock.default_value = value
    else:
        nt.links.new(value, sock)


def _math(nt, op, a=None, b=None, c=None, loc=(0, 0), clamp=False):
    n = _node(nt, "ShaderNodeMath", loc, operation=op, use_clamp=clamp)
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        _link(nt, v, n.inputs[i])
    return n.outputs[0]


def _map_range(nt, value, fmin, fmax, tmin, tmax, loc=(0, 0), clamp=True):
    n = _node(nt, "ShaderNodeMapRange", loc)
    n.clamp = clamp
    n.interpolation_type = "LINEAR"
    _link(nt, value, n.inputs[0])
    n.inputs[1].default_value = float(fmin)
    n.inputs[2].default_value = float(fmax)
    n.inputs[3].default_value = float(tmin)
    n.inputs[4].default_value = float(tmax)
    return _out_sock(n, ("Result",))


def _ramp(nt, fac, stops, loc=(0, 0), interp="LINEAR"):
    n = _node(nt, "ShaderNodeValToRGB", loc)
    cr = n.color_ramp
    cr.interpolation = interp
    while len(cr.elements) > 1:
        cr.elements.remove(cr.elements[-1])
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = (*stops[0][1], 1.0)
    for pos, col in stops[1:]:
        el = cr.elements.new(pos)
        el.color = (*col, 1.0)
    if fac is not None:
        nt.links.new(fac, n.inputs[0])
    return n


def _mixrgb(nt, blend, fac, c1, c2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMixRGB", loc, blend_type=blend)
    _link(nt, fac, n.inputs[0])
    _link(nt, c1, n.inputs[1])
    _link(nt, c2, n.inputs[2])
    return n


def _mix_shader(nt, fac, sh1, sh2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMixShader", loc)
    _link(nt, fac, n.inputs[0])
    if sh1 is None:
        pass
    else:
        nt.links.new(sh1, n.inputs[1])
    if sh2 is None:
        pass
    else:
        nt.links.new(sh2, n.inputs[2])
    return n


def _add_shader(nt, sh1, sh2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeAddShader", loc)
    nt.links.new(sh1, n.inputs[0])
    nt.links.new(sh2, n.inputs[1])
    return n


def _attr(nt, name, loc=(0, 0)):
    n = _node(nt, "ShaderNodeAttribute", loc)
    n.attribute_type = "GEOMETRY"
    n.attribute_name = name
    return n


def _sep(nt, vector, loc=(0, 0)):
    n = _node(nt, "ShaderNodeSeparateXYZ", loc)
    nt.links.new(vector, n.inputs[0])
    return n.outputs[0], n.outputs[1], n.outputs[2]


def _hue_value(nt, color, value, loc=(0, 0)):
    """Multiply colour brightness by a scalar (Hue/Saturation Value)."""
    n = _node(nt, "ShaderNodeHueSaturation", loc)

    def _inp(nm, idx):
        s = n.inputs.get(nm) if hasattr(n.inputs, "get") else None
        if s is None and len(n.inputs) > idx:
            s = n.inputs[idx]
        return s
    _link(nt, 0.5, _inp("Hue", 0))
    _link(nt, 1.0, _inp("Saturation", 1))
    _link(nt, value, _inp("Value", 2))
    _link(nt, 1.0, _inp("Fac", 3))
    _link(nt, color, _inp("Color", 4))
    out = n.outputs.get("Color") if hasattr(n.outputs, "get") else None
    if out is None:
        out = n.outputs[0]
    return out


def _principled(nt, loc=(0, 0)):
    n = _node(nt, "ShaderNodeBsdfPrincipled", loc)
    _set(n, ("Metallic",), 0.0)
    _set(n, ("IOR",), 1.45)
    return n


def _cell_bump(nt, normal_socket, loc=(0, -420), strength=0.30):
    """50 um Voronoi bump gated to zero above 3 cm view distance."""
    tc = _node(nt, "ShaderNodeTexCoord", (loc[0] - 620, loc[1] + 60))
    vor = _node(nt, "ShaderNodeTexVoronoi", (loc[0] - 420, loc[1] + 60),
                voronoi_dimensions="3D", feature="F1", distance="EUCLIDEAN")
    obj = _out_sock(tc, ("Object",))
    if obj is not None:
        nt.links.new(obj, vor.inputs["Vector"])
    _set(vor, ("Scale",), CELL_BUMP_SCALE)
    _try_set(vor, ("Randomness",), 0.85)
    cam = _node(nt, "ShaderNodeCameraData", (loc[0] - 620, loc[1] - 220))
    vdist = _out_sock(cam, ("View Distance", "View Z Depth"))
    ramp = _map_range(nt, vdist, 0.032, 0.014, 0.0, 1.0,
                      loc=(loc[0] - 420, loc[1] - 220))
    strength_sock = _math(nt, "MULTIPLY", ramp, strength,
                          loc=(loc[0] - 220, loc[1] - 220))
    bump = _node(nt, "ShaderNodeBump", (loc[0] - 20, loc[1] + 20))
    _set(bump, ("Distance",), CELL_BUMP_DIST)
    _link(nt, strength_sock, _sock(bump, ("Strength",)))
    h = _out_sock(vor, ("Distance", "Fac"))
    if h is not None:
        nt.links.new(h, _sock(bump, ("Height",)))
    nrm = _out_sock(bump, ("Normal",))
    if normal_socket is not None and nrm is not None:
        nt.links.new(nrm, normal_socket)
    return bump


def _noise(nt, vector, scale, detail=4.0, roughness=0.6, distortion=0.0,
           loc=(0, 0)):
    n = _node(nt, "ShaderNodeTexNoise", loc)
    if vector is not None:
        sock = _sock(n, ("Vector",))
        if sock is not None:
            nt.links.new(vector, sock)
    _set(n, ("Scale",), scale)
    _set(n, ("Detail",), detail)
    _set(n, ("Roughness",), roughness)
    _set(n, ("Distortion",), distortion)
    return n


def _disc_weight(nt, x, y, cx, cy, radius, loc=(0, 0)):
    """Smooth soft disc weight: (1 - d^2/r^2)^2 inside radius, 0 outside."""
    dx = _math(nt, "SUBTRACT", x, cx, loc=(loc[0] - 360, loc[1] + 60))
    dy = _math(nt, "SUBTRACT", y, cy, loc=(loc[0] - 360, loc[1] - 60))
    dx2 = _math(nt, "MULTIPLY", dx, dx, loc=(loc[0] - 200, loc[1] + 60))
    dy2 = _math(nt, "MULTIPLY", dy, dy, loc=(loc[0] - 200, loc[1] - 60))
    d2 = _math(nt, "ADD", dx2, dy2, loc=(loc[0] - 40, loc[1]))
    q = _math(nt, "DIVIDE", d2, radius * radius, loc=(loc[0] + 120, loc[1]))
    t = _map_range(nt, q, 0.0, 1.0, 1.0, 0.0, loc=(loc[0] + 280, loc[1]))
    w = _math(nt, "POWER", t, 2.0, loc=(loc[0] + 440, loc[1]))
    return w


# ----------------------------------------------------------------------------
# Leaf materials
# ----------------------------------------------------------------------------
def _leaf_material(name, hero_image=None):
    mat, nt, out = _new_material(name)
    attr = _attr(nt, "info", (-1600, 260))
    tint_r, age_g, mid_b = _sep(nt, _out_sock(attr, ("Color",)),
                                (-1420, 260))
    is_hero = hero_image is not None

    if is_hero:
        # --- hero leaf: deeper green base/midrib, paler yellow-green edge,
        # soft irregular patches (10 %), fine baked cell net, no bump ---
        tc_uv = _node(nt, "ShaderNodeTexCoord", (-1700, -100))
        uv_vec = _out_sock(tc_uv, ("UV",))
        uu, vv, _uvb = _sep(nt, uv_vec, (-1500, -100))
        e1 = _math(nt, "SUBTRACT", vv, 0.5, loc=(-1500, -220))
        # uniform yellow-green with only a subtle base->tip gradient
        # (no broad cross-leaf stripes)
        gfac = _math(nt, "ADD", _math(nt, "MULTIPLY", uu, 0.45,
                                      loc=(-1020, -340)),
                     0.35, loc=(-840, -280), clamp=True)
        base_ramp = _ramp(nt, gfac, [
            (0.10, (0.010, 0.034, 0.008)),
            (0.48, (0.032, 0.096, 0.017)),
            (0.82, (0.080, 0.190, 0.040)),
            (1.00, (0.140, 0.270, 0.060)),
        ], loc=(-1160, 420))
        trans_ramp = _ramp(nt, gfac, [
            (0.10, (0.075, 0.195, 0.045)),
            (0.48, (0.290, 0.455, 0.100)),
            (0.82, (0.470, 0.575, 0.160)),
            (1.00, (0.580, 0.650, 0.200)),
        ], loc=(-1160, 120))
        base_col = _out_sock(base_ramp, ("Color",))
        trans_col = _out_sock(trans_ramp, ("Color",))
        # soft irregular patches ~10 % on the leaf surface
        geo = _node(nt, "ShaderNodeNewGeometry", (-1900, -760))
        pos = _out_sock(geo, ("Position",))
        n_patch = _noise(nt, pos, 620.0, detail=2.0, roughness=0.5,
                         distortion=0.3, loc=(-1660, -760))
        pfac = _math(nt, "MULTIPLY", _out_sock(n_patch, ("Fac",)), 1.0,
                     loc=(-1420, -760))
        patch_f = _map_range(nt, pfac, 0.32, 0.68, 0.90, 1.10,
                             loc=(-1220, -760))
        base_col = _hue_value(nt, base_col, patch_f, loc=(-880, 420))
        trans_col = _hue_value(nt, trans_col, patch_f, loc=(-880, 120))
        # thin UV midrib: 0.08 mm dark line fading to both sides over 0.25 mm
        md = _math(nt, "ABSOLUTE", e1, loc=(-1500, 40))
        md_mm = _math(nt, "MULTIPLY", md, 2.0, loc=(-1340, 40))
        mid_mask = _map_range(nt, md_mm, 0.04, 0.19, 1.0, 0.0,
                              loc=(-1160, 40))
    else:
        mid_mask = mid_b
        base_ramp = _ramp(nt, age_g, [
            (0.00, LEAF_GREEN_DARK),
            (0.22, LEAF_GREEN_LIGHT),
            (0.52, LEAF_OLIVE),
            (0.82, LEAF_BROWN),
            (1.00, (0.070, 0.038, 0.014)),
        ], loc=(-1160, 420))
        trans_ramp = _ramp(nt, age_g, [
            (0.00, TRANS_GREEN),
            (0.28, (0.27, 0.39, 0.07)),
            (0.55, TRANS_OLIVE),
            (0.85, TRANS_BROWN),
            (1.00, (0.10, 0.055, 0.020)),
        ], loc=(-1160, 120))
        leaf_var = _map_range(nt, tint_r, 0.0, 1.0, 0.86, 1.14,
                              loc=(-1160, -200))
        oi = _node(nt, "ShaderNodeObjectInfo", (-1600, -420))
        rnd = _out_sock(oi, ("Random",))
        shoot_var = _map_range(nt, rnd, 0.0, 1.0, 0.85, 1.15,
                               loc=(-1160, -420))
        var = _math(nt, "MULTIPLY", leaf_var, shoot_var, loc=(-940, -300))
        base_col = _hue_value(nt, _out_sock(base_ramp, ("Color",)), var,
                              loc=(-700, 420))
        trans_col = _hue_value(nt, _out_sock(trans_ramp, ("Color",)), var,
                               loc=(-700, 120))

        # world-space colour patches (3-12 cm blobs), moderated
        geo = _node(nt, "ShaderNodeNewGeometry", (-1900, -760))
        pos = _out_sock(geo, ("Position",))
        n_patch = _noise(nt, pos, 16.0, detail=2.0, roughness=0.5,
                         distortion=0.25, loc=(-1660, -760))
        pfac = _out_sock(n_patch, ("Fac",))
        lemon_f = _map_range(nt, pfac, 0.54, 0.80, 0.0, 0.25,
                             loc=(-1420, -700))
        deep_f = _map_range(nt, pfac, 0.42, 0.20, 0.0, 0.42,
                            loc=(-1420, -900))
        base_col = _mixrgb(nt, "MIX", deep_f, base_col, LEAF_DEEP,
                           loc=(-420, 420)).outputs[0]
        trans_col = _mixrgb(nt, "MIX", deep_f, trans_col, TRANS_DEEP,
                            loc=(-420, 120)).outputs[0]
        base_col = _mixrgb(nt, "MIX", lemon_f, base_col, LEAF_LEMON,
                           loc=(-200, 420)).outputs[0]
        trans_col = _mixrgb(nt, "MIX", lemon_f, trans_col, TRANS_LEMON,
                            loc=(-200, 120)).outputs[0]

    if is_hero:
        # hero centre rib: lighter yellow-green line instead of a dark band
        mid_f = _math(nt, "MULTIPLY", mid_mask, 0.75, loc=(-940, 0),
                      clamp=True)
        base_col = _mixrgb(nt, "MIX", mid_f, base_col,
                           (0.165, 0.285, 0.072),
                           loc=(40, 420)).outputs[0]
        trans_mid_f = _math(nt, "MULTIPLY", mid_mask, 0.72,
                            loc=(-940, 80), clamp=True)
        trans_col = _mixrgb(nt, "MIX", trans_mid_f, trans_col,
                            (0.620, 0.660, 0.230),
                            loc=(40, 120)).outputs[0]
    else:
        mid_amt = 0.52
        mid_f = _math(nt, "MULTIPLY", mid_mask, mid_amt, loc=(-940, 0),
                      clamp=True)
        base_col = _mixrgb(nt, "MIX", mid_f, base_col, LEAF_MIDRIB_DARK,
                           loc=(40, 420)).outputs[0]
        trans_mid_f = _math(nt, "MULTIPLY", mid_mask, 0.42,
                            loc=(-940, 80), clamp=True)
        trans_col = _mixrgb(nt, "MIX", trans_mid_f, trans_col, TRANS_MIDRIB,
                            loc=(40, 120)).outputs[0]

    if is_hero:
        # fine irregular cell net from micro_cells; contrast 10 % at 12 mm
        # growing to 25 % at 5 mm (zero above 3 cm)
        tex = _node(nt, "ShaderNodeTexImage", (-680, -1100))
        tex.image = hero_image
        try:
            tex.interpolation = "Linear"
            tex.extension = "EXTEND"
        except Exception:
            pass
        if uv_vec is not None:
            nt.links.new(uv_vec, _sock(tex, ("Vector",)))
        col = _out_sock(tex, ("Color",))
        mask_r, _mg, _mb = _sep(nt, col, (-460, -1100))
        cam = _node(nt, "ShaderNodeCameraData", (-900, -1320))
        vdist = _out_sock(cam, ("View Distance", "View Z Depth"))
        du = _map_range(nt, vdist, 0.005, 0.030, 0.0, 1.0,
                        loc=(-680, -1320))
        c_ramp = _ramp(nt, du, [
            (0.00, (0.15, 0.15, 0.15)),
            (0.28, (0.10, 0.10, 0.10)),
            (1.00, (0.0, 0.0, 0.0)),
        ], loc=(-460, -1320))
        cr, _cg, _cb = _sep(nt, _out_sock(c_ramp, ("Color",)), (-240, -1320))
        inv = _math(nt, "SUBTRACT", 1.0, mask_r, loc=(-240, -1100))
        dark = _math(nt, "MULTIPLY", cr, inv, loc=(-60, -1200))
        net_fac = _math(nt, "SUBTRACT", 1.0, dark, loc=(120, -1200))
        base_col = _hue_value(nt, base_col, net_fac, loc=(220, 420))
        trans_col = _hue_value(nt, trans_col, net_fac, loc=(220, 120))

    pr = _principled(nt, (480, 300))
    _link(nt, base_col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.58 if is_hero else 0.62)
    _set(pr, ("Specular IOR Level", "Specular"), 0.16 if is_hero else 0.12)
    _try_set(pr, ("Sheen Weight", "Sheen"), 0.06 if is_hero else 0.04)
    _try_set(pr, ("Sheen Roughness",), 0.58)
    _try_set(pr, ("Sheen Tint",), (0.68, 0.80, 0.48, 1.0))
    if is_hero:
        # narrow slightly raised centre rib (bump only; geometry unchanged)
        rib_bump = _node(nt, "ShaderNodeBump", (300, 520))
        _set(rib_bump, ("Strength",), 0.60)
        _set(rib_bump, ("Distance",), 0.0008)
        _link(nt, mid_mask, _sock(rib_bump, ("Height",)))
        _link(nt, _out_sock(rib_bump, ("Normal",)), _sock(pr, ("Normal",)))

    trans = _node(nt, "ShaderNodeBsdfTranslucent", (480, -120))
    _link(nt, trans_col, _sock(trans, ("Color",)))

    if is_hero:
        fac_mid = _math(nt, "MULTIPLY", mid_mask, 0.12, loc=(-480, -680))
        fac2 = _math(nt, "SUBTRACT", 1.0, fac_mid, loc=(-300, -680))
        fac = _math(nt, "MULTIPLY", fac2, 0.84, loc=(-120, -680),
                    clamp=True)
    else:
        fac_age = _math(nt, "MULTIPLY", age_g, 0.40, loc=(-940, -560))
        fac_mid = _math(nt, "MULTIPLY", mid_b, 0.32, loc=(-940, -660))
        fac1 = _math(nt, "SUBTRACT", 1.0, fac_age, loc=(-720, -560))
        fac2 = _math(nt, "SUBTRACT", 1.0, fac_mid, loc=(-720, -660))
        fac3 = _math(nt, "MULTIPLY", fac1, fac2, loc=(-540, -600))
        fac = _math(nt, "MULTIPLY", fac3, 0.60, loc=(-360, -600),
                    clamp=True)

    leaf_mix = _mix_shader(nt, fac, _out_sock(pr, ("BSDF",)),
                           _out_sock(trans, ("BSDF",)), loc=(760, 80))

    # shadow rays: 45 % pass through tinted green
    lp = _node(nt, "ShaderNodeLightPath", (480, -520))
    is_shadow = _out_sock(lp, ("Is Shadow Ray",))
    sh_fac = _math(nt, "MULTIPLY", is_shadow, 0.45, loc=(700, -520),
                   clamp=True)
    tr = _node(nt, "ShaderNodeBsdfTransparent", (760, -300))
    _link(nt, SHADOW_TRANS, _sock(tr, ("Color",)))
    outer = _mix_shader(nt, sh_fac, _out_sock(leaf_mix, ("Shader",)),
                        _out_sock(tr, ("BSDF",)), loc=(940, 20))
    nt.links.new(_out_sock(outer, ("Shader",)), out.inputs["Surface"])
    return mat


def make_leaf():
    return _leaf_material("moss_leaf")


def make_hero_leaf(hero_image):
    return _leaf_material("moss_hero_leaf", hero_image=hero_image)


def make_stem():
    mat, nt, out = _new_material("moss_stem")
    attr = _attr(nt, "info", (-1000, 160))
    tint_r, brown_g, _b = _sep(nt, _out_sock(attr, ("Color",)), (-820, 160))
    col = _mixrgb(nt, "MIX", brown_g, STEM_GREEN, STEM_BROWN,
                  loc=(-560, 160))
    oi = _node(nt, "ShaderNodeObjectInfo", (-1000, -220))
    var = _map_range(nt, _out_sock(oi, ("Random",)), 0.0, 1.0, 0.86, 1.14,
                     loc=(-760, -220))
    lvar = _map_range(nt, tint_r, 0.0, 1.0, 0.88, 1.12, loc=(-760, -80))
    v = _math(nt, "MULTIPLY", var, lvar, loc=(-540, -160))
    col = _hue_value(nt, col.outputs[0], v, loc=(-320, 160))
    pr = _principled(nt, (120, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.72)
    _set(pr, ("Specular IOR Level", "Specular"), 0.15)
    _try_set(pr, ("Sheen Weight", "Sheen"), 0.05)
    tc = _node(nt, "ShaderNodeTexCoord", (-820, -480))
    noise = _noise(nt, _out_sock(tc, ("Object",)), 2600.0, detail=3.0,
                   roughness=0.55, loc=(-560, -480))
    bump = _node(nt, "ShaderNodeBump", (-80, -300))
    _set(bump, ("Strength",), 0.18)
    _set(bump, ("Distance",), 0.00015)
    h = _out_sock(noise, ("Fac",))
    if h is not None:
        nt.links.new(h, _sock(bump, ("Height",)))
    nrm = _out_sock(bump, ("Normal",))
    if nrm is not None:
        nt.links.new(nrm, _sock(pr, ("Normal",)))
    trans = _node(nt, "ShaderNodeBsdfTranslucent", (120, -160))
    _link(nt, col, _sock(trans, ("Color",)))
    mix = _mix_shader(nt, 0.08, _out_sock(pr, ("BSDF",)),
                      _out_sock(trans, ("BSDF",)), loc=(480, 0))
    nt.links.new(_out_sock(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_stalk():
    mat, nt, out = _new_material("moss_stalk")
    attr = _attr(nt, "info", (-900, 120))
    tint_r, age_g, _b = _sep(nt, _out_sock(attr, ("Color",)), (-720, 120))
    col = _mixrgb(nt, "MIX", age_g, STALK_BROWN, (0.14, 0.085, 0.030),
                  loc=(-460, 160))
    oi = _node(nt, "ShaderNodeObjectInfo", (-900, -240))
    var = _map_range(nt, _out_sock(oi, ("Random",)), 0.0, 1.0, 0.86, 1.14,
                     loc=(-660, -240))
    col = _hue_value(nt, col.outputs[0], var, loc=(-220, 160))
    pr = _principled(nt, (180, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.46)
    _set(pr, ("Specular IOR Level", "Specular"), 0.34)
    _try_set(pr, ("Sheen Weight", "Sheen"), 0.18)
    trans = _node(nt, "ShaderNodeBsdfTranslucent", (180, -160))
    _link(nt, STALK_TRANS, _sock(trans, ("Color",)))
    mix = _mix_shader(nt, 0.28, _out_sock(pr, ("BSDF",)),
                      _out_sock(trans, ("BSDF",)), loc=(520, 0))
    nt.links.new(_out_sock(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_capsule():
    mat, nt, out = _new_material("moss_capsule")
    attr = _attr(nt, "info", (-900, 120))
    _tint_r, age_g, _b = _sep(nt, _out_sock(attr, ("Color",)), (-720, 120))
    col = _mixrgb(nt, "MIX", age_g, CAPSULE_GREEN, CAPSULE_BROWN,
                  loc=(-460, 160))
    oi = _node(nt, "ShaderNodeObjectInfo", (-900, -240))
    var = _map_range(nt, _out_sock(oi, ("Random",)), 0.0, 1.0, 0.88, 1.12,
                     loc=(-660, -240))
    col = _hue_value(nt, col.outputs[0], var, loc=(-220, 160))
    pr = _principled(nt, (180, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.36)
    _set(pr, ("Specular IOR Level", "Specular"), 0.38)
    _try_set(pr, ("Sheen Weight", "Sheen"), 0.26)
    trans = _node(nt, "ShaderNodeBsdfTranslucent", (180, -160))
    _link(nt, (0.20, 0.17, 0.045), _sock(trans, ("Color",)))
    mix = _mix_shader(nt, 0.22, _out_sock(pr, ("BSDF",)),
                      _out_sock(trans, ("BSDF",)), loc=(520, 0))
    nt.links.new(_out_sock(mix, ("Shader",)), out.inputs["Surface"])
    return mat


def make_ground():
    """Log top: dark mossy substrate blending to bark, procedural relief."""
    mat, nt, out = _new_material("moss_ground")
    attr = _attr(nt, "info", (-1250, 120))
    bark_r, var_g, _moist_b = _sep(nt, _out_sock(attr, ("Color",)),
                                   (-1060, 120))
    tc = _node(nt, "ShaderNodeTexCoord", (-1500, -360))
    obj = _out_sock(tc, ("Object",))
    n_big = _noise(nt, obj, 18.0, detail=5.0, roughness=0.65,
                   distortion=0.3, loc=(-1250, -360))
    moss_grad = _ramp(nt, _out_sock(n_big, ("Fac",)), [
        (0.25, (0.032, 0.066, 0.020)),
        (0.55, GROUND_MOSS2),
        (0.80, (0.125, 0.195, 0.062)),
    ], loc=(-1000, -180))
    moss_col = _mixrgb(nt, "MIX", _out_sock(n_big, ("Fac",)),
                       _out_sock(moss_grad, ("Color",)),
                       GROUND_MOSS, loc=(-760, 40))
    moss_col = _hue_value(nt, moss_col.outputs[0],
                          _map_range(nt, var_g, 0.0, 1.0, 0.80, 1.20,
                                     loc=(-980, -420)),
                          loc=(-560, 40))
    mapping = _node(nt, "ShaderNodeMapping", (-1250, -660))
    _link(nt, obj, _sock(mapping, ("Vector",)))
    _try_set(mapping, ("Scale",), (0.35, 2.0, 1.0))
    n_bark = _noise(nt, _out_sock(mapping, ("Vector",)), 26.0, detail=8.0,
                    roughness=0.72, distortion=0.6, loc=(-1000, -660))
    wave = _node(nt, "ShaderNodeTexWave", (-1000, -900),
                 wave_type="BANDS", bands_direction="Y", wave_profile="SIN")
    _link(nt, _out_sock(mapping, ("Vector",)), _sock(wave, ("Vector",)))
    _set(wave, ("Scale",), 14.0)
    _try_set(wave, ("Distortion",), 7.0)
    _try_set(wave, ("Detail",), 4.0)
    bark_fac = _math(nt, "ADD",
                     _math(nt, "MULTIPLY", _out_sock(n_bark, ("Fac",)), 0.7,
                           loc=(-760, -660)),
                     _math(nt, "MULTIPLY", _out_sock(wave, ("Fac",)), 0.3,
                           loc=(-760, -900)),
                     loc=(-560, -760))
    bark_col = _ramp(nt, bark_fac, [
        (0.25, BARK_DARK),
        (0.55, BARK_BROWN),
        (0.85, (0.14, 0.085, 0.045)),
    ], loc=(-340, -660))
    mix_col = _mixrgb(nt, "MIX", bark_r, moss_col,
                      bark_col.outputs[0], loc=(-120, 120))
    bump_h = _math(nt, "ADD",
                   _math(nt, "MULTIPLY", _out_sock(n_big, ("Fac",)), 0.35,
                         loc=(-340, -360)),
                   _math(nt, "MULTIPLY", bark_fac, 0.85, loc=(-340, -520)),
                   loc=(-140, -420))
    pr = _principled(nt, (180, 160))
    _link(nt, mix_col.outputs[0], _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.88)
    _set(pr, ("Specular IOR Level", "Specular"), 0.18)
    tc_obj = _node(nt, "ShaderNodeTexCoord", (-700, -900))
    n_fine = _noise(nt, _out_sock(tc_obj, ("Object",)), 420.0, detail=5.0,
                    roughness=0.65, loc=(-460, -900))
    fine_h = _math(nt, "MULTIPLY", _out_sock(n_fine, ("Fac",)), 0.22,
                   loc=(-220, -900))
    total_h = _math(nt, "ADD", bump_h, fine_h, loc=(20, -700))
    bump = _node(nt, "ShaderNodeBump", (40, -360))
    _set(bump, ("Strength",), 0.55)
    _set(bump, ("Distance",), 0.0045)
    _link(nt, total_h, _sock(bump, ("Height",)))
    nrm = _out_sock(bump, ("Normal",))
    if nrm is not None:
        nt.links.new(nrm, _sock(pr, ("Normal",)))
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_bark():
    mat, nt, out = _new_material("moss_bark")
    attr = _attr(nt, "info", (-900, 120))
    _bark_r, var_g, _moist = _sep(nt, _out_sock(attr, ("Color",)),
                                  (-720, 120))
    tc = _node(nt, "ShaderNodeTexCoord", (-1100, -260))
    obj = _out_sock(tc, ("Object",))
    n = _noise(nt, obj, 70.0, detail=8.0, roughness=0.72, distortion=0.5,
               loc=(-880, -260))
    col = _ramp(nt, _out_sock(n, ("Fac",)), [
        (0.25, BARK_DARK),
        (0.55, BARK_BROWN),
        (0.82, (0.13, 0.078, 0.040)),
    ], loc=(-660, -60))
    col = _hue_value(nt, col.outputs[0],
                     _map_range(nt, var_g, 0.0, 1.0, 0.82, 1.18,
                                loc=(-660, -300)),
                     loc=(-420, 60))
    pr = _principled(nt, (180, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.88)
    _set(pr, ("Specular IOR Level", "Specular"), 0.18)
    bump = _node(nt, "ShaderNodeBump", (40, -300))
    _set(bump, ("Strength",), 0.50)
    _set(bump, ("Distance",), 0.0030)
    h = _out_sock(n, ("Fac",))
    if h is not None:
        nt.links.new(h, _sock(bump, ("Height",)))
    nrm = _out_sock(bump, ("Normal",))
    if nrm is not None:
        nt.links.new(nrm, _sock(pr, ("Normal",)))
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_needle():
    mat, nt, out = _new_material("moss_needle")
    attr = _attr(nt, "info", (-900, 120))
    tint_r, age_g, _b = _sep(nt, _out_sock(attr, ("Color",)), (-720, 120))
    col = _mixrgb(nt, "MIX", age_g, (0.085, 0.090, 0.028), NEEDLE_TAN,
                  loc=(-460, 160))
    oi = _node(nt, "ShaderNodeObjectInfo", (-900, -240))
    var = _map_range(nt, _out_sock(oi, ("Random",)), 0.0, 1.0, 0.82, 1.18,
                     loc=(-660, -240))
    lvar = _map_range(nt, tint_r, 0.0, 1.0, 0.85, 1.15, loc=(-660, -80))
    v = _math(nt, "MULTIPLY", var, lvar, loc=(-460, -160))
    col = _hue_value(nt, col.outputs[0], v, loc=(-220, 160))
    pr = _principled(nt, (180, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.56)
    _set(pr, ("Specular IOR Level", "Specular"), 0.22)
    _try_set(pr, ("Sheen Weight", "Sheen"), 0.10)
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_dry_leaf():
    mat, nt, out = _new_material("moss_dry_leaf")
    attr = _attr(nt, "info", (-950, 140))
    tint_r, age_g, mid_b = _sep(nt, _out_sock(attr, ("Color",)),
                                (-760, 140))
    col = _mixrgb(nt, "MIX", age_g, DRY_TAN, DRY_BROWN, loc=(-500, 180))
    oi = _node(nt, "ShaderNodeObjectInfo", (-950, -240))
    var = _map_range(nt, _out_sock(oi, ("Random",)), 0.0, 1.0, 0.84, 1.16,
                     loc=(-700, -240))
    lvar = _map_range(nt, tint_r, 0.0, 1.0, 0.82, 1.18, loc=(-700, -100))
    v = _math(nt, "MULTIPLY", var, lvar, loc=(-500, -180))
    col = _hue_value(nt, col.outputs[0], v, loc=(-240, 180))
    mid_f = _math(nt, "MULTIPLY", mid_b, 0.50, loc=(-500, -60), clamp=True)
    col = _mixrgb(nt, "MIX", mid_f, col, (0.035, 0.018, 0.008),
                  loc=(0, 180)).outputs[0]
    pr = _principled(nt, (280, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.62)
    _set(pr, ("Specular IOR Level", "Specular"), 0.24)
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_twig():
    mat, nt, out = _new_material("moss_twig")
    attr = _attr(nt, "info", (-900, 120))
    _tint_r, age_g, _b = _sep(nt, _out_sock(attr, ("Color",)), (-720, 120))
    tc = _node(nt, "ShaderNodeTexCoord", (-1100, -260))
    n = _noise(nt, _out_sock(tc, ("Object",)), 320.0, detail=6.0,
               roughness=0.7, distortion=0.2, loc=(-880, -260))
    col = _ramp(nt, _out_sock(n, ("Fac",)), [
        (0.25, TWIG_DARK),
        (0.55, TWIG_BROWN),
        (0.85, (0.14, 0.105, 0.070)),
    ], loc=(-640, -40))
    col = _hue_value(nt, col.outputs[0],
                     _map_range(nt, age_g, 0.0, 1.0, 0.88, 1.12,
                                loc=(-660, -300)),
                     loc=(-400, 80))
    pr = _principled(nt, (180, 160))
    _link(nt, col, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.84)
    _set(pr, ("Specular IOR Level", "Specular"), 0.20)
    bump = _node(nt, "ShaderNodeBump", (40, -300))
    _set(bump, ("Strength",), 0.40)
    _set(bump, ("Distance",), 0.0018)
    h = _out_sock(n, ("Fac",))
    if h is not None:
        nt.links.new(h, _sock(bump, ("Height",)))
    nrm = _out_sock(bump, ("Normal",))
    if nrm is not None:
        nt.links.new(nrm, _sock(pr, ("Normal",)))
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_dew():
    """Clear water drop: pure Glass, IOR 1.333, roughness 0, no emission."""
    mat, nt, out = _new_material("moss_dew")
    glass = _node(nt, "ShaderNodeBsdfGlass", (160, 120))
    _set(glass, ("Color",), (1.0, 1.0, 1.0, 1.0))
    _set(glass, ("IOR",), 1.333)
    _set(glass, ("Roughness",), 0.0)
    try:
        glass.distribution = "GGX"
    except Exception:
        pass
    nt.links.new(_out_sock(glass, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_trunk():
    """Distant blurred tree trunk: dark vertical bark shape."""
    mat, nt, out = _new_material("moss_trunk")
    tc = _node(nt, "ShaderNodeTexCoord", (-1100, -260))
    obj = _out_sock(tc, ("Object",))
    n = _noise(nt, obj, 9.0, detail=4.0, roughness=0.7, distortion=0.25,
               loc=(-880, -260))
    col = _ramp(nt, _out_sock(n, ("Fac",)), [
        (0.25, TRUNK_DARK),
        (0.60, (0.032, 0.026, 0.018)),
        (0.85, TRUNK_BROWN),
    ], loc=(-640, -40))
    pr = _principled(nt, (180, 160))
    _link(nt, col.outputs[0], _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.92)
    _set(pr, ("Specular IOR Level", "Specular"), 0.08)
    bump = _node(nt, "ShaderNodeBump", (40, -300))
    _set(bump, ("Strength",), 0.35)
    _set(bump, ("Distance",), 0.06)
    h = _out_sock(n, ("Fac",))
    if h is not None:
        nt.links.new(h, _sock(bump, ("Height",)))
    nrm = _out_sock(bump, ("Normal",))
    if nrm is not None:
        nt.links.new(nrm, _sock(pr, ("Normal",)))
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


def make_floor():
    """Soft green forest floor to 30 m with sunlit warm/green patches."""
    mat, nt, out = _new_material("moss_floor")
    geo = _node(nt, "ShaderNodeNewGeometry", (-1200, 120))
    pos = _out_sock(geo, ("Position",))
    n1 = _noise(nt, pos, 0.11, detail=4.0, roughness=0.55, distortion=0.3,
                loc=(-980, 260))
    n2 = _noise(nt, pos, 0.45, detail=3.0, roughness=0.6, distortion=0.2,
                loc=(-980, -80))
    f1 = _out_sock(n1, ("Fac",))
    col = _ramp(nt, f1, [
        (0.25, FLOOR_DARK),
        (0.50, FLOOR_MID),
        (0.72, (0.095, 0.140, 0.045)),
        (0.90, FLOOR_WARM),
    ], loc=(-720, 180))
    f2 = _map_range(nt, _out_sock(n2, ("Fac",)), 0.45, 0.75, 0.78, 1.22,
                    loc=(-720, -200))
    col2 = _hue_value(nt, col.outputs[0], f2, loc=(-420, 120))
    pr = _principled(nt, (180, 160))
    _link(nt, col2, _sock(pr, ("Base Color",)))
    _set(pr, ("Roughness",), 0.95)
    _set(pr, ("Specular IOR Level", "Specular"), 0.05)
    nt.links.new(_out_sock(pr, ("BSDF",)), out.inputs["Surface"])
    return mat


# ----------------------------------------------------------------------------
# World: directional sunlit-gap sky/backdrop + soft cool sky lighting
# ----------------------------------------------------------------------------
def build_world(grey=False):
    world = bpy.data.worlds.new("MossWorld")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (1100, 80)
    if grey:
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.name = "Background"
        bg.inputs[0].default_value = (0.18, 0.18, 0.18, 1.0)
        bg.inputs[1].default_value = 1.0
        nt.links.new(bg.outputs[0], out.inputs[0])
        return world

    # world-space view direction (not screen space): Generated in a world
    # shader is the ray direction; normalise for safety.
    tc = _node(nt, "ShaderNodeTexCoord", (-2200, 260))
    gen = _out_sock(tc, ("Generated",))
    if gen is None:
        gen = _out_sock(tc, ("Window",))
    vn = _node(nt, "ShaderNodeVectorMath", (-2000, 260),
               operation="NORMALIZE")
    nt.links.new(gen, vn.inputs[0])
    dirv = _out_sock(vn, ("Vector",))
    dx, dy, dz = _sep(nt, dirv, (-1800, 260))

    # elevation gradient: dark low -> warm gold horizon -> pale gold-green
    # gaps -> soft green -> cool sky
    elev_ramp = _ramp(nt, dz, [
        (-0.25, (0.018, 0.035, 0.012)),
        (0.00, (0.34, 0.30, 0.10)),
        (0.08, (0.46, 0.45, 0.16)),
        (0.20, (0.30, 0.40, 0.13)),
        (0.45, (0.10, 0.18, 0.10)),
        (0.85, (0.11, 0.19, 0.23)),
    ], loc=(-1500, 360))
    col = _out_sock(elev_ramp, ("Color",))

    # warm glow toward the low sun (ahead-left): sunlit gap between trunks
    dotn = _node(nt, "ShaderNodeVectorMath", (-1500, -260),
                 operation="DOT_PRODUCT")
    nt.links.new(dirv, dotn.inputs[0])
    try:
        dotn.inputs[1].default_value = tuple(ms_sun_dir())
    except Exception:
        pass
    dotv = _out_sock(dotn, ("Value",))
    glow = _map_range(nt, dotv, 0.35, 0.95, 0.0, 1.0, loc=(-1280, -260))
    glow2 = _math(nt, "POWER", glow, 2.2, loc=(-1080, -260))
    glow3 = _math(nt, "MULTIPLY", glow2, 0.72, loc=(-880, -260),
                  clamp=True)
    col = _mixrgb(nt, "MIX", glow3, col, (0.82, 0.62, 0.24),
                  loc=(-600, 260)).outputs[0]

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.name = "MossBackdrop"
    bg_cam.location = (750, 160)
    _link(nt, col, _sock(bg_cam, ("Color",)))
    _set(bg_cam, ("Strength",), 1.0)

    # soft cool sky lighting for non-camera rays (not visible to camera)
    bg_sky = nt.nodes.new("ShaderNodeBackground")
    bg_sky.name = "MossSky"
    bg_sky.location = (750, -120)
    bg_sky.inputs[0].default_value = (0.085, 0.135, 0.175, 1.0)
    bg_sky.inputs[1].default_value = 1.55
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (500, -340)
    is_cam = _out_sock(lp, ("Is Camera Ray",))
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (900, 20)
    _link(nt, is_cam, mix.inputs[0])
    nt.links.new(bg_sky.outputs[0], mix.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return world


def ms_sun_dir():
    """path.SUN_DIR without importing path into materials at module import."""
    import math
    el = math.radians(7.0)
    az = math.radians(8.0)
    return (-math.sin(az) * math.cos(el),
            math.cos(az) * math.cos(el),
            math.sin(el))


# ----------------------------------------------------------------------------
# Public
# ----------------------------------------------------------------------------
def build_materials(hero_net_image=None):
    """Create and return all beat-4 materials keyed by mesh mat_keys."""
    return {
        "leaf": make_leaf(),
        "hero_leaf": make_hero_leaf(hero_net_image),
        "stem": make_stem(),
        "stalk": make_stalk(),
        "capsule": make_capsule(),
        "ground": make_ground(),
        "bark": make_bark(),
        "needle": make_needle(),
        "dry_leaf": make_dry_leaf(),
        "twig": make_twig(),
        "dew": make_dew(),
        "trunk": make_trunk(),
        "floor": make_floor(),
    }
