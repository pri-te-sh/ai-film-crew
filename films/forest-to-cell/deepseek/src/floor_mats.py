"""Materials, fog, world and lights for the forest floor scene (Cycles 5.2).

All colours scene-linear.  Fog is mixed only on camera rays (Light Path Is
Camera Ray) and warm toward the sun.  Every material gets
`mat.cycles.emission_sampling = 'NONE'` (required for the fog emission and
any emission layers; otherwise the GPU can stall for minutes).
"""

from __future__ import annotations

import math

import bpy

import forest_valley as fv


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


def _out(node, names):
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
    return node.outputs[0]


def _val(node):
    """Value output of a Vector Math node (Value socket, index 1)."""
    try:
        s = node.outputs.get("Value")
    except Exception:
        s = None
    if s is None and len(node.outputs) > 1:
        s = node.outputs[1]
    if s is None:
        s = node.outputs[0]
    return s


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


def _node(nt, kind, loc=(0, 0), **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def _math(nt, op, a=None, b=None, c=None, loc=(0, 0), clamp=False):
    n = _node(nt, "ShaderNodeMath", loc, operation=op, use_clamp=clamp)
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        _link(nt, v, n.inputs[i])
    return n.outputs[0]


def _mixrgb(nt, blend, fac, c1, c2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMixRGB", loc, blend_type=blend)
    _link(nt, fac, n.inputs[0])
    _link(nt, c1, n.inputs[1])
    _link(nt, c2, n.inputs[2])
    return n


def _mix_shader(nt, fac, sh1, sh2, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMixShader", loc)
    _link(nt, fac, n.inputs[0])
    nt.links.new(sh1, n.inputs[1])
    nt.links.new(sh2, n.inputs[2])
    return n


def _map_range(nt, value, fmin, fmax, tmin, tmax, loc=(0, 0)):
    n = _node(nt, "ShaderNodeMapRange", loc)
    n.clamp = True
    n.interpolation_type = "LINEAR"
    _link(nt, value, n.inputs[0])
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
    r0, g0, b0 = stops[0][1]
    cr.elements[0].color = (r0, g0, b0, 1.0)
    for pos, col in stops[1:]:
        el = cr.elements.new(pos)
        el.color = (col[0], col[1], col[2], 1.0)
    if fac_socket is not None:
        _link(nt, fac_socket, n.inputs[0])
    return n


def _new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    return m, nt, out


def _vcol(nt, layer="Col", loc=(-800, 120)):
    n = _node(nt, "ShaderNodeAttribute", loc)
    n.attribute_type = "GEOMETRY"
    n.attribute_name = layer
    return n


def _noise(nt, vector, scale, detail=4.0, rough=0.6, loc=(-700, -240)):
    n = _node(nt, "ShaderNodeTexNoise", loc)
    if vector is not None:
        nt.links.new(vector, _sock(n, ("Vector",)))
    _set(n, ("Scale",), scale)
    _set(n, ("Detail",), detail)
    _set(n, ("Roughness",), rough)
    return n


def _bump(nt, bsdf, height_socket, strength=0.3, dist=0.05,
          loc=(-100, -280)):
    b = _node(nt, "ShaderNodeBump", loc)
    _set(b, ("Strength",), strength)
    _set(b, ("Distance",), dist)
    _link(nt, height_socket, _sock(b, ("Height",)))
    _link(nt, _out(b, ("Normal",)), _sock(bsdf, ("Normal",)))
    return b


def _simple_vcol_mat(name, rough=0.9, spec=0.15, bump_scale=None,
                     bump_strength=0.3, bump_dist=0.05,
                     translucent=0.0):
    m, nt, out = _new_mat(name)
    vc = _vcol(nt)
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (120, 120))
    _link(nt, _out(vc, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), rough)
    _set(bsdf, ("Specular IOR Level", "Specular"), spec)
    if bump_scale is not None:
        tc = _node(nt, "ShaderNodeTexCoord", (-1000, -300))
        n = _noise(nt, _out(tc, ("Object",)), bump_scale,
                   detail=5.0, rough=0.65)
        _bump(nt, bsdf, _out(n, ("Factor", "Fac")), bump_strength, bump_dist)
    if translucent > 0.0:
        tr = _node(nt, "ShaderNodeBsdfTranslucent", (120, -180))
        _link(nt, _out(vc, ("Color",)), _sock(tr, ("Color",)))
        mx = _mix_shader(nt, translucent, _out(bsdf, ("BSDF",)),
                         _out(tr, ("BSDF",)), loc=(420, 0))
        nt.links.new(_out(mx, ("Shader",)), out.inputs["Surface"])
    else:
        nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _ground_mat():
    m, nt, out = _new_mat("FloorGround")
    vc = _vcol(nt, "Col", (-1000, 160))
    geo = _node(nt, "ShaderNodeNewGeometry", (-1200, -260))
    pos = _out(geo, ("Position",))
    ramp_tint = _mixrgb(nt, "MULTIPLY", 1.0, _out(vc, ("Color",)),
                        _mixrgb(nt, "MIX", 0.5, (0.68, 0.68, 0.68),
                                (1.16, 1.16, 1.16), loc=(-520, 220)).outputs[0],
                        loc=(-300, 160))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (120, 160))
    _link(nt, _out(ramp_tint, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.94)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.12)
    n_med = _noise(nt, pos, 11.0, detail=5.0, rough=0.72, loc=(-700, -360))
    n2 = _noise(nt, pos, 38.0, detail=5.0, rough=0.72, loc=(-700, -540))
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", _out(n_med, ("Factor", "Fac")), 0.45,
                    loc=(-420, -260)),
              _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.55,
                    loc=(-420, -460)),
              loc=(-220, -340))
    _bump(nt, bsdf, h, 0.80, 0.035)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _stone_mat():
    m, nt, out = _new_mat("FloorStone")
    vc = _vcol(nt, "Col", (-1000, 160))
    geo = _node(nt, "ShaderNodeNewGeometry", (-1100, -240))
    pos = _out(geo, ("Position",))
    n = _noise(nt, pos, 11.0, detail=5.0, rough=0.72, loc=(-880, -240))
    nf = _noise(nt, pos, 42.0, detail=5.0, rough=0.74, loc=(-880, -420))
    dark = _mixrgb(nt, "MULTIPLY", 1.0, _out(vc, ("Color",)),
                   (0.42, 0.40, 0.38), loc=(-700, 160))
    nz = _node(nt, "ShaderNodeSeparateXYZ", (-1100, -440))
    nt.links.new(_out(geo, ("Normal",)), nz.inputs[0])
    up = _math(nt, "MAXIMUM", nz.outputs[2], 0.0, loc=(-880, -440))
    moss_f = _math(nt, "MULTIPLY", up, 1.15, loc=(-700, -440), clamp=True)
    moss_f = _math(nt, "MULTIPLY", moss_f,
                   _math(nt, "MULTIPLY", _out(n, ("Factor", "Fac")), 1.9,
                         loc=(-700, -260)),
                   loc=(-520, -380), clamp=True)
    moss_f = _math(nt, "MINIMUM", moss_f, 0.72, loc=(-360, -380))
    col = _mixrgb(nt, "MIX", moss_f, _out(dark, ("Color",)),
                  (0.026, 0.058, 0.017), loc=(-200, 140))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (160, 140))
    _link(nt, col.outputs[0], _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.95)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.10)
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", _out(n, ("Factor", "Fac")), 0.55,
                    loc=(-420, -240)),
              _math(nt, "MULTIPLY", _out(nf, ("Factor", "Fac")), 0.45,
                    loc=(-420, -420)), loc=(-240, -320))
    _bump(nt, bsdf, h, 0.80, 0.04)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _tree_needle_mat():
    m, nt, out = _new_mat("FloorTreeNeedles")
    vc = _vcol(nt, "Col", (-800, 160))
    oi = _node(nt, "ShaderNodeObjectInfo", (-800, -120))
    mixed = _mixrgb(nt, "MULTIPLY", 1.0, _out(vc, ("Color",)),
                    _out(oi, ("Color",)), loc=(-480, 120))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (100, 180))
    _link(nt, _out(mixed, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.62)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.26)
    tr = _node(nt, "ShaderNodeBsdfTranslucent", (100, -160))
    _link(nt, _out(mixed, ("Color",)), _sock(tr, ("Color",)))
    mx = _mix_shader(nt, 0.62, _out(bsdf, ("BSDF",)),
                     _out(tr, ("BSDF",)), loc=(420, 0))
    nt.links.new(_out(mx, ("Shader",)), out.inputs["Surface"])
    return m


def _tree_bark_mat():
    """Old conifer bark: long narrow vertical plates (noise stretched 8:1)."""
    m, nt, out = _new_mat("FloorTreeBark")
    vc = _vcol(nt, "Col", (-900, 160))
    geo = _node(nt, "ShaderNodeNewGeometry", (-1100, -180))
    pos = _out(geo, ("Position",))
    mp = _node(nt, "ShaderNodeMapping", (-900, -180))
    _link(nt, pos, _sock(mp, ("Vector",)))
    try:
        mp.inputs["Scale"].default_value = (1.0, 1.0, 0.125)
    except Exception:
        pass
    n1 = _noise(nt, _out(mp, ("Vector",)), 21.0, detail=4.0, rough=0.55,
                loc=(-680, -180))
    n2 = _noise(nt, _out(mp, ("Vector",)), 52.0, detail=4.0, rough=0.55,
                loc=(-680, -360))
    nf = _math(nt, "ADD",
               _math(nt, "MULTIPLY", _out(n1, ("Factor", "Fac")), 0.62,
                     loc=(-460, -180)),
               _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.38,
                     loc=(-460, -340)), loc=(-280, -260))
    plate = _ramp(nt, nf, [
        (0.22, (0.040, 0.030, 0.022)),
        (0.46, (0.085, 0.066, 0.049)),
        (0.66, (0.135, 0.100, 0.068)),
        (0.90, (0.185, 0.135, 0.088)),
    ], loc=(-80, -220))
    nvar = _noise(nt, pos, 4.0, detail=3.0, rough=0.55, loc=(-680, 220))
    varf = _map_range(nt, _out(nvar, ("Factor", "Fac")), 0.35, 0.70,
                      0.0, 1.0, loc=(-460, 220))
    hue_col = _mixrgb(nt, "MIX", varf, (0.105, 0.098, 0.086),
                      (0.165, 0.108, 0.070), loc=(-220, 140))
    col = _mixrgb(nt, "MULTIPLY", 1.0, _out(plate, ("Color",)),
                  _out(hue_col, ("Color",)), loc=(40, -80))
    col = _mixrgb(nt, "MIX", 0.22, _out(col, ("Color",)),
                  _out(vc, ("Color",)), loc=(180, 20))
    # little moss green on the lower/upper side near the foot
    sepz = _node(nt, "ShaderNodeSeparateXYZ", (-680, 420))
    _link(nt, pos, sepz.inputs[0])
    lowf = _map_range(nt, sepz.outputs[2], 2.8, 0.5, 0.0, 1.0,
                      loc=(-460, 420))
    nm = _noise(nt, pos, 7.0, detail=4.0, rough=0.6, loc=(-680, 560))
    mos = _map_range(nt, _out(nm, ("Factor", "Fac")), 0.60, 0.78,
                     0.0, 0.55, loc=(-460, 560))
    mos = _math(nt, "MULTIPLY", mos, lowf, loc=(-240, 480), clamp=True)
    col = _mixrgb(nt, "MIX", mos, _out(col, ("Color",)),
                  (0.030, 0.060, 0.021), loc=(300, 120))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (500, 140))
    _link(nt, _out(col, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.94)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.12)
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", nf, 0.72, loc=(80, -360)),
              _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.28,
                    loc=(80, -480)), loc=(240, -400))
    _bump(nt, bsdf, h, 0.55, 0.05)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _log_bark_mat():
    """Brown-grey/red-brown log bark, long plates along the log (no Voronoi)."""
    m, nt, out = _new_mat("FloorLogBark")
    geo = _node(nt, "ShaderNodeNewGeometry", (-1200, -260))
    pos = _out(geo, ("Position",))
    mp = _node(nt, "ShaderNodeMapping", (-1000, -260))
    _link(nt, pos, _sock(mp, ("Vector",)))
    try:
        # compress along log x -> 8:1 long narrow plates along the log
        mp.inputs["Scale"].default_value = (0.125, 1.0, 1.0)
    except Exception:
        pass
    n1 = _noise(nt, _out(mp, ("Vector",)), 22.0, detail=4.0, rough=0.55,
                loc=(-780, -260))
    n2 = _noise(nt, _out(mp, ("Vector",)), 54.0, detail=4.0, rough=0.55,
                loc=(-780, -440))
    nf = _math(nt, "ADD",
               _math(nt, "MULTIPLY", _out(n1, ("Factor", "Fac")), 0.62,
                     loc=(-560, -260)),
               _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.38,
                     loc=(-560, -420)), loc=(-380, -340))
    plate = _ramp(nt, nf, [
        (0.22, (0.042, 0.031, 0.023)),
        (0.46, (0.090, 0.068, 0.049)),
        (0.65, (0.145, 0.108, 0.072)),
        (0.88, (0.190, 0.140, 0.092)),
    ], loc=(-180, -300))
    nvar = _noise(nt, pos, 3.2, detail=3.0, rough=0.55, loc=(-780, 140))
    varf = _map_range(nt, _out(nvar, ("Factor", "Fac")), 0.35, 0.70,
                      0.0, 1.0, loc=(-560, 140))
    hue_col = _mixrgb(nt, "MIX", varf, (0.100, 0.092, 0.080),
                      (0.160, 0.105, 0.068), loc=(-320, 60))
    col = _mixrgb(nt, "MULTIPLY", 1.0, _out(plate, ("Color",)),
                  _out(hue_col, ("Color",)), loc=(-60, -160))
    # a little moss green on the upper side
    sepz = _node(nt, "ShaderNodeSeparateXYZ", (-780, 360))
    _link(nt, pos, sepz.inputs[0])
    upf = _map_range(nt, sepz.outputs[2], -0.40, -0.12, 0.0, 1.0,
                     loc=(-560, 360))
    nm = _noise(nt, pos, 8.0, detail=4.0, rough=0.6, loc=(-780, 500))
    mos = _map_range(nt, _out(nm, ("Factor", "Fac")), 0.58, 0.76,
                     0.0, 0.50, loc=(-560, 500))
    mos = _math(nt, "MULTIPLY", mos, upf, loc=(-340, 420), clamp=True)
    col = _mixrgb(nt, "MIX", mos, _out(col, ("Color",)),
                  (0.030, 0.060, 0.021), loc=(120, 120))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (320, 140))
    _link(nt, _out(col, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.93)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.13)
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", nf, 0.72, loc=(-80, -420)),
              _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.28,
                    loc=(-80, -540)), loc=(80, -460))
    _bump(nt, bsdf, h, 0.62, 0.055)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _branch_bark_mat():
    """Same bark as the log, scaled to fallen branches (local X grain)."""
    m, nt, out = _new_mat("FloorBranchBark")
    tc = _node(nt, "ShaderNodeTexCoord", (-1200, -260))
    mp = _node(nt, "ShaderNodeMapping", (-1000, -260))
    _link(nt, _out(tc, ("Object",)), _sock(mp, ("Vector",)))
    try:
        mp.inputs["Scale"].default_value = (0.28, 2.2, 2.2)
    except Exception:
        pass
    n1 = _noise(nt, _out(mp, ("Vector",)), 22.0, detail=4.0, rough=0.55,
                loc=(-780, -260))
    n2 = _noise(nt, _out(mp, ("Vector",)), 54.0, detail=4.0, rough=0.55,
                loc=(-780, -440))
    nf = _math(nt, "ADD",
               _math(nt, "MULTIPLY", _out(n1, ("Factor", "Fac")), 0.62,
                     loc=(-560, -260)),
               _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.38,
                     loc=(-560, -420)), loc=(-380, -340))
    plate = _ramp(nt, nf, [
        (0.22, (0.042, 0.031, 0.023)),
        (0.46, (0.090, 0.068, 0.049)),
        (0.65, (0.145, 0.108, 0.072)),
        (0.88, (0.190, 0.140, 0.092)),
    ], loc=(-180, -300))
    nvar = _noise(nt, _out(tc, ("Object",)), 9.0, detail=3.0, rough=0.55,
                  loc=(-780, 140))
    varf = _map_range(nt, _out(nvar, ("Factor", "Fac")), 0.35, 0.70,
                       0.0, 1.0, loc=(-560, 140))
    hue_col = _mixrgb(nt, "MIX", varf, (0.100, 0.092, 0.080),
                      (0.160, 0.105, 0.068), loc=(-320, 60))
    col = _mixrgb(nt, "MULTIPLY", 1.0, _out(plate, ("Color",)),
                  _out(hue_col, ("Color",)), loc=(-60, -160))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (320, 140))
    _link(nt, _out(col, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.93)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.13)
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", nf, 0.72, loc=(-80, -420)),
              _math(nt, "MULTIPLY", _out(n2, ("Factor", "Fac")), 0.28,
                    loc=(-80, -540)), loc=(80, -460))
    _bump(nt, bsdf, h, 0.62, 0.012)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _log_moss_mat():
    """Dark rough moss substrate on the trunk top (no bright flat green)."""
    m, nt, out = _new_mat("FloorLogMoss")
    vc = _vcol(nt, "Col", (-1000, 160))
    geo = _node(nt, "ShaderNodeNewGeometry", (-1200, -260))
    pos = _out(geo, ("Position",))
    n = _noise(nt, pos, 30.0, detail=6.0, rough=0.74, loc=(-1000, -260))
    nf = _noise(nt, pos, 95.0, detail=5.0, rough=0.72, loc=(-1000, -480))
    col = _mixrgb(nt, "MIX", 0.66, _out(vc, ("Color",)),
                  (0.018, 0.040, 0.011), loc=(-400, 140))
    col = _mixrgb(nt, "MULTIPLY", 1.0, _out(col, ("Color",)),
                  _mixrgb(nt, "MIX", 0.55, (0.50, 0.50, 0.50),
                          (1.10, 1.10, 1.10), loc=(-420, -120)).outputs[0],
                  loc=(-180, 80))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (160, 140))
    _link(nt, _out(col, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.97)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.06)
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", _out(n, ("Factor", "Fac")), 0.45,
                    loc=(-420, -260)),
              _math(nt, "MULTIPLY", _out(nf, ("Factor", "Fac")), 0.55,
                    loc=(-420, -440)), loc=(-240, -340))
    _bump(nt, bsdf, h, 1.0, 0.045)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _log_wood_mat():
    m, nt, out = _new_mat("FloorLogWood")
    vc = _vcol(nt, "Col", (-900, 160))
    tc = _node(nt, "ShaderNodeTexCoord", (-900, -260))
    n = _noise(nt, _out(tc, ("Object",)), 20.0, detail=6.0, rough=0.72,
               loc=(-700, -260))
    col = _mixrgb(nt, "MIX", 0.45, _out(vc, ("Color",)),
                  (0.045, 0.030, 0.018), loc=(-320, 140))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (160, 140))
    _link(nt, _out(col, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.86)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.14)
    _bump(nt, bsdf, _out(n, ("Factor", "Fac")), 0.50, 0.03)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _rotten_wood_mat():
    """Dark brown rough rotten wood, softly cracked (no stripes)."""
    m, nt, out = _new_mat("FloorRottenWood")
    vc = _vcol(nt, "Col", (-1000, 160))
    tc = _node(nt, "ShaderNodeTexCoord", (-1200, -260))
    mp = _node(nt, "ShaderNodeMapping", (-1020, -260))
    _link(nt, _out(tc, ("Object",)), _sock(mp, ("Vector",)))
    try:
        mp.inputs["Scale"].default_value = (1.0, 1.0, 1.8)
    except Exception:
        pass
    vor = _node(nt, "ShaderNodeTexVoronoi", (-820, -260),
                voronoi_dimensions="3D", feature="DISTANCE_TO_EDGE",
                distance="EUCLIDEAN")
    nt.links.new(_out(mp, ("Vector",)), _sock(vor, ("Vector",)))
    _set(vor, ("Scale",), 26.0)
    try:
        vor.inputs["Randomness"].default_value = 0.92
    except Exception:
        pass
    vdist = _out(vor, ("Distance",))
    crack = _map_range(nt, vdist, 0.0, 0.10, 1.0, 0.0, loc=(-600, -260))
    n = _noise(nt, _out(mp, ("Vector",)), 38.0, detail=6.0, rough=0.75,
               loc=(-600, -500))
    base = _ramp(nt, _out(n, ("Factor", "Fac")), [
        (0.22, (0.022, 0.014, 0.009)),
        (0.55, (0.046, 0.029, 0.017)),
        (0.86, (0.070, 0.044, 0.026)),
    ], loc=(-360, -400))
    col = _mixrgb(nt, "MIX", _math(nt, "MULTIPLY", crack, 0.62,
                                   loc=(-600, -160)),
                  _out(base, ("Color",)), (0.008, 0.006, 0.004),
                  loc=(-140, -220))
    col = _mixrgb(nt, "MULTIPLY", 1.0, _out(col, ("Color",)),
                  _out(vc, ("Color",)), loc=(40, -120))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (240, 140))
    _link(nt, _out(col, ("Color",)), _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.97)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.07)
    h = _math(nt, "ADD",
              _math(nt, "MULTIPLY", crack, 0.55, loc=(-20, -380)),
              _math(nt, "MULTIPLY", _out(n, ("Factor", "Fac")), 0.45,
                    loc=(-20, -500)), loc=(140, -420))
    _bump(nt, bsdf, h, 0.70, 0.025)
    nt.links.new(_out(bsdf, ("BSDF",)), out.inputs["Surface"])
    return m


def _fern_leaf_mat():
    """Thin translucent fern blades: RGB ~0.10,0.22,0.03, yellow-green glow."""
    m, nt, out = _new_mat("FloorFernLeaf")
    vc = _vcol(nt, "Col", (-900, 160))
    base = _out(vc, ("Color",))
    bsdf = _node(nt, "ShaderNodeBsdfPrincipled", (120, 180))
    _link(nt, base, _sock(bsdf, ("Base Color",)))
    _set(bsdf, ("Roughness",), 0.50)
    _set(bsdf, ("Specular IOR Level", "Specular"), 0.22)
    # translucent glow: brighter yellow-green, strongly backlit
    trans_col = _mixrgb(nt, "MIX", 0.55, _out(vc, ("Color",)),
                        (0.30, 0.46, 0.055), loc=(-400, -180))
    tr = _node(nt, "ShaderNodeBsdfTranslucent", (120, -180))
    _link(nt, _out(trans_col, ("Color",)), _sock(tr, ("Color",)))
    mx = _mix_shader(nt, 0.74, _out(bsdf, ("BSDF",)),
                     _out(tr, ("BSDF",)), loc=(420, 0))
    nt.links.new(_out(mx, ("Shader",)), out.inputs["Surface"])
    return m


def make_floor_materials():
    mats = {
        "floor_ground": _ground_mat(),
        "stone": _stone_mat(),
        "tree_needle": _tree_needle_mat(),
        "tree_bark": _tree_bark_mat(),
        "moss_carpet": _simple_vcol_mat("FloorMossCarpet", 0.92, 0.10,
                                        bump_scale=55.0, bump_strength=0.90,
                                        bump_dist=0.035),
        "log_moss": _log_moss_mat(),
        "log_bark": _log_bark_mat(),
        "branch_bark": _branch_bark_mat(),
        "log_wood": _log_wood_mat(),
        "rotten_wood": _rotten_wood_mat(),
        "litter_needle": _simple_vcol_mat("FloorLitterNeedle", 0.72, 0.18,
                                          translucent=0.10),
        "litter_twig": _simple_vcol_mat("FloorLitterTwig", 0.86, 0.14,
                                        bump_scale=90.0, bump_strength=0.25,
                                        bump_dist=0.01),
        "litter_cone": _simple_vcol_mat("FloorLitterCone", 0.82, 0.16,
                                        bump_scale=70.0, bump_strength=0.35,
                                        bump_dist=0.012),
        "litter_leaf": _simple_vcol_mat("FloorLitterLeaf", 0.62, 0.22,
                                        translucent=0.12),
        "litter_root": _simple_vcol_mat("FloorLitterRoot", 0.86, 0.14,
                                        bump_scale=55.0, bump_strength=0.3,
                                        bump_dist=0.02),
        "fern_leaf": _fern_leaf_mat(),
        "fern_stem": _simple_vcol_mat("FloorFernStem", 0.68, 0.16),
    }
    return mats


# ----------------------------------------------------------------------------
# Fog group (camera rays only) + wrapper
# ----------------------------------------------------------------------------
def make_fog_group():
    ng = bpy.data.node_groups.new("FloorFog", "ShaderNodeTree")
    for nm in ("CamX", "CamY", "CamZ", "Time"):
        ng.interface.new_socket(name=nm, in_out="INPUT",
                                socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="FogFactor", in_out="OUTPUT",
                            socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="HazeColor", in_out="OUTPUT",
                            socket_type="NodeSocketColor")
    ng.interface.new_socket(name="MistGain", in_out="INPUT",
                            socket_type="NodeSocketColor")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    geo = ng.nodes.new("ShaderNodeNewGeometry")
    pos = _out(geo, ("Position",))
    cam = ng.nodes.new("ShaderNodeCombineXYZ")
    ng.links.new(gin.outputs["CamX"], cam.inputs[0])
    ng.links.new(gin.outputs["CamY"], cam.inputs[1])
    ng.links.new(gin.outputs["CamZ"], cam.inputs[2])
    ray = _node(ng, "ShaderNodeVectorMath", operation="SUBTRACT")
    ng.links.new(pos, ray.inputs[0])
    ng.links.new(_out(cam, ("Vector",)), ray.inputs[1])
    L = _node(ng, "ShaderNodeVectorMath", operation="LENGTH")
    ng.links.new(_out(ray, ("Vector",)), L.inputs[0])
    # distance fog: tau = density * L with mild height falloff
    camz = gin.outputs["CamZ"]
    zex = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", camz, 8.0), 0.0)
    hfac = _math(ng, "EXPONENT", _math(ng, "MULTIPLY", zex, -0.122))
    hfac = _math(ng, "MAXIMUM", hfac, 0.10)
    tau = _math(ng, "MULTIPLY",
                _math(ng, "MULTIPLY", _val(L), 0.0175), hfac)
    neg_tau = _math(ng, "MULTIPLY", tau, -1.0, loc=(0, 0))
    tr = _math(ng, "EXPONENT", neg_tau, loc=(0, 0))
    fog = _math(ng, "SUBTRACT", 1.0, tr)
    fog = _math(ng, "MINIMUM", fog, 0.93)
    fog = _math(ng, "MAXIMUM", fog, 0.0)
    lp = ng.nodes.new("ShaderNodeLightPath")
    is_cam = _out(lp, ("Is Camera Ray",))
    fog = _math(ng, "MULTIPLY", fog, is_cam)
    # base directional mist colour (unchanged for frames outside join)
    rdir = _node(ng, "ShaderNodeVectorMath", operation="NORMALIZE")
    ng.links.new(_out(ray, ("Vector",)), rdir.inputs[0])
    dotn = _node(ng, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    ng.links.new(_out(rdir, ("Vector",)), dotn.inputs[0])
    try:
        dotn.inputs[1].default_value = tuple(float(c) for c in fv.SUN_DIR)
    except Exception:
        pass
    cp = _math(ng, "MAXIMUM", _val(dotn), 0.0)
    warm = _math(ng, "POWER", cp, 4.0)
    warm = _math(ng, "MULTIPLY", warm, 0.88)
    warm = _math(ng, "ADD", warm, 0.05)
    warm = _math(ng, "MINIMUM", warm, 1.0)
    sep_r = _node(ng, "ShaderNodeSeparateXYZ")
    ng.links.new(_out(rdir, ("Vector",)), sep_r.inputs[0])
    left_r = _map_range(
        ng, _math(ng, "MULTIPLY", sep_r.outputs[0], -1.0),
        -0.12, 0.22, 0.0, 1.0)
    warm = _math(ng, "MULTIPLY", warm, left_r)
    mc = _mixrgb(ng, "MIX", warm, (0.20, 0.28, 0.36),
                 (0.95, 0.66, 0.33))
    base_col = _out(mc, ("Color",))
    base_op = fog

    # ---- join canopy mist (same as valley render.py / canopy_mist.py) ----
    # frames 258..312, opacity = veil * (1-exp(-L/depth_m)) * wisp,
    # camera rays only, emission sampling NONE, 0 from 312 on.
    frame_t = _math(ng, "ADD",
                    _math(ng, "MULTIPLY", gin.outputs["Time"], 24.0), 1.0)

    def _soft(t):
        t2 = _math(ng, "MULTIPLY", t, t)
        s = _math(ng, "MULTIPLY", t2,
                  _math(ng, "SUBTRACT", 3.0,
                        _math(ng, "MULTIPLY", t, 2.0)))
        return _math(ng, "ADD", _math(ng, "MULTIPLY", t, 0.8),
                     _math(ng, "MULTIPLY", s, 0.2))

    trise = _math(ng, "MULTIPLY",
                   _math(ng, "SUBTRACT", frame_t, 232.0), 1.0 / 36.0,
                   clamp=True)
    tfall = _math(ng, "MULTIPLY",
                   _math(ng, "SUBTRACT", frame_t, 274.0), 1.0 / 38.0,
                   clamp=True)
    srise = _soft(trise)
    sfall = _soft(tfall)
    veil_v = _math(ng, "MULTIPLY",
                   _math(ng, "MULTIPLY", srise, 0.93),
                   _math(ng, "SUBTRACT", 1.0, sfall))
    # drifting 3D world-space wisps (identical to valley fog group)
    psep = _node(ng, "ShaderNodeSeparateXYZ")
    ng.links.new(pos, psep.inputs[0])
    wdx = _math(ng, "MULTIPLY", gin.outputs["Time"], 0.045)
    wdy = _math(ng, "MULTIPLY", gin.outputs["Time"], 0.030)
    wdz = _math(ng, "MULTIPLY", gin.outputs["Time"], 0.012)
    wv = _node(ng, "ShaderNodeCombineXYZ")
    _link(ng, _math(ng, "ADD", psep.outputs[0], wdx), wv.inputs[0])
    _link(ng, _math(ng, "ADD", psep.outputs[1], wdy), wv.inputs[1])
    _link(ng, _math(ng, "ADD", psep.outputs[2], wdz), wv.inputs[2])
    wnoise = _node(ng, "ShaderNodeTexNoise")
    try:
        wnoise.noise_dimensions = "3D"
    except Exception:
        pass
    _set(wnoise, ("Scale",), 0.055)
    _set(wnoise, ("Detail",), 3.0)
    _set(wnoise, ("Roughness",), 0.55)
    _set(wnoise, ("Distortion",), 0.40)
    ng.links.new(_out(wv, ("Vector",)), _sock(wnoise, ("Vector",)))
    wf = _out(wnoise, ("Fac", "Factor"))
    wisp = _math(ng, "MULTIPLY",
                 _math(ng, "SUBTRACT", wf, 0.30), 1.0 / 0.45, clamp=True)
    wisp = _math(ng, "ADD", _math(ng, "MULTIPLY", wisp, 0.15), 0.85)
    depth_v = _math(ng, "SUBTRACT", 70.0,
                    _math(ng, "MULTIPLY", srise, 65.0))
    depth_v = _math(ng, "ADD", depth_v,
                    _math(ng, "MULTIPLY", sfall, 35.0))
    depth_arg = _math(ng, "DIVIDE",
                      _math(ng, "MULTIPLY", _val(L), -1.0), depth_v)
    depth = _math(ng, "SUBTRACT", 1.0,
                  _math(ng, "EXPONENT", depth_arg))
    join_op = _math(ng, "MULTIPLY",
                    _math(ng, "MULTIPLY", veil_v, depth), wisp)
    join_op = _math(ng, "MAXIMUM", join_op, 0.0)
    join_op = _math(ng, "MULTIPLY", join_op, _out(lp, ("Is Camera Ray",)))
    join_op = _math(ng, "MINIMUM", join_op, 0.96)
    # mist colour = directional colour * self-calibrated per-channel gain
    gain_s = gin.outputs["MistGain"]
    jc = _mixrgb(ng, "MULTIPLY", 1.0, base_col, gain_s)
    join_col = _out(jc, ("Color",))
    # composite base fog with join mist (base first, join on top)
    one_m = _math(ng, "SUBTRACT", 1.0, base_op)
    join_eff = _math(ng, "MULTIPLY", join_op, one_m)
    total_op = _math(ng, "ADD", base_op, join_eff)
    total_op = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", total_op, 0.0),
                     0.96)
    cfac = _math(ng, "DIVIDE", join_eff,
                 _math(ng, "MAXIMUM", total_op, 1e-4), clamp=True)
    cmix = _mixrgb(ng, "MIX", cfac, base_col, join_col)
    ng.links.new(total_op, gout.inputs["FogFactor"])
    ng.links.new(_out(cmix, ("Color",)), gout.inputs["HazeColor"])
    return ng


def wrap_with_fog(mat, fog_group):
    try:
        mat.cycles.emission_sampling = "NONE"
    except Exception:
        pass
    nt = mat.node_tree
    out_node = None
    for n in nt.nodes:
        if n.type == "OUTPUT_MATERIAL":
            out_node = n
            break
    if out_node is None:
        return None
    surf = _sock(out_node, ("Surface",))
    if surf is None or not surf.is_linked:
        return None
    src = surf.links[0].from_socket
    grp = nt.nodes.new("ShaderNodeGroup")
    grp.node_tree = fog_group
    grp.location = (700, 0)
    fog_out = grp.outputs.get("FogFactor")
    if fog_out is None:
        fog_out = grp.outputs[0]
    haze_out = grp.outputs.get("HazeColor")
    if haze_out is None:
        haze_out = grp.outputs[1] if len(grp.outputs) > 1 else grp.outputs[0]
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.location = (700, 200)
    _set(emis, ("Strength",), 0.82)
    nt.links.new(haze_out, _sock(emis, ("Color",)))
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (920, 0)
    nt.links.new(fog_out, mix.inputs[0])
    nt.links.new(src, mix.inputs[1])
    nt.links.new(_out(emis, ("Emission",)), mix.inputs[2])
    for lk in list(surf.links):
        nt.links.remove(lk)
    nt.links.new(mix.outputs[0], surf)
    return grp


def force_emission_sampling_none():
    for m in bpy.data.materials:
        try:
            m.cycles.emission_sampling = "NONE"
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Valley-like sky world and lights
# ----------------------------------------------------------------------------
def setup_floor_world(scene):
    world = bpy.data.worlds.new("FloorSky")
    world.use_nodes = True
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    gen = _out(tc, ("Generated",))
    vn = _node(nt, "ShaderNodeVectorMath", operation="NORMALIZE")
    nt.links.new(gen, vn.inputs[0])
    d = _out(vn, ("Vector",))
    sep = ng_sep(nt, d)
    dx, dy, dz = sep
    # warm only left of view centre; right half stays cool mist
    waz = _map_range(nt, _math(nt, "MULTIPLY", dx, -1.0),
                     -0.12, 0.22, 0.0, 1.0)
    horizon = _mixrgb(nt, "MIX", waz, (0.16, 0.24, 0.33),
                      (0.78, 0.55, 0.30))
    fac = _math(nt, "MULTIPLY", dz, 2.6)
    fac = _math(nt, "ADD", fac, 0.025, clamp=True)
    grad = _mixrgb(nt, "MIX", fac, _out(horizon, ("Color",)),
                   (0.11, 0.25, 0.48))
    sun = tuple(float(c) for c in fv.SUN_DIR)
    dotn = _node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    nt.links.new(d, dotn.inputs[0])
    try:
        dotn.inputs[1].default_value = sun
    except Exception:
        pass
    cp = _math(nt, "MAXIMUM", _val(dotn), 0.0)
    g1 = _math(nt, "POWER", cp, 18.0)
    g2 = _math(nt, "POWER", cp, 3.0)
    glow = _math(nt, "ADD", _math(nt, "MULTIPLY", g1, 1.05),
                 _math(nt, "MULTIPLY", g2, 0.26), clamp=True)
    glow = _math(nt, "MULTIPLY", glow,
                 _math(nt, "ADD", _math(nt, "MULTIPLY", waz, 0.85), 0.15),
                 clamp=True)
    glowc = _mixrgb(nt, "ADD", glow, _out(grad, ("Color",)),
                    (1.05, 0.72, 0.34))
    # soft pale cloud/glow patches for gold-green gaps
    cx = _math(nt, "MULTIPLY", dx, 2.0)
    cy = _math(nt, "MULTIPLY", dy, 2.0)
    cz = _math(nt, "MULTIPLY", dz, 11.0)
    cv = _node(nt, "ShaderNodeCombineXYZ")
    _link(nt, cx, cv.inputs[0]); _link(nt, cy, cv.inputs[1])
    _link(nt, cz, cv.inputs[2])
    cn = _noise(nt, cv.outputs[0], 1.35, detail=5.0, rough=0.6)
    cf = _out(cn, ("Factor", "Fac"))
    cmask = _math(nt, "MAXIMUM", _math(nt, "SUBTRACT", cf, 0.52), 0.0)
    cmask = _math(nt, "MINIMUM", _math(nt, "MULTIPLY", cmask, 1.25), 0.55)
    gapcol = _mixrgb(nt, "MIX", waz, (0.39, 0.47, 0.52),
                     (0.68, 0.60, 0.42))
    skyc = _mixrgb(nt, "MIX", cmask, _out(glowc, ("Color",)),
                   _out(gapcol, ("Color",)))
    _link(nt, _out(skyc, ("Color",)), _sock(bg, ("Color",)))
    lp = nt.nodes.new("ShaderNodeLightPath")
    is_cam = _out(lp, ("Is Camera Ray",))
    # camera sees dark gold/green gaps and mist, not a white sky; lighting
    # rays still get a moderate cool sky fill
    stg = _math(nt, "ADD", _math(nt, "MULTIPLY", is_cam, -0.12), 0.58)
    _link(nt, stg, _sock(bg, ("Strength",)))
    nt.links.new(_out(bg, ("Background",)), out.inputs[0])
    return world


def ng_sep(nt, vec, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(vec, n.inputs[0])
    return n.outputs[0], n.outputs[1], n.outputs[2]


def setup_floor_lights(scene, sky_energy=45.0):
    from mathutils import Vector
    sun_data = bpy.data.lights.new("FloorSun", type="SUN")
    sun_data.energy = 30.0
    sun_data.color = (1.0, 0.74, 0.44)
    sun_data.angle = math.radians(2.5)
    sun = bpy.data.objects.new("FloorSun", sun_data)
    scene.collection.objects.link(sun)
    v = Vector(fv.SUN_DIR).normalized()
    sun.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    fill_data = bpy.data.lights.new("FloorSkyFill", type="SUN")
    fill_data.energy = 0.22
    fill_data.color = (0.55, 0.72, 1.0)
    fill_data.angle = math.radians(60.0)
    fill = bpy.data.objects.new("FloorSkyFill", fill_data)
    scene.collection.objects.link(fill)
    fill.rotation_euler = (0.0, 0.0, 0.0)
    # green bounce lighting around the moss/log: lifts shaded gaps without
    # touching sun highlights (lights hidden from camera)
    bounce_specs = [
        ("GreenBounce_Top", (0.0, 0.0, 1.25), (0.0, 0.0, 0.0),
         3.2, 38.0, (0.34, 0.52, 0.18)),
        ("GreenBounce_W", (-1.0, 0.2, 0.55), (0.9, 0.0, 1.1),
         1.8, 16.0, (0.32, 0.50, 0.17)),
        ("GreenBounce_E", (1.0, 0.2, 0.55), (-0.9, 0.0, 1.1),
         1.8, 16.0, (0.32, 0.50, 0.17)),
        ("GreenBounce_S", (0.0, -1.1, 0.45), (1.0, 0.6, 0.5),
         2.0, 16.0, (0.34, 0.50, 0.19)),
        ("GreenBounce_N", (0.0, 1.1, 0.55), (1.0, -0.6, 0.5),
         2.0, 14.0, (0.32, 0.48, 0.18)),
    ]
    for nm, loc, rot, size, energy, col in bounce_specs:
        try:
            ld = bpy.data.lights.new(nm, type="AREA")
            ld.shape = "DISK"
            ld.size = size
            ld.energy = energy
            ld.color = col
            ob = bpy.data.objects.new(nm, ld)
            scene.collection.objects.link(ob)
            ob.location = loc
            ob.rotation_euler = rot
            for attr in ("visible_camera",):
                try:
                    setattr(ob, attr, False)
                except Exception:
                    pass
        except Exception as exc:
            print("[floor] bounce light skipped:", nm, exc)
    # cool sky light from above: lifts green shadows and restores blue
    try:
        sd = bpy.data.lights.new("FloorSkyCool", type="AREA")
        sd.shape = "DISK"
        sd.size = 4.5
        sd.energy = float(sky_energy)
        sd.color = (0.48, 0.68, 1.0)
        so = bpy.data.objects.new("FloorSkyCool", sd)
        scene.collection.objects.link(so)
        so.location = (0.0, 0.45, 2.9)
        so.rotation_euler = (0.0, 0.0, 0.0)
        try:
            so.visible_camera = False
        except Exception:
            pass
    except Exception as exc:
        print("[floor] sky cool light skipped:", exc)
    # small warm backlight behind/above the hero leaf for translucent glow
    try:
        hd = bpy.data.lights.new("HeroBacklight", type="AREA")
        hd.shape = "DISK"
        hd.size = 0.20
        hd.energy = 0.18
        hd.color = (0.92, 1.0, 0.80)
        ho = bpy.data.objects.new("HeroBacklight", hd)
        scene.collection.objects.link(ho)
        hloc = Vector((-0.035, 0.045, 0.065))
        ho.location = hloc
        ho.rotation_euler = hloc.normalized().to_track_quat(
            "Z", "Y").to_euler()
        try:
            ho.visible_camera = False
        except Exception:
            pass
    except Exception as exc:
        print("[floor] hero backlight skipped:", exc)
