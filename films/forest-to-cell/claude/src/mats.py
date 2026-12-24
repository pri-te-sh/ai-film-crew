"""Shader nodes. Distance haze and valley mist are computed inside every material for camera rays, so they carry no noise."""
import bpy, numpy as np
from path import SUN
NUC_UM = (0., 0., 0.)     # nucleus centre in micrometres, set by leafcell
S = 1.0     # scene units per metre, set by world.build

class T:
    """Tiny node-writing helper."""
    def __init__(s, tree): s.t = tree; s.x = 0
    def n(s, typ, *ins, **kw):
        nd = s.t.nodes.new(typ if typ.startswith(('Node', 'Geo', 'Fun')) else 'ShaderNode' + typ); s.x += 40; nd.location = (s.x, 0); named = kw.pop('i', {})
        for k, v in kw.items(): setattr(nd, k, v)
        for k, v in list(enumerate(ins)) + list(named.items()):
            if v is None: continue
            sk = nd.inputs[k]
            if isinstance(v, bpy.types.Node): v = v.outputs[0]
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sk)
            else: sk.default_value = (*v, 1.) if hasattr(v, '__len__') and len(v) == 3 and len(getattr(sk, 'default_value', [0] * 3)) == 4 else v
        return nd
    def m(s, op, a, b=None, c=None, clamp=False): return s.n('Math', a, b, c, operation=op, use_clamp=clamp).outputs[0]
    def v(s, op, a, b=None, **k):
        nd = s.n('VectorMath', a, b, operation=op, i=k); return nd.outputs['Value'] if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else nd.outputs[0]
    def scale(s, a, f): nd = s.n('VectorMath', a, operation='SCALE'); s.put(nd.inputs['Scale'], f); return nd.outputs[0]
    def put(s, sk, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sk)
        else: sk.default_value = v
    def ramp(s, x, a, b, lo=0., hi=1.): return s.n('MapRange', x, a, b, lo, hi, interpolation_type='SMOOTHSTEP').outputs[0]
    def mix(s, f, a, b, mode='MIX'):
        nd = s.n('Mix', data_type='RGBA', blend_type=mode, clamp_factor=True); s.put(nd.inputs[0], f)
        for k, c in ((6, a), (7, b)): s.put(nd.inputs[k], (*c, 1.) if isinstance(c, tuple) and len(c) == 3 else c)
        return nd.outputs[2]
    def noise(s, vec, sc, det=3., rough=.55, dist=0.): return s.n('TexNoise', vec, i={'Scale': sc, 'Detail': det, 'Roughness': rough, 'Distortion': dist}).outputs[0]
    def attr(s, name, inst=False): return s.n('Attribute', attribute_name=name, attribute_type='INSTANCER' if inst else 'GEOMETRY').outputs['Fac']
    def sh(s, f, a, b): return s.n('MixShader', f, a, b).outputs[0]

SUNV = []      # every node that holds the sun's direction; world.set_frame moves them together
def sunv(t): nd = t.n('CombineXYZ', *[float(x) for x in SUN]); SUNV.append(nd); return nd.outputs[0]

def fogcolor(t, d):
    """Colour of lit air looking along d (unit, away from camera): cool grey, gold towards the sun."""
    c = t.m('MAXIMUM', t.v('DOT_PRODUCT', d, sunv(t)), 0.); g = t.m('ADD', t.m('MULTIPLY', t.m('POWER', c, 3.5), .80), t.m('MULTIPLY', t.m('POWER', c, 18.), 1.1))
    a = t.n('RGB'); a.outputs[0].default_value = (.205, .235, .30, 1); b = t.n('RGB'); b.outputs[0].default_value = (1.0, .53, .185, 1)
    return t.v('ADD', a.outputs[0], t.scale(b.outputs[0], g))

def fog_group():
    g = bpy.data.node_groups.new('Air', 'ShaderNodeTree'); g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader'); g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    t = T(g); I = t.n('NodeGroupInput'); O = t.n('NodeGroupOutput'); geo = t.n('NewGeometry'); D = t.m('DIVIDE', t.n('CameraData').outputs['View Distance'], S); P = t.scale(geo.outputs['Position'], 1 / S); inc = geo.outputs['Incoming']
    tm = t.n('Value', label='time'); tm.name = 'time'; tm = tm.outputs[0]
    z1 = t.n('SeparateXYZ', P).outputs[2]; iz = t.n('SeparateXYZ', inc).outputs[2]; dz = t.m('MULTIPLY', iz, D); z0 = t.m('ADD', z1, dz)
    e = lambda z, H, b=0.: t.m('EXPONENT', t.m('MINIMUM', t.m('DIVIDE', t.m('SUBTRACT', b, z), H), 1.6))
    # broad haze
    zm = t.m('MULTIPLY', t.m('ADD', z0, z1), .5); h = t.m('DIVIDE', t.m('ADD', t.m('ADD', e(z0, 420.), e(z1, 420.)), t.m('MULTIPLY', e(zm, 420.), 4.)), 6.); tau1 = t.m('MULTIPLY', t.m('MULTIPLY', D, h), 1 / 7200.)
    # mist lying in the valley, its top uneven and drifting
    drift = t.v('ADD', P, t.scale(t.n('CombineXYZ', 1., .35, .2).outputs[0], t.m('MULTIPLY', tm, 2.2)))
    n1 = t.noise(drift, 1 / 420., 4., .55); n2 = t.noise(drift, 1 / 95., 4., .6)
    zb = t.m('ADD', -34., t.m('ADD', t.ramp(n1, .36, .68, 0., 30.), t.m('MULTIPLY', n2, 34.))); H = 11.; sdz = t.m('MAXIMUM', dz, 2.)
    tau2 = t.m('MULTIPLY', t.m('MULTIPLY', t.m('DIVIDE', D, sdz), H / 95.), t.m('MAXIMUM', t.m('SUBTRACT', e(z1, H, zb), e(z0, H, zb)), 0.)); tau2 = t.m('MULTIPLY', tau2, t.ramp(D, 60., 330.))
    # thin wisps caught between the trees on the slopes
    w = t.m('MULTIPLY', t.ramp(t.m('ADD', t.m('MULTIPLY', t.noise(drift, 1 / 210., 5., .6, .6), .75), t.m('MULTIPLY', n2, .25)), .50, .82), t.ramp(D, 700., 2200., 0., .42))
    tau = t.m('ADD', t.m('ADD', tau1, tau2), w); f = t.m('SUBTRACT', 1., t.m('EXPONENT', t.m('MULTIPLY', tau, -1.)))
    f = t.m('MULTIPLY', f, t.n('LightPath').outputs['Is Camera Ray'], clamp=True)
    col = fogcolor(t, t.scale(inc, -1.)); mw = t.m('DIVIDE', t.m('ADD', tau2, w), t.m('ADD', tau, 1e-4)); col = t.mix(t.m('MULTIPLY', mw, .5), col, t.v('ADD', t.scale(col, .92), (.17, .115, .062)))
    g.links.new(t.sh(f, I.outputs[0], t.n('Emission', col)), O.inputs[0]); return g

def new(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; m.cycles.emission_sampling = 'NONE'; m.node_tree.nodes.clear(); return m, T(m.node_tree)

def done(m, t, sh, fog=True, disp=None):
    o = t.n('OutputMaterial')
    if fog: g = t.n('Group'); g.node_tree = bpy.data.node_groups.get('Air') or fog_group(); t.put(g.inputs[0], sh if isinstance(sh, bpy.types.NodeSocket) else sh.outputs[0]); sh = g.outputs[0]
    t.put(o.inputs[0], sh if isinstance(sh, bpy.types.NodeSocket) else sh.outputs[0]); return m

def pos(t): return t.scale(t.n('NewGeometry').outputs['Position'], 1 / S)
def obj(t): return t.n('TexCoord').outputs['Object']

def leafy(name, dark, light, trans=.4, gloss=.05, rough=.42, hue=.03, tr_col=None, bump=None, fog=True, tone=None):
    """Thin plant tissue: diffuse front, light passing through, a little wax shine."""
    m, t = new(name); r = t.n('ObjectInfo').outputs['Random']; c = t.mix(t.ramp(t.attr('tint'), 0., 1.), dark, light)
    hs = t.n('HueSaturation', t.m('ADD', .5 - hue / 2, t.m('MULTIPLY', r, hue)), t.m('ADD', .85, t.m('MULTIPLY', r, .3)), t.m('ADD', .72, t.m('MULTIPLY', t.m('FRACT', t.m('MULTIPLY', r, 7.31)), .56)), 1., c).outputs[0]
    if tone: hs = tone(t, hs)
    nrm = bump(t) if bump else None; tc = t.mix(.6, hs, tuple(np.multiply(tr_col or light, 1.5)))
    a = t.sh(trans, t.n('BsdfDiffuse', hs, i={'Normal': nrm}), t.n('BsdfTranslucent', tc, nrm))
    if gloss: a = t.sh(t.m('ADD', gloss * .5, t.m('MULTIPLY', t.m('POWER', t.n('LayerWeight', .5).outputs['Facing'], 4.), gloss * 1.6), clamp=True), a, t.n('BsdfGlossy', (.9, .95, 1.), rough, i={'Normal': nrm}))
    return done(m, t, a, fog)

def solid(name, colour, rough=.8, spec=.3, bump=None, fog=True):
    m, t = new(name); c = colour(t) if callable(colour) else colour; b = bump(t) if bump else None
    return done(m, t, t.n('BsdfPrincipled', i={'Base Color': c, 'Roughness': rough, 'Specular IOR Level': spec, 'Normal': b}), fog)

def bmp(t, h, dist, st=1.): return t.n('Bump', i={'Strength': st, 'Distance': dist * S, 'Height': h}).outputs[0]

def build():
    """All forest and moss materials by name."""
    fog_group(); M = {}
    M['needle'] = leafy('needle', (.012, .038, .013), (.070, .150, .030), .42, .05, hue=.05); M['larch'] = leafy('larch', (.075, .075, .012), (.21, .17, .025), .5, .03)
    M['fern'] = leafy('fern', (.024, .075, .012), (.095, .22, .03), .5, .05, hue=.05); M['fernstem'] = solid('fernstem', (.09, .06, .03))
    def bark(t):
        p = obj(t); g = t.attr('tint'); c = t.mix(g, (.018, .012, .009), (.105, .078, .058)); c = t.mix(t.ramp(t.noise(p, 9., 6.), .4, .7), c, (.085, .070, .060))
        c = t.mix(t.m('MULTIPLY', t.ramp(t.noise(p, 3.1, 7., .65), .56, .66), .7), c, (.19, .21, .17)); z = t.n('SeparateXYZ', p).outputs[2]
        return t.mix(t.m('MULTIPLY', t.ramp(t.m('ADD', z, t.m('MULTIPLY', t.noise(p, 2.3, 5.), 3.)), 3.2, 1.2), .85), c, t.mix(t.noise(p, 40.), (.020, .038, .006), (.075, .115, .016)))
    M['bark'] = solid('bark', bark, .9, .15, lambda t: bmp(t, t.noise(obj(t), 75., 7., .65), .010)); M['deadwood'] = solid('deadwood', lambda t: t.mix(t.noise(obj(t), 30., 4.), (.045, .033, .025), (.16, .125, .095)), .9, .1)
    leafbump = lambda t: bmp(t, t.attr('tint'), .0001)
    M['moss'] = leafy('moss', (.030, .062, .006), (.185, .300, .028), .58, .06, .35, .05); M['mossstem'] = solid('mossstem', (.085, .040, .015)); M['redstem'] = solid('redstem', (.16, .035, .015), .45, .5); M['seta'] = leafy('seta', (.23, .055, .012), (.30, .09, .02), .3, .1); M['capsule'] = solid('capsule', lambda t: t.mix(t.attr('tint'), (.16, .13, .03), (.26, .10, .025)), .4, .5)
    def cells(t, c):    # honeycomb seen in broad leaves, about 55 um a cell
        v = t.n('TexVoronoi', t.scale(obj(t), 1000.), i={'Scale': 1 / .062, 'Randomness': .8}, feature='DISTANCE_TO_EDGE').outputs[0]
        return t.mix(t.ramp(v, .02, .16), t.mix(.5, c, (.42, .55, .16)), c)
    M['thyme'] = leafy('thyme', (.050, .115, .012), (.115, .235, .026), .68, .07, .28, .03, tone=cells)
    M['cone'] = solid('cone', lambda t: t.mix(t.attr('tint'), (.05, .028, .016), (.20, .125, .07)), .7); M['litter'] = leafy('litter', (.055, .028, .012), (.21, .115, .045), .15, .03); M['deadleaf'] = leafy('deadleaf', (.09, .040, .014), (.24, .115, .032), .35, .05)
    M['stone'] = solid('stone', lambda t: t.mix(t.ramp(t.noise(obj(t), 4., 7.), .42, .6), t.mix(t.noise(obj(t), 22., 6.), (.05, .05, .048), (.17, .165, .155)), (.045, .075, .014)), .85, .3, lambda t: bmp(t, t.noise(obj(t), 30., 7.), .012))
    def logc(t):
        p = obj(t); c = t.mix(t.attr('tint'), (.012, .008, .006), (.085, .058, .040)); return t.mix(t.ramp(t.m('ADD', t.noise(p, 5., 6.), t.m('MULTIPLY', t.n('SeparateXYZ', t.n('NewGeometry').outputs['Normal']).outputs[2], .35)), .45, .7), c, t.mix(t.noise(p, 60.), (.012, .022, .004), (.05, .075, .012)))
    M['log'] = solid('log', logc, .9, .2, lambda t: bmp(t, t.noise(obj(t), 60., 8., .65), .012))
    def ground(t):
        p = pos(t); far = t.ramp(t.v('LENGTH', p), 60., 400.); a = t.mix(t.noise(p, 60., 8., .7), (.018, .011, .007), (.12, .068, .034)); a = t.mix(t.ramp(t.noise(p, .9, 6.), .46, .60), a, t.mix(t.noise(p, 45., 5.), (.018, .035, .006), (.085, .125, .018)))
        nz = t.n('SeparateXYZ', t.n('NewGeometry').outputs['Normal']).outputs[2]; b = t.mix(t.noise(p, 1 / 14., 8., .75), (.006, .014, .007), (.030, .050, .018)); b = t.mix(t.ramp(t.m('ADD', nz, t.m('MULTIPLY', t.noise(p, 1 / 60., 6.), .3)), .86, .74), b, (.10, .095, .088)); return t.mix(far, a, b)
    M['ground'] = solid('ground', ground, .95, .1, lambda t: bmp(t, t.noise(pos(t), 40., 8., .7), .02))
    m, t = new('water'); M['water'] = done(m, t, t.n('BsdfGlossy', (.8, .85, .9), .06, i={'Normal': bmp(t, t.noise(pos(t), .35, 4.), .12)}))
    m, t = new('dew'); g = t.n('BsdfGlass', (1, 1, 1), 0., 1.333); lp = t.n('LightPath'); M['dew'] = done(m, t, t.sh(lp.outputs['Is Shadow Ray'], g, t.n('BsdfTransparent', (.92, .95, .92))), False)
    return M

def cellmats():
    """The see-through leaf: walls, inner membrane, chloroplasts, nucleus, fluid."""
    C = {}; K = 1e6    # object coordinates are metres; work in micrometres
    def um(t): return t.scale(obj(t), K)
    def soft(m, t, sh, f, tint, shade):
        """Mostly see-through tissue. Light passing through it is tinted evenly, so no hard shadow edges fall inside the fluid."""
        a = t.sh(f, t.n('BsdfTransparent', tint), sh); return done(m, t, t.sh(t.n('LightPath').outputs['Is Shadow Ray'], a, t.n('BsdfTransparent', shade)), False)
    m, t = new('wall'); p = um(t); n = t.noise(p, .55, 6., .65); c = t.mix(n, (.36, .47, .16), (.62, .70, .34)); nb = bmp(t, n, .7e-6); b = t.sh(.66, t.n('BsdfDiffuse', c, i={'Normal': nb}), t.n('BsdfTranslucent', t.mix(.5, c, (.78, .86, .45)), nb)); b = t.sh(.05, b, t.n('BsdfGlossy', (1, 1, 1), .35, i={'Normal': nb})); soft(m, t, b, .74, (.90, .96, .78), (.93, .96, .82)); C['wall'] = m
    m, t = new('lumen'); nf = t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('MULTIPLY', t.attr('tint'), t.m('SUBTRACT', 1., t.n('NewGeometry').outputs['Backfacing'])), t.m('SUBTRACT', 1., t.ramp(t.m('MULTIPLY', t.n('CameraData').outputs['View Z Depth'], 1e6 / S), 2.3, 29.))))    # the film over the hero cell thins out softly as the camera comes to it, so passing it shows no step
    p = um(t); n = t.noise(p, .22, 5., .6); f = t.n('LayerWeight', .3).outputs['Facing']; c = t.mix(n, (.22, .40, .08), (.46, .64, .20)); b = t.sh(.72, t.n('BsdfDiffuse', c), t.n('BsdfTranslucent', c)); b = t.sh(.03, b, t.n('BsdfGlossy', (1, 1, 1), .25)); pv = t.n('Value'); pv.name = 'pale'; pale = t.m('MULTIPLY', pv.outputs[0], t.n('NewGeometry').outputs['Backfacing']); cr = t.mix(n, (.62, .74, .40), (.86, .90, .64)); b = t.sh(pale, b, t.sh(.86, t.n('BsdfDiffuse', cr), t.n('BsdfTranslucent', cr))); soft(m, t, b, t.m('MULTIPLY', nf, t.m('ADD', t.m('ADD', t.m('ADD', .045, t.m('MULTIPLY', n, .10)), t.m('MULTIPLY', t.m('POWER', f, 2.), .50)), t.m('MULTIPLY', pale, .72), clamp=True)), t.mix(nf, (1., 1., 1.), (.955, .985, .90)), (.95, .98, .88)); C['lumen'] = m
    m, t = new('chloro'); o = t.n('TexCoord').outputs['Object']; r = t.n('ObjectInfo').outputs['Random']; gr = t.n('TexVoronoi', o, i={'Scale': 9.}).outputs[0]; big = t.noise(o, 1.4, 3.)
    c = t.mix(t.ramp(gr, .20, .52), (.004, .024, .002), (.030, .120, .009)); c = t.mix(t.m('MULTIPLY', big, .4), c, (.060, .165, .014)); c = t.n('HueSaturation', t.m('ADD', .480, t.m('MULTIPLY', r, .035)), .95, t.m('ADD', .66, t.m('MULTIPLY', r, .55)), 1., c).outputs[0]; nb = bmp(t, big, .10e-6)
    b = t.sh(.68, t.n('BsdfDiffuse', c, i={'Normal': nb}), t.n('BsdfTranslucent', t.mix(.12, c, (.30, .60, .06)), nb)); b = t.sh(.03, b, t.n('BsdfGlossy', (.9, 1, .9), .38)); fa = t.n('LayerWeight', .3).outputs['Facing']; soft(m, t, b, t.m('SUBTRACT', 1., t.m('MULTIPLY', t.m('POWER', fa, 2.2), .8)), (.78, .95, .58), (.93, .97, .87)); C['chloro'] = m
    def rib(t):
        v = t.n('TexVoronoi', t.v('MULTIPLY', um(t), (1 / 160., 1 / 20., 1 / 20.)), i={'Scale': 1., 'Randomness': .7}, feature='DISTANCE_TO_EDGE').outputs[0]; return t.mix(t.ramp(v, .02, .14), (.40, .52, .16), (.14, .27, .035))
    m, t = new('rib'); c = rib(t); C['rib'] = done(m, t, t.sh(.62, t.n('BsdfDiffuse', c), t.n('BsdfTranslucent', t.mix(.5, c, (.4, .6, .1)))), False)
    # nucleus: pale, grainy, with a darker body inside it that shows softly through
    m, t = new('nucleus'); p = um(t); n = t.noise(p, 1.1, 6., .7); n2 = t.noise(p, 3.2, 3., .6); fa = t.n('LayerWeight', .35).outputs['Facing']; q = t.v('SUBTRACT', p, tuple(NUC_UM)); inc = t.n('VectorTransform', t.n('NewGeometry').outputs['Incoming'], vector_type='VECTOR', convert_from='WORLD', convert_to='OBJECT').outputs[0]
    ax = t.v('SUBTRACT', t.v('SUBTRACT', q, (.9, -.5, .4)), t.scale(inc, t.v('DOT_PRODUCT', t.v('SUBTRACT', q, (.9, -.5, .4)), inc))); core = t.ramp(t.v('LENGTH', ax), 1.45, 1.25)
    c = t.mix(t.ramp(n, .36, .64), (.54, .60, .40), (.76, .80, .58)); c = t.mix(t.m('MULTIPLY', t.ramp(n2, .55, .70), .28), c, (.40, .48, .26)); c = t.mix(t.m('MULTIPLY', core, 0.), c, (.36, .40, .20)); rg = t.v('LENGTH', ax); ring = t.m('MULTIPLY', t.ramp(rg, 1.12, 1.32), t.ramp(rg, 1.56, 1.36)); c = t.mix(t.m('MULTIPLY', ring, 0.), c, (.20, .25, .09)); nb = bmp(t, n, .07e-6)
    b = t.sh(.58, t.n('BsdfDiffuse', c, i={'Normal': nb}), t.n('BsdfTranslucent', c, nb)); b = t.sh(.025, b, t.n('BsdfGlossy', (1, 1, 1), .35, i={'Normal': nb})); soft(m, t, b, t.m('ADD', t.m('ADD', .30, t.m('MULTIPLY', t.ramp(n, .40, .62), .14)), t.m('MULTIPLY', t.m('POWER', fa, 2.2), .62), clamp=True), (.95, .97, .88), (.86, .90, .74)); C['nucleus'] = m
    m, t = new('nucleolus'); n = t.noise(um(t), 2.6, 5., .65); c = t.mix(n, (.10, .14, .035), (.30, .35, .12)); fa = t.n('LayerWeight', .4).outputs['Facing']; soft(m, t, t.sh(.5, t.n('BsdfDiffuse', c), t.n('BsdfTranslucent', c)), t.m('ADD', .66, t.m('MULTIPLY', t.m('POWER', fa, 2.), .30), clamp=True), (.85, .88, .70), (.88, .91, .78)); C['nucleolus'] = m
    m, t = new('strand'); fa = t.n('LayerWeight', .4).outputs['Facing']; n = t.noise(um(t), 1.6, 4.); soft(m, t, t.sh(.6, t.n('BsdfDiffuse', (.60, .70, .40)), t.n('BsdfTranslucent', (.68, .80, .44))), t.m('ADD', t.m('MULTIPLY', n, .16), t.m('MULTIPLY', t.m('POWER', fa, 1.6), .62)), (.97, .99, .93), (.98, .99, .95)); C['strand'] = m
    m, t = new('speck'); soft(m, t, t.sh(.6, t.n('BsdfDiffuse', (.75, .80, .5)), t.n('BsdfTranslucent', (.85, .9, .6))), .62, (.97, .99, .9), (.98, .99, .95)); C['speck'] = m
    return C
