"""Builds the whole place around the target leaf: valley, forest, log, moss, leaf and cell. One world, one camera.
scale = scene units per metre: 1 for the far part, 1000 for the near part, so that small things keep float precision."""
import bpy, numpy as np, time
import mats, flora, leafcell
from mats import T
from nz import noise3, fbm, ridged, ss, unit, tube, frames
from path import SUN, SUN_AZ, track, cam, dist, sun_at
GOLD = 2.39996

# ---------- land ----------
VA = np.radians(21); WATER = -11.
def fr_(x, y): return x * np.sin(VA) + y * np.cos(VA), x * np.cos(VA) - y * np.sin(VA)      # along the valley, across it
def riverline(l): return 150 + 55 * np.sin(l / 260. + .6) + 25 * np.sin(l / 97. + 2) + 1500 * ss(1500, 5200, l) ** 1.3
def log_axis(): a = np.radians(-40); return np.array([np.cos(a), np.sin(a), .035])
LOG_R, LOG_TOP = .37, -.0165
def ground(x, y, fine=True):
    x, y = np.asarray(x, float), np.asarray(y, float); r = np.hypot(x, y); l, a = fr_(x, y); c = 20 + 1500 * ss(1500, 5200, l) ** 1.3; u = a - c
    w = 230 + 90 * fbm(l / 700, 0 * l, 1.7, 3) + 70 * fbm(x / 420, y / 420, 4.2, 3) * ss(200, 500, r); L_ = ss(0, 1, (-u - w) / 900.) * 330; R_ = ss(0, 1, (u - w - 60) / 1150.) * 280; up = L_ + R_; hill = ss(150, 700, np.abs(u) - w)
    h = up + 260 * ss(5200, 8200, l) + 420 * ss(8000, 14000, l)
    h = h + (ridged(x / 1500, y / 1500, .3, 6, 11) - .35) * (230 * hill + 260 * ss(5000, 9000, l)) + (4 + 22 * hill) * fbm(x / 260, y / 260, 0, 4, 21) * ss(40, 400, r)
    dr = np.abs(a - riverline(l)); k = 1 - ss(16, 95, dr); h = h * (1 - k) + (WATER + 2.4) * k; h = h - 4.5 * (1 - ss(9, 22, dr))
    h = h + 1.1 * fbm(x / 17, y / 17, 0, 4, 31) * ss(1.5, 14, r)
    if fine: h = h + (.16 * fbm(x / 1.6, y / 1.6, 0, 5, 41) + .035 * fbm(x / .22, y / .22, 0, 4, 44)) * (1 - ss(60, 130, r))
    return h - .66
def rdist(x, y): l, a = fr_(x, y); return np.abs(a - riverline(l))
def floorness(x, y): l, a = fr_(x, y); return 1 - ss(200, 420, np.abs(a - 20 - 1500 * ss(1500, 5200, l) ** 1.3))

# ---------- blender helpers ----------
class W: pass
def mesh(name, parts, M, smooth=True):
    if isinstance(parts, tuple): parts = [parts]
    me = bpy.data.meshes.new(name); V = np.concatenate([p[0] for p in parts]); o = np.cumsum([0] + [len(p[0]) for p in parts[:-1]]); nf = [p[1].shape for p in parts]
    L = np.concatenate([(p[1] + k).ravel() for p, k in zip(parts, o)]).astype(np.int32); tot = np.concatenate([np.full(n, k, np.int32) for n, k in nf]); names = list(dict.fromkeys(p[2] for p in parts))
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set('vertex_index', L); me.polygons.add(len(tot)); me.polygons.foreach_set('loop_start', (np.cumsum(tot) - tot).astype(np.int32))
    for n in names: me.materials.append(M[n])
    if len(names) > 1: me.polygons.foreach_set('material_index', np.concatenate([np.full(n[0], names.index(p[2]), np.int32) for p, n in zip(parts, nf)]))
    a = me.attributes.new('tint', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.concatenate([np.broadcast_to(np.asarray(p[3], np.float32), (len(p[0]),)) for p in parts]))
    me.update(calc_edges=True); me.shade_smooth() if smooth else None; return me
def quat(yaw, n=None):
    """Turn about z by yaw, then tip z over to n. wxyz."""
    yaw = np.asarray(yaw, float); q = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
    if n is None: return q
    n = unit(np.broadcast_to(n, (len(yaw), 3))); a = np.stack([1 + n[:, 2], -n[:, 1], n[:, 0], 0 * yaw], 1); a = a / np.linalg.norm(a, axis=1)[:, None]; w1, x1, y1, z1 = a.T; w2, _, _, z2 = q.T
    return np.stack([w1 * w2 - z1 * z2, x1 * w2 + y1 * z2, y1 * w2 - x1 * z2, w1 * z2 + z1 * w2], 1)

class World:
    def __init__(s, scale): s.S = scale; mats.S = scale; s.M = mats.build(); s.sc = bpy.context.scene; s.log = []; s.t0 = time.time()
    def note(s, m): print(f'[{time.time() - s.t0:6.1f}s] {m}', flush=True)
    def obj(s, name, parts, link=True):
        o = bpy.data.objects.new(name, mesh(name, parts, s.M))
        if link: s.sc.collection.objects.link(o); o.scale = (s.S,) * 3
        return o
    def scatter(s, name, models, p, q, scl, idx):
        """Instances of `models` (parts lists) on points p, through geometry nodes."""
        col = bpy.data.collections.new(name)
        for i, m in enumerate(models): col.objects.link(m if isinstance(m, bpy.types.Object) else s.obj(f'{name}_{i:02d}', m, False))
        me = bpy.data.meshes.new(name + '_pts'); n = len(p); me.vertices.add(n); me.vertices.foreach_set('co', np.asarray(p, np.float32).ravel()); me.attributes.new('q', 'QUATERNION', 'POINT').data.foreach_set('value', np.asarray(q, np.float32).ravel())
        me.attributes.new('s', 'FLOAT', 'POINT').data.foreach_set('value', np.broadcast_to(np.asarray(scl, np.float32), (n,)).copy()); me.attributes.new('i', 'INT', 'POINT').data.foreach_set('value', np.asarray(idx, np.int32)); me.update()
        o = bpy.data.objects.new(name, me); s.sc.collection.objects.link(o); o.scale = (s.S,) * 3; g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); g.interface.new_socket('G', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('G', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        t = T(g); I = t.n('NodeGroupInput'); O = t.n('NodeGroupOutput'); at = lambda nm, ty: t.n('GeometryNodeInputNamedAttribute', data_type=ty, i={'Name': nm}).outputs[0]
        ci = t.n('GeometryNodeCollectionInfo', col, True, True); ip = t.n('GeometryNodeInstanceOnPoints', I.outputs[0], i={'Instance': ci.outputs[0], 'Pick Instance': True, 'Instance Index': at('i', 'INT'), 'Rotation': at('q', 'QUATERNION'), 'Scale': at('s', 'FLOAT')})
        g.links.new(ip.outputs[0], O.inputs[0]); o.modifiers.new('gn', 'NODES').node_group = g; s.note(f'{name}: {n} instances of {len(models)}'); return o

    # ---------- parts of the set ----------
    def land(s):
        def grid(name, half, step, sink=0., inner=0., cx=0., cy=0.):
            a = np.arange(-half, half + step / 2, step); X, Y = np.meshgrid(a + cx, a + cy, indexing='ij'); Z = ground(X, Y, step < 1); m = (np.abs(X) < inner) & (np.abs(Y) < inner); Z = Z - sink * m; n = len(a); i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
            s.obj(name, (np.stack([X, Y, Z], -1).reshape(-1, 3), np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4), 'ground', 0.))
        grid('land_far', 15000, 30, 25, 1100, 0, 6000); grid('land_mid', 1300, 3.2, 1.6, 36); grid('land_near', 40, .11, .22, 7.5); grid('land_floor', 8, .017)
        t = np.arange(-6000, 6000, 12.); w = 21.; q = riverline(t); A = lambda q_: np.stack([t * np.sin(VA) + q_ * np.cos(VA), t * np.cos(VA) - q_ * np.sin(VA), 0 * t + WATER], 1); V = np.concatenate([A(q - w), A(q + w)]); n = len(t); i = np.arange(n - 1); s.obj('river', (V, np.stack([i, i + 1, i + 1 + n, i + n], 1), 'water', 0.)); s.note('land')

    def forest(s, near=True, far=True):
        rng = np.random.default_rng(12); C = flora.conifer
        spec = [('spruce', 31, 2.0, 3.5, .40), ('fir', 37, 13.5, 4.4, .46), ('spruce', 26, 1.2, 3.2, .34), ('fir', 33, 12, 4.0, .40), ('young', 10, .4, 2.0, .11), ('snag', 24, 5, 2.4, .30), ('larch', 27, 6, 3.4, .30)]
        prob = np.array([.27, .22, .23, .13, .09, .025, .035])
        start = cam(0)['pos']; hd = -unit(start * [1, 1, 0]); rows = []
        for r0, r1, st, lay in ((0, 75, 6.4, 0), (75, 420, 5.3, 0), (420, 1500, 5.6, 1), (1500, 3200, 8.2, 1), (3200, 7200, 13., 1)):
            c0 = np.zeros(2) if lay == 0 else start[:2]; a = np.arange(-r1, r1, st); X, Y = np.meshgrid(a, a); p = np.stack([X + st / 2 * (np.arange(len(a))[:, None] % 2), Y], -1).reshape(-1, 2) + rng.uniform(-.46, .46, (len(a) ** 2, 2)) * st + (start[:2] if r1 > 500 else 0)
            ro = np.hypot(*p.T); rs = np.hypot(*(p - start[:2]).T); v = p - (start[:2] - hd[:2] * 60); ang = np.abs(np.arctan2(v @ np.array([-hd[1], hd[0]]), v @ hd[:2]))
            k = ((ro >= r0) & (ro < r1)) if r1 <= 420 else ((rs >= (0 if r0 == 420 else r0)) & (rs < r1) & (ro >= 420)); k &= (ro < 260) | (ang < np.radians(37)); p = p[k]; rows.append(p)
        p = np.concatenate(rows); r = np.hypot(*p.T); g = fbm(p[:, 0] / 120, p[:, 1] / 120, .2, 4, 61); fl_ = floorness(*p.T) * ss(70, 170, r); m = (rdist(*p.T) > 26 + 70 * np.clip(g + .22, 0, 1)) & (g > -.36 + .12 * (r < 60) + .10 * fl_) & (rng.random(len(p)) < .93 - .66 * fl_); p = p[m]; g = g[m]
        k = rng.choice(len(spec), len(p), p=prob / prob.sum()); r = np.hypot(*p.T); tall = np.isin(k, (1, 3)); k = np.where((r < 34) & ~tall & (rng.random(len(p)) < .86), np.where(rng.random(len(p)) < .6, 1, 3), k); sc = rng.uniform(.72, 1.12, len(p)) * (1 + .22 * g); sc = np.where(r < 34, rng.uniform(.86, 1.1, len(p)), sc); z = ground(*p.T)
        # keep the camera's way clear, and one lane of sun down to the leaf
        kinds = [x[0] for x in spec]; Hh = np.array([x[1] for x in spec])[k] * sc; Hb = np.array([x[2] for x in spec])[k] * sc; Lm = np.array([x[3] for x in spec])[k] * sc; ok = np.ones(len(p), bool); tr = track(700, 140, .3); near_i = np.where(r < 150)[0]
        def rad(i, h):
            out = np.zeros(len(h)); a = h - z[i]; c = (a > Hb[i] - .5) & (a < Hh[i] + .3); out[c] = 1.18 * Lm[i] * flora.crown_r(kinds[k[i]], (a[c] - Hb[i]) / (Hh[i] - Hb[i])); out[(a <= Hb[i] - .5)] = .55 if kinds[k[i]] == 'fir' else .4; out[a > Hh[i] + .3] = -9; return out
        ray = SUN[None] * np.linspace(.5, 130, 400)[:, None]
        for i in near_i:
            dd = np.hypot(tr[:, 0] - p[i, 0], tr[:, 1] - p[i, 1]); fr = np.linalg.norm(tr, axis=1)
            if (dd < rad(i, tr[:, 2]) + np.interp(fr, [.3, 4, 12, 40, 140], [1.0, .8, .9, 1.3, 3.])).any(): ok[i] = False
            dd = np.hypot(ray[:, 0] - p[i, 0], ray[:, 1] - p[i, 1])
            if (dd < rad(i, ray[:, 2]) * .8 + .15).any(): ok[i] = False
        ax = log_axis(); along = p @ ax[:2]; ok &= ~((np.abs(along) < 4.4) & (np.abs(p @ np.array([-ax[1], ax[0]])) < 1.3)) & (r > 2.3); p, k, sc, z, r = p[ok], k[ok], sc[ok], z[ok], r[ok]; s.trees = (p, k, sc)
        yaw = rng.random(len(p)) * 6.283; tilt = np.stack([rng.normal(0, .022, len(p)), rng.normal(0, .022, len(p)), np.ones(len(p))], 1); q = quat(yaw, tilt); P3 = np.column_stack([p, z - .1]); dcam = np.array([1e9] * len(p)); tr2 = track(300, 200, .5)
        for i in np.where(r < 300)[0]: dcam[i] = np.hypot(tr2[:, 0] - p[i, 0], tr2[:, 1] - p[i, 1]).min()
        lod = np.where(dcam < 17, 0, np.where((dcam < 90), 1, 2)); s.note(f'trees {len(p)}: close {np.sum(lod == 0)}, middle {np.sum(lod == 1)}, far {np.sum(lod == 2)}')
        for L, nm in ((0, 'hero'), (1, 'mid'), (2, 'far')):
            if (L < 2 and not near) or (L == 2 and not far): continue
            w = lod == L; mo = []
            for i, (kd, H, hb, lm, r0) in enumerate(spec): mo.append(C(100 + i, kd, H, hb, lm, nm, r0, bark=(kd == 'fir' and L == 0)))
            s.scatter('trees_' + nm, mo, P3[w], q[w], sc[w], k[w])

    def onlog(s, along, ang):
        """Point and outward normal on the log at distance `along` its axis and angle from the top."""
        ax = unit(log_axis()); sd = unit(np.cross([0, 0, 1.], ax)); un = np.cross(ax, sd); a = np.asarray(ang)[..., None]; l = np.asarray(along)[..., None]; n = np.cos(a) * un + np.sin(a) * sd
        R = LOG_R * (1 + .05 * fbm(l / .9, a * 1.1, 0, 3, 71)) + .012 * ridged(l * 2.2, a * 4.5, 0, 3, 75); R0 = LOG_R * (1 + .05 * fbm(0., 0., 0, 3, 71)) + .012 * ridged(0., 0., 0, 3, 75)
        return np.array([0, 0, LOG_TOP]) - un * R0 + ax * l + n * R, n
    def fallenlog(s):
        l = np.linspace(-3.4, 4.3, 900); a = np.linspace(-np.pi, np.pi, 300, endpoint=False); Lg, A = np.meshgrid(l, a, indexing='ij'); p, n = s.onlog(Lg, A); f = ridged(Lg * 2.2, A * 4.5, 0, 3, 75); f2 = fbm(Lg * 26, A * 9, 0, 4, 77); end = ss(3.7, 4.3, Lg + .25 * noise3(A * 2.2, Lg * 0, 3)) + ss(-2.9, -3.4, Lg + .25 * noise3(A * 2.2, Lg * 0, 8)); p = p + n * (.012 * f2 - LOG_R * .92 * end ** 2)[..., None]
        i, j = np.meshgrid(np.arange(899), np.arange(300), indexing='ij'); j2 = (j + 1) % 300; s.obj('log', (p.reshape(-1, 3), np.stack([i * 300 + j, i * 300 + j2, (i + 1) * 300 + j2, (i + 1) * 300 + j], -1).reshape(-1, 4)[:, ::-1], 'log', ss(.2, .7, f).ravel()))

    def carpet(s):
        rng = np.random.default_rng(31); F = flora; shoots = [F.hairmoss(i, h=rng.uniform(.028, .037), seg=6) for i in range(7)]; thy = [F.thyme_moss(50 + i, h=rng.uniform(.013, .019)) for i in range(4)]
        # clumps for everything further than 0.4 m from the leaf
        clumps = []
        for c in range(5):
            P = []; n = 44; q = np.sqrt((np.arange(n) + .5) / n) * .027; a = np.arange(n) * GOLD
            for i in range(n): b = F.hairmoss(200 + c * 50 + i, h=rng.uniform(.022, .036) * (1 - .25 * (q[i] / .027) ** 2), seg=2, n=40); o = np.array([np.cos(a[i]) * q[i], np.sin(a[i]) * q[i], 0]) + np.append(rng.normal(0, .0009, 2), 0); lean = np.array([np.cos(a[i]), np.sin(a[i])]) * q[i] * 6; P += [(np.column_stack([v[:, 0] + o[0] + lean[0] * v[:, 2], v[:, 1] + o[1] + lean[1] * v[:, 2], v[:, 2]]), f, m, t) for v, f, m, t in b]
            clumps.append(F.merge(P))
        U_ = lambda n: unit(n * .62 + np.array([0, 0, .5]))
        g = np.arange(-.46, .46, .0056); A, B = np.meshgrid(g, g); al = (A + .0028 * (np.arange(len(g))[:, None] % 2)).ravel() + rng.normal(0, .0011, A.size); bt = B.ravel() / LOG_R + rng.normal(0, .0011, A.size) / LOG_R; p, n = s.onlog(al, bt); r = np.linalg.norm(p - [0, 0, LOG_TOP], axis=1); k = r < .46 - .14 * rng.random(len(r)) ** 2; p, n, r = p[k], n[k], r[k]
        dens = fbm(p[:, 0] * 14, p[:, 1] * 14, p[:, 2] * 14, 3, 81); k = (dens > -.40) | (r < .05); p, n, r, dens = p[k], n[k], r[k], dens[k]; p = p - n * .003
        up = U_(n) + rng.normal(0, .09, p.shape); up = unit(up); h = .0325 * np.clip(1 + .55 * dens + rng.normal(0, .10, len(p)), .5, 1.5); h *= 1 - .22 * np.exp(-(r / .02) ** 2); idx = rng.integers(0, 7, len(p))
        # which are broad-leaved: a patch near the target, some scattered
        broad = (rng.random(len(p)) < .05 + .42 * np.exp(-(r / .022) ** 2)); idx = np.where(broad, 7 + rng.integers(0, 4, len(p)), idx); scl = np.where(broad, h / .0325, h / .0325)
        # clear way for the camera, the hero leaf and its light
        tr = track(1500, .16, 2e-3); top = np.where(broad, .017, .036) * scl; reach = np.where(broad, .0052, .0064); ok = np.ones(len(p), bool)
        fr = np.linalg.norm(tr, axis=1); ray = SUN[None] * np.linspace(.0, .06, 60)[:, None]
        for i in np.where(r < .2)[0]:
            hz = tr - p[i]; t = np.clip(hz @ up[i], 0, top[i]); dd = np.linalg.norm(hz - t[:, None] * up[i], axis=1); m = reach[i] + np.interp(fr, [.002, .01, .04, .16], [.0012, .0022, .005, .014])
            if (dd < m).any(): ok[i] = False
            hz = ray - p[i]; t = np.clip(hz @ up[i], 0, top[i]); dd = np.linalg.norm(hz - t[:, None] * up[i], axis=1)
            if (dd < reach[i] * .62 + .0012).any(): ok[i] = False
            hz = -p[i]; t = np.clip(hz @ up[i], 0, top[i])
            if np.linalg.norm(hz - t * up[i]) < reach[i] + .0026: ok[i] = False
        # low growth under the tall shoots, so no bare bark shows
        n_ = 5200; al = rng.normal(0, .055, n_); bt = rng.normal(0, .055, n_) / LOG_R; p2, m2 = s.onlog(al, bt); u2 = unit(U_(m2) + rng.normal(0, .22, p2.shape)); sc2 = rng.uniform(.26, .50, n_); br = rng.random(n_) < .35; t2 = np.where(br, .017, .036) * sc2; rc = .0060 * sc2; k2 = np.ones(n_, bool)
        for i in np.where(np.linalg.norm(p2, axis=1) < .08)[0]:
            hz = tr - p2[i]; t = np.clip(hz @ u2[i], 0, t2[i])
            if (np.linalg.norm(hz - t[:, None] * u2[i], axis=1) < rc[i] + .0012).any(): k2[i] = False
        s.scatter('mosslow', shoots + thy, p2[k2] - m2[k2] * .001, quat(rng.random(k2.sum()) * 6.283, u2[k2]), sc2[k2], np.where(br, 7 + rng.integers(0, 4, n_), rng.integers(0, 7, n_))[k2])
        s.note(f'moss shoots removed for the way in: {np.sum(~ok)}'); p, up, scl, idx, top, r = p[ok], up[ok], scl[ok], idx[ok], top[ok], r[ok]; yaw = rng.random(len(p)) * 6.283; s.shoots = (p, up, top)
        s.moss = s.scatter('moss', shoots + thy, p, quat(yaw, up), scl, idx); s.moss_base = (yaw, up.copy(), p)
        # red stalks with capsules
        n_ = 5000; q, m = s.onlog(rng.uniform(-3.2, 4.1, n_), rng.normal(0, .55, n_)); g_ = fbm(q[:, 0] * 3.1 + 5, q[:, 1] * 3.1, q[:, 2] * 3.1, 3, 88); rq = np.linalg.norm(q, axis=1); trk = track(900, 1.2, 2e-3); w = (g_ > .16) & (rq > .035); q, m = q[w], m[w]; w = np.array([np.linalg.norm(trk - (x + [0, 0, .045]), axis=1).min() > .022 for x in q]); q, m = q[w], m[w]; n_ = len(q)
        s.scatter('stalks', [F.sporophyte(i) for i in range(4)], q, quat(rng.random(n_) * 6.283, unit(m * .3 + [0, 0, .8] + rng.normal(0, .08, (n_, 3)))), rng.uniform(.85, 1.35, n_), rng.integers(0, 4, n_))
        # clumps on the rest of the log
        n_ = 15000; al = rng.uniform(-3.3, 4.2, n_); bt = rng.uniform(-1.9, 1.9, n_); p, n = s.onlog(al, bt); r = np.linalg.norm(p, axis=1); d = fbm(p[:, 0] * 2.6, p[:, 1] * 2.6, p[:, 2] * 2.6, 4, 83); k = (r > .33 + .11 * rng.random(len(r))) & (d > -.18 + .30 * ss(.7, 1.7, np.abs(bt)) - .15 * (r < .8)); p, n, d = p[k], n[k], d[k]
        s.scatter('mossclumps', clumps, p - n * .006, quat(rng.random(len(p)) * 6.283, U_(n)), rng.uniform(.8, 1.25, len(p)) * (1 + .3 * d), rng.integers(0, 5, len(p)))
        # and in cushions on the ground
        n_ = 150000; rr = 17 * rng.random(n_) ** .75; aa = rng.random(n_) * 6.283; q = np.stack([rr * np.cos(aa), rr * np.sin(aa)], 1); d = fbm(q[:, 0] / 1.5, q[:, 1] / 1.5, 0, 5, 86); k = d > .07; q, d = q[k], d[k]; z = ground(*q.T); s.scatter('mossground', clumps, np.column_stack([q, z - .012]), quat(rng.random(len(q)) * 6.283), rng.uniform(1., 1.9, len(q)) * (1 + .5 * d), rng.integers(0, 5, len(q)))

    def floor(s):
        rng = np.random.default_rng(41); F = flora; tr = track(900, 60, .25); ax = log_axis()
        def spots(n, half, clear, seed, thr=-1., f=2.5): 
            rr = half * rng.random(n) ** .72; aa = rng.random(n) * 6.283; q = np.stack([rr * np.cos(aa), rr * np.sin(aa)], 1); d = fbm(q[:, 0] / f, q[:, 1] / f, 0, 3, seed); q = q[(d > thr)]; k = np.abs(q @ np.array([-ax[1], ax[0]])) > .42; k |= (q @ ax[:2] > 4.2) | (q @ ax[:2] < -3.3); q = q[k]; z = ground(*q.T); lo = np.array([np.min(np.hypot(tr[:, 0] - a, tr[:, 1] - b) + 9 * (tr[:, 2] - h > clear * 1.15)) for (a, b), h in zip(q, z)]) if clear else np.full(len(q), 9.); k = lo > clear; return np.column_stack([q, z])[k]
        p = spots(1700, 36, 1.0, 91, -.16); s.scatter('ferns', [F.fern(i, 11 + i, .62 + .13 * i) for i in range(4)], p, quat(rng.random(len(p)) * 6.28, np.array([0, 0, 1.]) + rng.normal(0, .07, (len(p), 3))), rng.uniform(.55, 1.2, len(p)), rng.integers(0, 4, len(p))); s.fern_p = p
        p = spots(42000, 21, 0, 92); s.scatter('litter', [F.litterpatch(i) for i in range(6)], p + [0, 0, .003], quat(rng.random(len(p)) * 6.28), rng.uniform(.7, 1.3, len(p)), rng.integers(0, 6, len(p)))
        p = spots(2600, 16, 0, 93); s.scatter('leaves', [F.deadleaf(i) for i in range(6)], p + [0, 0, .018], quat(rng.random(len(p)) * 6.28, np.array([0, 0, 1.]) + rng.normal(0, .4, (len(p), 3))), rng.uniform(.5, 1.2, len(p)), rng.integers(0, 6, len(p)))
        p = spots(260, 9, 0, 94); s.scatter('cones', [F.cone(i) for i in range(3)], p + [0, 0, .02], quat(rng.random(len(p)) * 6.28, unit(np.column_stack([rng.normal(size=(len(p), 2)), rng.normal(0, .15, len(p))]))), rng.uniform(.7, 1.1, len(p)), rng.integers(0, 3, len(p)))
        p = spots(140, 26, 1.2, 95); s.scatter('stones', [F.stone(i) for i in range(4)], p, quat(rng.random(len(p)) * 6.28), rng.uniform(.3, 2.2, len(p)) ** 1.4, rng.integers(0, 4, len(p)))
        p = spots(230, 40, 1.6, 96, -.05); s.scatter('seedlings', [F.conifer(300 + i, 'young', 1.5, .08, .5, 'seed', .013) for i in range(3)], p, quat(rng.random(len(p)) * 6.28), rng.uniform(.35, 1.25, len(p)), rng.integers(0, 3, len(p)))
        sticks = []
        for i in range(46):
            c = rng.uniform(-7, 7, 2); a = rng.random() * 6.28; l = rng.uniform(.5, 2.6); x = np.linspace(-.5, .5, 26); q = c + np.stack([np.cos(a) * x, np.sin(a) * x], 1) * l + np.cumsum(rng.normal(0, .009, (26, 2)), 0); r0 = rng.uniform(.006, .022)
            if np.min(np.abs(q @ np.array([-ax[1], ax[0]]))) < .5: continue
            z = ground(*q.T); z = np.polyval(np.polyfit(x, z, 2), x) + r0 * 2; sticks.append((*tube(np.column_stack([q, z]), r0 * (1 - .6 * (x + .5)), 8), 'deadwood', .5))
        s.obj('sticks', flora.merge(sticks)); s.note('floor')

    def dew(s):
        rng = np.random.default_rng(51); p, up, top = s.shoots; r = np.linalg.norm(p, axis=1); k = np.where((rng.random(len(p)) < np.where(r < .06, .30, .11)))[0]; a = rng.random(len(k)) * 6.283; f = rng.uniform(.55, 1.0, len(k)); of = rng.uniform(.0, .0042, len(k)) * (f < .93); q = p[k] + up[k] * (top[k] * f)[:, None] + np.column_stack([np.cos(a) * of, np.sin(a) * of, 0 * a]); rad = 10 ** rng.uniform(-3.55, -2.92, len(k)); tr = track(1500, .2, 2e-4); ok = np.array([np.linalg.norm(tr - x, axis=1).min() > .0011 + y * 1.25 for x, y in zip(q, rad)]) & (np.linalg.norm(q, axis=1) > .0034); q, rad = q[ok], rad[ok]
        d = np.stack(np.meshgrid(np.linspace(0, 2 * np.pi, 64, endpoint=False), np.linspace(0, np.pi, 34)), -1).reshape(-1, 2); V = np.stack([np.sin(d[:, 1]) * np.cos(d[:, 0]), np.sin(d[:, 1]) * np.sin(d[:, 0]), np.cos(d[:, 1]) * .94], 1); i, j = np.meshgrid(np.arange(33), np.arange(64), indexing='ij'); j2 = (j + 1) % 64; F = np.stack([i * 64 + j, (i + 1) * 64 + j, (i + 1) * 64 + j2, i * 64 + j2], -1).reshape(-1, 4)
        s.dew_o = s.scatter('dew', [[(V, F, 'dew', 0.)]], q, quat(0 * rad), rad, 0 * rad); s.dew_base = (q, rad)

    def leaf(s):
        s.M.update(mats.cellmats()); parts, cp, cn, crank, hero = leafcell.build(); parts = [(v, f, m, (np.arange(len(v)) < 26 * len(hero['outline'])).astype(np.float32) if m == 'lumen' else t) for v, f, m, t in parts]; R = leafcell.ROT; W_ = lambda v: v @ R.T    # tint 1 marks the hero cell's own film
        s.obj('hero_leaf', [(v, f, m, t) for v, f, m, t in parts]).rotation_mode = 'QUATERNION'; o = bpy.data.objects['hero_leaf']; from mathutils import Matrix; o.rotation_quaternion = Matrix(R).to_quaternion()
        a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 56, endpoint=False), np.linspace(0, np.pi, 30)); ch = []
        for k in range(4): d = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3); w = d * (1 + .07 * fbm(*(d * 1.2).T, 2, 90 + k))[:, None] * [1, .90, .44]; i, j = np.meshgrid(np.arange(29), np.arange(56), indexing='ij'); j2 = (j + 1) % 56; ch.append([(w, np.stack([i * 56 + j, (i + 1) * 56 + j, (i + 1) * 56 + j2, i * 56 + j2], -1).reshape(-1, 4), 'chloro', 0.)])
        rng = np.random.default_rng(61); s.ch = dict(p=cp, n=cn, rank=crank, yaw=rng.random(len(cp)) * 6.283, r=rng.uniform(2.65, 3.35, len(cp)) * 1e-6, ph=rng.random((len(cp), 3)) * 6.283); s.ch_o = s.scatter('chloroplasts', ch, W_(cp), quat(s.ch['yaw'], W_(cn)), s.ch['r'], rng.integers(0, 4, len(cp)))
        P, sp, sr = leafcell.organs(hero); o2 = s.obj('organs', P); o2.rotation_mode = 'QUATERNION'; o2.rotation_quaternion = o.rotation_quaternion; s.organ_o = o2; s.sp = (sp, sr, rng.random((len(sp), 6)) * 6.283); ball = [(d * 1., ch[0][0][1], 'speck', 0.)]; s.sp_o = s.scatter('specks', [ball], W_(sp), quat(0 * sr), sr, 0 * sr); s.hero = hero
        # the shoot that carries it: stem from the bark, up to the base of the leaf, other leaves around
        base = W_(np.array([[-leafcell.X0, -leafcell.Y0, float(leafcell.surf(-leafcell.X0, -leafcell.Y0))]]))[0]; g, n = s.onlog(base @ unit(log_axis()), 0.); root = np.array([base[0] - .001, base[1] + .002, g[2] - .002]); x = np.linspace(0, 1, 24)[:, None]; st = root + (base - root) * x + np.array([.0008, .0006, 0]) * np.sin(np.pi * x); PP = [(*tube(st, .00030 - .00012 * x[:, 0], 9), 'redstem', .3)]
        for i in range(10):
            u = .30 + .062 * i; o_ = np.array([np.interp(u, x[:, 0], st[:, c]) for c in range(3)]); a = i * GOLD + 2.2; e = np.radians(2 + 38 * (u - .3) / .6); d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); L = .0046 * (.62 + .5 * u)
            if d @ leafcell.NRM > .25 and u > .62: continue
            V, F_, uv, t = flora.broadleaf(L, L * .6, 22, 10, i, curl=30 + 5 * i); PP.append((V @ frames(d, (0, 0, 1))[0].T + o_, F_, 'thyme', t))
        s.obj('hero_shoot', flora.merge(PP)); s.note(f'leaf: {len(cp)} chloroplasts')

    def light(s, volume=True):
        sc = s.sc; w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True; w.node_tree.nodes.clear(); t = T(w.node_tree); d = t.scale(t.n('NewGeometry').outputs['Incoming'], -1.); z = t.n('SeparateXYZ', d).outputs[2]
        c = t.mix(t.ramp(z, -.02, .55), (.52, .62, .74), (.13, .24, .48)); sx = t.v('MULTIPLY', t.n('VectorMath', d, t.n('CombineXYZ', *[t.m('ADD', t.m('ABSOLUTE', z), .12)] * 3), operation='DIVIDE').outputs[0], (1, 1, 0)); cl = t.ramp(t.noise(t.v('MULTIPLY', sx, (.55, 1.5, 1)), 1.15, 8., .62, .8), .50, .80)
        cs = t.m('MAXIMUM', t.v('DOT_PRODUCT', d, mats.sunv(t)), 0.); disc = t.m('MULTIPLY', t.m('MULTIPLY', t.m('POWER', cs, 6000.), 9.), t.n('LightPath').outputs['Is Camera Ray']); c = t.mix(t.m('MULTIPLY', cl, .62), c, t.mix(t.m('POWER', cs, 2.), (.62, .58, .60), (1.5, 1.05, .70))); c = t.v('ADD', c, t.scale(t.n('CombineXYZ', 1., .62, .30).outputs[0], t.m('ADD', t.m('MULTIPLY', t.m('POWER', cs, 5.), .55), t.m('MULTIPLY', t.m('POWER', cs, 60.), 2.2))))
        hz = t.m('EXPONENT', t.m('MULTIPLY', t.m('MAXIMUM', z, 0.), -9.)); c = t.mix(t.m('MULTIPLY', hz, .92), c, mats.fogcolor(t, d)); c = t.v('ADD', c, t.scale(t.n('CombineXYZ', 1., .86, .62).outputs[0], disc)); t.put(t.n('OutputWorld').inputs[0], t.n('Background', c, 1.).outputs[0]); w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 512
        L = bpy.data.lights.new('sun', 'SUN'); L.energy = 6.5; L.angle = np.radians(.6); L.color = (1., .77, .50); o = bpy.data.objects.new('sun', L); sc.collection.objects.link(o); from mathutils import Vector; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Vector(SUN).to_track_quat('Z', 'Y'); s.sun = o
        if volume:
            m, t = mats.new('beams'); v = t.n('VolumeScatter', (1., .94, .84), 0., i={'Anisotropy': .68}); v.name = 'vol'; t.put(t.n('OutputMaterial').inputs['Volume'], v.outputs[0]); s.vol = v; me = bpy.data.meshes.new('air'); h = 75.; z0, z1 = -16., 40.
            vs = [(x, y, z) for z in (z0, z1) for y in (-h, h) for x in (-h, h)]; me.from_pydata(vs, [], [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]); me.materials.append(m); a = bpy.data.objects.new('air', me); a.scale = (s.S,) * 3; sc.collection.objects.link(a); s.air = a
        else: s.vol = None

    def camera(s, w=1920, h=1080):
        c = bpy.data.cameras.new('cam'); o = bpy.data.objects.new('cam', c); s.sc.collection.objects.link(o); s.sc.camera = o; o.rotation_mode = 'QUATERNION'; c.sensor_width = 36; c.dof.use_dof = True; s.cam = o; s.sc.render.resolution_x, s.sc.render.resolution_y = w, h; s.sc.render.fps = 24
        from mathutils import Matrix; prev = None; tm = bpy.data.node_groups['Air'].nodes['time'].outputs[0]
        for f in range(-1, 962):
            k = cam(min(max(f, 0), 959)); o.location = k['pos'] * s.S; q = Matrix(k['rot']).to_quaternion(); q = -q if prev and prev.dot(q) < 0 else q; prev = q; o.rotation_quaternion = q; o.keyframe_insert('location', frame=f); o.keyframe_insert('rotation_quaternion', frame=f)
            c.lens = 18 / np.tan(k['hfov'] / 2); c.keyframe_insert('lens', frame=f); c.dof.focus_distance = k['d'] * s.S; c.dof.keyframe_insert('focus_distance', frame=f); c.dof.aperture_fstop = max(1e-4, c.lens * 1e-3 / (2 * max(k['k'], 1e-6) * k['d'] * s.S)); c.dof.keyframe_insert('aperture_fstop', frame=f)
        for i in (o, c):
            for l in i.animation_data.action.layers:
                for st in l.strips:
                    for b in st.channelbags:
                        for fc in b.fcurves: fc.keyframe_points.foreach_set('interpolation', [1] * len(fc.keyframe_points)); fc.update()

EXPO = np.array([(900, 1.0), (300, 1.0), (120, 1.25), (45, 1.9), (12, 2.15), (4, 2.2), (1, 2.3), (.25, 2.2), (.05, 2.3), (.015, 1.9), (.006, 1.2), (.002, .7), (5e-4, .5), (1e-4, .6), (2e-5, .55)])
SUNE = np.array([(900, 7.5), (120, 7.5), (45, 9.5), (1, 9.5), (.12, 6.5), (1e-6, 6.5)])
VOL = np.array([(130, 0.), (60, .0024), (30, .0064), (5, .0080), (.3, .0095), (.03, .010), (.008, .0), (1e-6, 0.)])
def curve(tab, d): o = np.argsort(tab[:, 0]); return float(np.interp(np.log10(d), np.log10(tab[o, 0]), tab[o, 1]))

def set_frame(s, f):
    """Everything that lives: called before each frame is rendered."""
    d = float(dist(f)); t = f / 24.; sc = s.sc; sc.frame_set(int(f)); sc.view_settings.exposure = curve(EXPO, d); bpy.data.node_groups['Air'].nodes['time'].outputs[0].default_value = t
    if s.vol: v = curve(VOL, d) if d < 105 else .003104 * .06 * float(np.log1p((130 / d) ** (1 / .06))); s.vol.inputs['Density'].default_value = v / s.S; s.air.hide_render = v < 1e-6    # the sunlit air comes in softly from 180 m on
    v, k = sun_at(d); [setattr(n.inputs[i], 'default_value', float(v[i])) for n in mats.SUNV for i in range(3)]; from mathutils import Vector; s.sun.rotation_quaternion = Vector(v).to_track_quat('Z', 'Y'); s.sun.data.color = (1., .58 + .16 * k, .27 + .18 * k); s.sun.data.energy = curve(SUNE, d); bpy.data.materials['lumen'].node_tree.nodes['pale'].outputs[0].default_value = float(1 - ss(np.log10(1.3e-4), np.log10(1.2e-3), np.log10(d))) if 'lumen' in bpy.data.materials else 0
    s.cam.data.clip_start = max(d * .02, 1.5e-6) * s.S; s.cam.data.clip_end = 40000 * s.S; far = d > .02
    for n in ('trees_far', 'land_far', 'river'):
        o = bpy.data.objects.get(n)
        if o: o.hide_render = not (far or n == 'land_far')
    if hasattr(s, 'dew_o') and d < 1.5:
        q, r = s.dew_base; w = np.sin(t * 7.1 + q[:, 0] * 9e3) * .010 + np.sin(t * 11.3 + q[:, 1] * 7e3) * .006; s.dew_o.data.attributes['s'].data.foreach_set('value', (r * (1 + w)).astype(np.float32)); s.dew_o.data.update()
    if hasattr(s, 'moss') and d < 1.5:
        yaw, up, p = s.moss_base; a = .020 * np.sin(t * 1.7 + p[:, 0] * 60 + p[:, 1] * 25) + .008 * np.sin(t * 3.9 + p[:, 1] * 140); k = np.exp(-(np.linalg.norm(p, axis=1) / .012) ** 2); u2 = up + np.column_stack([a, .6 * a, 0 * a]) * (1 - .8 * k)[:, None]; s.moss.data.attributes['q'].data.foreach_set('value', quat(yaw, u2).astype(np.float32).ravel()); s.moss.data.update()
    if hasattr(s, 'ch_o') and d < 4e-4:
        c = s.ch; near = np.exp(-np.linalg.norm(c['p'], axis=1) / 2.5e-4)[:, None]; cen = np.append(s.hero['cen'], leafcell.MID); p = c['p'].copy(); h = c['rank'] == 0; n = c['n']; e1 = unit(np.cross(n, [.3, .9, .2])); e2 = np.cross(n, e1); ph = c['ph']
        p += near * 1e-6 * (e1 * (1.3 * np.sin(t * .55 + ph[:, 0]) + .5 * np.sin(t * 1.3 + ph[:, 1]))[:, None] + e2 * (1.3 * np.sin(t * .47 + ph[:, 2]) + .4 * np.sin(t * 1.1 + ph[:, 0]))[:, None]); W_ = lambda v: v @ leafcell.ROT.T
        s.ch_o.data.vertices.foreach_set('co', W_(p).astype(np.float32).ravel()); s.ch_o.data.attributes['q'].data.foreach_set('value', quat(c['yaw'] + .12 * np.sin(t * .4 + ph[:, 1]), W_(unit(n + .10 * np.column_stack([np.sin(t * .6 + ph[:, 0]), np.sin(t * .5 + ph[:, 1]), 0 * t + 0 * ph[:, 0]])))).astype(np.float32).ravel()); s.ch_o.data.update()
        q, r, a = s.sp; q2 = q + 1e-6 * np.stack([1.2 * np.sin(t * .8 + a[:, i]) + .5 * np.sin(t * 2.3 + a[:, i + 3]) for i in range(3)], 1); s.sp_o.data.vertices.foreach_set('co', W_(q2).astype(np.float32).ravel()); s.sp_o.data.update()

def build(scale=1., parts='land forest log carpet floor dew leaf', volume=True, w=1920, h=1080, far=True, near=True):
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    s = World(scale); s.light(volume); P = parts.split()
    if 'land' in P: s.land()
    if 'forest' in P: s.forest(near, far)
    if 'log' in P: s.fallenlog()
    if 'carpet' in P: s.carpet()
    if 'floor' in P: s.floor()
    if 'dew' in P: s.dew()
    if 'leaf' in P: s.leaf()
    s.camera(w, h); s.note('built'); return s
