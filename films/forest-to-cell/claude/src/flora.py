"""Plants as plain numpy meshes, in metres. Every builder returns a Part list: (verts, faces, material name, tint per vertex)."""
import numpy as np
from nz import noise3, fbm, ridged, ss, unit, frames, tube
up = np.array([0., 0, 1])

def place(T, F, pos, R, scl):
    """Copies a template (verts T, faces F) with rotation R (M,3,3), position and scale."""
    M = len(pos); V = np.einsum('mij,tj->mti', R, T) * np.asarray(scl).reshape(-1, 1, 1) + pos[:, None]
    return V.reshape(-1, 3), (F[None] + (np.arange(M) * len(T))[:, None, None]).reshape(-1, F.shape[1])

def merge(parts):
    """Join parts that share material and face size."""
    out = {}
    for V, F, m, t in parts: out.setdefault((m, F.shape[1]), []).append((V, F, np.broadcast_to(np.asarray(t, np.float32), (len(V),))))
    res = []
    for (m, _), L in out.items():
        o = np.cumsum([0] + [len(v) for v, _, _ in L[:-1]])
        res.append((np.concatenate([v for v, _, _ in L]), np.concatenate([f + k for (_, f, _), k in zip(L, o)]), m, np.concatenate([t for _, _, t in L])))
    return res

def twig(rng, L=.16, n=34, nl=.021, nw=.0024, flat=.55):
    """A shoot along +x carrying n needles, each one tapering triangle."""
    s = (np.arange(n) + rng.random(n) * .7) / n * L; a = np.arange(n) * 2.4 + rng.normal(0, .3, n); an = np.radians(rng.uniform(42, 66, n))
    l = nl * rng.uniform(.75, 1.15, n) * (1 - .35 * ss(.8, 1, s / L))
    d = np.stack([np.cos(an), np.sin(an) * np.cos(a), np.sin(an) * np.sin(a) * flat + .12], 1); d = unit(d)
    w = unit(np.cross(d, unit(rng.normal(size=(n, 3))))) * nw / 2; b = np.stack([s, 0 * s, 0 * s], 1)
    V = np.stack([b - w, b + w, b + d * l[:, None]], 1).reshape(-1, 3); F = np.arange(3 * n).reshape(-1, 3)
    return V, F, np.tile([0, 0, 1.], n)

LOD = dict(hero=dict(ds=.086, dt=.105, n=40, nl=.024, nw=.0033, L=.17, k=5), seed=dict(ds=.030, dt=.045, n=34, nl=.013, nw=.0016, L=.065, k=5), mid=dict(ds=.13, dt=.15, n=15, nl=.040, nw=.0095, L=.22, k=4), far=dict(ds=.24, dt=.28, n=6, nl=.14, nw=.042, L=.34, k=3))

def trunk(rng, H, r0, bark=False, seed=0, lean=.35):
    if bark:
        z = np.concatenate([np.arange(-.4, 9, .022), np.linspace(9.05, H, 60)]); k = 168
    else: z = np.concatenate([np.linspace(-.4, 3, 9), np.linspace(3.6, H, 26)]) if H > 5 else np.linspace(-.05, H, 24); k = 9
    r = r0 * np.clip(1 - np.clip(z, 0, None) / H, 0, 1) ** .82 + .006
    ax = np.stack([lean * fbm(z / 11, seed * 3.1, oct=2), lean * fbm(z / 11, 9 + seed * 1.7, oct=2), z], 1); ax[:, :2] *= ss(0, 6, z)[:, None]
    a = np.arange(k) / k * 2 * np.pi; A, Z = np.meshgrid(a, z); Rr = np.repeat(r[:, None], k, 1)
    Rr = Rr * (1 + .75 * np.exp(-np.clip(Z + .1, 0, None) / .38) * (.55 + .45 * np.cos(A * 5 + 2 * noise3(np.cos(A), np.sin(A), seed)))) 
    t = np.zeros_like(Rr)
    if bark:
        q = r0 * 1.0; X, Y = np.cos(A) * q, np.sin(A) * q
        warp = .05 * fbm(X * 5, Y * 5, Z * 2.5, 3, seed)
        f = ridged((X + warp) * 9, (Y + warp) * 9, Z * 1.7, 3, seed + 5); pl = fbm(X * 26, Y * 26, Z * 13, 4, seed + 8)
        dsp = .048 * ss(.12, .62, f) + .010 * pl; Rr = Rr + (dsp - .03) * ss(H, 6, Z); t = ss(.12, .62, f)
    V = np.stack([ax[:, None, 0] + Rr * np.cos(A), ax[:, None, 1] + Rr * np.sin(A), Z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(z) - 1), np.arange(k), indexing='ij'); j2 = (j + 1) % k
    return V, np.stack([i * k + j, i * k + j2, (i + 1) * k + j2, (i + 1) * k + j], -1).reshape(-1, 4), t.ravel(), z, ax, r

def crown_r(kind, s):
    """Crown radius share against height share s inside the crown."""
    s = np.clip(s, 0, 1)
    return {'spruce': (1 - s) ** .86 * ss(-.12, .10, s) + .025, 'fir': (1 - s) ** .55 * ss(-.35, .28, s) * .95 + .03, 'young': (1 - s) ** .95 + .03, 'larch': (1 - s) ** .7 * ss(-.2, .2, s) + .03, 'snag': (1 - s) ** .6}[kind]

def conifer(seed, kind, H, hb, Lmax, lod, r0=None, bark=False):
    rng = np.random.default_rng(seed); q = LOD[lod]; r0 = r0 or H * .0125
    V, F, t, tz, ax, tr = trunk(rng, H, r0, bark, seed); P = [(V, F, 'bark', t)]
    gap = {'hero': .30, 'seed': .10, 'mid': .33, 'far': .42}[lod] * (.75 if kind == 'young' else 1.1 if kind == 'fir' else 1); T = [twig(rng, q['L'], q['n'], q['nl'], q['nw']) for _ in range(5)]
    tp, tR, tt, tk = [], [], [], []
    hs = np.arange(hb, H - .15, gap); hole = lambda h, a: noise3(np.cos(a) * 1.3, np.sin(a) * 1.3, h * .33, seed + 3)
    for h in hs:
        n = rng.integers(4, 7) if kind != 'larch' else rng.integers(3, 5); a0 = rng.random() * 6.28
        for i in range(n):
            hh = h + rng.uniform(-.5, .5) * gap; s = np.clip((hh - hb) / (H - hb), 0, .995); a = a0 + (i + rng.uniform(-.25, .25)) / n * 6.283
            hv = hole(hh, a); L = Lmax * float(crown_r(kind, s)) * rng.uniform(.72, 1.1) * (1 + .35 * hv)
            if kind == 'snag': L *= rng.uniform(.1, .8)
            if (kind != 'young' and hv < -.42) or L < .06: continue
            if kind == 'fir' and s < .3 and rng.random() < .35: continue
            e0 = {'spruce': -14 + 62 * s ** 1.4, 'fir': 4 + 48 * s ** 1.5, 'young': 12 + 50 * s ** 1.5, 'larch': 6 + 35 * s, 'snag': -8 + 40 * s}[kind] + rng.normal(0, 6)
            dr = {'spruce': 26, 'fir': 20, 'young': 14, 'larch': 22, 'snag': 18}[kind] * min(1, L / 2)
            m = 9; x = np.linspace(0, 1, m); e = np.radians(e0 - dr * np.sin(np.pi * np.clip(x * 1.1, 0, 1)) + 22 * x ** 2.2); aa = a + np.cumsum(rng.normal(0, .045, m))
            d = np.stack([np.cos(e) * np.cos(aa), np.cos(e) * np.sin(aa), np.sin(e)], 1)
            o = np.array([np.interp(hh, tz, ax[:, 0]), np.interp(hh, tz, ax[:, 1]), hh]); B = o + np.concatenate([[[0, 0, 0]], np.cumsum(d[:-1] * L / (m - 1), 0)])
            br = (.0085 * L + .005) * (1 - .85 * x)
            bv, bf = tube(B, br, q['k']); P.append((bv, bf, 'bark' if kind != 'snag' else 'deadwood', .3))
            if kind == 'snag': continue
            # side branchlets, then twigs along them
            ns = max(2, int(L * .93 / q['ds'])); sp = (.1 if L > 1 else .02) + (np.arange(ns) + rng.random(ns) * .6) / ns * (.9 if L > 1 else .97); sp = np.repeat(np.clip(sp, 0, 1), 2); sd = np.tile([1., -1], ns)
            lb = np.minimum(.30 * L + .10, .95) * (1.06 - sp) ** .75 * rng.uniform(.6, 1.15, len(sp)) * ss(-.12, .28, sp)
            fi = sp * (m - 1); i0 = np.minimum(fi.astype(int), m - 2); fr = (fi - i0)[:, None]; p0 = B[i0] * (1 - fr) + B[i0 + 1] * fr; dd = unit(d[i0] * (1 - fr) + d[i0 + 1] * fr)
            side = unit(np.cross(up, dd)) * sd[:, None]; fan = np.radians(rng.normal(56, 8, len(sp)))[:, None]
            bd = unit(dd * np.cos(fan) + side * np.sin(fan) + up * rng.normal(-.10, .10, len(sp))[:, None])
            nt = np.maximum(1, np.ceil(lb / q['dt']).astype(int)); ix = np.repeat(np.arange(len(sp)), nt); k = np.arange(len(ix)) - np.repeat(np.cumsum(nt) - nt, nt); r = k * q['dt']
            sag = .28 if kind == 'spruce' else .16
            p = p0[ix] + bd[ix] * r[:, None] - up * (sag * r ** 2 / .5)[:, None]; bdd = unit(bd[ix] - up * (2 * sag * r / .5)[:, None])
            sw = np.where(k % 2 == 0, 1., -1.)[:, None]; sn = unit(np.cross(up, bdd)) * sw
            # one twig along the branchlet and one to the side, plus the leading shoot
            dirs = np.concatenate([unit(bdd + rng.normal(0, .08, bdd.shape)), unit(bdd * .72 + sn * .69 - up * .06 + rng.normal(0, .1, bdd.shape))]); pos = np.concatenate([p, p]); tr_ = r / np.maximum(lb[ix], .05)
            tin = np.concatenate([.25 + .5 * tr_ + .3 * sp[ix], .2 + .5 * tr_ + .3 * sp[ix]]) + rng.normal(0, .07, 2 * len(ix))
            nl = max(1, int(L * .25 / q['dt'])); lp = 1 - np.arange(nl) / nl * .25; dirs = np.concatenate([dirs, np.repeat(d[-1:], nl, 0)]); pos = np.concatenate([pos, np.stack([np.interp(lp, x, B[:, c]) for c in range(3)], 1)]); tin = np.concatenate([tin, np.full(nl, .95)])
            if lb.max() < q['dt'] * .8 and lod == 'far': pass
            tp.append(pos); tR.append(dirs); tt.append(tin); tk.append(rng.integers(0, 5, len(pos)))
        # small bare dead stubs under the crown
    if bark:
        for _ in range(26):
            hh = rng.uniform(2.2, hb + 1); a = rng.random() * 6.28; L = rng.uniform(.15, 1.3); x = np.linspace(0, 1, 6)
            o = np.array([np.interp(hh, tz, ax[:, 0]), np.interp(hh, tz, ax[:, 1]), hh]); B = o + np.stack([np.cos(a + .3 * x) * x * L, np.sin(a + .3 * x) * x * L, (-.25 * x ** 2 + .05 * np.sin(x * 7 + a)) * L], 1) + np.array([np.cos(a), np.sin(a), 0]) * r0 * .6
            bv, bf = tube(B, (.007 * L + .007) * (1 - .7 * x), 5); P.append((bv, bf, 'deadwood', .3))
    if tp:
        pos, dr, tin, tk = np.concatenate(tp), np.concatenate(tR), np.concatenate(tt), np.concatenate(tk); R = frames(dr, up); sc = rng.uniform(.8, 1.15, len(pos))
        for j, (tv, tf, ttip) in enumerate(T):
            w = tk == j; v, f = place(tv, tf, pos[w], R[w], sc[w]); P.append((v, f, 'needle' if kind != 'larch' else 'larch', (np.repeat(tin[w], len(tv)) + np.tile(ttip * .12, w.sum())).astype(np.float32)))
    return merge(P)

def fern(seed, fronds=13, L=.85):
    rng = np.random.default_rng(seed); P = []
    for i in range(fronds):
        a = i * 2.4 + rng.normal(0, .2); l = L * rng.uniform(.65, 1.1); m = 34; x = np.linspace(0, 1, m); e = np.radians(rng.uniform(58, 74) - (95 + rng.uniform(-15, 25)) * x ** 1.35); aa = a + .25 * rng.normal() * x
        d = np.stack([np.cos(e) * np.cos(aa), np.cos(e) * np.sin(aa), np.sin(e)], 1); B = np.concatenate([[[0, 0, 0]], np.cumsum(d[:-1] * l / (m - 1), 0)])
        v, f = tube(B, .0024 * (1 - .8 * x) + .0004, 5); P.append((v, f, 'fernstem', .2)); F = frames(d, up); tw = rng.normal(0, .15)
        n = 38; s = np.linspace(.16, .995, n); w = l * .185 * np.sin(np.pi * np.clip((s - .08) / .97, 0, 1) ** .72) ** .8 + .004
        for sd in (1, -1):
            for q in range(n):
                fi = s[q] * (m - 1); i0 = min(int(fi), m - 2); fr = fi - i0; p0 = B[i0] * (1 - fr) + B[i0 + 1] * fr; R = F[i0]; dirp = unit(R @ np.array([.22 + .25 * s[q], sd, -.10 + tw * sd + rng.normal(0, .05)]))
                k = 12; y = (np.arange(k) + .5) / k; lw = w[q] * .17 * (1.05 - y) ** .7 + .0008; bx = p0 + dirp * (y * w[q])[:, None] - up * (.22 * w[q] * y ** 2)[:, None]; nrm = R[:, 2]; sx = unit(np.cross(nrm, dirp)); hl = w[q] / k * .56
                for g in (1, -1):    # lobes: a kite of two triangles, tipped forward
                    c = bx; tip = c + sx * g * lw[:, None] + dirp * (hl * .9); a1 = c - dirp * hl; a2 = c + dirp * hl; md = c + sx * g * (lw * .62)[:, None] - dirp * hl * .75 - nrm * (lw * .12)[:, None]
                    V = np.stack([a1, md, tip, a2], 1).reshape(-1, 3); P.append((V, np.arange(4 * k).reshape(-1, 4) if g == 1 else np.arange(4 * k).reshape(-1, 4)[:, ::-1], 'fern', .35 + .5 * s[q]))
    return merge(P)

def blade(L, W, n, fold, curl, prof):
    """A leaf along +x: folded strip with n segments, two halves."""
    x = np.linspace(0, 1, n + 1); w = W / 2 * prof(x); ang = np.radians(curl) * x; cx = np.concatenate([[0], np.cumsum(np.cos(ang[:-1]))]) * L / n; cz = -np.concatenate([[0], np.cumsum(np.sin(ang[:-1]))]) * L / n
    V = np.stack([np.stack([cx, -w, cz + w * fold], 1), np.stack([cx, 0 * w, cz], 1), np.stack([cx, w, cz + w * fold], 1)], 1).reshape(-1, 3); i = np.arange(n)[:, None] * 3
    return V, np.concatenate([i + [0, 3, 4, 1], i + [1, 4, 5, 2]]), np.repeat(x, 3)

def hairmoss(seed, h=.034, seg=5, n=64):
    """Polytrichum-like shoot: upright stem, narrow spreading leaves. Reads as a small conifer."""
    rng = np.random.default_rng(seed); P = []; z = np.linspace(0, 1, 9); b = rng.normal(0, .10, 2); ax = np.stack([b[0] * z ** 2 * h, b[1] * z ** 2 * h, z * h], 1); v, f = tube(ax, .00042 * (1 - .5 * z), 5); P.append((v, f, 'mossstem', .2))
    for i in range(n):
        s = .16 + .84 * (i / (n - 1)) ** .9; a = i * 2.39996 + rng.normal(0, .12); o = np.array([np.interp(s, z, ax[:, 0]), np.interp(s, z, ax[:, 1]), s * h]); open_ = np.interp(s, [.16, .5, .85, 1], [-8, 22, 46, 80]) + rng.normal(0, 6)
        L = np.interp(s, [.16, .45, .9, 1], [.0040, .0066, .0058, .0036]) * rng.uniform(.85, 1.12); e = np.radians(open_)
        V, F, t = blade(L, .00105, seg, .45, rng.uniform(8, 42) * (1 - .5 * ss(.8, 1, s)), lambda x: (1 - x) ** .62 * (.75 + .5 * ss(0, .12, x)) + .015)
        d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); R = frames(d, up if e < 1.2 else -np.array([np.cos(a), np.sin(a), 0]))[0]; P.append((V @ R.T + o, F, 'moss', .1 + .55 * s + .3 * t))
    return merge(P)

def sporophyte(seed, h=.052):
    rng = np.random.default_rng(seed); z = np.linspace(0, 1, 14); b = rng.normal(0, .12, 2); ax = np.stack([b[0] * z ** 2 * h, b[1] * z ** 2 * h, z * h], 1); v, f = tube(ax, .00013 + 0 * z, 5); P = [(v, f, 'seta', .3)]
    x = np.linspace(0, 1, 11); r = .0009 * np.sin(np.pi * np.clip(x * .93 + .05, 0, 1)) ** .6; e = np.radians(rng.uniform(10, 40)); d = np.array([np.cos(e), .2, np.sin(e)]); d /= np.linalg.norm(d); v, f = tube(ax[-1] + d * (x * .0042)[:, None], r, 12); P.append((v, f, 'capsule', x.repeat(12))); return merge(P)

def broadleaf(L, W, nu=18, nv=10, seed=0, cup=.10, curl=30, wave=.03):
    """Obovate leaf along +x with midrib groove and a wavy edge; returns verts, faces, uv (metres on the blade), tint."""
    u = np.linspace(0, 1, nu + 1); v = np.linspace(-1, 1, 2 * nv + 1); U, Vv = np.meshgrid(u, v, indexing='ij'); w = W / 2 * (np.sin(np.pi * np.clip(U, 0, 1) ** 1.35) ** .62 * .97 + .05 * (1 - U)); x = U * L * (1 + .03 * (1 - Vv ** 2)); y = Vv * w
    z = cup * W * Vv ** 2 - L * np.radians(curl) * U ** 2 / 2 + wave * W * np.abs(Vv) ** 2 * np.sin(U * 17 + 2 * Vv + seed) - .012 * W * np.exp(-(Vv / .05) ** 2)
    P = np.stack([x, y, z], -1).reshape(-1, 3); k = 2 * nv + 1; i, j = np.meshgrid(np.arange(nu), np.arange(2 * nv), indexing='ij'); F = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], -1).reshape(-1, 4)
    return P, F, np.stack([x, y], -1).reshape(-1, 2), U.ravel()

def thyme_moss(seed, h=.016, n=11, L=.0050, skip_top=0):
    """Mnium-like shoot with broad see-through leaves."""
    rng = np.random.default_rng(seed); z = np.linspace(0, 1, 10); b = rng.normal(0, .15, 2); ax = np.stack([b[0] * z ** 2 * h, b[1] * z ** 2 * h, z * h], 1); v, f = tube(ax, .00028 * (1 - .45 * z), 7); P = [(v, f, 'redstem', .3)]
    for i in range(n - skip_top):
        s = .30 + .70 * i / (n - 1); a = i * 2.39996 + rng.normal(0, .2); o = np.array([np.interp(s, z, ax[:, 0]), np.interp(s, z, ax[:, 1]), s * h]); e = np.radians(np.interp(s, [.3, .7, 1], [2, 24, 52]) + rng.normal(0, 7)); l = L * np.interp(s, [.3, .7, 1], [.6, 1, .8]) * rng.uniform(.85, 1.1)
        V, F, uv, t = broadleaf(l, l * .58, 14, 7, seed + i, curl=rng.uniform(15, 55)); d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); R = frames(d, up)[0]; P.append((V @ R.T + o, F, 'thyme', t))
    return merge(P)

def cone(seed, L=.085):
    rng = np.random.default_rng(seed); P = []; n = 95; W = .0135
    for i in range(n):
        s = (i + .5) / n; a = i * 2.39996; r = .0125 * np.sin(np.pi * (s * .86 + .1)) ** .7; e = np.radians(42 + 30 * s); o = np.array([np.cos(a) * r, np.sin(a) * r, s * L]); V, F, t = blade(.017, W, 3, .25, -18, lambda x: np.sqrt(np.clip(1 - x ** 3, 0, 1)) * .8 + .1)
        d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); P.append((V @ frames(d, up)[0].T + o, F, 'cone', t))
    return merge(P)

def litterpatch(seed, r=.16, n=420):
    """A loose mat of fallen needles and twiglets."""
    rng = np.random.default_rng(seed); P = []; a = rng.random(n) * 6.283; q = np.sqrt(rng.random(n)) * r; p = np.stack([np.cos(a) * q, np.sin(a) * q, rng.uniform(.0, .014, n)], 1); d = unit(np.stack([rng.normal(size=n), rng.normal(size=n), rng.normal(0, .16, n)], 1))
    T = np.array([[-.5, -.5, 0], [-.5, .5, 0], [.5, .3, 0], [.5, -.3, 0]]) * [.024, .0017, 1]; v, f = place(T, np.array([[0, 1, 2, 3]]), p, frames(d, unit(rng.normal(size=(n, 3)) * .35 + up)), rng.uniform(.6, 1.2, n)); P.append((v, f, 'litter', np.repeat(rng.random(n), 4)))
    for _ in range(7):
        x = np.linspace(-.5, .5, 7); a = rng.random() * 6.28; l = rng.uniform(.05, .22); c = np.append(rng.normal(0, r * .5, 2), .012); B = c + np.stack([np.cos(a) * x * l, np.sin(a) * x * l, .01 * np.sin(x * 9 + a)], 1); B[:, :2] += np.cumsum(rng.normal(0, .0025, (7, 2)), 0); v, f = tube(B, rng.uniform(.0012, .0036), 5); P.append((v, f, 'deadwood', .4))
    return merge(P)

def deadleaf(seed, L=.07):
    V, F, uv, t = broadleaf(L, L * .72, 16, 8, seed, cup=.22, curl=np.random.default_rng(seed).uniform(-60, 80), wave=.10); return [(V, F, 'deadleaf', t)]

def stone(seed, r=.2):
    n = 60; a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, n // 2)); d = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3); R = r * (1 + .35 * fbm(*(d * 1.3).T, 3, seed) + .10 * fbm(*(d * 6).T, 4, seed + 4)); V = d * R[:, None] * [1, .8, .6]
    i, j = np.meshgrid(np.arange(n // 2 - 1), np.arange(n), indexing='ij'); j2 = (j + 1) % n; return [(V, np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j2, i * n + j2], -1).reshape(-1, 4), 'stone', np.zeros(len(V)))]
