"""The hero moss leaf, one cell thick, built from real cells. Local frame: x along the leaf, y across, z towards the camera; metres."""
import numpy as np
from mathutils.geometry import delaunay_2d_cdt
from mathutils import Vector
from nz import noise3, fbm, ss, unit, tube, frames
from path import cam, frame_at, track
U = 1e-6
c = cam(frame_at(1e-3)); NRM = unit(c['pos']); _x = np.array([0, 0, 1.]) + .42 * np.cross(np.array([0, 0, 1.]), NRM); XL = unit(_x - NRM * (_x @ NRM)); YL = np.cross(NRM, XL)
ROT = np.stack([XL, YL, NRM], 1)                       # local to world
LEN, WID, X0, Y0 = 5.6e-3, 3.5e-3, 3.0e-3, .62e-3      # leaf size, and where on the blade the target sits
TH, WALL, MID = 42 * U, 1.5 * U, 11 * U                # thickness, half wall, middle plane above the target

def halfw(x): u = np.clip((x + X0) / LEN, 0, 1); return WID / 2 * (np.sin(np.pi * u ** 1.25) ** .62 * .97 + .06 * (1 - u))
def surf(x, y):
    r2 = x * x + y * y; q = ss(4e-4, 1.6e-3, np.sqrt(r2)); yy = (y + Y0) / (WID / 2)
    return MID - r2 / 2 / .014 + q * (1.1e-4 * np.sin(x * 2300 + 1) * np.abs(yy) ** 1.5 + 5e-5 * noise3(x * 900, y * 900, 3))
def lift(P2, h):
    """Points on the blade raised h along its local normal."""
    x, y = P2[..., 0], P2[..., 1]; e = 2e-6; z = surf(x, y); n = unit(np.stack([-(surf(x + e, y) - z) / e, -(surf(x, y + e) - z) / e, np.ones_like(z)], -1)); return np.stack([x, y, z], -1) + n * np.asarray(h)[..., None], n

def voronoi(p):
    r = delaunay_2d_cdt([Vector(q / U) for q in p], [], [], 0, 1e-6); V = np.array([v[:] for v in r[0]]) * U; F = np.array(r[2]); a, b, d = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    D = 2 * (a[:, 0] * (b[:, 1] - d[:, 1]) + b[:, 0] * (d[:, 1] - a[:, 1]) + d[:, 0] * (a[:, 1] - b[:, 1])); q = lambda s: (s ** 2).sum(1)
    C = np.stack([(q(a) * (b[:, 1] - d[:, 1]) + q(b) * (d[:, 1] - a[:, 1]) + q(d) * (a[:, 1] - b[:, 1])) / D, (q(a) * (d[:, 0] - b[:, 0]) + q(b) * (a[:, 0] - d[:, 0]) + q(d) * (b[:, 0] - a[:, 0])) / D], 1)
    fan = [[] for _ in V]; [fan[i].append(k) for k, f in enumerate(F) for i in f]; cells = []
    for i, k in enumerate(fan):
        if len(k) < 4: cells.append(None); continue
        w = C[k]; o = np.argsort(np.arctan2(*(w - V[i]).T[::-1])); cells.append(w[o])
    return V, cells

def chaikin(P, n):
    for _ in range(n): Q = np.roll(P, -1, 0); P = np.stack([.78 * P + .22 * Q, .22 * P + .78 * Q], 1).reshape(-1, 2)
    return P

def inset(P, w):
    """Move polygon edges inward by w (convex, ordered counter-clockwise)."""
    e = np.roll(P, -1, 0) - P; n = unit(np.stack([-e[:, 1], e[:, 0]], 1)); a = P + n * w; out = []
    for i in range(len(P)):
        j = i - 1; A = np.array([e[j], -e[i]]).T; d = np.linalg.det(A); out.append(a[i] if abs(d) < 1e-14 else a[j] + e[j] * np.linalg.solve(A, a[i] - a[j])[0])
    return np.array(out)

def build():
    """The leaf takes minutes to compute, so the first process keeps it on disk for the others (named after the code that made it)."""
    import hashlib, os, pickle; here = os.path.dirname(os.path.abspath(__file__)); k = hashlib.sha1(b''.join(open(f'{here}/{f}.py', 'rb').read() for f in ('leafcell', 'path', 'nz'))).hexdigest()[:12]; f = os.path.join(os.path.dirname(here), f'leaf_{k}.pkl')
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    r = make(); t = f'{f}.{os.getpid()}'; pickle.dump(r, open(t, 'wb'), 4); os.replace(t, f); return r

def make(seed=5, dens=1.0):
    rng = np.random.default_rng(seed); sp = 52 * U; g = np.arange(-70, 71); X, Y = np.meshgrid(g, g); P = np.stack([(X + .5 * (Y % 2)) * sp * 1.10, Y * sp * .866 * .95], -1).reshape(-1, 2) + rng.normal(0, .17 * sp, (g.size ** 2, 2))
    inside = lambda q, m=0.: (np.abs(q[:, 1] + Y0) < halfw(q[:, 0]) - m) & (q[:, 0] > -X0 + 8e-5) & (q[:, 0] < LEN - X0 - 8e-5)
    P = P[inside(P, -2.5e-4)]
    for _ in range(2): V, C = voronoi(P); P = np.array([v if (w is None or np.abs(w - v).max() > 3 * sp) else .4 * v + .6 * w.mean(0) for v, w in zip(V, C)])
    i0 = np.argmin((P ** 2).sum(1)); P -= P[i0] * np.exp(-(P ** 2).sum(1) / (2e-4) ** 2)[:, None]; P = P * (1 + .42 * np.exp(-(P ** 2).sum(1) / (85 * U) ** 2))[:, None]; P += np.array([2.5, 1.5]) * U * np.exp(-(P ** 2).sum(1) / (2e-4) ** 2)[:, None]
    V, C = voronoi(P); ok = inside(V, 7e-5) & (np.abs(V[:, 1] + Y0) > 0.6e-5 + 6.4e-5 * (1 - .7 * np.clip((V[:, 0] + X0) / LEN, 0, 1))); parts = []; pl = []; hero = None; lv, lf, wv, wf = [], [], [], []; nl = nw = 0
    order = np.argsort((V ** 2).sum(1)); trk = (track(9000, 3e-4) @ ROT)
    for rank, i in enumerate(order):
        w = C[i]
        if not ok[i] or w is None or np.abs(w - V[i]).max() > 2.5 * sp: continue
        near = rank < 40; r = np.sqrt((V[i] ** 2).sum()); O = chaikin(inset(w, WALL), 3 if near else 2); cen = O.mean(0); m = len(O); L = 26 if near else 9
        ph = np.linspace(-np.pi / 2, np.pi / 2, L); cs = np.cos(ph) ** .42; sn = np.sign(np.sin(ph)) * np.abs(np.sin(ph)) ** .62; cs[[0, -1]] = 2e-5    # closed at the poles: a hole there shows as a black dot in the cell
        rng_ = np.random.default_rng(1000 + i); th = TH * rng_.uniform(.92, 1.05); q = cen + (O - cen)[None] * cs[:, None, None]; p3, _ = lift(q, np.repeat((sn * (th / 2 - .8 * U))[:, None], m, 1))
        a, b = np.meshgrid(np.arange(L - 1), np.arange(m), indexing='ij'); b2 = (b + 1) % m; lf.append(np.stack([a * m + b, a * m + b2, (a + 1) * m + b2, (a + 1) * m + b], -1).reshape(-1, 4) + nl); lv.append(p3.reshape(-1, 3)); nl += L * m
        # wall between the cells: a soft ridge from the shared edge, rounding down onto the cell, on both faces
        dq = O - cen; e0 = w; e1 = np.roll(w, -1, 0) - w; den = dq[:, None, 0] * e1[None, :, 1] - dq[:, None, 1] * e1[None, :, 0]; b0 = e0 - cen; tt = (b0[None, :, 0] * e1[None, :, 1] - b0[None, :, 1] * e1[None, :, 0]) / np.where(np.abs(den) < 1e-20, 1e-20, den); ss_ = (b0[None, :, 0] * dq[:, None, 1] - b0[None, :, 1] * dq[:, None, 0]) / np.where(np.abs(den) < 1e-20, 1e-20, den); tt = np.where((ss_ > -1e-3) & (ss_ < 1.001) & (tt > 0), tt, 9.).min(1); tt = np.where(tt > 3, 1.04, tt); E = cen + dq * tt[:, None]
        rings = 6 if near else 3
        for s in (1, -1):
            R_ = [lift(E + (O - E) * a_ * 1.06, np.full(m, s * th / 2 * (.90 - .02 * a_ - .50 * a_ ** 3)))[0] for a_ in np.linspace(0, 1, rings)]; a, b = np.meshgrid(np.arange(rings - 1), np.arange(m), indexing='ij'); b2 = (b + 1) % m; q_ = np.stack([a * m + b, a * m + b2, (a + 1) * m + b2, (a + 1) * m + b], -1).reshape(-1, 4); wf.append((q_ if s < 0 else q_[:, ::-1]) + nw); wv.append(np.concatenate(R_)); nw += rings * m
        # chloroplasts against the two faces and the side walls
        n = 50 if rank == 0 else int(rng_.integers(36, 50) * dens); got = []; mind = 6.1 * U
        for _ in range(n * 14):
            if len(got) >= n: break
            j = rng_.integers(m); up = rng_.random(); face = up < (.72 if rank else .80)
            if face: f = np.sqrt(rng_.random()) * .86; q2 = cen + (O[j] - cen) * f; s = (1. if rng_.random() < (.5 if rank else .22) else -1.); h = s * (th / 2 * (1 - .55 * f ** 7) - 2.6 * U); nn = np.array([0, 0, s]) + (f ** 5) * .9 * np.append(unit(O[j] - cen), 0)
            else: s = 0; q2 = cen + (O[j] - cen) * .92 - unit(O[j] - cen) * 1.6 * U; h = rng_.uniform(-.55, .55) * th / 2; nn = np.append(unit(O[j] - cen), 0)
            v3 = lift(q2, np.array(h))[0]
            if rank == 0 and np.linalg.norm(trk - v3, axis=1).min() < 9.5 * U: continue
            if rank == 0 and np.linalg.norm(v3 - NUC) < 7.5 * U: continue
            if all(np.linalg.norm(v3 - g_[0]) > mind for g_ in got): got.append((v3, unit(nn), f if face else 1., rank))
        pl += got
        if rank == 0: hero = dict(outline=O, cen=cen, th=th)
    parts += [(np.concatenate(lv), np.concatenate(lf), 'lumen', 0.), (np.concatenate(wv), np.concatenate(wf), 'wall', 0.)]
    # midrib and border, drawn out of long narrow cells
    x = np.linspace(-X0 - 1.5e-4, LEN - X0 - 2.6e-4, 160); y = np.full_like(x, -Y0); ctr = lift(np.stack([x, y], 1), np.zeros(160))[0]; parts.append((*tube(ctr, 9.2e-5 * (1 - .7 * np.linspace(0, 1, 160)) , 14), 'rib', 0.))
    for s in (1, -1): x = np.linspace(-X0, LEN - X0, 260); y = -Y0 + s * (halfw(x) - 3e-5); ctr = lift(np.stack([x, y], 1), np.zeros(260))[0]; parts.append((*tube(ctr, 4.2e-5, 10), 'rib', 0.))
    return parts, np.array([p[0] for p in pl]), np.array([p[1] for p in pl]), np.array([p[3] for p in pl]), hero
_e = cam(959)['rot']; NUC = ROT.T @ (_e[:, 0] * -4.6 + _e[:, 1] * -1.1 - _e[:, 2] * 3.0) * U    # nucleus centre: left of the middle when the move ends, a little behind the target
import mats; mats.NUC_UM = tuple(float(x / U) for x in NUC)

def organs(hero, seed=3):
    """Nucleus, strands of cytoplasm holding it, and floating specks, in the hero cell."""
    rng = np.random.default_rng(seed); a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 72, endpoint=False), np.linspace(0, np.pi, 40)); d = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3); r = 4.1 * U * (1 + .05 * fbm(*(d * 1.5).T, 3, 2))
    i, j = np.meshgrid(np.arange(39), np.arange(72), indexing='ij'); j2 = (j + 1) % 72; F = np.stack([i * 72 + j, (i + 1) * 72 + j, (i + 1) * 72 + j2, i * 72 + j2], -1).reshape(-1, 4); P = [(NUC + d * r[:, None] * [1.08, 1, .82], F, 'nucleus', 0.), (NUC + ROT.T @ (_e[:, 0] * .75 + _e[:, 1] * .55) * U + d * (r * .34)[:, None] * [1, 1, .9], F, 'nucleolus', 0.)]
    trk = track(5000, 6e-5) @ ROT; O, cen, th = hero['outline'], hero['cen'], hero['th']; n = 0
    for _ in range(400):
        if n >= 15: break
        o = O[rng.integers(len(O))]; h = rng.uniform(-.8, .45) * th / 2; e = np.append(cen + (o - cen) * .985 * np.cos(np.arcsin(min(abs(h) / (th / 2 - .8 * U), .99) ** (1 / .62))) ** .42, MID + h); x = np.linspace(0, 1, 60)[:, None]; w1 = rng.normal(0, 2.6, 3) * U; w2 = rng.normal(0, .5, 3) * U; q = NUC + (e - NUC) * x + w1 * np.sin(np.pi * x) + w2 * np.sin(3 * np.pi * x); ok = np.linalg.norm((q - NUC) / [1.08, 1, .82], axis=1) > 3.7 * U; a_ = int(np.argmax(ok)); q, x = q[a_:], x[a_:]
        if min(np.linalg.norm(trk - w, axis=1).min() for w in q) < 3.2 * U: continue
        X_ = np.linspace(0, 1, 3000)[:, None]; Q_ = NUC + (e - NUC) * X_ + w1 * np.sin(np.pi * X_) + w2 * np.sin(3 * np.pi * X_); k0 = int(np.argmax(np.linalg.norm((Q_ - NUC) / [1.08, 1, .82], axis=1) > 3.72 * U)); x = np.linspace(X_[k0, 0], 1, 60)[:, None]; q = NUC + (e - NUC) * x + w1 * np.sin(np.pi * x) + w2 * np.sin(3 * np.pi * x)    # the visible strand starts just under the nucleus surface
        P.append((*tube(q, (.11 + .26 * (1 - x[:, 0]) ** 9 + .26 * x[:, 0] ** 9 + .035 * np.sin(x[:, 0] * 19 + n)) * U * rng.uniform(.6, 1.15), 18), 'strand', 0.)); n += 1
    s = []
    while len(s) < 90:
        q = np.append(cen + (O[rng.integers(len(O))] - cen) * np.sqrt(rng.random()) * .85, MID + rng.uniform(-.85, .8) * th / 2)
        if np.linalg.norm(trk - q, axis=1).min() > 4.5 * U and np.linalg.norm(q - NUC) > 5 * U: s.append(q)
    return P, np.array(s), rng.uniform(.16, .52, 90) * U
