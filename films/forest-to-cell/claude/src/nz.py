"""Seeded numpy noise and small vector helpers (no scipy inside Blender)."""
import numpy as np
_r = np.random.default_rng(7)
_P = np.concatenate([_r.permutation(256)] * 3).astype(np.int64)
_G = _r.normal(size=(256, 3)); _G /= np.linalg.norm(_G, axis=1)[:, None]

def _f(t): return t * t * t * (t * (t * 6 - 15) + 10)

def noise3(x, y, z=0.0, seed=0):
    x, y, z = np.broadcast_arrays(np.asarray(x, float) + seed * 17.13, np.asarray(y, float) + seed * 5.71, np.asarray(z, float) + seed * 9.37)
    xi, yi, zi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
    fx, fy, fz = x - xi, y - yi, z - zi
    u, v, w = _f(fx), _f(fy), _f(fz)
    def g(i, j, k):
        h = _P[_P[_P[(xi + i) & 255] + ((yi + j) & 255)] + ((zi + k) & 255)]
        q = _G[h]
        return q[..., 0] * (fx - i) + q[..., 1] * (fy - j) + q[..., 2] * (fz - k)
    def l(a, b, t): return a + t * (b - a)
    return 1.6 * l(l(l(g(0,0,0), g(1,0,0), u), l(g(0,1,0), g(1,1,0), u), v),
                   l(l(g(0,0,1), g(1,0,1), u), l(g(0,1,1), g(1,1,1), u), v), w)

def fbm(x, y, z=0.0, oct=5, seed=0, gain=.5, lac=2.03):
    s, a, n = 0., 1., 0.
    for i in range(oct):
        s = s + a * noise3(np.asarray(x) * lac**i, np.asarray(y) * lac**i, np.asarray(z) * lac**i, seed + i); n += a; a *= gain
    return s / n

def ridged(x, y, z=0.0, oct=5, seed=0, gain=.5, lac=2.03):
    s, a, n, prev = 0., 1., 0., 1.
    for i in range(oct):
        r = 1 - np.abs(noise3(np.asarray(x) * lac**i, np.asarray(y) * lac**i, np.asarray(z) * lac**i, seed + i))
        r = r * r * prev; s = s + a * r; n += a; a *= gain; prev = np.clip(r * 1.4, 0, 1)
    return s / n

def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)

def frames(t, up=(0, 0, 1)):
    """Rotation matrices (N,3,3) with columns x=t, y=side, z=normal closest to `up`."""
    t = unit(np.atleast_2d(t)); up = np.broadcast_to(np.asarray(up, float), t.shape)
    s = np.cross(up, t); bad = np.linalg.norm(s, axis=1) < 1e-5
    if bad.any(): s = np.where(bad[:, None], np.cross(np.array([1., .01, 0]), t), s)
    s = unit(s); n = np.cross(t, s)
    return np.stack([t, s, n], -1)

def tube(P, R, k=8, cap=True):
    """Swept tube along the points P with radii R: verts, quad faces."""
    P = np.asarray(P, float); n = len(P); T = np.gradient(P, axis=0); F = frames(T, (0.31, 0.95, 0.05) if abs(unit(T.mean(0))[2]) > .8 else (0, 0, 1))
    a = np.arange(k) / k * 2 * np.pi; R = np.broadcast_to(np.asarray(R, float), (n,))
    V = P[:, None] + R[:, None, None] * (np.cos(a)[None, :, None] * F[:, None, :, 1] + np.sin(a)[None, :, None] * F[:, None, :, 2])
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing='ij'); j2 = (j + 1) % k
    Q = np.stack([i * k + j, i * k + j2, (i + 1) * k + j2, (i + 1) * k + j], -1).reshape(-1, 4)
    return V.reshape(-1, 3), Q
