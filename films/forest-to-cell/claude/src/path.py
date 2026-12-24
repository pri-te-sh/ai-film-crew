"""The one camera move, in real metres. The target (a cell in a moss leaf) is the origin.
sun: +Y turned 28 deg towards +X, 22 deg high. Everything else asks this file where the camera is."""
import numpy as np
FPS, N = 24, 960
D0, D1 = 620.0, 20e-6
SUN_AZ, SUN_EL = np.radians(28), np.radians(22)
SUN = np.array([np.sin(SUN_AZ) * np.cos(SUN_EL), np.cos(SUN_AZ) * np.cos(SUN_EL), np.sin(SUN_EL)])

def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * t * (t * (t * 6 - 15) + 10)

# distance (m), elevation of camera above target, bearing, look-up offset, look-right offset, roll (deg), hfov (deg), blur k
K = np.array([
 (2000,  21, -24, 14,    0,  0,  58, 0),
 (620,   21, -23, 14,    0,  0,  58, 0),
 (400,   22, -22, 13,    0,  0,  58, 0),
 (200,   30, -20,  9,    0,  1,  58, 0.0001),
 (110,   38, -18,  7,    0,  3,  58, 0.0002),
 (60,    28, -16,  9,    0,  4,  58, 0.0005),
 (35,    15, -15,  8,    0,  2,  58, 0.0010),
 (19,     9, -13,  5,    0,  0,  58, 0.0015),
 (7,      9, -10,  5,    0,  0,  57, 0.0028),
 (4,     10,  -8,  4,    0,  0,  56, 0.004),
 (1.5,   14,  -5,  4,    0,  0,  54, 0.006),
 (0.5,   24,  -2,  6,    0,  0,  52, 0.010),
 (0.25,  29,   0,  9,    0,  0,  52, 0.013),
 (0.10,  40,   0,  5,    0, -2,  51, 0.018),
 (0.04,  50,  -2,  0,    0, -4,  50, 0.024),
 (0.018, 34,  -7,  0,    0, -2,  49, 0.030),
 (0.008,  8, -13,  0,    0,  0,  48, 0.034),
 (0.003, -4, -18,  0,    0,  0,  48, 0.030),
 (0.0008,-6, -20,  0,    0,  0,  48, 0.026),
 (2e-4,  -6, -20,  0,    0,  0,  50, 0.024),
 (8e-5,  -4, -17,  0,    0,  1,  58, 0.022),
 (2e-5,   4,  -4,  0,    0,  3,  72, 0.016),
 (1e-6,   4,  -4,  0,    0,  3,  72, 0.016)], float)
_u = np.linspace(-6.5, 4, 4201); _s = 0.17                      # log10(d) table, Gaussian smoothing
_g = np.exp(-.5 * (np.arange(-1000, 1001) * (_u[1] - _u[0]) / _s) ** 2); _g /= _g.sum()
_o = np.argsort(K[:, 0]); _lk = np.log10(K[_o, 0])
_T = [np.convolve(np.pad(np.interp(_u, _lk, K[_o, c]), 1000, mode='edge'), _g, 'valid') for c in range(1, 8)]

# pace: a slow look over the valley, a dive, time among the trunks, quickly through the small world, slowly inside the cell
P = np.array([(0, 620), (5.3, 380), (6.3, 250), (8, 105), (9.8, 60), (11.6, 45), (13.4, 30), (16, 16), (18.7, 6), (22.2, .85), (23.2, .40), (24.2, .18), (26, .048), (29.3, .0078), (31.4, .0016), (34, 1.7e-4), (35.2, 7e-5), (37, 3.6e-5), (40, 2e-5)])
_tt = np.linspace(0, N - 1, 20001) / (N - 1); _h = _tt[1] * (N - 1) / FPS; _r = -np.gradient(np.interp(_tt * (N - 1) / FPS, P[:, 0], np.log10(P[:, 1])), _h)
_q = np.arange(-4000, 4001) * _h; _q = np.exp(-.5 * (_q / .95) ** 2); _q /= _q.sum(); _rate = np.convolve(np.pad(_r, 4000, mode='edge'), _q, 'valid')
_rate = _rate * (.45 + .55 * _ss(0, .05, _tt)) * (1 - _ss(.90, 1.0, _tt))
_c = np.concatenate([[0], np.cumsum((_rate[1:] + _rate[:-1]) / 2)]); _c /= _c[-1]

def sun_at(d):
    """Dawn: the sun stands low ahead of us over the valley and is higher by the time we are on the ground."""
    k = 1 - _ss(np.log10(40), np.log10(420), np.log10(d)); a, e = SUN_AZ + (1 - k) * (np.radians(16) - SUN_AZ), SUN_EL + (1 - k) * (np.radians(8.3) - SUN_EL); return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]), float(k)

def dist(f):
    p = np.interp(np.asarray(f, float) / (N - 1), _tt, _c)
    return 10 ** (np.log10(D0) + (np.log10(D1) - np.log10(D0)) * p)

def frame_at(d): return float(np.interp(np.log10(D0 / d) / np.log10(D0 / D1), _c, _tt) * (N - 1))

def cam(f):
    """dict with pos (m), rot (3x3, columns = camera x,y,z axes), d, hfov (rad), k (aperture radius / d)."""
    d = float(dist(f)); u = np.log10(d); el, az, up, rt, roll, fov, k = [float(np.interp(u, _u, t)) for t in _T]
    e, a = np.radians(el), np.radians(az)
    p = d * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    pe, pa = np.radians(-el + up), np.radians(-az + rt)
    fw = np.array([np.sin(pa) * np.cos(pe), np.cos(pa) * np.cos(pe), np.sin(pe)])
    r = np.array([np.cos(pa), -np.sin(pa), 0.]); v = np.cross(r, fw); q = np.radians(roll)
    return dict(pos=p, d=d, hfov=np.radians(fov), k=k, rot=np.stack([np.cos(q) * r + np.sin(q) * v, -np.sin(q) * r + np.cos(q) * v, -fw], 1))

def track(n=4000, dmax=1e9, dmin=0):
    f = np.linspace(0, N - 1, n); d = dist(f); f = f[(d <= dmax) & (d >= dmin)]
    return np.array([cam(x)['pos'] for x in f])

if __name__ == '__main__':
    C = [cam(f) for f in range(N)]
    print(' frame   sec      dist     el   height')
    for f in list(range(0, N, 60)) + [N - 1]:
        c = C[f]; print(f'{f:5d} {f/24:6.1f} {c["d"]:11.4g} {np.degrees(np.arcsin(c["pos"][2]/c["d"])):6.1f} {c["pos"][2]:11.4g}')
    for n, d in (('dive', 120), ('floor', 6), ('moss', .25), ('leaf', 6e-3), ('cell', 1.5e-4)): print(n, 'from frame', round(frame_at(d)))
    # motion in the picture: turn of the view, and shift of position relative to distance, per frame
    R = np.array([c['rot'] for c in C]); w = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:], R[:-1]) - 1) / 2, -1, 1)))
    P = np.array([c['pos'] for c in C]); D = np.array([c['d'] for c in C]); mv = np.linalg.norm(np.diff(P, axis=0), axis=1) / D[1:]
    print('turn deg/frame max %.3f, biggest change between frames %.4f' % (w.max(), np.abs(np.diff(w)).max()))
    print('move/distance per frame max %.4f, biggest change %.5f' % (mv.max(), np.abs(np.diff(mv)).max()))
