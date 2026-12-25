"""Coordinator tool: smooth the exposure curve after the last finished film frame (204)."""
import json, sys, copy
import numpy as np
sys.path.insert(0, 'src')
import forest_dive_light as f
c = json.load(open('work/dive_light_e16.json'))
T = f.TABLE_START; a = np.array(c['exposure_add'], float)
import path as cp
base = np.array([f.base_exposure_from_distance(cp.state(x).distance) for x in range(T, f.TABLE_END + 1)])
tot = base + a; lo, hi = 204 - T, 283 - T
def smooth(lam):
    n = len(tot); D = np.diff(np.eye(n), 3, axis=0); W = np.ones(n)
    W[:lo + 1] = 1e9; W[hi:] = 1e9
    return np.linalg.solve(np.diag(W) + lam * D.T @ D, W * tot)
for lam in (0, 300, 3000, 20000, 100000):
    s = smooth(lam) if lam else tot
    d = np.abs(np.diff(s))[lo - 4:hi]
    out = copy.deepcopy(c); out['exposure_add'] = [float(v) for v in np.where(np.arange(len(s)) <= lo, a, s - base)]
    try: f.validate_ramp(out, verbose=False); ok = 'ramp ok'
    except Exception as e: ok = str(e)[:110]
    print(lam, 'max step %.3f at %d' % (d.max(), d.argmax() + 200), ok, {x: round(float(s[x - T]), 2) for x in (204, 209, 213, 218, 222, 226, 231, 236, 240, 245, 250, 258, 268, 280)})
    json.dump(out, open(f'work/smooth_{lam}.json', 'w'))
