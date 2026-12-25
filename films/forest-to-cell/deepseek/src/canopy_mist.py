"""Shared canopy mist bank curve + directional mist colour + floor join weight.

Pure Python (math only, no bpy/numpy), imported by both threads.
"""
from __future__ import annotations

import math

VEIL_START = 232.0
VEIL_FULL = 268.0
VEIL_HOLD_END = 274.0
VEIL_END = 312.0
VEIL_MAX = 0.93
JOIN_START = 264.0
JOIN_FULL = 278.0
LOOK_START = 143.0
LOOK_FULL = 186.0
MIST_DEPTH_NEAR = 70.0
MIST_DEPTH_MIN = 5.0
MIST_DEPTH_END = 40.0
SUN_ELEV_DEG = 10.0
SUN_AZ_DEG = -37.0
_SEL = math.radians(SUN_ELEV_DEG)
_SAZ = math.radians(SUN_AZ_DEG)
SUN_DIR = (math.sin(_SAZ) * math.cos(_SEL),
           math.cos(_SAZ) * math.cos(_SEL),
           math.sin(_SEL))
# Exact directional mist colours from src/floor_mats.py make_fog_group:
MIST_COOL = (0.20, 0.28, 0.36)
MIST_WARM = (0.95, 0.66, 0.33)
# Exact horizon colours from src/floor_mats.py setup_floor_world:
WORLD_COOL = (0.16, 0.24, 0.33)
WORLD_WARM = (0.78, 0.55, 0.30)


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)


def _smooth(t):
    t = _clamp(t)
    return t * t * (3.0 - 2.0 * t)


def _soft_ramp(t):
    """Smooth monotone ramp with max slope < 1.25/L (linear+smoothstep blend),
    keeping adjacent frame changes below 4% of range."""
    t = _clamp(t)
    return 0.8 * t + 0.2 * t * t * (3.0 - 2.0 * t)


def veil(frame):
    """Mist opacity: 0 <=232, smooth rise to 0.93 at 268, hold to 274,
    smooth fall to 0 at 312."""
    f = float(frame)
    if f <= VEIL_START or f >= VEIL_END:
        return 0.0
    if f < VEIL_FULL:
        return VEIL_MAX * _soft_ramp((f - VEIL_START) / (VEIL_FULL - VEIL_START))
    if f <= VEIL_HOLD_END:
        return VEIL_MAX
    return VEIL_MAX * (1.0 - _soft_ramp((f - VEIL_HOLD_END) / (VEIL_END - VEIL_HOLD_END)))


def floor_weight(frame):
    """Weight of floor scene in final join: 0 <=264, smooth to 1 at 278."""
    f = float(frame)
    if f <= JOIN_START:
        return 0.0
    if f >= JOIN_FULL:
        return 1.0
    return _soft_ramp((f - JOIN_START) / (JOIN_FULL - JOIN_START))


def look_mix(frame):
    """Old approved opening look -> dive look, 0 <=143, smooth to 1 at 186."""
    f = float(frame)
    if f <= LOOK_START:
        return 0.0
    if f >= LOOK_FULL:
        return 1.0
    return _soft_ramp((f - LOOK_START) / (LOOK_FULL - LOOK_START))


def skyfill_ramp(frame):
    """Cool blue sky fill ramp: 0 <=143, smooth to 1 at 172, constant after."""
    f = float(frame)
    if f <= 143.0:
        return 0.0
    if f >= 172.0:
        return 1.0
    return _soft_ramp((f - 143.0) / (172.0 - 143.0))


def depth_m(frame):
    """Depth fade length: smooth from 70 m at 232 to 5 m at 268, hold 5 m to
    274, smooth back up to 40 m at 312 (>=312 stays 40 m)."""
    f = float(frame)
    if f <= VEIL_START:
        return MIST_DEPTH_NEAR
    if f <= VEIL_FULL:
        s = _soft_ramp((f - VEIL_START) / (VEIL_FULL - VEIL_START))
        return MIST_DEPTH_NEAR + (MIST_DEPTH_MIN - MIST_DEPTH_NEAR) * s
    if f <= VEIL_HOLD_END:
        return MIST_DEPTH_MIN
    if f >= VEIL_END:
        return MIST_DEPTH_END
    s = _soft_ramp((f - VEIL_HOLD_END) / (VEIL_END - VEIL_HOLD_END))
    return MIST_DEPTH_MIN + (MIST_DEPTH_END - MIST_DEPTH_MIN) * s


def _noise_wisp(frame, x, y, z):
    t = float(frame)
    dx = t * 0.045; dy = t * 0.030; dz = t * 0.012
    xs = 0.055 * (x + dx); ys = 0.055 * (y + dy); zs = 0.075 * (z + dz)
    return (0.55 * _vnoise3(xs, ys, zs)
            + 0.30 * _vnoise3(xs * 2.1 + 7.3, ys * 2.1 - 1.7, zs * 2.1 + 3.1)
            + 0.15 * _vnoise3(xs * 4.3 - 2.2, ys * 4.3 + 5.1, zs * 4.3 - 4.4))


def fix_weight(frame):
    """Unified dive lighting: 0 <=143 (frozen opening), linear to 1 at 171,
    hold 1 until 266, linear to 0 at 278 (hidden in closed canopy mist);
    1..266 covers all mist-passage frames, 278..292 frozen old lamps."""
    f = float(frame)
    if f <= 143.0 or f >= 278.0:
        return 0.0
    if f < 171.0:
        return _clamp((f - 143.0) / 28.0)
    if f <= 266.0:
        return 1.0
    return _clamp((278.0 - f) / 12.0)


def haze_weight(frame):
    """Thin morning haze weight: 0<=143, ramp to1@171, hold to232, fade out
    232..262 as canopy mist takes over (never both full)."""
    f = float(frame)
    if f <= 143.0 or f >= 262.0:
        return 0.0
    if f < 171.0:
        return _clamp((f - 143.0) / 28.0)
    if f <= 232.0:
        return 1.0
    return _clamp((262.0 - f) / 30.0)


def haze_shape(ray_length):
    """Thin morning haze opacity vs distance: 0 at 60 m, ~25% at 200 m,
    ~40% at 400 m, ~62% at 800 m (soft power ramp)."""
    t = _clamp((max(float(ray_length), 0.0) - 60.0) / 740.0)
    return 0.60 * (t ** 0.55)


def haze_opacity(frame, ray_length):
    return haze_weight(frame) * haze_shape(ray_length)


def direction_from_ray(ray):
    n = math.sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2])
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (ray[0] / n, ray[1] / n, ray[2] / n)


def colour(direction, sun_dir=SUN_DIR):
    """Directional mist colour, exactly the floor make_fog_group formula:
    warm toward sun AND left of view; cool blue-grey otherwise."""
    d = direction_from_ray(direction)
    dot = d[0] * sun_dir[0] + d[1] * sun_dir[1] + d[2] * sun_dir[2]
    cp = dot if dot > 0.0 else 0.0
    warm = min(1.0, (cp ** 4.0) * 0.88 + 0.05)
    left_r = _clamp((-d[0] + 0.12) / 0.34)
    warm *= left_r
    return tuple(MIST_COOL[i] + (MIST_WARM[i] - MIST_COOL[i]) * warm
                 for i in range(3))


def world_colour(direction, sun_dir=SUN_DIR):
    """Floor setup_floor_world horizon colours (for reference/other modules)."""
    d = direction_from_ray(direction)
    waz = _clamp((-d[0] + 0.12) / 0.34)
    h = [WORLD_COOL[i] + (WORLD_WARM[i] - WORLD_COOL[i]) * waz for i in range(3)]
    fac = _clamp(d[2] * 2.6 + 0.025)
    zenith = (0.11, 0.25, 0.48)
    return tuple(h[i] + (zenith[i] - h[i]) * fac for i in range(3))


def _hash3(ix, iy, iz):
    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647) & 0xFFFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFFFF) / float(0xFFFFFF)


def _vnoise3(x, y, z):
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fz = fz * fz * (3.0 - 2.0 * fz)
    def h(a, b, c):
        return _hash3(ix + a, iy + b, iz + c)
    c00 = h(0, 0, 0) + (h(1, 0, 0) - h(0, 0, 0)) * fx
    c10 = h(0, 1, 0) + (h(1, 1, 0) - h(0, 1, 0)) * fx
    c01 = h(0, 0, 1) + (h(1, 0, 1) - h(0, 0, 1)) * fx
    c11 = h(0, 1, 1) + (h(1, 1, 1) - h(0, 1, 1)) * fx
    c0 = c00 + (c10 - c00) * fy
    c1 = c01 + (c11 - c01) * fy
    return c0 + (c1 - c0) * fz


def wisp(frame, x, y, z):
    """3D world-space drifting wisp modulation (0.85..1.0, at most 15%
    opacity change): slow drift function of frame only, never a flat sheet."""
    n = _noise_wisp(frame, x, y, z)
    return 0.85 + 0.15 * _clamp((n - 0.30) / 0.45)


def mist_opacity(frame, ray_length, x, y, z):
    """Depth effect: near branches stay visible longest, far fades first;
    fade length depth_m(frame) -> at 268 a 3 m branch is ~60% visible and
    the 37 m ground ~7% visible (before wisp variation <=15%)."""
    v = veil(frame)
    if v <= 0.0:
        return 0.0
    depth = 1.0 - math.exp(-max(ray_length, 0.0) / depth_m(frame))
    return _clamp(v * depth * wisp(frame, x, y, z), 0.0, 0.96)


def print_depth_table():
    frames = [240, 250, 258, 264, 268, 274, 280, 290, 300]
    ls = [3, 10, 20, 37]
    print("frame veil  depth | " + " | ".join(f"L={L:>2}m opac/vis" for L in ls))
    for f in frames:
        v = veil(f); d = depth_m(f)
        cols = []
        for L in ls:
            op = v * (1.0 - math.exp(-L / d))
            cols.append(f"{op:5.3f}/{100*(1-op):5.1f}%")
        print(f"{f:5d} {v:4.2f} {d:5.1f} | " + " | ".join(cols))
    # explicit frame-268 check
    v = veil(268); d = depth_m(268)
    for L in (3, 37):
        op = v * (1.0 - math.exp(-L / d))
        print(f"CHECK frame268 L={L}m opacity={op:.3f} visible={100*(1-op):.1f}%")


if __name__ == "__main__":
    print_depth_table()
