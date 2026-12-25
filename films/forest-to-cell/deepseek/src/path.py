"""The film's only camera path, in real metres, pure Python (math only).

World frame
-----------
* Origin: the point on the moss leaf where the film ends (centre of the hero
  cell).  +Z is up; units are metres.
* Camera comes from the south/east: position is on a sphere of radius
  `distance` around the origin.  Its azimuth around the target swings from
  12 deg east of south at 900 m smoothly to 0 at 9 m and stays 0 inward; its
  elevation above the target follows the key table (15 deg at 900 m, up to
  60 deg in the dive, 9 deg at the 9 m floor glide, then rising to 45 deg at
  12 mm).  The camera is ALWAYS ABOVE the leaf (z > 0, and on the upper side
  z > y of the leaf plane) and looks down at it at the end.
* Aim yaw follows the target horizontally at every distance (heading error
  0), so the target stays horizontally centred; pitch follows the key table
  and is exactly -elevation from 18 cm down, so the target is exactly centred
  from 18 cm down.  From 12 mm down camera elevation is fixed at 45 deg and
  aim pitch at -45 deg along VIEW_DIR = (0, cos45, -sin45) (north/down).
* Hero leaf: lies in the plane z = y with its upper side facing the camera;
  its upper-side normal is LEAF_NORMAL = (0, -cos45, +sin45) (south/up,
  toward the camera).  The low sun ahead of us (north, 8 deg west, 7 deg
  elevation) shines through the leaf from behind (SUN_DIR dot LEAF_NORMAL < 0).
* Terrain assumption: a simple plane hillside rising to the south at 10%
  grade.  The target/log top is at z = 0; local ground under the target is
  z = -0.6 m (the log is about 0.6 m above ground):
      ground_height(x, y) = -0.6 + 0.10 * max(0, -y)
  (ground rises south of the target; no east-west slope).  NOTES.md lists the
  ground height and camera clearance at every key.

Distance pacing, elevation, pitch and azimuth
---------------------------------------------
ln(distance) is the integral of a positive C2 cubic speed spline (45 knots)
fitted through all brief pacing keys within 3% (limit 6%); d(46 s)=20 um
exact, speed max ~0.87 /s, strictly falling after 36 s, gentle stop last 2 s.
Elevation and pitch are C2 piecewise-quintic functions of u = ln(900/d)
(PCHIP slopes, monotone between every table point, passing exactly through
the table within 0 deg; limit 2 deg).  From 18 cm down pitch = -elevation;
from 12 mm down both are fixed (-45 deg aim pitch) with zero slope/curvature
at the join.  Azimuth is a C2 smoothstep from 12 deg east of south at 900 m
to 0 at 9 m.

Frame/time: frame f (1-indexed, float allowed) is t=(f-1)/24 s.  Frame 1 is
t=0; last rendered frame 1104 is t=45.9583 s.  The 46 s key is frame 1105.0,
accepted so frame_for_distance() inverts the full range exactly.
"""

import bisect
import math
from typing import NamedTuple, Tuple

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
FPS = 24.0
DURATION = 46.0
FRAME_START = 1
FRAME_END = 1104
FRAME_AT_DURATION = 1.0 + DURATION * FPS  # 1105.0

SENSOR_WIDTH_MM = 36.0
SENSOR_HEIGHT_MM = 20.25
FOCAL_LENGTH_MM = 24.0
VFOV_DEG = 2.0 * math.degrees(
    math.atan((SENSOR_HEIGHT_MM * 0.5) / FOCAL_LENGTH_MM)
)

SUN_ELEVATION_DEG = 7.0
SUN_AZIMUTH_WEST_DEG = 8.0
_el = math.radians(SUN_ELEVATION_DEG)
_az = math.radians(SUN_AZIMUTH_WEST_DEG)
SUN_DIR = (-math.sin(_az) * math.cos(_el),
           math.cos(_az) * math.cos(_el),
           math.sin(_el))

# From 12 mm down: camera elevation 45 deg above target, looking down along
# VIEW_DIR; leaf plane z = y, upper-side normal toward camera.
VIEW_ELEVATION_DEG = 45.0
_v = math.radians(VIEW_ELEVATION_DEG)
VIEW_DIR = (0.0, math.cos(_v), -math.sin(_v))       # camera looks north/down
LEAF_NORMAL = (0.0, -math.cos(_v), math.sin(_v))    # leaf upper side to camera

# Terrain assumption (metres, relative to target/leaf origin).
TERRAIN_SLOPE_SOUTH = 0.10
TERRAIN_TARGET_GROUND_Z = -0.60

# Pacing keys (time s, distance m).  Curve stays within 3% (limit 6%).
TARGET_DISTANCE_KEYS = (
    (0.0, 900.0), (6.0, 480.0), (7.7, 185.0), (9.2, 95.0), (10.7, 45.0),
    (12.5, 20.0), (14.5, 9.0), (19.7, 3.5), (22.7, 1.0), (24.2, 0.45),
    (25.7, 0.18), (27.2, 0.06), (28.7, 0.03), (30.0, 0.019),
    (31.5, 0.012), (33.0, 0.005), (34.5, 0.0017), (36.0, 0.00045),
    (37.5, 0.00017), (39.0, 80e-6), (40.5, 58e-6), (43.5, 30e-6),
    (46.0, 20e-6),
)

# Camera elevation/pitch key table from the reviewer (distance m, elevation
# deg above target as seen from target, aim pitch deg relative horizontal).
CAMERA_KEYS = (
    (900.0, 15.0, -5.0),
    (480.0, 22.0, -6.0),
    (185.0, 40.0, -38.0),
    (95.0, 58.0, -58.0),
    (45.0, 60.0, -60.0),
    (20.0, 38.0, -36.0),
    (9.0, 9.0, -3.0),
    (3.5, 7.0, -3.0),
    (1.0, 10.0, -8.0),
    (0.45, 17.0, -16.0),
    (0.18, 27.0, -27.0),
    (0.06, 36.0, -36.0),
    (0.03, 41.0, -41.0),
    (0.012, 45.0, -45.0),
)
_TARGET_AT_18CM = 0.18
_FIXED_VIEW_DISTANCE = 0.012

AZIMUTH_START_DEG = 12.0
AZIMUTH_END_DISTANCE = 9.0
_U9 = math.log(900.0 / AZIMUTH_END_DISTANCE)
_U18 = math.log(900.0 / 0.18)
_U12 = math.log(900.0 / 0.012)

# Limits checked by `python3 src/path.py`
MAX_KEY_REL_ERROR = 0.06
MAX_SPEED = 0.95
MAX_ELEV_PITCH_KEY_ERROR_DEG = 2.0
MAX_AIM_CHANGE_DEG_PER_FRAME = 1.4
MAX_ROLL_TOTAL_DEG = 6.0
MAX_ROLL_CHANGE_DEG_PER_FRAME = 0.15
HORIZON_MIN = 0.36
HORIZON_MAX = 0.40
MAX_D2_JUMP_RATIO = 1.00

# ---------------------------------------------------------------------------
# Speed spline data: knots (s) and speed (positive ln-units/s)
# ---------------------------------------------------------------------------
_SPEED_T = [
    0.0, 3.0, 6.0, 6.85, 7.7, 8.45, 9.2, 9.95, 10.7, 11.6,
    12.5, 13.5, 14.5, 17.1, 19.7, 21.2, 22.7, 23.45, 24.2, 24.95,
    25.7, 26.45, 27.2, 27.95, 28.7, 29.35, 30.0, 30.75, 31.5, 32.25,
    33.0, 33.75, 34.5, 35.25, 36.0, 36.75, 37.5, 38.25, 39.0, 39.75,
    40.5, 42.0, 43.5, 44.75, 46.0,
]

_SPEED_V = [
    0.04, 0.0668619501697, 0.382095216622, 0.562367428322, 0.552677045679, 0.474545107947, 0.442490715121, 0.458818086495, 0.479714792909, 0.48134548609,
    0.450259734314, 0.380287280995, 0.288336987616, 0.139202579837, 0.282431232455, 0.406153838299, 0.488730214322, 0.529982538962, 0.584773407457, 0.651172944008,
    0.707296554507, 0.707736764817, 0.626418777283, 0.496526330723, 0.37453227026, 0.306519432731, 0.288357079288, 0.331754183018, 0.42881304335, 0.546214269334,
    0.656842522282, 0.760445792235, 0.846876768134, 0.863822171156, 0.786898505166, 0.682855754601, 0.601255623671, 0.475854456706, 0.294690015922, 0.238347221738,
    0.231192604638, 0.223692604638, 0.216192604638, 0.175993837198, 0.0,
]

# ---------------------------------------------------------------------------
# Elevation and pitch curves in u = ln(900/d): C2 piecewise quintics.
# Segment tuple: (u0, h, a, b, c, d, e, g) with s=(u-u0)/h in [0,1] and
# value(s)=a+s*(b+s*(c+s*(d+s*(e+s*g)))).  Values are degrees.
# ---------------------------------------------------------------------------
_ELEV_SEGS = [
    (0, 0.6286086594, 15, 5.065892668, 0, 5.890459737, -5.697623772, 1.741271367),
    (0.6286086594, 0.9534302788, 22, 13.12447654, 2.066630589, 6.741518316, -3.593327055, -0.3392983927),
    (1.582038938, 0.6664789335, 40, 14.96803224, -1.300660601, 79.01479769, -127.2972946, 52.61512529),
    (2.248517872, 0.7472144018, 58, 3.697008676, -2.374102873, 1.894614932, -1.454955949, 0.2374352136),
    (2.995732274, 0.8109302162, 60, 0, -3.587197586, -108.7844211, 143.5258633, -53.15424459),
    (3.80666249, 0.7985076962, 38, -24.80946331, -0.3177633134, -123.8479856, 206.1640327, -86.18882056),
    (4.605170186, 0.9444616088, 9, -3.875884595, 4.524668743, -9.465733497, 10.86099914, -4.044049796),
    (5.549631795, 1.252762968, 7, 0, 1.500722833, 8.028609986, -10.47936527, 3.95003245),
    (6.802394763, 0.7985076962, 10, 3.135979779, 0.8981469409, 18.10345637, -24.18967479, 9.0520917),
    (7.60090246, 0.9162907319, 17, 8.886731981, 0.7787143542, 9.70239037, -15.90045665, 6.532619942),
    (8.517193191, 1.098612289, 27, 10.3263225, -0.2740756881, -5.444834089, 7.018546065, -2.625958792),
    (9.61580548, 0.6931471806, 36, 5.292276101, -0.3012967777, 3.530041648, -6.138803819, 2.617782848),
    (10.30895266, 0.9162907319, 41, 5.041181321, -0.6398733142, 11.67253202, -21.59016937, 9.516329351),
]

_PITCH_SEGS = [
    (0, 0.6286086594, -5, 0, 0, -4.262914523, 5.323430917, -2.060516395),
    (0.6286086594, 0.9534302788, -6, -2.726478594, -3.343328204, -170.6466558, 232.3405302, -87.62406762),
    (1.582038938, 0.6664789335, -38, -21.0487968, 1.231003392, -61.39429303, 106.6193853, -45.40729888),
    (2.248517872, 0.7472144018, -58, -3.731842586, 3.383011815, -4.424185043, 3.626704986, -0.8536891716),
    (2.995732274, 0.8109302162, -60, 0, 3.926588354, 116.1842492, -152.1300526, 56.01921503),
    (3.80666249, 0.7985076962, -36, 27.5531402, -0.1055206195, 161.2651703, -267.4263395, 111.7135496),
    (4.605170186, 0.9444616088, -3, 0, -5.221750132, 15.21414933, -14.76304827, 4.770649068),
    (5.549631795, 1.252762968, -3, 0, -0.7936756334, -20.29652101, 25.35979468, -9.269598036),
    (6.802394763, 0.7985076962, -8, -4.707641436, -0.9021143295, -14.64597813, 19.53238625, -7.276652354),
    (7.60090246, 0.9162907319, -16, -9.98732498, -0.5428427635, -13.80644715, 22.80332742, -9.466712534),
]


# Roll: smooth C2 bank during the dive/swing, zero elsewhere.
_ROLL_START_T = 6.0
_ROLL_END_T = 14.5
_ROLL_AMPLITUDE_DEG = -2.5


# ---------------------------------------------------------------------------
# Pure-Python spline helpers
# ---------------------------------------------------------------------------
def _thomas(sub, diag, sup, rhs):
    n = len(diag)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = sup[0] / diag[0]
    dp[0] = rhs[0] / diag[0]
    for i in range(1, n):
        den = diag[i] - sub[i] * cp[i - 1]
        cp[i] = sup[i] / den if i < n - 1 else 0.0
        dp[i] = (rhs[i] - sub[i] * dp[i - 1]) / den
    x = [0.0] * n
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def _natural_segments(t, y):
    n = len(t) - 1
    h = [t[i + 1] - t[i] for i in range(n)]
    M = [0.0] * (n + 1)
    if n > 1:
        m = n - 1
        sub = [0.0] * m
        diag = [0.0] * m
        sup = [0.0] * m
        rhs = [0.0] * m
        for j in range(m):
            i = j + 1
            sub[j] = h[i - 1] if j > 0 else 0.0
            diag[j] = 2.0 * (h[i - 1] + h[i])
            sup[j] = h[i] if i < n - 1 else 0.0
            rhs[j] = 6.0 * ((y[i + 1] - y[i]) / h[i]
                            - (y[i] - y[i - 1]) / h[i - 1])
        interior = _thomas(sub, diag, sup, rhs)
        for j in range(m):
            M[j + 1] = interior[j]
    segs = []
    for i in range(n):
        a = y[i]
        c = M[i] * 0.5
        d = (M[i + 1] - M[i]) / (6.0 * h[i])
        b = (y[i + 1] - y[i]) / h[i] - h[i] * (2.0 * M[i] + M[i + 1]) / 6.0
        segs.append((t[i], t[i + 1], a, b, c, d))
    return segs


def _seg_eval(segs, t, der=0):
    starts = [s[0] for s in segs]
    idx = bisect.bisect_right(starts, t) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(segs):
        idx = len(segs) - 1
    t0, _t1, a, b, c, d = segs[idx]
    u = t - t0
    if der == 0:
        return a + u * (b + u * (c + u * d))
    if der == 1:
        return b + u * (2.0 * c + u * (3.0 * d))
    if der == 2:
        return 2.0 * c + 6.0 * d * u
    return 6.0 * d


_SPEED_SEGS = _natural_segments(_SPEED_T, _SPEED_V)
_SPEED_INT = [0.0] * len(_SPEED_T)
for _seg in _SPEED_SEGS:
    _t0, _t1, _a, _b, _c, _d = _seg
    _h = _t1 - _t0
    _i = _SPEED_T.index(_t0)
    _inc = (_a * _h + _b * _h ** 2 / 2.0 + _c * _h ** 3 / 3.0
            + _d * _h ** 4 / 4.0)
    _SPEED_INT[_i + 1] = _SPEED_INT[_i] + _inc
_LN_START_DISTANCE = math.log(900.0)
_LN_END_DISTANCE = _LN_START_DISTANCE - _SPEED_INT[-1]


def _speed(t):
    if t <= 0.0:
        return _SPEED_V[0]
    if t >= DURATION:
        return 0.0
    return _seg_eval(_SPEED_SEGS, t, 0)


def _speed_accel(t):
    if t <= 0.0 or t >= DURATION:
        return 0.0
    return -_seg_eval(_SPEED_SEGS, t, 1)


def _speed_integral(t):
    if t <= 0.0:
        return 0.0
    if t >= DURATION:
        return _SPEED_INT[-1]
    idx = bisect.bisect_right(_SPEED_T, t) - 1
    if idx >= len(_SPEED_SEGS):
        idx = len(_SPEED_SEGS) - 1
    t0, _t1, a, b, c, d = _SPEED_SEGS[idx]
    u = t - t0
    return _SPEED_INT[idx] + (a * u + b * u ** 2 / 2.0
                              + c * u ** 3 / 3.0 + d * u ** 4 / 4.0)


def ln_distance_at_time(t):
    return _LN_START_DISTANCE - _speed_integral(t)


def distance_at_time(t):
    return math.exp(ln_distance_at_time(t))


def frame_of_time(t):
    return 1.0 + t * FPS


def time_of_frame(frame):
    return (float(frame) - 1.0) / FPS


def _quintic_eval(segs, u):
    starts = [s[0] for s in segs]
    idx = bisect.bisect_right(starts, u) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(segs):
        idx = len(segs) - 1
    u0, h, a, b, c, d, e, g = segs[idx]
    s = (u - u0) / h
    return a + s * (b + s * (c + s * (d + s * (e + s * g))))


def _azimuth_deg(u):
    """Camera-position azimuth around target: 12 deg east of south at 900 m
    easing C2 to 0 at 9 m and staying 0 inward."""
    if u <= 0.0:
        return AZIMUTH_START_DEG
    if u >= _U9:
        return 0.0
    x = u / _U9
    # quintic smoothstep with zero 1st and 2nd derivatives at both ends
    q = x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
    return AZIMUTH_START_DEG * (1.0 - q)


def elevation_pitch_deg(distance):
    """Return (elevation_deg, pitch_deg) at a given distance (m)."""
    u = math.log(900.0 / max(distance, 1e-12))
    if u >= _U12:
        return 45.0, -45.0
    if u < 0.0:
        u = 0.0
    elev = _quintic_eval(_ELEV_SEGS, u)
    if u >= _U18:
        pitch = -elev
    else:
        pitch = _quintic_eval(_PITCH_SEGS, u)
    return elev, pitch


def azimuth_deg_at_distance(distance):
    u = math.log(900.0 / max(distance, 1e-12))
    return _azimuth_deg(u)


def _roll_deg(t):
    if t <= _ROLL_START_T or t >= _ROLL_END_T:
        return 0.0
    x = (t - _ROLL_START_T) / (_ROLL_END_T - _ROLL_START_T)
    s = math.sin(math.pi * x)
    return _ROLL_AMPLITUDE_DEG * s * s * s


def ground_height(x, y):
    """Assumed terrain height under a world (x, y) position (metres).

    Plane hillside rising to the south at 10%; the target/log top is at z=0
    and local ground under the log is z=-0.6 m.
    """
    return TERRAIN_TARGET_GROUND_Z + TERRAIN_SLOPE_SOUTH * max(0.0, -float(y))


# ---------------------------------------------------------------------------
# Public state API
# ---------------------------------------------------------------------------
class CameraState(NamedTuple):
    distance: float                         # metres, camera to target
    position: Tuple[float, float, float]    # metres, world coords (x, y, z)
    aim: Tuple[float, float, float]         # unit vector, direction of view
    roll: float                             # degrees
    focal_length: float                     # mm (36 mm sensor width)
    focus_distance: float                   # metres


def state(frame):
    """Camera state at `frame` (1-indexed; floats allowed for motion blur).

    Valid for frames 1..1105 (frame 1105.0 is the 46.0 s key).  Returns
    CameraState(distance, position, aim, roll, focal_length, focus_distance).
    """
    t = time_of_frame(frame)
    if not math.isfinite(t):
        raise ValueError("frame must be finite")
    if t < -1e-12 or t > DURATION + 1e-12:
        raise ValueError("frame out of range: valid frames are 1..1105 "
                         "(t = 0..46 s)")
    t = min(max(t, 0.0), DURATION)
    d = distance_at_time(t)
    u = math.log(900.0 / d)
    elev_deg, pitch_deg = elevation_pitch_deg(d)
    az_deg = _azimuth_deg(u)
    el = math.radians(elev_deg)
    az = math.radians(az_deg)
    # camera above target, south/east position
    x = d * math.cos(el) * math.sin(az)
    y = -d * math.cos(el) * math.cos(az)
    z = d * math.sin(el)
    position = (x, y, z)
    # heading follows target horizontally: yaw = -az
    yaw = -az
    pr = math.radians(pitch_deg)
    aim = (math.sin(yaw) * math.cos(pr),
           math.cos(yaw) * math.cos(pr),
           math.sin(pr))
    return CameraState(
        distance=d,
        position=position,
        aim=aim,
        roll=_roll_deg(t),
        focal_length=FOCAL_LENGTH_MM,
        focus_distance=d,
    )


def frame_for_distance(d):
    """Invert distance(frame) exactly; valid for 20e-6 .. 900 m."""
    d = float(d)
    if not math.isfinite(d):
        raise ValueError("distance must be finite")
    d_min = math.exp(_LN_END_DISTANCE)
    d_max = math.exp(_LN_START_DISTANCE)
    if d < d_min - 1e-15 or d > d_max + 1e-9:
        raise ValueError("distance %.12g outside path range [%.12g, %.12g] m"
                         % (d, d_min, d_max))
    target = math.log(min(max(d, d_min), d_max))
    lo, hi = 0.0, DURATION
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if ln_distance_at_time(mid) > target:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    for _ in range(4):
        sp = _speed(t)
        if sp <= 0.0:
            break
        t -= (ln_distance_at_time(t) - target) / (-sp)
    return frame_of_time(min(max(t, 0.0), DURATION))


def horizon_fraction(frame):
    """Horizon height as fraction from the top of the frame at `frame`."""
    st = state(frame)
    p_deg = math.degrees(math.asin(max(-1.0, min(1.0, st.aim[2]))))
    return 0.5 + p_deg / VFOV_DEG


# ---------------------------------------------------------------------------
# Self-check / table printed by `python3 src/path.py`
# ---------------------------------------------------------------------------
def _d2_jump_ratio(seq):
    n = len(seq)
    if n < 4:
        return 0.0
    d2 = [seq[i + 2] - 2.0 * seq[i + 1] + seq[i] for i in range(n - 2)]
    d3 = [d2[i + 1] - d2[i] for i in range(len(d2) - 1)]
    m2 = max(abs(x) for x in d2)
    if m2 == 0.0:
        return 0.0
    return max(abs(x) for x in d3) / m2


def main():
    errors = []

    def angle_between(a, b):
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
        return math.degrees(math.acos(dot))

    # 1) Pacing table with camera height, elevation, pitch, azimuth, terrain
    print("Distance pacing + camera table (height = camera z above target/leaf):")
    header = ("  time(s)  frame   wanted(m)  actual(m)  err%    speed/s  "
              "elev    pitch   az     cam_x     cam_y    cam_z   ground   "
              "above_gnd")
    print(header)
    for t, want in TARGET_DISTANCE_KEYS:
        got = distance_at_time(t)
        rel = (got / want - 1.0) * 100.0
        fr = frame_of_time(t)
        sp = _speed(t)
        st = state(fr)
        px, py, pz = st.position
        el_deg, pitch_deg = elevation_pitch_deg(got)
        az_deg = azimuth_deg_at_distance(got)
        gz = ground_height(px, py)
        print("  %7.2f %6.1f %10.5g %10.5g %+6.2f %7.4f %6.2f %6.2f %5.2f "
              "%9.4g %9.4g %8.4g %7.3f %8.3f"
              % (t, fr, want, got, rel, sp, el_deg, pitch_deg, az_deg,
                 px, py, pz, gz, pz - gz))
        if abs(got / want - 1.0) > MAX_KEY_REL_ERROR:
            errors.append("key t=%.2f distance error %.3f%% > 6%%" %
                          (t, rel))

    # Speed checks
    n_grid = 9200
    t_grid = [DURATION * i / n_grid for i in range(n_grid + 1)]
    speeds = [_speed(t) for t in t_grid]
    v_max = max(speeds)
    print("\nSpeed: max %.4f /s (limit %.2f), start %.4f, end %.4f"
          % (v_max, MAX_SPEED, speeds[0], speeds[-1]))
    if v_max > MAX_SPEED:
        errors.append("speed %.4f exceeds %.2f" % (v_max, MAX_SPEED))
    if min(speeds[:-1]) <= 0.0:
        errors.append("speed is not positive on [0, 46)")
    for i in range(1, len(t_grid)):
        if t_grid[i] < DURATION + 1e-12:
            if distance_at_time(t_grid[i]) >= distance_at_time(t_grid[i - 1]):
                errors.append("distance not strictly falling at t=%.4f"
                              % t_grid[i])
                break
    i36 = min(i for i, t in enumerate(t_grid) if t >= 36.0)
    for i in range(i36 + 1, len(t_grid)):
        if speeds[i] > speeds[i - 1] + 1e-9:
            errors.append("speed rises after 36 s at t=%.3f" % t_grid[i])
            break
    print("Speed at 44, 45, 45.5, 46 s: %.4f, %.4f, %.4f, %.4f"
          % (_speed(44.0), _speed(45.0), _speed(45.5), _speed(46.0)))

    # 2) Camera key table: desired vs actual elevation/pitch, height, terrain
    print("\nCamera key table (elev = camera elevation above target; pitch = "
          "aim relative horizontal):")
    print("  dist(m)  frame    elev_want elev_act  d_elev   pitch_want "
          "pitch_act d_pitch  az(deg)  cam_z(m)  ground(m)  above_gnd(m)")
    max_ep_err = 0.0
    for dist, e_want, p_want in CAMERA_KEYS:
        fr = frame_for_distance(dist)
        t = time_of_frame(fr)
        st = state(fr)
        e_act, p_act = elevation_pitch_deg(dist)
        az = azimuth_deg_at_distance(dist)
        gz = ground_height(st.position[0], st.position[1])
        max_ep_err = max(max_ep_err, abs(e_act - e_want), abs(p_act - p_want))
        print("  %7.4g %7.2f  %8.2f %8.2f %+6.2f  %10.2f %9.2f %+6.2f  "
              "%7.2f  %8.4g  %8.3f  %10.3f"
              % (dist, fr, e_want, e_act, e_act - e_want, p_want, p_act,
                 p_act - p_want, az, st.position[2], gz,
                 st.position[2] - gz))
        if abs(e_act - e_want) > MAX_ELEV_PITCH_KEY_ERROR_DEG or \
           abs(p_act - p_want) > MAX_ELEV_PITCH_KEY_ERROR_DEG:
            errors.append("camera key %.4g m off by > %.1f deg" %
                          (dist, MAX_ELEV_PITCH_KEY_ERROR_DEG))
    print("Camera key max elevation/pitch deviation: %.4f deg (limit %.1f)"
          % (max_ep_err, MAX_ELEV_PITCH_KEY_ERROR_DEG))

    # Monotone between camera keys in ln(distance)
    mono_ok = True
    us = [math.log(900.0 / k[0]) for k in CAMERA_KEYS]
    for i in range(len(CAMERA_KEYS) - 1):
        uu = [us[i] + (us[i + 1] - us[i]) * j / 200.0 for j in range(201)]
        evs = []
        pvs = []
        for uu_i in uu:
            dd = 900.0 * math.exp(-uu_i)
            e, p = elevation_pitch_deg(dd)
            evs.append(e)
            pvs.append(p)
        de = CAMERA_KEYS[i + 1][1] - CAMERA_KEYS[i][1]
        dp = CAMERA_KEYS[i + 1][2] - CAMERA_KEYS[i][2]
        if abs(de) > 1e-9:
            sg = 1.0 if de > 0 else -1.0
            if any((evs[j + 1] - evs[j]) * sg < -1e-7
                   for j in range(len(evs) - 1)):
                mono_ok = False
                errors.append("elevation not monotone between keys %d-%d"
                              % (i, i + 1))
        if abs(dp) > 1e-9:
            sg = 1.0 if dp > 0 else -1.0
            if any((pvs[j + 1] - pvs[j]) * sg < -1e-7
                   for j in range(len(pvs) - 1)):
                mono_ok = False
                errors.append("pitch not monotone between keys %d-%d"
                              % (i, i + 1))
    print("Elevation/pitch monotone between every key pair: %s"
          % ("yes" if mono_ok else "NO"))

    # Azimuth checks
    az900 = azimuth_deg_at_distance(900.0)
    az9 = azimuth_deg_at_distance(9.0)
    az_small = max(abs(azimuth_deg_at_distance(dd))
                   for dd in (9.0, 3.5, 1.0, 0.18, 0.012, 20e-6))
    print("Azimuth: %.3f deg east of south at 900 m, %.3f at 9 m, "
          "max |az| for d<=9 m %.2e; heading follows target horizontally"
          % (az900, az9, az_small))
    if abs(az900 - AZIMUTH_START_DEG) > 1e-6 or az_small > 1e-9:
        errors.append("azimuth endpoints wrong")
    # azimuth monotone
    prev_az = az900
    for j in range(1, 501):
        uu = _U9 * j / 500.0
        azv = _azimuth_deg(uu)
        if azv > prev_az + 1e-9:
            errors.append("azimuth not easing monotonically to 0")
            break
        prev_az = azv

    # 3) Horizon at 900 and 480 m
    print("\nHorizon height (fraction from top, limit 0.36-0.40):")
    for dist in (900.0, 480.0):
        fr = frame_for_distance(dist)
        hf = horizon_fraction(fr)
        st = state(fr)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, st.aim[2]))))
        print("  distance %5.0f m -> frame %7.2f (t=%5.2f s), pitch %+6.2f, "
              "horizon %.4f (%.2f%% from top)"
              % (dist, fr, time_of_frame(fr), pitch, hf, hf * 100.0))
        if not (HORIZON_MIN <= hf <= HORIZON_MAX):
            errors.append("horizon at %.0f m is %.3f, outside [%.2f, %.2f]"
                          % (dist, hf, HORIZON_MIN, HORIZON_MAX))
    # horizon leaves top of frame during dive
    for f in range(FRAME_START, FRAME_END + 1):
        if horizon_fraction(float(f)) < 0.0:
            print("  horizon leaves top of frame at frame %d (t=%.2f s)"
                  % (f, time_of_frame(f)))
            break

    # 4) Per-frame limits
    frames = [float(f) for f in range(FRAME_START, FRAME_END + 2)]
    states = [state(f) for f in frames]
    n_f = len(states)
    ln_d = [math.log(s.distance) for s in states]
    pos_x = [s.position[0] for s in states]
    pos_y = [s.position[1] for s in states]
    pos_z = [s.position[2] for s in states]
    aim_x = [s.aim[0] for s in states]
    aim_y = [s.aim[1] for s in states]
    aim_z = [s.aim[2] for s in states]
    rolls = [s.roll for s in states]
    aim_changes = [angle_between(states[i].aim, states[i + 1].aim)
                   for i in range(n_f - 1)]
    max_aim = max(aim_changes)
    i_aim = aim_changes.index(max_aim)
    roll_changes = [abs(rolls[i + 1] - rolls[i]) for i in range(n_f - 1)]
    max_roll_ch = max(roll_changes)
    i_roll = roll_changes.index(max_roll_ch)
    roll_total = max(rolls) - min(rolls)
    print("\nWorst per-frame changes (frames 1..1105):")
    print("  aim change: max %.4f deg/frame at frame %.0f (limit %.2f)"
          % (max_aim, frames[i_aim + 1], MAX_AIM_CHANGE_DEG_PER_FRAME))
    print("  roll: range %.3f to %.3f, total %.4f deg (limit %.1f), "
          "max change %.4f deg/frame at frame %.0f (limit %.2f)"
          % (min(rolls), max(rolls), roll_total, MAX_ROLL_TOTAL_DEG,
             max_roll_ch, frames[i_roll + 1],
             MAX_ROLL_CHANGE_DEG_PER_FRAME))
    if max_aim > MAX_AIM_CHANGE_DEG_PER_FRAME:
        errors.append("aim change %.4f > %.2f deg/frame" %
                      (max_aim, MAX_AIM_CHANGE_DEG_PER_FRAME))
    if roll_total > MAX_ROLL_TOTAL_DEG:
        errors.append("roll total %.3f > %.1f deg" %
                      (roll_total, MAX_ROLL_TOTAL_DEG))
    if max_roll_ch > MAX_ROLL_CHANGE_DEG_PER_FRAME:
        errors.append("roll change %.4f > %.2f deg/frame" %
                      (max_roll_ch, MAX_ROLL_CHANGE_DEG_PER_FRAME))
    # dense sub-frame check
    sub_states = [state(FRAME_START + 0.1 * i)
                  for i in range(int((FRAME_END - FRAME_START) * 10) + 1)]
    dense_aim = max(angle_between(sub_states[i].aim, sub_states[i + 1].aim)
                    for i in range(len(sub_states) - 1)) * 10.0
    dense_roll = max(abs(sub_states[i + 1].roll - sub_states[i].roll)
                     for i in range(len(sub_states) - 1)) * 10.0
    print("  dense sub-frame (0.1 frame): aim %.4f deg/frame, roll %.4f"
          % (dense_aim, dense_roll))
    if dense_aim > MAX_AIM_CHANGE_DEG_PER_FRAME:
        errors.append("dense aim change %.4f > %.2f" %
                      (dense_aim, MAX_AIM_CHANGE_DEG_PER_FRAME))
    if dense_roll > MAX_ROLL_CHANGE_DEG_PER_FRAME:
        errors.append("dense roll change %.4f > %.2f" %
                      (dense_roll, MAX_ROLL_CHANGE_DEG_PER_FRAME))

    # Second-difference smoothness
    seqs = {
        "ln(distance)": ln_d, "position.x": pos_x, "position.y": pos_y,
        "position.z": pos_z, "aim.x": aim_x, "aim.y": aim_y,
        "aim.z": aim_z, "roll": rolls,
    }
    print("\nSecond-difference smoothness (max |D3| / max |D2|, limit %.2f):"
          % MAX_D2_JUMP_RATIO)
    for name, seq in seqs.items():
        ratio = _d2_jump_ratio(seq)
        print("  %-12s %.4f" % (name, ratio))
        if ratio > MAX_D2_JUMP_RATIO:
            errors.append("second-difference jump ratio for %s is %.3f"
                          % (name, ratio))

    # 5) Geometry/heading/leaf/terrain checks
    min_z = min(s.position[2] for s in states)
    min_upper = min(s.position[2] - s.position[1] for s in states)
    max_heading_err = 0.0
    max_center_err = 0.0
    fixed_dev = 0.0
    min_clearance = 1e9
    for fr, s in zip(frames, states):
        px, py, pz = s.position
        gz = ground_height(px, py)
        min_clearance = min(min_clearance, pz - gz)
        # horizontal heading error: aim xy vs direction to target xy
        distxy = math.hypot(px, py)
        if distxy > 1e-9:
            dx, dy = -px / distxy, -py / distxy
            alen = math.hypot(s.aim[0], s.aim[1])
            if alen > 1e-12:
                dot = (s.aim[0] * dx + s.aim[1] * dy) / alen
                dot = max(-1.0, min(1.0, dot))
                max_heading_err = max(max_heading_err,
                                      math.degrees(math.acos(dot)))
        if s.distance <= _TARGET_AT_18CM:
            norm = math.sqrt(px * px + py * py + pz * pz)
            dir_to = (-px / norm, -py / norm, -pz / norm)
            max_center_err = max(max_center_err,
                                 angle_between(s.aim, dir_to))
        if s.distance <= _FIXED_VIEW_DISTANCE:
            fixed_dev = max(fixed_dev, angle_between(s.aim, VIEW_DIR))
    print("\nCamera above leaf: min camera z = %.4e m (>0), min (z-y) on "
          "upper side of plane z=y = %.4e m (>0)" % (min_z, min_upper))
    print("Heading follows target horizontally: max horizontal error = "
          "%.3e deg" % max_heading_err)
    print("Target centred for d <= 18 cm: max angle off centre = %.3e deg"
          % max_center_err)
    print("Fixed view from d <= 12 mm: max deviation from VIEW_DIR = "
          "%.3e deg (aim pitch %.2f deg, camera elevation %.2f deg)"
          % (fixed_dev, -VIEW_ELEVATION_DEG, VIEW_ELEVATION_DEG))
    print("Terrain clearance: min height above assumed ground = %.3f m"
          % min_clearance)
    if min_z <= 0.0:
        errors.append("camera not above leaf (min z %.3e)" % min_z)
    if min_upper <= 0.0:
        errors.append("camera not on upper side of leaf plane")
    if max_heading_err > 1e-5:
        errors.append("heading does not follow target (%.3e deg)" %
                      max_heading_err)
    if max_center_err > 1e-5:
        errors.append("target not centred from 18 cm down (%.3e deg)" %
                      max_center_err)
    if fixed_dev > 1e-5:
        errors.append("view not fixed from 12 mm down (%.3e deg)" % fixed_dev)
    if min_clearance <= 0.25:
        errors.append("camera too close to assumed ground (%.3f m)" %
                      min_clearance)
    # camera comes from south/east initially, south later
    if not (states[0].position[0] > 0.0 and states[0].position[1] < 0.0):
        errors.append("camera at 900 m is not east of south")

    # 6) frame_for_distance round-trip
    max_rt_err = 0.0
    for want in (900.0, 480.0, 185.0, 20.0, 9.0, 1.0, 0.18, 0.012, 20e-6):
        fr = frame_for_distance(want)
        got = state(fr).distance
        max_rt_err = max(max_rt_err, abs(got / want - 1.0))
    print("frame_for_distance round-trip max relative error: %.3e"
          % max_rt_err)
    if max_rt_err > 1e-9:
        errors.append("frame_for_distance round-trip error %.3e" % max_rt_err)

    if errors:
        print("\nFAILED LIMIT CHECKS:")
        for e in errors:
            print("  - " + e)
        raise SystemExit(1)
    print("\nAll path checks passed.")


if __name__ == "__main__":
    main()
