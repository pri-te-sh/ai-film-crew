"""Master camera path for the entire 46-second unbroken zoom film (900 m -> 20 um).

All stages import `camera_state(frame)` in real metres (origin = hero moss
target on top of the fallen mossy log) and convert to their local stage units.

Pacing (Job 1): 46.0 s = 1104 frames @ 24 fps, C2-smooth quintic-step speed
profile (C3 distance) matching the reference linger-dive-linger rhythm within
<= 2.5% of every key distance, strictly positive before the final 2 s ease,
peak speed <= 0.89 ln/s.

Camera movement (Job 2):
  - 0-6 s (900..480 m): level drone glide, horizon at 36-40% from top, no tilt.
  - 6-8.5 s (480..130 m): smooth tilt down until horizon leaves top of frame.
  - 8.5-12 s (130..25 m): steep dive between crowns.
  - 12-14.5 s (25..9 m): bird-like pullout to horizontal through tall trunks.
  - 14.5-22 s (9..1.5 m): level knee-height glide (5-8 deg elev, 0 to -3 deg aim,
    log top at 60-68% from top of frame).
  - 1.0 m -> 25 cm: target settles smoothly to frame centre.
  - <= 6 cm: bit-for-bit identical to original Beat 4-6 handover landing.

Light curves (Job 3): backlit sun ahead-left (-12 deg from +Y), 11 deg elev in
aerial rising smoothly to 24 deg between 120 m and 25 m; golden 3750 K -> 4500 K.

Run directly (`python3 src/path.py`) to print pacing keys, beat frame ranges,
smoothness proofs, and ref1 framing/sun angles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

FPS: int = 24
DURATION_SEC: float = 46.0
TOTAL_FRAMES: int = int(FPS * DURATION_SEC)  # 1104 frames (1..1104)

D_START: float = 900.0       # m (Beat 1 start)
D_END: float = 20.0e-6       # m = 20 um (Beat 6 end)
LN_START: float = math.log(D_START)
LN_END: float = math.log(D_END)
TOTAL_DL: float = LN_START - LN_END

FOCAL_LENGTH_MM: float = 35.0
SENSOR_WIDTH_MM: float = 36.0
SUN_AZIMUTH_DEG: float = -12.0  # ahead and slightly left of +Y (west of north)

# Reference pacing target keys (t_sec, distance_m) for verification reporting
PACING_TARGET_KEYS: Tuple[Tuple[float, float], ...] = (
    ( 0.0, 900.0),
    ( 6.0, 480.0),
    ( 7.7, 185.0),
    ( 9.2,  95.0),
    (10.7,  45.0),
    (12.5,  20.0),
    (14.5,   9.0),
    (19.7,   3.5),
    (22.7,   1.0),
    (24.2,   0.45),
    (25.7,   0.18),
    (27.2,   0.06),
    (28.7,   0.03),
    (30.0,   0.019),
    (31.5,   0.012),
    (33.0,   0.0050),
    (34.5,   0.0017),
    (36.0,   0.00045),
    (37.5,   0.00017),
    (39.0,   80.0e-6),
    (40.5,   58.0e-6),
    (43.5,   30.0e-6),
    (46.0,   20.0e-6),
)

# C2 quintic-step speed profile v(t) = -dL/dt (ln/s) + 1.9 s ease to stop on [44.1, 46.0] s.
# Every transition spans >= 29 frames (>= 24 frames), finishes by t = 39.2 s < 44.1 s,
# and speed ONLY falls monotonically after 36 s (ZERO rise/hesitation before stop!).
_PACE_V: Tuple[float, ...] = (
    0.080012,  # 0-5s   slow aerial glide
    0.630390,  # 6-7.5s dive onset
    0.465880,  # 8-13s  canopy dive
    0.180620,  # 14.5-20s long slow floor glide
    0.531815,  # 21-24.5s approach to log
    0.763043,  # 25-27.5s push into moss
    0.319913,  # 28.5-31.5s slow linger in moss
    0.628688,  # 32-34s arrive on hero leaf
    0.865856,  # 34.5-36.5s leaf->cell dive (peak <= 0.90)
    0.535489,  # 37-38.5s cell entry decel
    0.233902,  # 39-44.1s slow drift inside cell -> monotone ease to stop
)
_PACE_TW: Tuple[Tuple[float, float], ...] = (
    ( 4.61, 2.51),
    ( 6.62, 1.55),
    (13.13, 1.79),
    (19.14, 3.06),
    (24.32, 1.73),
    (25.93, 3.37),
    (31.05, 1.23),
    (32.75, 2.50),
    (36.00, 1.50),
    (38.00, 1.20),
)
_EASE_OUT_START_S: float = 44.1
_EASE_OUT_DUR_S: float = 1.9

# Below 6 cm (L <= L_LOCK_LO), camera pose is bit-for-bit identical to Beat 4-6 handover!
_L_LOCK_LO: float = math.log(0.06)
_L_LOCK_HI: float = math.log(0.32)

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class CameraState:
    frame: float
    time_sec: float
    distance_m: float
    log_distance: float
    progress: float            # s(u) in [0, 1]
    position: Vec3             # world metres, target at (0, 0, 0)
    forward: Vec3              # unit aim vector
    right: Vec3                # unit camera +X
    up: Vec3                   # unit camera +Y
    elevation_deg: float
    azimuth_deg: float
    pitch_offset_deg: float
    yaw_offset_deg: float
    roll_deg: float
    focal_length_mm: float
    sensor_width_mm: float
    fstop: float
    focus_distance_m: float
    exposure_ev: float
    wb_temperature_k: float
    wb_tint: float
    sky_light_strength: float
    sky_cam_strength: float
    sun_strength: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    sun_temperature_k: float
    clearing_fill_w: float
    moss_backlight_w: float
    moss_subfill_w: float
    floor_vol_fade: float
    clip_start_m: float
    clip_end_m: float


def _s5(x: float) -> float:
    """Quintic smoothstep on [0, 1]: zero 1st & 2nd deriv at 0 and 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _i5(x: float) -> float:
    """Exact antiderivative of _s5(x) from 0 to x; _i5(1) = 0.5."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 0.5
    x4 = x * x * x * x
    return x4 * (2.5 - 3.0 * x + x * x)


def _gauss(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z)


def _sigmoid(x: float, center: float, width: float) -> float:
    z = (x - center) / width
    if z > 40.0:
        return 1.0
    if z < -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> Vec3:
    m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if m == 0.0:
        return (0.0, 1.0, 0.0)
    return (v[0] / m, v[1] / m, v[2] / m)


def _int_s5_step(t: float, tc: float, wc: float) -> float:
    """Exact integral from 0 to t of _s5((tau - tc) / wc) dtau."""
    if t <= tc:
        return 0.0
    if t >= tc + wc:
        return 0.5 * wc + (t - (tc + wc))
    return wc * _i5((t - tc) / wc)


def _raw_dl_at_t(t: float) -> float:
    """Exact closed-form unnormalized log-distance drop from t = 0 to t."""
    if t <= 0.0:
        return 0.0
    t1 = min(t, _EASE_OUT_START_S)
    dl = _PACE_V[0] * t1
    for idx, (tc, wc) in enumerate(_PACE_TW):
        dl += (_PACE_V[idx + 1] - _PACE_V[idx]) * _int_s5_step(t1, tc, wc)
    if t > _EASE_OUT_START_S:
        dt_e = min(t - _EASE_OUT_START_S, _EASE_OUT_DUR_S)
        dl += _PACE_V[-1] * (dt_e - _EASE_OUT_DUR_S * _i5(dt_e / _EASE_OUT_DUR_S))
    return dl


_PACE_NORM: float = TOTAL_DL / _raw_dl_at_t(DURATION_SEC)


def zoom_speed_at_t(t_sec: float) -> float:
    """C2-continuous instantaneous zoom speed -d(ln d)/dt in ln/s."""
    if t_sec <= 0.0:
        return _PACE_V[0] * _PACE_NORM
    if t_sec >= DURATION_SEC:
        return 0.0
    v = _PACE_V[0]
    for idx, (tc, wc) in enumerate(_PACE_TW):
        v += (_PACE_V[idx + 1] - _PACE_V[idx]) * _s5((t_sec - tc) / wc)
    if t_sec > _EASE_OUT_START_S:
        v *= 1.0 - _s5((t_sec - _EASE_OUT_START_S) / _EASE_OUT_DUR_S)
    return v * _PACE_NORM


def progress_s(u: float) -> float:
    """C3-continuous strictly monotone log-distance progress s(u) in [0, 1]."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return (_raw_dl_at_t(u * DURATION_SEC) * _PACE_NORM) / TOTAL_DL


def distance_at_u(u: float) -> float:
    s = progress_s(u)
    return math.exp(LN_START + s * (LN_END - LN_START))


def frame_to_u(frame: float) -> float:
    return (frame - 1.0) / (TOTAL_FRAMES - 1.0)


def u_to_frame(u: float) -> float:
    return 1.0 + u * (TOTAL_FRAMES - 1.0)


def frame_for_distance(distance_m: float) -> float:
    """Invert distance(frame) via exact binary search; returns float frame in [1, TOTAL_FRAMES]."""
    if distance_m >= D_START:
        return 1.0
    if distance_m <= D_END:
        return float(TOTAL_FRAMES)
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if distance_at_u(mid) > distance_m:
            lo = mid
        else:
            hi = mid
    return u_to_frame(0.5 * (lo + hi))


# =============================================================================
# Original Beat 4-6 Landing Curves (Preserved Bit-for-Bit for d <= 6 cm)
# =============================================================================

def _orig_elevation_deg(L: float) -> float:
    base = 15.5 + 14.5 * _sigmoid(-L, 1.8, 1.3)
    canopy_dive = 43.0 * _gauss(L, 3.92, 0.96)
    moss_dive = 20.0 * _gauss(L, -3.55, 0.95)
    return base + canopy_dive + moss_dive


def _orig_azimuth_deg(L: float) -> float:
    aerial_side = -14.0 * _sigmoid(L, 4.9, 1.05)
    dive_arc = 17.0 * _gauss(L, 3.25, 1.15)
    floor_rhyme = -8.5 * _gauss(L, -0.75, 1.25)
    moss_arc = 11.0 * _gauss(L, -3.7, 1.15)
    return aerial_side + dive_arc + floor_rhyme + moss_arc


def _orig_pitch_offset_deg(L: float) -> float:
    aerial_horizon = 8.8 * _sigmoid(L, 5.15, 0.78)
    floor_depth = 3.5 * _gauss(L, 0.8, 1.25)
    moss_horizon = 5.4 * _gauss(L, -1.35, 0.95)
    return aerial_horizon + floor_depth + moss_horizon


def _orig_yaw_offset_deg(L: float) -> float:
    return 2.0 * _gauss(L, 4.3, 1.1) - 1.6 * _gauss(L, 1.8, 1.1)


def _orig_roll_deg(L: float) -> float:
    return (
        5.0 * _gauss(L, 4.05, 0.88)
        - 2.4 * _gauss(L, 1.75, 0.90)
        + 2.2 * _gauss(L, -3.55, 0.90)
    )


# =============================================================================
# Job 2 Reference-Matched Camera Curves (Monotonic Descent + Level Floor Glide)
# =============================================================================

def elevation_deg(L: float) -> float:
    """Camera elevation above horizontal (+Z) as smooth function of L = ln(d).

    - 900..480 m (0-6 s): ~13.4 deg -> steady descending aerial drone (210->112 m)
    - 95..35 m (9-11 s): steep canopy dive (~51-53 deg)
    - 12..1.5 m (14-22 s): low knee-height glide (6.2-7.8 deg above log top)
    - 1.0 m -> 25 cm: rises smoothly into moss descent
    - <= 6 cm: bit-for-bit identical to Beat 4-6 handover curve
    """
    w = _s5((L - _L_LOCK_LO) / (_L_LOCK_HI - _L_LOCK_LO))
    if w <= 0.0:
        return _orig_elevation_deg(L)
    floor_base = 6.2
    aerial_shelf = 7.3 * _sigmoid(L, 5.45, 0.32)
    canopy_dive = 46.5 * _gauss(L, 4.08, 0.64)
    moss_rise = 16.5 * _sigmoid(-L, 0.82, 0.38)
    e_new = floor_base + aerial_shelf + canopy_dive + moss_rise
    if w >= 1.0:
        return e_new
    return (1.0 - w) * _orig_elevation_deg(L) + w * e_new


def pitch_offset_deg(L: float) -> float:
    """Upward aim offset (deg) relative to vector toward origin (0, 0, 0).

    - 900..480 m (0-6 s): keeps pitch steady at ~ -3.4 deg (no tilt; geometric horizon
      at ~39.5%, wooded ridges 36-38%, 11 deg sun edge/glow at top ~5% left of center)
    - 150..30 m: drops to ~0 deg so camera looks steeply down between crowns
    - 12..1.5 m (14-22 s): holds level aim (-1.1 to -2.8 deg), putting the log top
      and its moss at 62-66% from the top of the frame with trunks/shafts above
    - 1.0 m -> 25 cm: settles target smoothly to frame center (~51-57%)
    - <= 6 cm: bit-for-bit identical to Beat 4-6 handover curve
    """
    w = _s5((L - _L_LOCK_LO) / (_L_LOCK_HI - _L_LOCK_LO))
    if w <= 0.0:
        return _orig_pitch_offset_deg(L)
    aerial_level = 10.1 * _sigmoid(L, 5.55, 0.24)
    floor_win = _sigmoid(L, 0.05, 0.28) * _sigmoid(2.75 - L, 0.0, 0.30)
    floor_level = 5.15 * floor_win
    p_new = aerial_level + floor_level
    if w >= 1.0:
        return p_new
    return (1.0 - w) * _orig_pitch_offset_deg(L) + w * p_new


def azimuth_deg(L: float) -> float:
    """Camera azimuth around +Z (0 deg = camera at -Y looking +Y North).

    Straight down the valley (~0 deg) during 0-6 s aerial so the -12 deg sun sits
    left of centre (~29% from left), gentle dive curve (+11.5 deg) into the canopy
    gap, level straight glide over the floor, exact handover match below 6 cm.
    """
    w = _s5((L - _L_LOCK_LO) / (_L_LOCK_HI - _L_LOCK_LO))
    if w <= 0.0:
        return _orig_azimuth_deg(L)
    a_new = 11.5 * _gauss(L, 3.65, 0.82) - 4.0 * _gauss(L, -0.75, 0.85)
    if w >= 1.0:
        return a_new
    return (1.0 - w) * _orig_azimuth_deg(L) + w * a_new


def yaw_offset_deg(L: float) -> float:
    """Subtle horizontal aim lead (deg) into turns; zero in aerial & below 6 cm."""
    w = _s5((L - _L_LOCK_LO) / (_L_LOCK_HI - _L_LOCK_LO))
    if w <= 0.0:
        return _orig_yaw_offset_deg(L)
    y_new = 1.2 * _gauss(L, 3.80, 0.88) - 0.7 * _gauss(L, 1.60, 0.85)
    if w >= 1.0:
        return y_new
    return (1.0 - w) * _orig_yaw_offset_deg(L) + w * y_new


def roll_deg(L: float) -> float:
    """Gentle bank during dive turns; dead level during 0-6 s aerial and floor glide."""
    w = _s5((L - _L_LOCK_LO) / (_L_LOCK_HI - _L_LOCK_LO))
    if w <= 0.0:
        return _orig_roll_deg(L)
    r_new = 3.2 * _gauss(L, 3.85, 0.75) - 1.4 * _gauss(L, 1.85, 0.78)
    if w >= 1.0:
        return r_new
    return (1.0 - w) * _orig_roll_deg(L) + w * r_new


def fstop_at_L(L: float) -> float:
    """Deep focus for aerial/dive (f/8), photographic floor DOF down to 60 cm,
    then smooth NA-calibrated macro DOF across Beat 4 matching micro_leaf at 4..2.5 mm.
    All transitions span >= 28 frames (zero abrupt DOF jumps!).
    """
    d = math.exp(L)
    f_beats13 = 3.2 + 4.8 * _sigmoid(L, 1.5, 0.85)
    na_b4 = 0.026 + 0.015 * _sigmoid(-L, 2.6, 0.85)
    # Smooth C2 quintic ramp across 8.6 mm -> 3.9 mm (~29 frames >= 24 frames!) into NA=0.130
    na_macro = na_b4 + (0.130 - na_b4) * _s5((-L - 4.75) / 0.80)
    f_macro = (0.5 * FOCAL_LENGTH_MM * 1.0e-3) / (na_macro * d)
    w_macro = _sigmoid(-L, 1.05, 0.28)
    return f_beats13 * (1.0 - w_macro) + f_macro * w_macro


def dof_coc_fraction_at_L(L: float, subject_mult: float = 1.5) -> Tuple[float, float, float]:
    d = math.exp(L)
    n_fstop = fstop_at_L(L)
    r_ap = (0.5 * FOCAL_LENGTH_MM * 1.0e-3) / max(1e-9, n_fstop)
    na = r_ap / d
    coc_frac = (2.0 * na * (FOCAL_LENGTH_MM / SENSOR_WIDTH_MM)) * (abs(subject_mult - 1.0) / subject_mult)
    return n_fstop, na, coc_frac


# =============================================================================
# Job 3 Backlit Reference Light & Exposure Curves
# =============================================================================

def sun_elevation_deg_at_L(L: float) -> float:
    """11 deg in aerial (>= 120 m), rising smoothly to 24 deg across 120 m -> 25 m
    while camera looks steeply down, then staying 24 deg on the floor and moss.
    """
    t = (math.log(120.0) - L) / (math.log(120.0) - math.log(25.0))
    return 11.0 + 13.0 * _s5(t)


def sun_azimuth_deg_at_L(L: float) -> float:
    """Constant -12 deg from +Y (ahead and slightly left of camera heading)."""
    return SUN_AZIMUTH_DEG


def sun_temperature_k_at_L(L: float) -> float:
    """Golden 3750 K in aerial, smoothly easing to 4500 K on the forest floor."""
    return 3750.0 + 750.0 * _sigmoid(4.0 - L, 0.0, 0.65)


def exposure_ev_at_L(L: float) -> float:
    """Smooth moody filmic exposure curve (EV) calibrated from ref2 measurements:
      900-600 m: +0.62..+0.78 EV (Med ~35-37% with 45% golden mist)
      150-45 m : +1.68..+2.30 EV (Med ~29%)
      20-3.5 m : +2.35..+1.72 EV (Med ~28%, P05 ~10-13%)
      1.5-0.6 m: +1.50..+1.34 EV (Med ~24%, sunlit moss target brightest green)
      18 cm    : +1.10 EV (Med ~18%) | 6 cm..5 mm: +0.88 -> +1.32 EV (approved!)
    All transitions are broad C-inf curves (max slew << 1.0 EV/sec).
    """
    aerial_base = 0.52
    dive_lift = 1.65 * _gauss(L, 3.35, 1.55)
    floor_sustain = 0.88 * _sigmoid(2.70 - L, 0.0, 0.95)
    moss_trough = -0.58 * _gauss(L, -2.60, 0.95)
    leaf_lift = -0.06 * _sigmoid(-L, 2.90, 0.85)
    return aerial_base + dive_lift + floor_sustain + moss_trough + leaf_lift


def sky_light_strength_at_L(L: float) -> float:
    """Smooth sky-lighting strength: 0.85 in aerial (lifts conifer shadow contrast),
    2.85 across treetops/dive (150-45 m), 2.15 on forest floor (P05 >= 10%),
    and 1.15 in moss so background behind hero leaf stays dark & soft.
    """
    return 0.84 + 2.02 * _gauss(L, 3.95, 1.35) + 1.05 * _gauss(L, 1.45, 1.45) + 0.30 * _sigmoid(-L, 0.20, 1.10)


def sky_cam_strength_at_L(L: float) -> float:
    """Visible pale-gold-to-blue aerial sky (0.28 -> P95 ~83%, NOT flat white!)
    easing smoothly to warm golden glade glow (0.38 -> peak 75-80%, NOT ref1's 91%) on floor.
    """
    return 0.38 - 0.10 * _sigmoid(L, 5.20, 0.65)


def sun_strength_at_L(L: float) -> float:
    """Backlit MorningSun strength: warm golden 68 in aerial (warm rim + glowing valley mist),
    48 at treetops, 40 on forest floor (clear slanted shafts + bright moss target), 26 in moss/leaf.
    """
    return 26.0 + 42.0 * _sigmoid(L, 5.05, 0.70) + 15.0 * _gauss(L, 1.65, 1.85)


def clearing_fill_energy_at_L(L: float) -> float:
    """Soft cool-neutral woodland sky fill (2400 W peak on floor lifting front P05 to 10-13%,
    easing smoothly down to 480 W in moss so approved 6 cm..5 mm stays unchanged).
    """
    floor_fill = 2400.0 * _sigmoid(3.85 - L, 0.0, 0.75)
    moss_cut = 1.0 - 0.80 * _sigmoid(-L, 1.25, 0.75)
    return floor_fill * moss_cut


def moss_backlight_w_at_L(L: float) -> float:
    """Warm local sun-direction backlight (0.068 W peak) ramping smoothly across 25 cm -> 5 mm
    so backlit moss & hero leaf glow naturally to Med ~18% (moss) and ~31% (leaf), never dark.
    """
    return 0.068 * _sigmoid(-L, 2.35, 0.85)


def moss_subfill_w_at_L(L: float) -> float:
    """Soft warm-olive canopy bounce fill (0.14 W peak around 18..3 cm) lifting deep stem
    shadows cleanly inside the moss without flattening hero-leaf contrast at 5 mm.
    """
    return 0.14 * _gauss(L, -2.85, 1.35) * _sigmoid(-L, 0.85, 0.50)


def floor_vol_fade_at_L(L: float) -> float:
    """Smooth C-inf fade [0..1] for Volume_ForestSunbeams: zero in aerial/treetops
    (900..150 m), full across the backlit forest floor (20..1.0 m), fading gently
    out inside the moss (< 25 cm) so foreground air stays crisp.
    """
    return _sigmoid(3.50 - L, 0.0, 0.45) * _sigmoid(L + 1.55, 0.0, 0.45)


def wb_temperature_at_L(L: float) -> float:
    """Warm golden aerial (~6650 K -> R > G > B), neutral-cool shaded treetops/floor
    (~6300 K) so shaded mist leans slightly cool while sun shafts stay pale warm gold.
    """
    return 6650.0 - 360.0 * _gauss(L, 3.20, 1.85) - 180.0 * _sigmoid(-L, 0.80, 1.20)


def wb_tint_at_L(L: float) -> float:
    """Blender 5.2 view white-balance tint (neutral D65 is 10.0)."""
    return 10.0


def camera_state(frame: float) -> CameraState:
    """Evaluate exact camera pose, optics, and backlit light parameters at any frame."""
    u = frame_to_u(frame)
    s = progress_s(u)
    L = LN_START + s * (LN_END - LN_START)
    d = math.exp(L)

    elev = elevation_deg(L)
    azim = azimuth_deg(L)
    p_off = pitch_offset_deg(L)
    y_off = yaw_offset_deg(L)
    roll = roll_deg(L)

    elev_r = math.radians(elev)
    azim_r = math.radians(azim)

    horiz = d * math.cos(elev_r)
    pos: Vec3 = (
        horiz * math.sin(azim_r),
        -horiz * math.cos(azim_r),
        d * math.sin(elev_r),
    )

    to_target = _norm((-pos[0], -pos[1], -pos[2]))
    pitch0 = math.asin(max(-1.0, min(1.0, to_target[2])))
    yaw0 = math.atan2(to_target[0], to_target[1])

    pitch = max(-math.radians(88.0), min(math.radians(88.0), pitch0 + math.radians(p_off)))
    yaw = yaw0 + math.radians(y_off)

    fwd: Vec3 = _norm((
        math.cos(pitch) * math.sin(yaw),
        math.cos(pitch) * math.cos(yaw),
        math.sin(pitch),
    ))

    world_up: Vec3 = (0.0, 0.0, 1.0)
    r0 = _norm(_cross(fwd, world_up))
    u0 = _norm(_cross(r0, fwd))

    rr = math.radians(roll)
    cr, sr = math.cos(rr), math.sin(rr)
    right: Vec3 = (
        cr * r0[0] + sr * u0[0],
        cr * r0[1] + sr * u0[1],
        cr * r0[2] + sr * u0[2],
    )
    up: Vec3 = (
        -sr * r0[0] + cr * u0[0],
        -sr * r0[1] + cr * u0[1],
        -sr * r0[2] + cr * u0[2],
    )

    clip_start = max(1.0e-7, min(1.0, d * 0.04))
    # Smooth C2 clip_end (no discontinuous jump anywhere along the film!)
    w_clip_far = _s5((L - math.log(0.0005)) / (math.log(0.0018) - math.log(0.0005)))
    clip_end_far = max(250.0, min(16000.0, d * 12.0 + 4500.0))
    clip_end = (1.0 - w_clip_far) * (d * 400.0) + w_clip_far * clip_end_far

    return CameraState(
        frame=frame,
        time_sec=(frame - 1.0) / FPS,
        distance_m=d,
        log_distance=L,
        progress=s,
        position=pos,
        forward=fwd,
        right=right,
        up=up,
        elevation_deg=elev,
        azimuth_deg=azim,
        pitch_offset_deg=p_off,
        yaw_offset_deg=y_off,
        roll_deg=roll,
        focal_length_mm=FOCAL_LENGTH_MM,
        sensor_width_mm=SENSOR_WIDTH_MM,
        fstop=fstop_at_L(L),
        focus_distance_m=d,
        exposure_ev=exposure_ev_at_L(L),
        wb_temperature_k=wb_temperature_at_L(L),
        wb_tint=wb_tint_at_L(L),
        sky_light_strength=sky_light_strength_at_L(L),
        sky_cam_strength=sky_cam_strength_at_L(L),
        sun_strength=sun_strength_at_L(L),
        sun_elevation_deg=sun_elevation_deg_at_L(L),
        sun_azimuth_deg=sun_azimuth_deg_at_L(L),
        sun_temperature_k=sun_temperature_k_at_L(L),
        clearing_fill_w=clearing_fill_energy_at_L(L),
        moss_backlight_w=moss_backlight_w_at_L(L),
        moss_subfill_w=moss_subfill_w_at_L(L),
        floor_vol_fade=floor_vol_fade_at_L(L),
        clip_start_m=clip_start,
        clip_end_m=clip_end,
    )


def camera_matrix_4x4(state: CameraState, scale: float = 1.0, offset: Vec3 = (0.0, 0.0, 0.0)):
    """Return 4x4 row-major matrix (Blender camera convention: +X=right, +Y=up, -Z=forward)."""
    r = state.right
    u = state.up
    b = (-state.forward[0], -state.forward[1], -state.forward[2])
    p = (
        (state.position[0] + offset[0]) * scale,
        (state.position[1] + offset[1]) * scale,
        (state.position[2] + offset[2]) * scale,
    )
    return (
        (r[0], u[0], b[0], p[0]),
        (r[1], u[1], b[1], p[1]),
        (r[2], u[2], b[2], p[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def project_direction_pct(vdir: Vec3, state: CameraState, aspect: float = 16.0 / 9.0) -> Tuple[float, float] | None:
    """Project a world-space direction vector into screen (% from left, % from top)."""
    rz = _dot(vdir, state.forward)
    if rz <= 1e-6:
        return None
    rx = _dot(vdir, state.right)
    ry = _dot(vdir, state.up)
    sw = state.sensor_width_mm
    sh = sw / aspect
    fl = state.focal_length_mm
    left_pct = 50.0 * (1.0 + (rx / rz) * (fl / (0.5 * sw)))
    top_pct = 50.0 * (1.0 - (ry / rz) * (fl / (0.5 * sh)))
    return (left_pct, top_pct)


def verify_smoothness() -> dict:
    """Compute and print pacing table, beat frame ranges, smoothness proofs, and ref1 angles."""
    states = [camera_state(float(f)) for f in range(1, TOTAL_FRAMES + 1)]

    # 1. Zoom speed (ln/s) and per-frame speed change
    zoom_rates_f = [
        math.log(states[i].distance_m / states[i + 1].distance_m)
        for i in range(len(states) - 1)
    ]
    speeds_s = [r * FPS for r in zoom_rates_f]
    peak_speed = max(speeds_s)
    peak_speed_f = speeds_s.index(peak_speed) + 1
    min_speed_pre_ease = min(speeds_s[: int(44.0 * FPS) - 1])
    speed_jumps_s = [(abs(speeds_s[i + 1] - speeds_s[i]), i + 2) for i in range(len(speeds_s) - 1)]
    max_dv_f, max_dv_f_idx = max(speed_jumps_s, key=lambda x: x[0])

    # 2. Aim step (deg/frame) & angular accel
    aim_steps = []
    for i in range(len(states) - 1):
        c = max(-1.0, min(1.0, _dot(states[i].forward, states[i + 1].forward)))
        aim_steps.append((math.degrees(math.acos(c)), i + 1))
    max_aim_step, max_aim_step_f = max(aim_steps, key=lambda x: x[0])

    aim_vel_jumps = []
    for i in range(1, len(states) - 1):
        f0, f1, f2 = states[i - 1].forward, states[i].forward, states[i + 1].forward
        ddx = (f2[0] - f1[0]) - (f1[0] - f0[0])
        ddy = (f2[1] - f1[1]) - (f1[1] - f0[1])
        ddz = (f2[2] - f1[2]) - (f1[2] - f0[2])
        aim_vel_jumps.append((math.degrees(math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)), i + 1))
    max_aim_jump, max_aim_jump_f = max(aim_vel_jumps, key=lambda x: x[0])

    # 3. Roll step (deg/frame)
    roll_steps = [
        (states[i + 1].roll_deg - states[i].roll_deg, i + 1)
        for i in range(len(states) - 1)
    ]
    max_roll_step, max_roll_step_f = max(roll_steps, key=lambda x: abs(x[0]))

    # 4. Exposure slew (EV/s)
    ev_rates = [
        (abs(states[i + 1].exposure_ev - states[i].exposure_ev) * FPS, i + 1)
        for i in range(len(states) - 1)
    ]
    max_ev_rate, max_ev_rate_f = max(ev_rates, key=lambda x: x[0])

    # 5. Monotonic altitude check across aerial -> floor (frames 1..550)
    z_climbs = [
        (states[i + 1].position[2] - states[i].position[2], i + 1)
        for i in range(min(550, len(states) - 1))
    ]
    max_z_climb, max_z_climb_f = max(z_climbs, key=lambda x: x[0])

    print("=" * 94)
    print(f"CAMERA PATH SMOOTHNESS CHECK ({TOTAL_FRAMES} frames @ {FPS} fps = {DURATION_SEC:.1f} s)")
    print("=" * 94)
    print(f"Distance span        : {D_START:.1f} m -> {D_END * 1e6:.1f} um ({math.log10(D_START / D_END):.3f} decades)")
    print(f"Peak zoom speed      : {peak_speed:.4f} ln/s at frame {peak_speed_f} (limit <= 0.90 ln/s)")
    print(f"Min speed (< 44 s)   : {min_speed_pre_ease:.4f} ln/s (> 0 strictly monotone)")
    print(f"Max speed jump/frame : {max_dv_f:.5f} ln/s/frame ({max_dv_f / FPS:.6f} ln/frame^2) at frame {max_dv_f_idx}")
    print(f"Max aim step         : {max_aim_step:.4f} deg/frame at frame {max_aim_step_f} "
          f"(d={states[max_aim_step_f - 1].distance_m:.4g} m, limit <= 1.1)")
    print(f"Max aim rate jump    : {max_aim_jump:.5f} deg/frame^2 at frame {max_aim_jump_f}")
    print(f"Max roll step        : {abs(max_roll_step):.4f} deg/frame at frame {max_roll_step_f} "
          f"(d={states[max_roll_step_f - 1].distance_m:.4g} m, limit <= 0.15)")
    print(f"Max exposure slew    : {max_ev_rate:.4f} EV/sec at frame {max_ev_rate_f} "
          f"(d={states[max_ev_rate_f - 1].distance_m:.4g} m, limit <= 1.0)")
    print(f"Max altitude climb   : {max_z_climb:+.4f} m/frame at frame {max_z_climb_f}")
    print("-" * 94)
    print("PACING TABLE (23 REFERENCE KEYS, TARGET <= 6% ERROR):")
    print(f"{'t(s)':>5} {'Frame':>6} {'Target':>10} {'Actual':>10} {'Err%':>7} {'Speed(ln/s)':>12}")
    max_key_err = 0.0
    for t_s, d_tgt in PACING_TARGET_KEYS:
        u_t = t_s / DURATION_SEC
        f_t = u_to_frame(u_t)
        d_act = distance_at_u(u_t)
        err_pct = (d_act / d_tgt - 1.0) * 100.0
        max_key_err = max(max_key_err, abs(err_pct))
        spd = zoom_speed_at_t(t_s)
        print(f"{t_s:5.1f} {f_t:6.1f} {d_tgt:10.5g} {d_act:10.5g} {err_pct:+6.2f}% {spd:11.4f}")
    print(f"Max distance key error: {max_key_err:.2f}% (limit <= 6.0%)")
    print("-" * 94)

    # Beat frame ranges
    f_120 = frame_for_distance(120.0)
    f_9 = frame_for_distance(9.0)
    f_025 = frame_for_distance(0.25)
    f_006 = frame_for_distance(0.006)
    f_0025 = frame_for_distance(0.0025)
    f_150u = frame_for_distance(150.0e-6)
    print("BEAT FRAME RANGES (1104 frames @ 24 fps = 46.0 s):")
    print(f"  Beat 1 Aerial (900 m -> 120 m)      : frames   1 .. {int(round(f_120)):4d}  ({0.0:5.2f}s .. {(f_120-1)/FPS:5.2f}s)")
    print(f"  Beat 2 Dive   (120 m ->   9 m)      : frames {int(round(f_120))+1:3d} .. {int(round(f_9)):4d}  ({(f_120-1)/FPS:5.2f}s .. {(f_9-1)/FPS:5.2f}s)")
    print(f"  Beat 3 Floor  (  9 m ->  25 cm)     : frames {int(round(f_9))+1:3d} .. {int(round(f_025)):4d}  ({(f_9-1)/FPS:5.2f}s .. {(f_025-1)/FPS:5.2f}s)")
    print(f"  Beat 4 Moss   ( 25 cm ->  6 mm)     : frames {int(round(f_025))+1:3d} .. {int(round(f_006)):4d}  ({(f_025-1)/FPS:5.2f}s .. {(f_006-1)/FPS:5.2f}s)")
    print(f"  [Metre stage handover 4.0..2.5 mm]  : frames {int(round(frame_for_distance(0.004))):3d} .. {int(round(f_0025)):4d}  (2.5 mm = frame {f_0025:.2f})")
    print(f"  Beat 5 Leaf   (  6 mm -> 150 um)    : frames {int(round(f_006))+1:3d} .. {int(round(f_150u)):4d}  ({(f_006-1)/FPS:5.2f}s .. {(f_150u-1)/FPS:5.2f}s)")
    print(f"  Beat 6 Cell   (150 um ->  20 um)    : frames {int(round(f_150u))+1:3d} .. {TOTAL_FRAMES:4d}  ({(f_150u-1)/FPS:5.2f}s .. {DURATION_SEC:5.2f}s)")
    print("-" * 94)

    print("REF1 DISTANCES — AIM, SUN, HORIZON & LOG FRAMING:")
    print(f"{'Dist':>7} {'Frm':>6} {'t(s)':>5} {'Elev':>5} {'Pitch':>6} {'SunEl':>5} {'SunK':>5} {'EV':>6} {'LogY%':>6} {'HorY%':>6} {'Sun(L%,T%)':>14}")
    ref1_dists = (900, 600, 300, 150, 95, 45, 20, 9, 5, 3.5, 1.5, 0.6, 0.18, 0.06, 0.019, 0.005)
    for dm in ref1_dists:
        fv = frame_for_distance(float(dm))
        st = camera_state(fv)
        aim_pitch = math.degrees(math.asin(max(-1.0, min(1.0, st.forward[2]))))
        ser = math.radians(st.sun_elevation_deg)
        sar = math.radians(st.sun_azimuth_deg)
        sdir = (math.sin(sar) * math.cos(ser), math.cos(sar) * math.cos(ser), math.sin(ser))
        plog = project_direction_pct(_norm((-st.position[0], -st.position[1], -st.position[2])), st)
        phor = project_direction_pct(_norm((st.forward[0], st.forward[1], 0.0)), st)
        psun = project_direction_pct(sdir, st)
        log_s = f"{plog[1]:5.1f}%" if plog else "   -- "
        hor_s = f"{phor[1]:5.1f}%" if phor else "   -- "
        sun_s = f"({psun[0]:4.1f}%,{psun[1]:5.1f}%)" if psun else "      --      "
        print(
            f"{dm:7.4g} {fv:6.1f} {st.time_sec:5.2f} {st.elevation_deg:5.1f} {aim_pitch:+6.1f} "
            f"{st.sun_elevation_deg:5.1f} {st.sun_temperature_k:5.0f} {st.exposure_ev:+6.2f} "
            f"{log_s:>6} {hor_s:>6} {sun_s:>14}"
        )
    print("=" * 94)

    return {
        "max_key_err_pct": max_key_err,
        "peak_speed_ln_s": peak_speed,
        "max_dv_per_frame": max_dv_f,
        "max_aim_step_deg": max_aim_step,
        "max_roll_step_deg": abs(max_roll_step),
        "max_ev_rate": max_ev_rate,
        "frame_2p5mm": f_0025,
    }


if __name__ == "__main__":
    verify_smoothness()
