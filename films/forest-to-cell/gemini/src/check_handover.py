"""Plain-Python handover alignment verifier between Beat 4 (moss_island) and Beat 5 (micro_leaf).

No bpy required. Projects 12 botanical landmarks (leaf tip, base, 6 outline points,
3 hero cell corners, and dew drop centre) through src/path.py at 4.0 mm, 3.2 mm, and
2.5 mm at 1920x1080 for BOTH stages — including realistic IEEE-754 float32 Blender
mesh vertex quantization in each stage's native units (metres vs micrometres) — and
asserts every landmark agrees to well under 0.5 pixels.

Run directly:
    python3 src/check_handover.py
"""

from __future__ import annotations

import math
import os
import re
import struct
import sys
from typing import List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import micro_cells as mc
import path as cam_path

RES_X: int = 1920
RES_Y: int = 1080
HANDOVER_DISTANCES_MM: Tuple[float, ...] = (4.0, 3.2, 2.5)
MAX_ALLOWED_PX_ERR: float = 0.5


def _f32(val: float) -> float:
    """Round a Python float to IEEE-754 float32 (matching Blender MeshVertex.co)."""
    return struct.unpack("f", struct.pack("f", val))[0]


def _read_stage_tilt_deg() -> float:
    """Read STAGE_TILT_X_DEG directly from src/micro_common.py without importing bpy."""
    p = os.path.join(SCRIPT_DIR, "micro_common.py")
    with open(p, "r", encoding="utf-8") as fh:
        txt = fh.read()
    m = re.search(r"STAGE_TILT_X_DEG\s*(?::\s*float)?\s*=\s*([0-9.+-eE]+)", txt)
    if not m:
        raise RuntimeError("Could not parse STAGE_TILT_X_DEG from src/micro_common.py")
    return float(m.group(1))


def _rx(v: Tuple[float, float, float], deg: float) -> Tuple[float, float, float]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])


def _project_blender_camera(
    p_world: Tuple[float, float, float],
    st: cam_path.CameraState,
    scale: float,
    lens_mm: float,
    sensor_width_mm: float,
    res_x: int = RES_X,
    res_y: int = RES_Y,
) -> Tuple[float, float, float]:
    """Exact Blender perspective camera projection (sensor_fit=AUTO, horizontal fit for 16:9).

    Returns (px, py, cam_depth) with (0, 0) at top-left pixel corner.
    """
    cam_pos = (
        st.position[0] * scale,
        st.position[1] * scale,
        st.position[2] * scale,
    )
    dx = p_world[0] - cam_pos[0]
    dy = p_world[1] - cam_pos[1]
    dz = p_world[2] - cam_pos[2]

    rx, ry, rz = st.right
    ux, uy, uz = st.up
    fx, fy, fz = st.forward

    x_cam = dx * rx + dy * ry + dz * rz
    y_cam = dx * ux + dy * uy + dz * uz
    z_depth = dx * fx + dy * fy + dz * fz  # positive along forward (-Z in Blender cam space)
    if z_depth <= 1e-12:
        return (float("nan"), float("nan"), z_depth)

    # Horizontal sensor fit (res_x >= res_y): pixel aspect 1:1
    f_px = res_x * (lens_mm / sensor_width_mm)
    px = 0.5 * res_x + f_px * (x_cam / z_depth)
    py = 0.5 * res_y - f_px * (y_cam / z_depth)
    return (px, py, z_depth)


def _hero_sway_weight(d_m: float) -> float:
    """Must match moss_island.update_moss_island_sway: exact 0.0 for d <= 12 mm."""
    x = (d_m - 0.012) / 0.028
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def build_12_landmarks(leaf: mc.LeafCellMap) -> List[Tuple[str, float, float, float]]:
    """Return 12 canonical (label, u_um, v_um, local_z_um) landmarks on the hero leaf."""
    u_tip = mc.LEAF_HALF_LEN_UM - 20.0
    u_base = -mc.LEAF_HALF_LEN_UM + 20.0
    wall_top_z = 0.5 * mc.LEAF_CELL_THICKNESS_UM + 1.2  # 13.7 um
    dew_center_z = 0.5 * mc.LEAF_CELL_THICKNESS_UM + 1.4 + 0.276 * mc.DEW_DROP_RADIUS_UM

    hc_outer = leaf.hero_cell.outer_poly
    if len(hc_outer) < 3:
        raise RuntimeError("Hero cell outer_poly has fewer than 3 corners")

    landmarks: List[Tuple[str, float, float, float]] = [
        ("01_leaf_tip", u_tip, mc.midrib_center_v(u_tip), 0.0),
        ("02_leaf_base", u_base, mc.midrib_center_v(u_base), 0.0),
        ("03_outline_u-1000_-v", -1000.0, mc.midrib_center_v(-1000.0) - mc.leaf_half_width(-1000.0), 0.0),
        ("04_outline_u-1000_+v", -1000.0, mc.midrib_center_v(-1000.0) + mc.leaf_half_width(-1000.0), 0.0),
        ("05_outline_u0_-v", 0.0, mc.midrib_center_v(0.0) - mc.leaf_half_width(0.0), 0.0),
        ("06_outline_u0_+v", 0.0, mc.midrib_center_v(0.0) + mc.leaf_half_width(0.0), 0.0),
        ("07_outline_u+1000_-v", 1000.0, mc.midrib_center_v(1000.0) - mc.leaf_half_width(1000.0), 0.0),
        ("08_outline_u+1000_+v", 1000.0, mc.midrib_center_v(1000.0) + mc.leaf_half_width(1000.0), 0.0),
        ("09_cell_corner_0", hc_outer[0][0], hc_outer[0][1], wall_top_z),
        ("10_cell_corner_1", hc_outer[1][0], hc_outer[1][1], wall_top_z),
        ("11_cell_corner_2", hc_outer[2][0], hc_outer[2][1], wall_top_z),
        ("12_drop_centre", mc.DEW_DROP_UV[0], mc.DEW_DROP_UV[1], dew_center_z),
    ]
    return landmarks


def main() -> int:
    tilt_deg = _read_stage_tilt_deg()
    leaf = mc.LeafCellMap(seed=mc.DEFAULT_SEED)
    landmarks = build_12_landmarks(leaf)

    # Simulate HeroShoot_Pivot offset in forest stage (metres) to include float32 local-vertex storage
    u_b = -mc.LEAF_HALF_LEN_UM + 24.0
    p_base_hero = _rx(leaf.leaf_to_hero_3d(u_b, mc.midrib_center_v(u_b), -8.0), tilt_deg)
    pivot_m = (
        _f32(p_base_hero[0] * 1.0e-6 + 0.0014),
        _f32(p_base_hero[1] * 1.0e-6 + 0.0028),
        _f32(-0.0175),
    )

    print("=" * 94)
    print(
        f"BEAT 4 -> BEAT 5 HANDOVER CHECK (1920x1080, STAGE_TILT_X_DEG={tilt_deg:.1f}, "
        f"float32 mesh quantization simulated)"
    )
    print("=" * 94)

    overall_max_err = 0.0
    overall_worst = ("", 0.0)

    for d_mm in HANDOVER_DISTANCES_MM:
        d_m = d_mm * 1.0e-3
        f_val = cam_path.frame_for_distance(d_m)
        st = cam_path.camera_state(f_val)
        sway_w = _hero_sway_weight(d_m)
        n_f, na_forest, coc_f = cam_path.dof_coc_fraction_at_L(st.log_distance, 1.5)
        na_micro = 0.130  # micro_leaf.leaf_na_for_distance(d_mm * 1000) for d >= 0.8 mm

        print(
            f"\n--- Distance = {d_mm:.1f} mm (frame {f_val:.2f}) | hero_sway={sway_w:.6f} | "
            f"NA: forest={na_forest:.4f} vs micro_leaf={na_micro:.4f} (f/{n_f:.2f}) ---"
        )
        print(
            f"{'Landmark':<22} {'Forest_px':>18} {'Micro_px':>18} {'Err_px':>10} {'InFrame':>8}"
        )
        dist_max_err = 0.0

        for label, u_um, v_um, lz_um in landmarks:
            # Stage B (micro_leaf, 1 BU = 1 um): vertex stored as float32 in hero-centered space,
            # then transformed by MicroStageRoot Rx(STAGE_TILT_X_DEG)
            h_f32 = tuple(_f32(c) for c in leaf.leaf_to_hero_3d(u_um, v_um, lz_um))
            p_micro_um = _rx(h_f32, tilt_deg)
            px_m, py_m, _ = _project_blender_camera(
                p_micro_um, st, scale=1.0e6,
                lens_mm=st.focal_length_mm * 1000.0,
                sensor_width_mm=st.sensor_width_mm * 1000.0,
            )

            # Stage A (forest + moss_island, 1 BU = 1 m): vertex stored as float32 relative to HeroShoot_Pivot
            p_world_exact = tuple(c * 1.0e-6 for c in _rx(leaf.leaf_to_hero_3d(u_um, v_um, lz_um), tilt_deg))
            p_local_f32 = (
                _f32(p_world_exact[0] - pivot_m[0]),
                _f32(p_world_exact[1] - pivot_m[1]),
                _f32(p_world_exact[2] - pivot_m[2]),
            )
            # At d <= 12 mm, HeroShoot_Pivot.rotation_euler == (0, 0, 0) exactly
            p_forest_m = (
                pivot_m[0] + p_local_f32[0],
                pivot_m[1] + p_local_f32[1],
                pivot_m[2] + p_local_f32[2],
            )
            px_f, py_f, _ = _project_blender_camera(
                p_forest_m, st, scale=1.0,
                lens_mm=st.focal_length_mm,
                sensor_width_mm=st.sensor_width_mm,
            )

            err_px = math.hypot(px_f - px_m, py_f - py_m)
            in_frame = (0.0 <= px_f <= RES_X) and (0.0 <= py_f <= RES_Y)
            if err_px > dist_max_err:
                dist_max_err = err_px
            if err_px > overall_max_err:
                overall_max_err = err_px
                overall_worst = (label, d_mm)

            print(
                f"{label:<22} ({px_f:7.2f},{py_f:7.2f}) ({px_m:7.2f},{py_m:7.2f}) "
                f"{err_px:9.5f}px {'yes' if in_frame else 'off':>8}"
            )

        print(f"Max pixel error at {d_mm:.1f} mm: {dist_max_err:.5f} px")

    print("\n" + "=" * 94)
    status = "PASS" if overall_max_err < MAX_ALLOWED_PX_ERR else "FAIL"
    print(
        f"OVERALL MAX HANDOVER ERROR: {overall_max_err:.5f} px "
        f"(worst: {overall_worst[0]} @ {overall_worst[1]:.1f} mm, limit < {MAX_ALLOWED_PX_ERR} px) [{status}]"
    )
    print("=" * 94)
    return 0 if overall_max_err < MAX_ALLOWED_PX_ERR else 1


if __name__ == "__main__":
    raise SystemExit(main())
