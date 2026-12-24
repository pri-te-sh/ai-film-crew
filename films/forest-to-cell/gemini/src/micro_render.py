"""Headless Cycles renderer for Beats 5 & 6 (micro_leaf.py and micro_cell.py).

Supports both diagnostic stills (by distance in um) and deterministic sharded
animation sequences (one build per process, zero randomness after build).

Examples:
    # Four diagnostic stills (960x540, 384 samples, OPTIX)
    $BLENDER -b --factory-startup --python-exit-code 1 --python src/micro_render.py -- \\
        --stage both --res 960x540 --samples 384 --device OPTIX --out renders/micro/r2

    # Sharded animation sequence (one build per process, deterministic streaming)
    SHARD=1/4 $BLENDER -b --factory-startup --python-exit-code 1 --python src/micro_render.py -- \\
        --stage cell --frame-start 810 --frame-end 960 --res 1920x1080 --samples 192 \\
        --device OPTIX --out renders/micro/seq_cell
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bpy

import micro_cell
import micro_cells as mc
import micro_common as mcom
import micro_leaf
import path as cam_path


def parse_shard(spec: str) -> Tuple[int, int]:
    """Parse 1-based shard spec 'i/n' -> (i, n). Empty string returns (1, 1)."""
    s = (spec or "").strip()
    if not s:
        return (1, 1)
    if "/" not in s:
        raise ValueError(f"Invalid --shard '{spec}'; expected i/n (1-based, e.g. 1/4)")
    a, b = s.split("/", 1)
    idx, total = int(a.strip()), int(b.strip())
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"Invalid --shard '{spec}'; require 1 <= i <= n")
    return (idx, total)


def parse_frame_list(frames_arg: str, f_start: Optional[int], f_end: Optional[int], f_step: int) -> List[int]:
    """Resolve frame list from --frames ('START:END[:STEP]' or 'f1,f2,...') or --frame-start/--frame-end."""
    if frames_arg:
        s = frames_arg.strip()
        if ":" in s:
            parts = [int(p.strip()) for p in s.split(":")]
            lo = parts[0]
            hi = parts[1] if len(parts) >= 2 else lo
            step = parts[2] if len(parts) >= 3 else 1
            return list(range(lo, hi + 1, max(1, step)))
        return [int(tok.strip()) for tok in s.split(",") if tok.strip()]
    if f_start is not None or f_end is not None:
        lo = f_start if f_start is not None else f_end
        hi = f_end if f_end is not None else f_start
        assert lo is not None and hi is not None
        return list(range(lo, hi + 1, max(1, f_step)))
    return []


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Render Beats 5 & 6 (moss leaf & hero cell) stills or sequences.")
    p.add_argument("--stage", default="both", choices=["leaf", "cell", "both"], help="Which micro stage(s) to render")
    p.add_argument(
        "--leaf-distances",
        default="1500,400",
        help="Comma-separated leaf camera distances in um (default: 1500,400)",
    )
    p.add_argument(
        "--cell-distances",
        default="120,40",
        help="Comma-separated hero-cell camera distances in um (default: 120,40)",
    )
    p.add_argument("--frames", default="", help="Frame range START:END[:STEP] or comma-separated list (1-based)")
    p.add_argument("--frame-start", type=int, default=None, help="First frame (inclusive, 1-based)")
    p.add_argument("--frame-end", type=int, default=None, help="Last frame (inclusive, 1-based)")
    p.add_argument("--frame-step", type=int, default=1, help="Frame stride when using --frame-start/--frame-end")
    p.add_argument(
        "--auto-range",
        action="store_true",
        help="Compute stage frame range dynamically from path.frame_for_distance() (never hard-coded)",
    )
    p.add_argument(
        "--leaf-start-um",
        type=float,
        default=4000.0,
        help="Leaf stage start distance in um for --auto-range (default: 4000.0 = 4.0 mm)",
    )
    p.add_argument(
        "--handover-um",
        type=float,
        default=150.0,
        help="Leaf->Cell handover distance in um for --auto-range (default: 150.0)",
    )
    p.add_argument(
        "--overlap-half",
        type=int,
        default=6,
        help="Half-width of overlap in frames around handover for --auto-range (default: 6 -> 12 overlapping frames)",
    )
    p.add_argument(
        "--shard",
        default=os.environ.get("SHARD", ""),
        help="1-based shard spec i/n (default from SHARD env var, e.g. 1/4)",
    )
    p.add_argument(
        "--time",
        "--time-sec",
        dest="time_sec",
        type=float,
        default=None,
        help="Explicit streaming time t in seconds (overrides per-frame time in sequence mode; default 0.0 for stills)",
    )
    p.add_argument("--res", default="960x540", help="Resolution WxH (default: 960x540)")
    p.add_argument("--samples", type=int, default=384, help="Cycles samples (default: 384)")
    p.add_argument(
        "--adaptive-threshold",
        type=float,
        default=0.025,
        help="Cycles adaptive sampling noise threshold (default: 0.025; final: 0.015)",
    )
    p.add_argument(
        "--dither",
        type=float,
        default=1.0,
        help="8-bit PNG dither intensity 0..2 (default: 1.0 for zero gradient banding)",
    )
    p.add_argument("--device", default="OPTIX", choices=["OPTIX", "CUDA", "CPU", "METAL"], help="Cycles compute device")
    p.add_argument("--backlight-ev", type=float, default=0.0, help="Backlight EV offset (e.g. -1.0 for 1 EV lower)")
    p.add_argument("--bg-gain", type=float, default=1.0, help="Background brightness multiplier (default: 1.0)")
    p.add_argument("--chl-dark", type=float, default=1.0, help="Chloroplast lightness multiplier (default: 1.0)")
    p.add_argument("--veil", type=float, default=0.15, help="Remaining fill/ambient veil 0..1 (default: 0.15)")
    p.add_argument("--warmth", type=float, default=0.0, help="Shift green toward yellow-green (default: 0.0)")
    p.add_argument("--leaf-gain", type=float, default=1.0, help="Leaf brightness multiplier at 4-1.5 mm (default: 1.0)")
    p.add_argument(
        "--look-sweep",
        default="",
        help="Stills sweep 'name:bg=1,chl=0.8,veil=0.2,warm=0.1,leaf=1;name2:...' -> renders into <out>/<name>/ without rebuilding",
    )
    p.add_argument("--seed", type=int, default=mc.DEFAULT_SEED, help="Seed for shared leaf cell map")
    p.add_argument(
        "--prefix",
        default="",
        help="Optional output filename prefix (sequence default: 'frame_'; e.g. 'leaf_' -> leaf_0640.png)",
    )
    p.add_argument(
        "--motion-blur",
        action="store_true",
        help="Enable Cycles motion blur with camera and chloroplasts keyframed across [f-1, f, f+1]",
    )
    p.add_argument(
        "--shutter",
        type=float,
        default=0.5,
        help="Motion blur shutter length in frames (default: 0.5 = 180-degree shutter)",
    )
    p.add_argument("--out", required=True, help="Output directory (relative or absolute)")
    p.add_argument("--overwrite", action="store_true", help="Re-render existing frames instead of skipping")
    p.add_argument("--max-seconds", type=float, default=7200.0, help="Self time-limit in seconds (default: 7200)")
    return p.parse_args(argv)


def parse_look_sweep(
    sweep_spec: str,
    defaults: dict,
) -> List[Tuple[str, dict]]:
    """Parse --look-sweep 'name:bg=1,chl=0.8,...;name2:...' into [(name, look_dict), ...]."""
    s = (sweep_spec or "").strip()
    if not s:
        return [("", dict(defaults))]
    key_map = {
        "bg": "bg_gain",
        "bg_gain": "bg_gain",
        "bg-gain": "bg_gain",
        "chl": "chl_dark",
        "chl_dark": "chl_dark",
        "chl-dark": "chl_dark",
        "veil": "veil",
        "warm": "warmth",
        "warmth": "warmth",
        "leaf": "leaf_gain",
        "leaf_gain": "leaf_gain",
        "leaf-gain": "leaf_gain",
    }
    out: List[Tuple[str, dict]] = []
    for entry in s.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            name, kv_str = entry.split(":", 1)
        else:
            name, kv_str = entry, ""
        name = name.strip()
        if not name:
            raise ValueError(f"Empty look name in --look-sweep entry '{entry}'")
        look = dict(defaults)
        for tok in kv_str.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Expected key=val in --look-sweep token '{tok}'")
            k, v = tok.split("=", 1)
            k_norm = key_map.get(k.strip().lower())
            if k_norm is None:
                raise ValueError(f"Unknown look key '{k}' in --look-sweep (valid: bg, chl, veil, warm, leaf)")
            look[k_norm] = float(v.strip())
        out.append((name, look))
    return out


def _render_atomic(scene: bpy.types.Scene, out_path: str) -> None:
    """Render to a temporary .tmp.png file and atomically rename when complete."""
    base_dir = os.path.dirname(out_path)
    os.makedirs(base_dir, exist_ok=True)
    tmp_path = out_path + ".tmp.png"
    if os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    scene.render.use_file_extension = True
    scene.render.filepath = tmp_path
    try:
        bpy.ops.render.render(write_still=True)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1024:
            raise RuntimeError(f"Render output missing or corrupt: {tmp_path}")
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def configure_micro_cycles(
    device: str,
    res_x: int,
    res_y: int,
    samples: int,
    motion_blur: bool = False,
    shutter: float = 0.5,
    adaptive_threshold: float = 0.025,
    dither: float = 1.0,
) -> None:
    """Configure Cycles for high-transmission sunlit microscopy stills/sequences (Blender 5.2)."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.fps = int(round(cam_path.FPS))
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(adaptive_threshold)

    # Motion blur (180-degree shutter = 0.5 frames, centered on frame)
    scene.render.use_motion_blur = bool(motion_blur)
    scene.render.motion_blur_shutter = float(shutter)
    scene.render.motion_blur_position = "CENTER"

    # OpenImageDenoise with albedo + normal passes
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_prefilter = "ACCURATE"

    # Lowest bounce limits with zero visual loss (zero volumes, max ~12-14 transparent overlaps)
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_indirect = 5.0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    # Deterministic seed independent of frame number (nothing random after build!)
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False

    # Filmic AgX color management (matched to metre-scale stage)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Resolution & 8-bit RGB PNG output with dither for band-free pale gradients
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = float(dither)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    # Compute device selection (Linux OPTIX/CUDA or CPU)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if device == "CPU":
        scene.cycles.device = "CPU"
        prefs.compute_device_type = "NONE"
    else:
        scene.cycles.device = "GPU"
        prefs.compute_device_type = device
        if device == "METAL" and hasattr(prefs, "kernel_optimization_level"):
            prefs.kernel_optimization_level = "OFF"
        prefs.get_devices()
        enabled = []
        for dev in prefs.devices:
            dev.use = dev.type == device
            if dev.use:
                enabled.append(f"{dev.name} ({dev.type})")
        if not enabled:
            avail = [(d.name, d.type) for d in prefs.devices]
            print(f"[micro_render] WARNING: No {device} devices found; available={avail}", flush=True)
        print(f"[micro_render] Cycles device={device}, enabled={enabled}", flush=True)


def _parse_distances(csv_str: str) -> List[float]:
    return [float(tok.strip()) for tok in csv_str.split(",") if tok.strip()]


def _print_stage_summary(stage_name: str, stats: dict, backlight_ev: float, shard: Tuple[int, int]) -> None:
    print(
        f"[micro_render] === Stage '{stage_name}' summary "
        f"(backlight_ev={backlight_ev:+.2f}, shard={shard[0]}/{shard[1]}) ===",
        flush=True,
    )
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  - {k:<24}: {v:.2f}", flush=True)
        elif isinstance(v, int):
            print(f"  - {k:<24}: {v:,}", flush=True)
        else:
            print(f"  - {k:<24}: {v}", flush=True)


def _build_stage(stage_name: str, args: argparse.Namespace, init_time: float) -> dict:
    if stage_name == "leaf":
        return micro_leaf.build_leaf_stage(
            seed=args.seed,
            backlight_ev=args.backlight_ev,
            time_sec=init_time,
        )
    if stage_name == "cell":
        return micro_cell.build_cell_stage(
            seed=args.seed,
            backlight_ev=args.backlight_ev,
            time_sec=init_time,
        )
    raise ValueError(f"Unknown stage: {stage_name}")


def _render_stage_stills(
    stage_name: str,
    distances_um: List[float],
    args: argparse.Namespace,
    res_x: int,
    res_y: int,
    out_dir: str,
    shard: Tuple[int, int],
    t_wall0: float,
) -> Tuple[float, List[Tuple[str, float]]]:
    """Build one stage ONCE and render its sharded distance stills (plus optional --look-sweep)."""
    shard_i, shard_n = shard
    my_dists = [d for idx, d in enumerate(distances_um) if (idx % shard_n) == (shard_i - 1)]
    if not my_dists:
        print(f"[micro_render] Stage '{stage_name}': 0 stills assigned to shard {shard_i}/{shard_n}", flush=True)
        return 0.0, []

    base_look = {
        "bg_gain": args.bg_gain,
        "chl_dark": args.chl_dark,
        "veil": args.veil,
        "warmth": args.warmth,
        "leaf_gain": args.leaf_gain,
    }
    looks = parse_look_sweep(args.look_sweep, base_look)

    t_eval = 0.0 if args.time_sec is None else args.time_sec
    ctx = _build_stage(stage_name, args, init_time=t_eval)
    stats = ctx["stats"]
    _print_stage_summary(stage_name, stats, args.backlight_ev, shard)

    configure_micro_cycles(
        args.device,
        res_x,
        res_y,
        args.samples,
        motion_blur=False,
        shutter=args.shutter,
        adaptive_threshold=args.adaptive_threshold,
        dither=args.dither,
    )
    scene = bpy.context.scene
    apply_cam = micro_leaf.apply_leaf_camera if stage_name == "leaf" else micro_cell.apply_cell_camera

    frame_times: List[Tuple[str, float]] = []
    stop_now = False
    for look_name, look_params in looks:
        if stop_now:
            break
        mcom.apply_look_controls(ctx, **look_params)
        target_dir = os.path.join(out_dir, look_name) if look_name else out_dir
        os.makedirs(target_dir, exist_ok=True)
        tag = f"[{look_name}] " if look_name else ""
        if look_name:
            print(
                f"[micro_render] Applying look '{look_name}' (zero rebuild): "
                f"bg={look_params['bg_gain']:.2f} chl={look_params['chl_dark']:.2f} "
                f"veil={look_params['veil']:.2f} warm={look_params['warmth']:+.3f} "
                f"leaf={look_params['leaf_gain']:.2f}",
                flush=True,
            )

        for d_um in my_dists:
            fname = f"{args.prefix}{stage_name}_{int(round(d_um)):04d}um.png"
            out_path = os.path.join(target_dir, fname)

            if not args.overwrite and os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
                print(f"[micro_render] SKIP existing {os.path.relpath(out_path)}", flush=True)
                continue

            if (time.perf_counter() - t_wall0) > args.max_seconds:
                print(f"[micro_render] Reached time limit ({args.max_seconds:.0f}s); stopping gracefully.", flush=True)
                stop_now = True
                break

            apply_cam(ctx, d_um)
            t0 = time.perf_counter()
            _render_atomic(scene, out_path)
            dt = time.perf_counter() - t0
            label = f"{look_name}/{fname}" if look_name else fname
            frame_times.append((label, dt))
            print(
                f"[micro_render] {tag}RENDERED {fname:<18} | d={d_um:6.0f} um | t={t_eval:.2f}s | "
                f"samples={args.samples} | {dt:.2f} s/frame -> {os.path.relpath(out_path)}",
                flush=True,
            )

    return float(stats["build_seconds"]), frame_times


def _render_stage_sequence(
    stage_name: str,
    frames: List[int],
    args: argparse.Namespace,
    res_x: int,
    res_y: int,
    out_dir: str,
    shard: Tuple[int, int],
    t_wall0: float,
) -> Tuple[float, List[Tuple[str, float]]]:
    """Build stage ONCE per process and render deterministic sharded animation sequence."""
    shard_i, shard_n = shard
    my_frames = [f for idx, f in enumerate(frames) if (idx % shard_n) == (shard_i - 1)]
    if not my_frames:
        print(f"[micro_render] Stage '{stage_name}': 0 frames assigned to shard {shard_i}/{shard_n}", flush=True)
        return 0.0, []

    init_t = args.time_sec if args.time_sec is not None else ((my_frames[0] - 1.0) / cam_path.FPS)
    ctx = _build_stage(stage_name, args, init_time=init_t)
    mcom.apply_look_controls(
        ctx,
        bg_gain=args.bg_gain,
        chl_dark=args.chl_dark,
        veil=args.veil,
        warmth=args.warmth,
        leaf_gain=args.leaf_gain,
    )
    stats = ctx["stats"]
    _print_stage_summary(stage_name, stats, args.backlight_ev, shard)

    configure_micro_cycles(
        args.device,
        res_x,
        res_y,
        args.samples,
        motion_blur=args.motion_blur,
        shutter=args.shutter,
        adaptive_threshold=args.adaptive_threshold,
        dither=args.dither,
    )
    scene = bpy.context.scene
    apply_frame = micro_leaf.apply_leaf_frame if stage_name == "leaf" else micro_cell.apply_cell_frame
    update_time = micro_leaf.update_leaf_time if stage_name == "leaf" else micro_cell.update_cell_time
    na_fn = micro_leaf.leaf_na_for_distance if stage_name == "leaf" else micro_cell.cell_na_for_distance
    seq_prefix = args.prefix if args.prefix else "frame_"

    frame_times: List[Tuple[str, float]] = []
    last_t = init_t
    for f_idx in my_frames:
        fname = f"{seq_prefix}{f_idx:04d}.png"
        out_path = os.path.join(out_dir, fname)

        if not args.overwrite and os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            print(f"[micro_render] SKIP existing {os.path.relpath(out_path)}", flush=True)
            continue

        if (time.perf_counter() - t_wall0) > args.max_seconds:
            print(f"[micro_render] Reached time limit ({args.max_seconds:.0f}s); stopping gracefully.", flush=True)
            break

        t_cur = args.time_sec if args.time_sec is not None else ((f_idx - 1.0) / cam_path.FPS)
        if args.motion_blur:
            # Always keyframe [f-1, f, f+1] for camera, chloroplasts/specks, and stage look fades
            update_time(ctx, t_cur, motion_blur_frame=f_idx, fps=cam_path.FPS)
            st = mcom.keyframe_micro_camera_window(ctx["camera"], f_idx, na_fn)
            if stage_name == "cell":
                micro_cell.keyframe_hero_top_membrane_window(ctx, f_idx)
            else:
                micro_leaf.keyframe_leaf_look_window(ctx, f_idx)
            scene.frame_set(f_idx)
            last_t = t_cur
        else:
            if abs(t_cur - last_t) > 1e-9:
                update_time(ctx, t_cur)
                last_t = t_cur
            apply_frame(ctx, float(f_idx))
            st = cam_path.camera_state(float(f_idx))

        t0 = time.perf_counter()
        _render_atomic(scene, out_path)
        dt = time.perf_counter() - t0
        frame_times.append((fname, dt))
        mb_tag = f"mb={args.shutter:.2f}" if args.motion_blur else "mb=off"
        print(
            f"[micro_render] RENDERED {fname:<18} | d={st.distance_m*1e6:7.1f} um | t={t_cur:6.2f}s | "
            f"{mb_tag} | samples={args.samples} | {dt:.2f} s/frame -> {os.path.relpath(out_path)}",
            flush=True,
        )

    return float(stats["build_seconds"]), frame_times


def resolve_auto_range(
    stage_name: str,
    leaf_start_um: float,
    handover_um: float,
    overlap_half: int,
    step: int = 1,
) -> Tuple[List[int], Tuple[int, int]]:
    """Compute stage frames dynamically from src/path.py (never hard-code frame numbers)."""
    f_leaf_start = max(1, int(math.floor(cam_path.frame_for_distance(leaf_start_um * 1.0e-6))))
    f_h = cam_path.frame_for_distance(handover_um * 1.0e-6)
    ov_start = max(1, int(math.ceil(f_h)) - overlap_half)
    ov_end = min(cam_path.TOTAL_FRAMES, ov_start + 2 * overlap_half - 1)
    if stage_name == "leaf":
        lo, hi = f_leaf_start, ov_end
    elif stage_name == "cell":
        lo, hi = ov_start, cam_path.TOTAL_FRAMES
    else:
        raise ValueError("--auto-range requires --stage leaf or --stage cell.")
    return list(range(lo, hi + 1, max(1, step))), (ov_start, ov_end)


def main() -> None:
    t_wall0 = time.perf_counter()
    args = parse_args()
    res_x, res_y = (int(x) for x in args.res.lower().split("x"))
    shard = parse_shard(args.shard)
    if args.auto_range:
        frames, (ov_lo, ov_hi) = resolve_auto_range(
            args.stage,
            leaf_start_um=args.leaf_start_um,
            handover_um=args.handover_um,
            overlap_half=args.overlap_half,
            step=args.frame_step,
        )
        print(
            f"[micro_render] AUTO-RANGE stage={args.stage}: frames {frames[0]}..{frames[-1]} "
            f"({len(frames)} frames) | handover={args.handover_um:g} um overlap={ov_lo}..{ov_hi} "
            f"({ov_hi - ov_lo + 1} frames) | TOTAL_FRAMES={cam_path.TOTAL_FRAMES}",
            flush=True,
        )
    else:
        frames = parse_frame_list(args.frames, args.frame_start, args.frame_end, args.frame_step)

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    all_times: List[Tuple[str, float]] = []
    total_build = 0.0

    if frames:
        if args.stage == "both":
            raise ValueError("Sequence mode (--frames / --frame-start..--frame-end) requires --stage leaf or --stage cell.")
        b_dt, f_times = _render_stage_sequence(args.stage, frames, args, res_x, res_y, out_dir, shard, t_wall0)
        total_build += b_dt
        all_times.extend(f_times)
    else:
        stages = ["leaf", "cell"] if args.stage == "both" else [args.stage]
        for st in stages:
            dists = _parse_distances(args.leaf_distances if st == "leaf" else args.cell_distances)
            b_dt, f_times = _render_stage_stills(st, dists, args, res_x, res_y, out_dir, shard, t_wall0)
            total_build += b_dt
            all_times.extend(f_times)

    total_wall = time.perf_counter() - t_wall0
    print("=" * 76, flush=True)
    if all_times:
        avg_s = sum(dt for _, dt in all_times) / len(all_times)
        print(
            f"[micro_render] DONE ({os.path.relpath(out_dir)}, shard {shard[0]}/{shard[1]}): "
            f"{len(all_times)} frames | build={total_build:.2f}s | "
            f"avg={avg_s:.2f} s/frame | total={total_wall:.2f}s",
            flush=True,
        )
        for fn, dt in all_times:
            print(f"  * {fn:<20}: {dt:.2f} s", flush=True)
    else:
        print(
            f"[micro_render] DONE ({os.path.relpath(out_dir)}, shard {shard[0]}/{shard[1]}): "
            f"0 frames rendered | total={total_wall:.2f}s",
            flush=True,
        )
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
