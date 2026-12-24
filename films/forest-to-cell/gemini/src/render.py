"""Unified headless Cycles renderer for forest-zoom stages.

Supports single-build multi-light sweeps (`--light-sweep`) and sharded,
flicker-free motion rendering (`--frame-start`, `--frame-end`, `--frame-step`,
`--shard i/n`, fixed deterministic seed per frame number).

Examples:
    # Single-build 3-way sky sweep (Round 4)
    blender -b --factory-startup --python src/render.py -- \\
        --stage forest --distances 900,250,60,15,4,0.6 \\
        --res 960x540 --samples 192 --device OPTIX \\
        --light-sweep "1.0,1.0,renders/m1/round4;0.5,1.0,renders/m1/round4_lo;2.0,1.0,renders/m1/round4_hi"

    # Sharded motion test (frames 60..440, 180 deg shutter, 96 samples)
    blender -b --factory-startup --python src/render.py -- \\
        --stage forest --frame-start 60 --frame-end 440 --frame-step 1 --shard 1/4 \\
        --res 960x540 --samples 96 --device OPTIX --motion-blur --shutter 0.5 \\
        --out renders/m1/motion1
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

# Ensure `src/` is importable when invoked from repo root via Blender
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bpy

import look as look_mod
import path as cam_path
import stage_forest


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Render forest-zoom stage stills or animation.")
    p.add_argument("--stage", default="forest", choices=["forest"], help="Stage name")
    p.add_argument("--distances", default="", help="Comma-separated distances in metres (e.g. 900,250,60,15,4,0.6)")
    p.add_argument("--frames", default="", help="Frame range START:END[:STEP] (inclusive, 1-based)")
    p.add_argument("--frame-start", type=int, default=None, help="Start frame (inclusive, 1-based)")
    p.add_argument("--frame-end", type=int, default=None, help="End frame (inclusive, 1-based)")
    p.add_argument("--frame-step", type=int, default=1, help="Frame step (default 1)")
    p.add_argument("--shard", default="1/1", help="Multi-process shard spec i/n (1-based, e.g. 1/4)")
    p.add_argument("--res", default="960x540", help="Resolution WxH")
    p.add_argument("--samples", type=int, default=96, help="Cycles samples")
    p.add_argument("--adaptive-threshold", type=float, default=0.015, help="Cycles adaptive sampling noise threshold")
    p.add_argument("--dither", type=float, default=1.0, help="8-bit PNG dithering intensity (default 1.0)")
    p.add_argument("--samples-900", type=int, default=0, help="Override minimum Cycles samples for d >= 400 m (e.g. 128)")
    p.add_argument("--exposure-offset", type=float, default=0.0, help="EV offset added to keyed exposure_ev")
    p.add_argument("--sky-mult", type=float, default=1.0, help="Multiplier applied post-build to sky & clearing sky fill")
    p.add_argument("--sun-mult", type=float, default=1.0, help="Multiplier applied post-build to MorningSun lamp")
    p.add_argument(
        "--light-sweep",
        default="",
        help="Semicolon-separated 'sky_mult,sun_mult,out_dir' passes rendered in ONE Blender build",
    )
    p.add_argument(
        "--look",
        default="",
        help="Optional look JSON file (defaults to src/look.json if present, neutral when missing)",
    )
    p.add_argument(
        "--look-sweep",
        default="",
        help="Semicolon-separated 'name=file.json;name2=file2.json' rendered into <out>/<name>/ in ONE build",
    )
    p.add_argument("--device", default="OPTIX", choices=["METAL", "OPTIX", "CUDA", "CPU"], help="Cycles compute device")
    p.add_argument("--out", default="", help="Output directory (required unless --light-sweep is set)")
    p.add_argument("--overwrite", action="store_true", help="Re-render existing frames instead of skipping")
    p.add_argument("--motion-blur", action="store_true", help="Enable Cycles camera/object motion blur")
    p.add_argument("--shutter", type=float, default=0.5, help="Motion blur shutter (frames; 0.5 = 180 deg)")
    p.add_argument("--check-clearance", action="store_true", help="Run exact 3D BVH clearance check across Beats 1-3")
    p.add_argument("--max-seconds", type=float, default=7200.0, help="Self time-limit in seconds before graceful exit")
    return p.parse_args(argv)


def parse_shard(spec: str) -> Tuple[int, int]:
    if "/" not in spec:
        raise ValueError(f"Invalid --shard '{spec}': expected i/n (1-based)")
    a, b = spec.split("/", 1)
    idx, total = int(a), int(b)
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"Invalid --shard '{spec}': require 1 <= i <= n")
    return idx, total


def configure_cycles(
    device: str,
    res_x: int,
    res_y: int,
    samples: int,
    motion_blur: bool,
    shutter: float,
    adaptive_threshold: float = 0.015,
    dither: float = 1.0,
) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = adaptive_threshold
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_prefilter = "ACCURATE"

    # Generous indirect light bounces (>=8 diffuse, >=12 transmission, 24 transparent bounces
    # so light bounces richly through single-cell moss leaves & crystal dew drops without clamping!)
    scene.cycles.max_bounces = 16
    scene.cycles.diffuse_bounces = 8
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 12
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 24
    scene.cycles.volume_step_rate = 1.8
    scene.cycles.volume_preview_step_rate = 1.8
    scene.cycles.volume_max_steps = 128
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    if hasattr(scene.cycles, "use_fast_gi"):
        scene.cycles.use_fast_gi = False

    # Fixed deterministic seed per frame number (set explicitly per render below; never animated-random!)
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False

    # Motion blur (180 deg shutter = 0.5 frames)
    scene.render.use_motion_blur = motion_blur
    scene.render.motion_blur_shutter = shutter

    # Color management: soft filmic AgX base look (moody soft shadows & rare clipped whites!)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "None"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    # Resolution & output format (8-bit PNG with dithering to eliminate banding in golden mist)
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = float(dither)
    scene.render.use_file_extension = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    # Device configuration (supports Linux OPTIX/CUDA, macOS METAL, or CPU)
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
            print(f"[render] WARNING: No {device} devices found; available={[(d.name, d.type) for d in prefs.devices]}")
        print(f"[render] Cycles device={device}, enabled={enabled}", flush=True)


def bake_camera_and_sway_keyframes(scene_ctx: dict, f_start: int, f_end: int) -> None:
    """Keyframe camera pose, living sway, and ClearingSkyFill across [f_start-1 .. f_end+1]
    for flicker-free native Cycles motion blur (Euler-continuous, zero random calls).
    """
    cam_obj = scene_ctx["camera"]
    cam_data = cam_obj.data
    fill_light = scene_ctx["light_handles"]["clearing_fill_light"]
    sun_obj = scene_ctx["light_handles"]["sun_obj"]
    lo = max(1, f_start - 1)
    hi = min(cam_path.TOTAL_FRAMES, f_end + 1)

    prev_eul = None
    for f in range(lo, hi + 1):
        stage_forest.apply_frame_state(scene_ctx, float(f))
        if prev_eul is not None:
            cam_obj.rotation_euler.make_compatible(prev_eul)
        prev_eul = cam_obj.rotation_euler.copy()

        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        cam_data.keyframe_insert(data_path="clip_start", frame=f)
        cam_data.keyframe_insert(data_path="clip_end", frame=f)
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=f)
        cam_data.dof.keyframe_insert(data_path="aperture_fstop", frame=f)
        fill_light.keyframe_insert(data_path="energy", frame=f)
        sun_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        mi = scene_ctx.get("moss_island")
        if mi is not None and mi.get("lights") is not None:
            mi["lights"]["backlight_light"].keyframe_insert(data_path="energy", frame=f)
            mi["lights"]["subfill_light"].keyframe_insert(data_path="energy", frame=f)

        # Keyframe hero trees, ferns, and moss island foreground pivots every 4 frames
        if (f - lo) % 4 == 0 or f == hi:
            for obj, _, _, _ in scene_ctx["sway_trees"]:
                obj.keyframe_insert(data_path="rotation_euler", frame=f)
            for obj, _, _, _ in scene_ctx["sway_ferns"]:
                obj.keyframe_insert(data_path="rotation_euler", frame=f)
            if mi is not None:
                mi["hero_pivot"].keyframe_insert(data_path="rotation_euler", frame=f)
                for sk_obj, *_ in mi["skyline_stalks"]:
                    sk_obj.keyframe_insert(data_path="rotation_euler", frame=f)
                for dinfo in mi["mounted_drops"]:
                    if dinfo["kind"] == "hanging":
                        dinfo["obj"].keyframe_insert(data_path="location", frame=f)
                        dinfo["obj"].keyframe_insert(data_path="rotation_euler", frame=f)

    print(f"[render] Baked keyframes for frames {lo}..{hi}", flush=True)


def format_dist_tag(d_m: float) -> str:
    if d_m >= 1.0:
        if abs(d_m - round(d_m)) < 1e-3:
            return f"d_{int(round(d_m)):04d}m"
        whole = int(math.floor(d_m))
        frac = int(round((d_m - whole) * 10.0))
        return f"d_{whole:04d}p{frac}m"
    if d_m >= 0.02:
        cm = d_m * 100.0
        if abs(cm - round(cm)) < 1e-3:
            return f"d_{int(round(cm)):03d}cm"
        return f"d_{cm:.1f}cm".replace(".", "p")
    mm = d_m * 1000.0
    if abs(mm - round(mm)) < 1e-3:
        return f"d_{int(round(mm)):02d}mm"
    return f"d_{mm:.1f}mm".replace(".", "p")


def resolve_frame_range(args: argparse.Namespace) -> Tuple[int, int, int] | None:
    if args.frame_start is not None or args.frame_end is not None:
        f0 = args.frame_start if args.frame_start is not None else args.frame_end
        f1 = args.frame_end if args.frame_end is not None else f0
        step = max(1, int(args.frame_step))
        return int(f0), int(f1), step
    if args.frames:
        parts = [int(p) for p in args.frames.split(":")]
        f0 = parts[0]
        f1 = parts[1] if len(parts) >= 2 else f0
        step = parts[2] if len(parts) >= 3 else max(1, int(args.frame_step))
        return f0, f1, step
    return None


def main() -> None:
    t_wall0 = time.perf_counter()
    args = parse_args()
    res_x, res_y = (int(x) for x in args.res.lower().split("x"))
    shard_i, shard_n = parse_shard(args.shard)

    # Parse render passes: list of (label, sky_mult, sun_mult, look_curve, out_dir)
    passes: List[Tuple[str, float, float, look_mod.LookCurve, str]] = []
    if args.look_sweep.strip():
        if not args.out:
            raise ValueError("--look-sweep requires --out <base_dir>")
        base_out = os.path.abspath(args.out)
        for entry in args.look_sweep.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(f"Invalid --look-sweep entry '{entry}': expected name=file.json")
            name, fpath = entry.split("=", 1)
            name = name.strip()
            fpath = fpath.strip()
            lc = look_mod.load_look(fpath)
            passes.append((f"look={name} ({fpath})", args.sky_mult, args.sun_mult, lc, os.path.join(base_out, name)))
    elif args.light_sweep.strip():
        lc_default = look_mod.load_look(args.look.strip() or None)
        for entry in args.light_sweep.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            parts = [p.strip() for p in entry.split(",")]
            if len(parts) != 3:
                raise ValueError(f"Invalid --light-sweep entry '{entry}': expected sky_mult,sun_mult,out_dir")
            passes.append((f"sky={parts[0]},sun={parts[1]}", float(parts[0]), float(parts[1]), lc_default, os.path.abspath(parts[2])))
    else:
        if not args.out:
            raise ValueError("Must specify --out (or --light-sweep)")
        lc_default = look_mod.load_look(args.look.strip() or None)
        passes.append((f"look={lc_default.source}", args.sky_mult, args.sun_mult, lc_default, os.path.abspath(args.out)))

    for _, _, _, _, p_out in passes:
        os.makedirs(p_out, exist_ok=True)

    # Build stage ONCE per process
    t_build0 = time.perf_counter()
    if args.stage == "forest":
        scene_ctx = stage_forest.build_forest_stage()
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")
    build_dt = time.perf_counter() - t_build0
    print(f"[render] Built stage '{args.stage}' in {build_dt:.2f}s", flush=True)
    ic = scene_ctx.get("instance_counts")
    if ic:
        total_inst = sum(ic.values())
        print(f"[render] Instance summary (total {total_inst:,}):", flush=True)
        for k, v in ic.items():
            print(f"  - {k:<26}: {v:,}", flush=True)

    configure_cycles(
        args.device, res_x, res_y, args.samples, args.motion_blur, args.shutter,
        adaptive_threshold=args.adaptive_threshold, dither=args.dither,
    )

    # Optional geometry clearance verification (once per build, Beats 1-4: frames 1..frame_of_2.5mm)
    # FAILS the job (non-zero exit) if the 25% clearance rule is not met!
    if args.check_clearance:
        stage_forest.apply_frame_state(scene_ctx, 1.0)
        bpy.context.view_layer.update()
        f_b4_end = int(math.ceil(cam_path.frame_for_distance(0.0025)))
        clr_res = stage_forest.check_geometry_clearance(scene_ctx, 1, f_b4_end)
        b4_ratio = clr_res.get("beat4_min_nonhero_ratio", 1.0)
        if b4_ratio < 0.25:
            print(
                f"[render] ERROR: Beat 4 clearance violation ({b4_ratio * 100.0:.1f}% < 25.0% rule). "
                f"Failing job!",
                flush=True,
            )
            sys.exit(1)

    frame_rng = resolve_frame_range(args)
    if args.motion_blur and frame_rng is not None and len(passes) == 1:
        # Apply light multipliers & look curve before baking ClearingSkyFill / MossIsland keyframes
        stage_forest.apply_light_multipliers(scene_ctx, passes[0][1], passes[0][2])
        stage_forest.apply_look_curve(scene_ctx, passes[0][3])
        bake_camera_and_sway_keyframes(scene_ctx, frame_rng[0], frame_rng[1])

    scene = bpy.context.scene
    times: List[float] = []
    skipped = 0
    rendered = 0
    stop_early = False

    for pass_idx, (pass_lbl, sky_m, sun_m, lc, out_dir) in enumerate(passes):
        if stop_early:
            break
        stage_forest.apply_light_multipliers(scene_ctx, sky_m, sun_m)
        stage_forest.apply_look_curve(scene_ctx, lc)
        print(
            f"[render] === Pass {pass_idx + 1}/{len(passes)}: {pass_lbl}, sky_mult={sky_m:g}, "
            f"sun_mult={sun_m:g} -> {os.path.relpath(out_dir)} ===",
            flush=True,
        )

        # Build job list for this pass
        jobs: List[Tuple[float, str, str]] = []  # (frame_float, out_path, label)
        if args.distances:
            dist_items = [tok.strip() for tok in args.distances.split(",") if tok.strip()]
            for idx_d, tok in enumerate(dist_items):
                if idx_d % shard_n != (shard_i - 1):
                    continue
                d_m = float(tok)
                f_val = cam_path.frame_for_distance(d_m)
                fname = f"{format_dist_tag(d_m)}.png"
                jobs.append((f_val, os.path.join(out_dir, fname), f"{d_m:g}m (f={f_val:.2f})"))
        elif frame_rng is not None:
            f0, f1, step = frame_rng
            all_frames = list(range(f0, f1 + 1, step))
            my_frames = [f for idx_f, f in enumerate(all_frames) if idx_f % shard_n == (shard_i - 1)]
            print(
                f"[render] Frame range {f0}..{f1} step {step} ({len(all_frames)} total), "
                f"shard {shard_i}/{shard_n} owns {len(my_frames)} frames",
                flush=True,
            )
            for f in my_frames:
                fname = f"frame_{f:04d}.png"
                jobs.append((float(f), os.path.join(out_dir, fname), f"frame {f}"))

        for f_val, out_path, label in jobs:
            if not args.overwrite and os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
                skipped += 1
                continue

            elapsed = time.perf_counter() - t_wall0
            if elapsed > args.max_seconds:
                print(
                    f"[render] Reached time limit ({args.max_seconds:.0f}s) after {rendered} renders "
                    f"({skipped} skipped). Stopping gracefully.",
                    flush=True,
                )
                stop_early = True
                break

            if args.motion_blur and frame_rng is not None:
                scene.frame_set(int(round(f_val)))
                st = stage_forest.apply_non_keyframed_frame_state(
                    scene_ctx, f_val, exposure_offset=args.exposure_offset
                )
            else:
                st = stage_forest.apply_frame_state(
                    scene_ctx, f_val, exposure_offset=args.exposure_offset
                )

            # Fixed deterministic noise seed strictly keyed to frame number (no random calls after build!)
            scene.cycles.use_animated_seed = False
            scene.cycles.seed = int(round(f_val))

            # Optional per-distance sample floor
            cur_samples = args.samples
            if args.samples_900 > 0 and st.distance_m >= 400.0:
                cur_samples = max(cur_samples, args.samples_900)
            scene.cycles.samples = cur_samples

            # Atomic output write: render to temporary file in same directory, then rename on completion
            tmp_path = f"{out_path}.tmp.{os.getpid()}.png"
            scene.render.filepath = tmp_path
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            if not os.path.exists(tmp_path) and os.path.exists(tmp_path + ".png"):
                tmp_path = tmp_path + ".png"
            os.replace(tmp_path, out_path)
            dt = time.perf_counter() - t0
            times.append(dt)
            rendered += 1
            eff_ev = bpy.context.scene.view_settings.exposure
            lh = scene_ctx["light_handles"]
            sky_cur = lh["sky_light_node"].inputs["Strength"].default_value
            sun_cur = lh["sun_emission_node"].inputs["Strength"].default_value
            fill_cur = lh["clearing_fill_light"].energy
            print(
                f"[render] {label:<18} seed={scene.cycles.seed:4d} s={cur_samples:3d} "
                f"sky={sky_cur:.2f} sun={sun_cur:.1f} fill={fill_cur:4.0f}W "
                f"EV={eff_ev:+.2f} WB={st.wb_temperature_k:.0f}K -> "
                f"{os.path.relpath(out_path)}  ({dt:.2f}s)",
                flush=True,
            )

    if times:
        avg_t = sum(times) / len(times)
        print(
            f"[render] DONE: {rendered} rendered, {skipped} skipped, "
            f"avg {avg_t:.2f}s/frame, build {build_dt:.2f}s, total {time.perf_counter() - t_wall0:.2f}s",
            flush=True,
        )
    else:
        print(
            f"[render] DONE: 0 rendered, {skipped} skipped, "
            f"build {build_dt:.2f}s, total {time.perf_counter() - t_wall0:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
