"""Film renderer for the opening valley dive (frames 1..340).

Reads work/dive_light.json (version 3, no calibration in this script), builds
the valley scene once, keeps it in memory (persistent data), sets every
per-frame value directly (no keyframes/animation data), and renders frames to
OUT/NNNN.png with temp-then-rename and skip-existing resumability.

Run inside Blender:
  $BLENDER -b --factory-startup --python-exit-code 1 \
      --python src/valley_render.py -- \
      --frames 1 2 3 ... --out frames/valley --res 1920x1080 \
      --samples 96 --early-samples 128 --device OPTIX --skip-existing

Sampling: 96 samples by default, 128 for frames <=143 (sky/fog noise).
Prints per frame: total seconds, sync seconds, BVH (persistent warmup once)
and sampling seconds separately.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import bpy  # noqa: E402
import render as R  # noqa: E402
import forest_scene as fs  # noqa: E402
import forest_dive_light as fdl  # noqa: E402


def _parse_res(res):
    s = str(res).lower().replace(" ", "")
    if "x" in s:
        a, b = s.split("x", 1)
    elif "," in s:
        a, b = s.split(",", 1)
    else:
        raise ValueError("--res must look like WxH")
    return int(a), int(b)


def main():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    ap = argparse.ArgumentParser(description="Valley film renderer")
    ap.add_argument("--frames", nargs="+", type=int, required=True)
    ap.add_argument("--out", default="frames/valley")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--early-samples", type=int, default=128,
                    help="samples for frames <=143 (default 128)")
    ap.add_argument("--device", default="OPTIX")
    ap.add_argument("--skip-existing", action="store_true", default=False)
    args = ap.parse_args(argv)
    frames = sorted(set(int(f) for f in args.frames))
    if not frames:
        raise SystemExit("no frames selected")

    dive_variant = fdl.variant_name_from_env()
    json_path = fdl.variant_json_path(dive_variant) if dive_variant else fdl.JSON_PATH
    if not os.path.exists(json_path):
        raise SystemExit(f"ERROR: {json_path} missing; run jobs/forest_17.sh "
                         f"(or calibration) first (valley_final does no calibration).")
    ver = fdl.curve_version(json_path)
    if ver != fdl.CURVE_VERSION:
        raise SystemExit(f"ERROR: {json_path} has version {ver}, need "
                         f"{fdl.CURVE_VERSION}; regenerate with "
                         f"jobs/forest_15.sh.")
    curve = fdl.load_curve(json_path)

    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    W, H = _parse_res(args.res)
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = False
    scene.render.use_file_extension = False
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    R._setup_cycles(scene, args.samples, args.device)
    R._setup_color(scene)
    t_build0 = time.perf_counter()
    fs.build(scene, near_floor=True)
    state = fs.LAST
    cam = state["camera"]
    fog_nodes = state["fog_nodes"]
    # static camera data (constant 24 mm, no DOF rebuild, small constant clip
    # start) and clear all lamp animation data once; per frame only matrix
    # and the values that actually change are set.
    cam.data.lens = 24.0
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.clip_start = 0.05
    cam.data.clip_end = 6000.0
    try:
        cam.data.dof.use_dof = False
    except Exception:
        pass
    for nm in ("sun_near_a", "sun_near_b", "sun_far", "skyfill"):
        try:
            lo = state["light_linking"][nm]
            lo.animation_data_clear()
            lo.data.animation_data_clear()
        except Exception:
            pass
    scene.render.use_persistent_data = True
    if dive_variant:
        R._set_unified_sun_elevation(state, fdl.VARIANT_ELEVATIONS[dive_variant])
        print(f"VALLEY FILM VARIANT: DIVE_VARIANT={dive_variant}, sun elevation "
              f"{fdl.VARIANT_ELEVATIONS[dive_variant]:g} deg, curve {json_path}",
              flush=True)
    print(f"VALLEY FILM: scene build {time.perf_counter() - t_build0:.2f} s, "
          f"static camera (24mm, DOF off, clip 0.05), persistent data ON, "
          f"{len(frames)} frames {frames[0]}..{frames[-1]}, {W}x{H}, "
          f"samples {args.samples} (<=143: {args.early_samples}), "
          f"json v{fdl.CURVE_VERSION}", flush=True)

    out_dir = args.out
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(fdl.ROOT, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Persistent BVH/sync warmup once (1 sample, first selected frame, no file).
    first_frame = frames[0]
    scene.cycles.samples = 1
    R._valley_prepare_frame(scene, first_frame, cam, fog_nodes, state, curve)
    warm_path = scene.render.filepath
    scene.render.filepath = os.path.join(out_dir, ".warmup.part.png")
    tw0 = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    bvh_sync_s = time.perf_counter() - tw0
    scene.render.filepath = warm_path
    print(f"BVH/SYNC (persistent warmup, frame {first_frame}, 1 spp): "
          f"{bvh_sync_s:.2f} s", flush=True)

    n_rendered = 0
    for frame in frames:
        final = os.path.join(out_dir, f"{frame:04d}.png")
        if args.skip_existing and os.path.exists(final):
            print(f"SKIP {final} (exists)", flush=True)
            continue
        spp = args.early_samples if frame <= 143 else args.samples
        scene.cycles.samples = int(spp)
        t_frame0 = time.perf_counter()
        sync_s, st, exposure, ev = R._valley_prepare_frame(
            scene, frame, cam, fog_nodes, state, curve)
        tmp = final[:-4] + ".part.png"
        scene.render.filepath = tmp
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        render_s = time.perf_counter() - t0
        if os.path.exists(tmp):
            os.replace(tmp, final)
        total_s = time.perf_counter() - t_frame0
        bvh_s = bvh_sync_s if n_rendered == 0 else 0.0
        print(f"FRAME {frame:04d} {W}x{H} {spp} spp: total {total_s:.2f} s | "
              f"BVH/sync {sync_s:.2f} s (warmup {bvh_sync_s:.2f} s cached) | "
              f"sampling {render_s:.2f} s | exposure {exposure:+.3f} "
              f"A {ev['A']:.2f} B {ev['B']:.2f} sky {ev['skyfill']:.2f}",
              flush=True)
        n_rendered += 1


if __name__ == "__main__":
    main()
