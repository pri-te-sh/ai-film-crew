"""Small Cycles benchmark: about 60 glossy/glass spheres, area lights, one frame.

blender -b --factory-startup --python cycles_benchmark.py -- --backend METAL --out DIR
Backends: METAL (Mac), OPTIX or CUDA (NVIDIA). OPTIX falls back to CUDA.
The frame is rendered twice: "cold" includes loading GPU kernels, "warm" is what
each later frame of an animation costs. Exits with an error rather than use the CPU.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="METAL", choices=["METAL", "OPTIX", "CUDA"])
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--samples", type=int, default=256)
args = ap.parse_args(argv)
os.makedirs(args.out, exist_ok=True)


def pick_gpu(wanted):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in [wanted] + (["CUDA"] if wanted == "OPTIX" else []):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
        except Exception as exc:
            print(f"BENCH backend {backend} not usable: {exc!r}")
            continue
        for dev in prefs.devices:
            dev.use = dev.type == backend  # GPU only, never the CPU
        used = [(d.name, d.type) for d in prefs.devices if d.use]
        if used:
            return backend, used
        print(f"BENCH backend {backend}: no device found")
    sys.exit("BENCH ERROR: no GPU device, refusing to render on the CPU")


def material(name, color, metallic=0.0, rough=0.1, glass=0.0):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Transmission Weight"].default_value = glass
    bsdf.inputs["IOR"].default_value = 1.45
    return mat


def aim(obj, target=(0, 0, 0.5)):
    d = [t - o for t, o in zip(target, obj.location)]
    obj.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0,
                          math.atan2(d[1], d[0]) - math.pi / 2)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    link = scene.collection.objects.link
    rng = random.Random(7)

    bpy.ops.mesh.primitive_plane_add(size=60)
    bpy.context.object.data.materials.append(material("floor", (0.18, 0.19, 0.21), rough=0.25))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1)
    proto = bpy.context.object
    bpy.ops.object.shade_smooth()
    mesh = proto.data
    bpy.data.objects.remove(proto)

    count = 0
    for ix in range(10):
        for iy in range(6):
            r = rng.uniform(0.28, 0.46)
            col = [rng.uniform(0.15, 0.95) for _ in range(3)]
            kind = count % 3
            if kind == 0:
                mat = material(f"glass{count}", [0.7 + 0.3 * c for c in col], rough=0.0, glass=1.0)
            elif kind == 1:
                mat = material(f"metal{count}", col, metallic=1.0, rough=rng.uniform(0.03, 0.3))
            else:
                mat = material(f"gloss{count}", col, rough=rng.uniform(0.05, 0.3))
            obj = bpy.data.objects.new(f"ball{count}", mesh.copy())
            obj.data.materials.append(mat)
            obj.scale = (r, r, r)
            obj.location = (ix - 4.5 + rng.uniform(-0.05, 0.05), iy - 2.5 + rng.uniform(-0.05, 0.05), r)
            link(obj)
            count += 1

    for i, (loc, energy, size, col) in enumerate([
        ((-6, -5, 7), 900, 4, (1.0, 0.85, 0.7)),
        ((7, -3, 6), 700, 3, (0.7, 0.85, 1.0)),
        ((0, 8, 6), 800, 5, (1.0, 1.0, 1.0)),
    ]):
        light = bpy.data.lights.new(f"area{i}", "AREA")
        light.energy, light.size, light.color = energy, size, col
        obj = bpy.data.objects.new(f"area{i}", light)
        obj.location = loc
        aim(obj)
        link(obj)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 42
    cam.location = (0, -11, 5)
    aim(cam)
    link(cam)
    scene.camera = cam
    return scene, count


scene, spheres = build()
backend, used = pick_gpu(args.backend)

scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = args.samples
scene.cycles.use_adaptive_sampling = False  # same work on every machine
scene.cycles.use_denoising = False
scene.cycles.seed = 1
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

tag = backend.lower()
scene.render.filepath = os.path.join(args.out, f"benchmark_{tag}.png")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, f"benchmark_{tag}.blend"), copy=True)

times = []
for label in ("cold", "warm"):
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    times.append(time.perf_counter() - t0)
    print(f"BENCH {label} render: {times[-1]:.2f} s")

print("BENCH RESULT " + json.dumps({
    "blender": bpy.app.version_string, "backend": backend, "devices": used,
    "cycles_device": scene.cycles.device, "spheres": spheres,
    "resolution": "1280x720", "samples": args.samples,
    "cold_s": round(times[0], 2), "warm_s": round(times[1], 2),
    "png": scene.render.filepath,
}))
