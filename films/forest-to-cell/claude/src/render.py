"""blender -b --factory-startup --python src/render.py -- --out DIR [--frames 0-959 | 1,5,9] [--scale auto|1|1000] [--w 1920] [--spp 128] [--device METAL|OPTIX] [--parts ...] [--shard i/n]"""
import bpy, sys, os, time, argparse; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, world; from path import dist, frame_at
a = argparse.ArgumentParser(); a.add_argument('--out', required=True); a.add_argument('--frames', default='0-959'); a.add_argument('--scale', default='auto'); a.add_argument('--w', type=int, default=1920); a.add_argument('--spp', type=int, default=128); a.add_argument('--device', default='METAL')
a.add_argument('--parts', default='land forest log carpet floor dew leaf'); a.add_argument('--shard', default='0/1'); a.add_argument('--novol', action='store_true'); a.add_argument('--noblur', action='store_true'); a.add_argument('--nofar', action='store_true'); a.add_argument('--save', default=''); a = a.parse_args(sys.argv[sys.argv.index('--') + 1:])
F = [int(x) for x in a.frames.split(',')] if ',' in a.frames else (lambda r: list(range(int(r[0]), int(r[-1].split(':')[0]) + 1, int(a.frames.split(':')[1]) if ':' in a.frames else 1)))(a.frames.split('-')); F.sort(key=lambda f: (-min(f & -f, 64) if f else -64, f)) if len(F) > 40 else None; i, n = map(int, a.shard.split('/')); F = F[i::n]    # every 64th frame first, then 32nd and so on: the whole film can be judged early
_s = 'spp_' + os.environ.get('GROUP', '-'); _s = _s if os.path.exists(_s) else 'spp'; a.spp = int(open(_s).read()) if os.path.exists(_s) else a.spp    # a file named spp overrides the sample count for runs that start later
SW = int(frame_at(.6)); sc = bpy.context.scene; r = sc.render; r.engine = 'CYCLES'; c = sc.cycles; P = bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type = a.device; P.get_devices()
if a.device == 'METAL': P.kernel_optimization_level = 'OFF'
for d in P.devices: d.use = d.type == a.device
c.device = 'GPU'; c.samples = a.spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .012; c.adaptive_min_samples = 32; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_use_gpu = True; c.denoising_prefilter = 'ACCURATE'; c.denoising_input_passes = 'RGB_ALBEDO'    # without the normals: they are noisy where the picture is out of focus and leave grain there
c.max_bounces = 9; c.diffuse_bounces = 4; c.glossy_bounces = 3; c.transmission_bounces = 8; c.volume_bounces = 1; c.transparent_max_bounces = 40; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 6; c.blur_glossy = 1.; c.film_exposure = 1.; c.pixel_filter_type = 'BLACKMAN_HARRIS'; c.use_light_tree = False
r.use_motion_blur = not a.noblur; r.motion_blur_shutter = .38; r.use_persistent_data = True; r.image_settings.file_format = 'PNG'; r.image_settings.color_depth = '8'; r.dither_intensity = 1.; r.resolution_percentage = 100
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; os.makedirs(a.out, exist_ok=True); cur = None; wd = None
for f in F:
    out = f'{a.out}/{f:04d}.png'
    if os.path.exists(out) and os.path.getsize(out) > 1000: continue
    if os.path.exists('hold_' + os.environ.get('GROUP', '-')): print('held back: leaving the slot after a finished frame', flush=True); break
    s = float(a.scale) if a.scale != 'auto' else (1. if f < SW else 1000.)
    if s != cur:
        if cur is not None: print('NEXT SCALE: start a new process', flush=True); break
        cur = s; wd = world.build(s, a.parts, not a.novol, a.w, a.w * 9 // 16, not a.nofar)
        if a.save: bpy.ops.wm.save_as_mainfile(filepath=a.save)
    t = time.time(); world.set_frame(wd, f); d = dist(f); c.samples = int(a.spp * (1.75 if .03 < d < 1.5 else 1.)); c.adaptive_threshold = .008 if .03 < d < 1.5 else .012; c.seed = 0 if False else f; r.filepath = out + '.part.png'; bpy.ops.render.render(write_still=True); os.replace(r.filepath, out); print(f'FRAME {f} d={dist(f):.3g} {time.time() - t:.1f}s', flush=True)
