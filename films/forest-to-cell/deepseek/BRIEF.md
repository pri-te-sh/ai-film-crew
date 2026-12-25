# Film brief: one unbroken fall, from a forest to a living cell

You write all the code of this film. A reviewer runs it on a cloud GPU, looks at the pictures and sends you notes.
Work only inside this folder. Never open, list or search its sibling folders: they hold other people's versions of the same film, and this one must be your own work. Leave `coordinator/` alone.

## The film
46.0 s, 1104 frames, 24 fps, 1920x1080, motion blur. ONE continuous camera move, no cuts:

| Beat | Camera distance to target | What we see |
|---|---|---|
| 1 Aerial | 900 m to 480 m | Sunrise over a mountain valley of mixed conifers. Low golden sun ahead of us, slightly left. Mist lies between the trees, dark sharp treetops stand out of it, ridges fade into warm haze, a thin river |
| 2 Dive | 480 m to 20 m | The camera tips down and falls between the crowns. Branches pass close on both sides |
| 3 Floor | 20 m to 25 cm | It swings up to level and glides at knee height through tall trunks, towards shafts of sunlight, ferns, leaf litter and a fallen log thick with moss |
| 4 Moss | 25 cm to 5 mm | The moss is a second forest: upright shoots, translucent backlit leaves, dew drops that refract the light |
| 5 Leaf | 5 mm to 150 um | One moss leaf fills the frame, lit from behind. It is one cell thick, so its honeycomb of cells shows |
| 6 Cell | 150 um to 20 um | Through the wall into one cell: clear walls, many lens-shaped green chloroplasts pressed to the edges and drifting slowly, a pale nucleus, clear fluid, a few specks. The move eases to rest |

The idea that makes it ours: the moss looks like the forest we just left, so the fall seems to start again.

## Pacing (time in s : distance to target)
0:900 m, 6:480 m, 7.7:185 m, 9.2:95 m, 10.7:45 m, 12.5:20 m, 14.5:9 m, 19.7:3.5 m, 22.7:1.0 m, 24.2:45 cm, 25.7:18 cm, 27.2:6 cm, 28.7:3 cm, 30:19 mm, 31.5:12 mm, 33:5 mm, 34.5:1.7 mm, 36:0.45 mm, 37.5:0.17 mm, 39:80 um, 40.5:58 um, 43.5:30 um, 46:20 um.
The film lingers, dives, lingers, dives. Slow places are 0-6 s, 14.5-20 s, about 29-31 s and 39 s to the end, and no others.

## Camera
- 0-6 s: level drone glide, horizon at 36-40% from the top of the frame, a valley between two dark ridges, a few tall treetops in the lower third sliding past.
- 6-8.5 s: tilts down until the horizon leaves the top. 8.5-12 s: falls between crowns looking steeply down.
- 12-14.5 s: swings up to level while still sinking, like a bird pulling out of a dive.
- 14.5-22 s: level glide at knee height, aim 0 to -3 degrees, the mossy log in the lower middle, trunks and light above it.
- Then it pushes in on the moss, one leaf, one cell.

## Light and exposure, measured on a reference film
Percent of full display brightness: 5th percentile / median / 95th percentile, then mean R, G, B.
| Where | P5/P50/P95 | R,G,B |
|---|---|---|
| Aerial 900-480 m | 12 / 37 / 83 | 45, 39, 31 |
| Treetops 150 m | 13 / 29 / 53 | 30, 31, 23 |
| Floor 9-4 m | 13 / 28 / 52 | 28, 29, 25 |
| Log at 1 m | 11 / 24 / 56 | 28, 29, 20 |
| Moss 25-5 cm | 4 / 18 / 48 | 18, 21, 11 |
| Leaf 12-5 mm | 5 / 31 / 54 | 28, 34, 17 |
| Leaf 1.5 mm | 14 / 45 / 66 | 42, 49, 24 |
| Leaf 400 um | 27 / 53 / 68 | 49, 55, 28 |
| Cell 150-60 um | 23 / 55 / 78 | 49, 58, 24 |
| Cell 40-20 um | 23 / 57 / 79 | 51, 60, 27 |
The numbers are a floor, not the goal. The goal is a picture that could be a photograph.

## Rules
- Everything is made by code. No generated video or images, no downloaded models or textures, no web access.
- Realistic, photographic: believable light, natural variation, depth of field at small scales. No plastic, no toy look, no flat noise-textured planes standing in for detail.
- Correct biology and scale. Moss leaf about 4 x 2 mm, leaf cell about 50 um across, chloroplast 5-6 um wide and 2-2.5 um thick, nucleus 8-9 um.
- No text or scale bar.
- Motion is judged hardest. Position, aim, roll, exposure and light are smooth in speed, no kinks where beats meet. The camera never passes through solid geometry. Nothing pops, flickers or switches on: all placement is seeded once at build time and never depends on the frame; anything that changes with distance changes smoothly over at least 24 frames.
- Everything alive moves a little: mist drifts, ferns sway, dew trembles, chloroplasts stream.

## Technical
- Blender 5.2.3 on Linux, Cycles, OPTIX, NVIDIA RTX PRO 6000 (96 GB), up to 6 Blender processes at once. Blender does NOT run on this Mac and you must not try. You write code, the reviewer runs it and brings back pictures and logs.
- The bpy reference for 5.2 is in a local folder (one .rst per class, for example `bpy.types.ShaderNodeBsdfPrincipled.rst`). Look up every class, socket name and operator you are not certain of. A wrong name costs a whole round.
- One world cannot span 900 m to 20 um in float precision. How you solve that is your design decision, but the viewer must never see a join.
- Blender call: `$BLENDER -b --factory-startup --python-exit-code 1 --python src/render.py -- <args>`. `$BLENDER` comes from the environment and may already add `-b --factory-startup`. Relative paths only.
- Instancing for everything repeated. Build once per process, then only per-frame values change. Keep the build under 3 minutes and one process under 14 GB.
- Renders can be stopped at any second and started again later: write each frame under a temporary name, rename it when complete, and skip frames that already exist.
- Denoise with OpenImageDenoise using the albedo pass only (the normal pass leaves grain in blurred areas).
- This Mac is a laptop someone is working on: keep local checks light. One process at a time, each under 30 s, vectorised numpy, cache slow results in old/ and test on a small subset first. The GPU machine has 48 CPUs for heavy work.
- Local checks: `.venv/bin/python` has numpy, scipy and pillow. Run `python3 -m py_compile` and `.venv/bin/python -m pyflakes` on every file before handing over; no undefined names. Pure geometry (camera path, cell map, leaf shape, tree skeletons) should live in modules without bpy so you can test them here with numbers.

## How work is given
One asset or one problem per message, with measurements and a pass check. Finish each job by writing `jobs/<name>.sh` (bash, run from this folder, uses `$BLENDER`, honours `SHARD=i/n` for frame ranges), read your own code once more as a critic, compile everything, then stop and report briefly: what you made, the numbers from your checks, what you are least sure about. Keep `NOTES.md` (or the notes file your message names) up to date.
You can open PNG files with your read tool. When the reviewer brings pictures back, look at them yourself at full size before changing anything.

## Working rhythm
Think in short steps and put work on disk early. Decide one thing, write that file, compile or test it, then go on. Never design the whole job in your head first: a reply that only plans is lost work. Prefer several files under 500 lines. Temporary test scripts go in `old/`.
