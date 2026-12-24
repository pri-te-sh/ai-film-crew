> The brief both builders work from, lightly edited for publishing. It was written for the Antigravity worker, so some rules (allowed commands, who runs the renders) apply only to that side. The render rule at the end was added on day one and replaces the earlier lines about rendering on the Mac.

# Film brief: one unbroken fall, from a forest to a living cell

You are the sole builder of this film. A reviewer will look at your renders frame by frame and send notes back.
Work only inside this folder (`forest-zoom/`). Never write to its sibling folders. Leave `coordinator/` alone.

## The film
About 40 seconds, 16:9, final 1920x1080 at 24 fps with motion blur. ONE continuous camera move, no cuts:

| Beat | Camera distance to target | What we see |
|---|---|---|
| 1 Aerial | 900 m to 120 m | Dawn over a mountain forest of mixed conifers. Ridges fading into haze, mist lying in the valley, a thin river catching the light |
| 2 Dive | 120 m to 6 m | We tip over and fall between the crowns. Branches pass close on both sides, light turns from gold to green |
| 3 Floor | 6 m to 25 cm | We level out among trunks, sunbeams in the haze, ferns, leaf litter, a fallen log thick with moss |
| 4 Moss | 25 cm to 6 mm | The moss becomes a forest of its own: upright shoots, translucent leaves, dew drops that refract the light |
| 5 Leaf | 6 mm to 150 um | One moss leaf fills the frame, lit from behind. Moss leaves are one cell thick, so its honeycomb of cells shows through |
| 6 Cell | 150 um to 20 um | Through the wall into one cell: walls, 30 to 50 lens-shaped green chloroplasts pressed to the edges and drifting slowly, a pale nucleus, clear fluid, floating specks. The move eases to rest here |

The idea that makes it ours: the moss looks like the forest we just left, so the fall seems to start again. Rhyme the framing of beat 4 with beat 1.

## Rules
- Made entirely by code. No generated video, no AI images, no downloaded models or textures, no web access. Everything is procedural.
- Realistic, photographic look: believable light, natural colour variation, depth of field at small scales, no plastic or toy look, no flat noise-textured planes standing in for detail.
- Correct biology and scale. A moss leaf cell is about 50 um across, a chloroplast about 5 um, a nucleus about 8 um.
- No text or scale bar on screen.
- Motion is judged hardest. Zoom at an even rate in log(distance), ease only at the very start and very end. Position, aim and roll must be smooth in velocity, with no kinks where beats meet. The camera never passes through solid geometry.
- Everything alive moves a little: mist drifts, branches and ferns sway, dew trembles, chloroplasts stream.

## Technical guidance (this Mac: Apple M6, 32 GB, Blender 5.2, no other renders running)
- Blender + Cycles on METAL. Run as `blender -b --factory-startup --python src/<file>.py -- <args>`. Use ffmpeg for video.
- One GPU render at a time. Several at once run out of memory.
- Set the Metal kernel optimisation level to OFF in the Cycles preferences. With it on, shaders compile for minutes and renders have hung.
- Motion blur has hung with hair curves here. Prefer mesh geometry.
- A single scene cannot span 900 m to 20 um in float precision. Build nested stages, each in its own sensible units, all driven by ONE camera function `src/path.py` in real metres that every stage converts from. Neighbouring stages must agree on what fills the frame at the handover, so the dissolve between them cannot be seen as a dissolve.
- Use instancing for the forest (tens of thousands of trees, several distinct tree models with real branches and needles sprays, age and lean variation, gaps, dead snags). Trees near the camera need close-up detail.
- Keep randomness seeded and independent of the frame number, so nothing flickers or pops. Denoise with OpenImageDenoise and check it does not shimmer.
- Aim for a 1080p frame under 20 s here. Heavy final frames can go to a cloud GPU later, on Linux with OPTIX, so keep the device a command-line option and paths relative.

## Files
`src/path.py` (camera), `src/stage_*.py` (sets), `src/render.py` (args: stage/frame range/resolution/samples/device/out, skips finished frames), `src/assemble.py`, `renders/`, `NOTES.md` (what you did, what is weak, timings).

## How to work
Look at every render yourself and compare it with photographs of real forests, moss and moss cells as you know them. List what looks fake, fix the worst thing, render again. Be blunt with yourself in NOTES.md. Do not report something as done that you have not looked at. Run long renders in the background and check on them; keep each single command under about 5 minutes.

## Commands you may run
This is an unattended run. A command outside this list is refused and ends your whole run, so do not try others:
ffmpeg, ffprobe, python3, uv run, ls, cat, head, tail, grep, rg, wc, find, mkdir, cp, mv, touch, test, sort, uniq, cut, tr, awk, sed -n, diff, stat, du, file, which, pwd, printf, echo, tee, date, time, sleep, ps, pgrep, nohup, wait, magick, sips.
Use your own file tools for writing and editing files. Start each command with one of these names, avoid environment-variable prefixes and inline shell scripting, and put anything complicated in a Python file under `src/`. You cannot kill processes, so give long scripts their own time limit. Do not delete files; move unwanted ones to `old/`.

## Render rule (overrides anything above)
Blender does NOT run on this Mac any more, not even for a small still. The client wants every Blender run on a cloud GPU (Linux, Blender 5.2.3, OPTIX, NVIDIA RTX PRO 6000, 96 GB). You cannot reach it. You write code here, the reviewer runs it there and brings back the images and logs.
- Finish each job by writing `jobs/<name>.sh`: a bash script, run from this folder, that calls `$BLENDER -b --factory-startup --python-exit-code 1 --python src/render.py -- ... --device OPTIX --out renders/...`. Batch everything you want to see into one job.
- Nothing may depend on this Mac: relative paths only, no Metal-only code, no time limit under an hour by default.
- You cannot test by running, so read your own code twice, run `python3 -m py_compile` on every file, and keep each change small enough that a failure is easy to place.
- Ignore the older lines about METAL, seconds per frame on this Mac, and running blender yourself.
