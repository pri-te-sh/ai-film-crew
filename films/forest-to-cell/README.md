# From a forest to a living cell: the code

Inspired by [Claude's own forest-to-atoms zoom](https://x.com/claudeai/status/2135097194029949001), which Claude Opus 5.6 built with code and Anthropic posted on 21 December 2026. The idea is theirs. The code here was written for this project, and none of the original footage is used.

The final code of all three versions of the film, for Blender 5.2.3. There are no models, textures or photos to download, because the code builds everything. The finished films are on the [release page](https://github.com/pri-te-sh/ai-film-crew/releases/tag/forest-to-cell).

The code is shown as the workers left it. It was written for these films, on a Colab G4, and it isn't a tidy library. No version has been rendered again from this folder.

You need an NVIDIA GPU with ray-tracing cores and plenty of memory. In my runs, one Version B worker used 11 to 16 GB of GPU memory and 13 to 15 GB of system memory.

## Version A, `gemini/`

Written by Gemini Neon. The two scripts in `finish/` and the light settings in `looks/final.json` are Claude's.

| Path | What it is |
|---|---|
| `src/path.py` | The camera move, 900 m to 20 µm in 1,104 frames |
| `src/stage_forest.py`, `conifer_bough.py`, `moss_island.py` | Valley, trees, forest floor, log and moss |
| `src/micro_*.py` | The moss leaf and the living cell |
| `src/render.py`, `src/micro_render.py` | The two renderers |
| `src/static_check.py`, `check_handover.py`, `measure.py` | Checks that run without Blender |
| `jobs/` | The two final render jobs |
| `finish/steady.py`, `finish/join.py` | Calm the shimmer, then join the frames into a film |

From inside `gemini/`:

```bash
export BLENDER=/path/to/blender
bash jobs/final_forest.sh --look looks/final.json --max-seconds 999999
bash jobs/final_micro.sh
```

Then, with numpy, Pillow and OpenCV installed, plus ffmpeg:

```bash
python3 finish/steady.py renders/final/forest/frame_%04d.png renders/final/forest_st 1 829
LEAFGAIN=.76,.985,.40 python3 finish/join.py film.mp4 1 1104 --fade 800 824
```

To split the work, start several copies with `SHARD=1/3`, `SHARD=2/3` and so on.

## Version B, `claude/`

Written by Claude. It is one world with one camera path, built in metres for the far half and at 1,000 units to the metre for the near half.

| Path | What it is |
|---|---|
| `src/path.py` | The camera move, 620 m to 20 µm in 960 frames |
| `src/world.py` | Builds the set and updates it for each frame |
| `src/flora.py`, `leafcell.py`, `mats.py`, `nz.py` | Plants, the leaf and its cells, materials, noise |
| `src/render.py` | The renderer |
| `src/job.sh`, `film.sh` | Render a list of frames, then make the film |
| `src/colab.sh`, `full.sh`, `lane.sh`, `runs.py`, `jobs.py` | How the full render was spread over the [shared queue](../../render/queue/) on Colab |

From inside `claude/`, one still, then the whole film:

```bash
export BLENDER=/path/to/blender
bash src/job.sh stills 1920 160 430
bash src/job.sh full 1920 160 0-536 && bash src/job.sh full 1920 160 537-959
bash src/film.sh pack full film
```

The two halves have to run separately because the scale changes between them. Most of the film used 160 samples, the first frames 256, and the inside of the cell 100.

## Version C, `deepseek/`

Written by DeepSeek V4.1 Flash. `jobs/smooth_curve.py` is Claude's, and Claude also made small fixes in some job scripts.

| Path | What it is |
|---|---|
| `BRIEF.md` | The brief DeepSeek worked from, with the lessons of the first two films in it |
| `src/path.py` | The camera move, 900 m to 20 µm in 1,104 frames |
| `src/forest_*.py`, `canopy_mist.py`, `render.py`, `valley_render.py` | Valley, trees, the light in the dive, the mist |
| `src/floor_*.py`, `moss_*.py` | Forest floor, log and moss |
| `src/micro_*.py` | The moss leaf and the living cell |
| `src/join_valley.py`, `src/join.py` | The two joins |
| `jobs/` | Every round's script, plus the three final render jobs |
| `coordinator/` | How DeepSeek was run: `run.sh` starts or continues a conversation in the DeepSeek Harness, and `dsh-patch.yml` points it at DeepSeek V4.1 Flash on Ollama's cloud, with web access off |
| `coordinator/messages/` | All 47 messages Claude sent, named by turn as in the log's `stats.csv` |
| `log/` | [The running log](deepseek/log/README.md), numbers for every turn, and pictures |
| `work/` | The tuned light and brightness settings that the final render reads |

From inside `deepseek/`, the three final jobs:

```bash
export BLENDER=/path/to/blender
bash jobs/valley_final.sh   # frames 1 to 282
bash jobs/floor_final.sh    # frames 262 to 856
bash jobs/micro_final.sh    # frames 816 to 1104
```

Then join the frames, with numpy and Pillow installed, and make the film with ffmpeg:

```bash
python3 src/join_valley.py --start 1 --end 815 --valley frames/valley --floor frames/floor --out frames/film
python3 src/join.py --moss frames/floor --rgba frames/micro --opaque frames/micro --out frames/film --start 816 --end 860
for n in $(seq -f %04g 861 1104); do cp frames/micro/$n.png frames/film/; done
ffmpeg -framerate 24 -start_number 1 -i frames/film/%04d.png -vf scale=out_color_matrix=bt709:out_range=tv,format=yuv420p -c:v libx264 -crf 15 film.mp4
```

Don't run `forest_17.sh`, `forest_18.sh` or `forest_19.sh` first. They are calibration rounds and overwrite `work/dive_light_e16.json`.

Expect a match to the eye, not pixel for pixel. Frames 144 to 204 began rendering while the last calibration was still running, so their mist may differ in brightness by up to about 2%.

`work/dive_light_e16.json` includes Claude's smoothing of frames 205 to 282. To redo it, copy `work/dive_light_e16_f19.json` over it and run `python3 jobs/smooth_curve.py`. The version used is the one it writes as `work/smooth_100000.json`.
