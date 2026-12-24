# From a forest to a living cell: the code

The final code of both versions of the film, for Blender 5.2.3. There are no models, textures or photos to download, because the code builds everything. The finished films are on the [release page](https://github.com/pri-te-sh/ai-film-crew/releases/tag/forest-to-cell).

The code is shown as the workers left it. It was written for these two films, on a Colab G4, and it isn't a tidy library. Neither version has been rendered again from this folder.

You need an NVIDIA GPU with ray-tracing cores and plenty of memory. In our runs, one Version B worker used 11 to 16 GB of GPU memory and 13 to 15 GB of system memory.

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
