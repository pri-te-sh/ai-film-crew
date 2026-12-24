# Rendering on Colab

Workers never render. They write code and a job script, and the job runs on a Google Colab GPU with Blender 5.2.3.

| File | What it does |
|---|---|
| [`setup.sh`](setup.sh) | Installs Blender and its libraries on a fresh runtime and checks the download against a SHA-256. Takes under a minute |
| [`run_job.sh`](run_job.sh) | Unpacks the project from `fz.zip`, runs `jobs/<name>.sh`, prints errors and saved files, zips whatever was rendered |
| [`queue/`](queue/) | Lets two films share one GPU: six render slots, half for each film, and spare slots go to whoever is waiting |
| [`cycles_benchmark.py`](cycles_benchmark.py) | The small test scene behind the table below |

In a Colab notebook with a GPU runtime, after uploading the files to `/content`:

```
!bash setup.sh
!bash run_job.sh light1
```

A job script is a few lines that call `$BLENDER` with relative paths, so the same file works on any Linux machine with an NVIDIA GPU.

## Two films on one GPU

Put the files from [`queue/`](queue/) in `/content/queue` and `setup.sh` in `/content`, then:

```
!bash /content/queue/shared_setup.sh
!python3 /content/queue/q.py submit claude test -w 3 -- bash src/my_job.sh
!python3 /content/queue/q.py status
```

Each film has its own folder, `/content/gemini` or `/content/claude`. The names are fixed near the top of `q.py`. Commands get `$BLENDER`, which waits for a free slot before every frame, and `$SHARD` (such as `2/3`), so several copies can split the frames between them. The slots only limit how many frames render at once, so watch the memory too: these scenes needed 11 to 16 GB of GPU memory per worker.

## Which GPU

Seconds per frame for one 1280x720 test frame of 60 glossy and glass spheres, no denoising, second render of each run. Measured on 23 December 2026.

| GPU | 256 samples | 2048 samples | Colab credits per hour |
|---|---|---|---|
| Colab G4 (RTX PRO 6000 Blackwell, 96 GB) | 1.31 | 7.97 | 12.35 |
| Colab L4 (23 GB) | 3.69 | 25.87 | 2.73 |
| Colab T4 (15 GB) | 8.28 | 65.57 | 2.17 |
| Apple M6, Metal | 4.80 | 42.17 | n/a |

- The first render of a session is slower, because the GPU kernels have to load.
- Colab can hand you a different GPU from the one you picked. We were once given an A100, and Blender did not finish a frame on it in three minutes. We don't know why. Check the GPU name before starting a job.
- Download the zip before deleting the runtime, and compare the checksum that `run_job.sh` prints.
- Delete the runtime when you are done. An idle one still uses credits.
