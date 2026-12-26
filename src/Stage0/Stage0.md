## Why this experiment
**Question:** Which machine, and which software build, produce my numbers?

**Why it matters:** Memory and tokens per second mean nothing without the hardware behind them. A wrong setup still runs and still prints numbers, just the wrong ones.

**What I expected:** A 6 GB laptop GPU that PyTorch can actually use. Two setup mistakes showed this cannot be assumed:

- **CPU-only torch.** A plain `pip install torch` on Windows installs a CPU build. Training then fails with
  "Torch not compiled with CUDA enabled", and the first bandwidth numbers (13 to 23 GB/s) were the CPU's, not the
  GPU's. Check: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` must print `True`
  (no `+cpu` in the version). It happened twice; installing a requirements file can silently replace the CUDA build.
- **Disk space.** Models are large (FP16 model about 3 GB, merged copy 3 GB, F16 GGUF 3 GB). Plan for 10 GB or more
  and delete intermediates once they are no longer needed.

**What depends on the answer:** Whether any later measurement can be trusted or compared.

## Current layout
The layout above was the first plan. The repo now looks like this:
```
tiny-llm-pipeline/
  README.md                results table, stage index, quickstart
  requirements.txt         training / benchmarking environment (install CUDA torch first)
  requirements-api.txt     the small API container (no torch)
  src/Stage0 ... Stage7/   one folder per stage: code + a StageN.md write-up
  src/utils/               bench_utils.py (timing), eval_utils.py (metrics)
  scripts/                 make_dataset.py, prompts.json
  tests/                   pytest, runs without a GPU
  results/                 benchmark.csv, plots, small result files (model files are git-ignored)
  Dockerfile, docker-compose.yml, Makefile, .github/workflows/
```

## Result
Machine used for every measurement unless stated otherwise: RTX 3060 laptop GPU, 6 GB VRAM, Windows.
(Stage 5 ran on a Colab T4 and is marked "not comparable" wherever it appears.)
