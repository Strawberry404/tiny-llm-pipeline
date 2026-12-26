

## Why this experiment
**Question:** Can I tell what a model will cost before downloading or running it?

**Why it matters:** A robot or an edge board has fixed memory. I want to choose a model and a format by calculation, not by trial and error.

**What I expected:** Weights plus KV cache give the memory needed, and memory bandwidth divided by weight size gives a ceiling on decode speed. It is a lower bound for memory and an upper bound for speed.

**What depends on the answer:** What fits in 6 GB, and the predictions that Stages 2 and 4 are checked against.

Two checks follow from this:
1. **Does it fit?** weights + KV cache + runtime overhead against the VRAM you have.
2. **How fast can it decode?** Each generated token reads all the weights from memory once, so decode is
   memory-bound. The ceiling is `memory bandwidth / bytes of weights read per token`.

## How
- `memory_calc.py`: `weight_memory_gb(params, bytes_per_param)`, `kv_bytes_per_token`, `kv_cache_gb`,
  `effective_bits_per_param`, `decode_speed_limit_tps(bandwidth, model_gb)`, and `fetch_metadata(model)`, which reads
  layers, query heads, KV heads, head_dim and parameter count from Ollama's `/api/show`, so it works for any Ollama model.
- `hardware.py`: the facts about the machine (see above). The bandwidth number is measured with a big GPU copy,
  because the spec-sheet number is higher than what you can actually get.
- Checks: `tests/test_memory_calc.py` holds the hand calculations (the asserts were worked out on paper first);
  `tests/test1.py` tests `hardware.py` with fake `nvidia-smi` and Ollama output.

The KV cache formula: `2 (K and V) x layers x kv_heads x head_dim x bytes per value`, per token.
Quantizing the weights does not shrink it.

## Results
Qwen2.5-1.5B-Instruct (28 layers, 12 query heads, 2 KV heads, head_dim 128):

| Quantity | Value |
|---|---|
| KV cache per token (FP16) | 28,672 bytes |
| KV cache at context 2048 / 4096 / 16384 | 0.059 / 0.117 / 0.470 GB |
| 8 sequences of 4096 tokens | about 0.94 GB |
| Weights in FP16 | parameters x 2 bytes = about 3.09 GB |
| Measured GPU memory bandwidth | 286 to 310 GB/s (spec range for this laptop GPU class: 282 to 336 GB/s) |

Measured with Ollama, Q4_K_M models:
- `deepseek-r1:1.5b`: 1.8 B parameters, 1.1 GB file (about 4.89 effective bits per parameter, not 4), 2.0 GB loaded on
  the GPU. About 0.8 GB is beyond weights + KV cache: runtime overhead and work buffers.
- `llama3.1:8b`: 4.92 GB file, 21% CPU / 79% GPU, 6.24 GB loaded. It does not fit in 6 GB, so part of it runs on the
  CPU and decode is slow. This is the "does it fit" check failing in practice.
- `qwen2.5:1.5b`: predictions made (KV 0.059 / 0.117 / 0.470 GB at the three context sizes); the measured `eval rate`
  and `ollama ps` values were not recorded yet.

## What it means
- The first bandwidth numbers (13 to 23 GB/s) were the CPU's system RAM, not the GPU's: torch was a CPU-only build,
  so the test ran on the CPU. After installing the CUDA build, the same test gave 286 to 310 GB/s, inside the
  282 to 336 GB/s spec range. When a measured number is far from the spec sheet, first check which device and
  which build actually produced it.
- At about 300 GB/s, a 3.09 GB FP16 model has a decode ceiling of about 93 to 100 tok/s, and a 0.99 GB Q4 model
  about 3x that. Stage 2 and Stage 4 check how close the real runtimes get.

## Caveats
Calculator numbers ignore the CUDA context (about 0.2 GB), activations and the runtime's buffers. Treat them as a lower
bound for memory and an upper bound for speed.
