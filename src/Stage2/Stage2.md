# Stage 2: FP16 baseline with Transformers

## Why this experiment
**Question:** How close does the unoptimized model get to what the calculator predicts?

**Why it matters:** Without a reference, "smaller" or "faster" later means nothing. This run also saves the FP16 answers, so a mistake the model already makes is not blamed on quantization.

**What I expected:** About 3.09 GB of weights, and a decode speed below the ceiling of about 93 tok/s.

**What depends on the answer:** Every later speed, memory and quality comparison. A large gap to the ceiling also shows that the bytes read are not the only cost.

## How
- `stage2_fp16_baseline.py` loads `Qwen/Qwen2.5-1.5B-Instruct` in FP16 on the GPU and runs the 5 fixed prompts
  in `scripts/prompts.json` (greedy decoding, `max_new_tokens` 250). Same prompts at every stage.
- Timing helpers are in `src/utils/bench_utils.py`: `torch.cuda.synchronize()` before starting and stopping the
  clock (CUDA is asynchronous), prefill = generate 1 token, decode ms/token = (time for N tokens - time for 1) / (N - 1).
- 3 warm-up runs, then 30 timed runs; report p50 and p95 (`numpy.percentile`).
- `results/fp16_outputs.json` keeps the 5 greedy outputs as the quality reference.

Run from the repo root (needs CUDA torch, see `requirements.txt`): `python src/Stage2/stage2_fp16_baseline.py`

## Results
| Quantity | Predicted | Measured |
|---|---|---|
| Weights | 3.09 GB | 3.088 GB allocated (1.5437 B params x 2 bytes) |
| Whole-GPU memory after load | - | 3.29 GB (CUDA context about 0.20 GB), peak allocated 3.117 GB |
| Decode speed | 93 tok/s (bandwidth / weight bytes) | **19.2 tok/s** (p50 52.03 ms/token, p95 62.57 ms/token) |
| Prefill, 263-token prompt | - | p50 82.8 ms, p95 133.9 ms (includes one decode step) |

The GPU copy test measured 286 to 310 GB/s of memory bandwidth, inside the 282 to 336 GB/s spec range.

## What it means
- Decode reaches only about 21% of the bandwidth ceiling. The ceiling assumes the GPU does nothing but read the
  weights; Hugging Face `generate` adds Python and kernel-launch overhead on every token. (Hypothesis, not isolated.)
- `weights_arithmetic` is already wrong in FP16 ("16-bit = 65536 bits"), so that failure can never be blamed on
  quantization later.
- The p95/p50 spread is about 20%, and runs 12 to 15 were slower (probably thermal throttling or background load).

## Caveats
Laptop GPU, Windows, one run of 30 measurements. Treat differences under about 10% as noise.
