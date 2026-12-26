# Stage 5 (optional): AWQ 4-bit served with vLLM

## Why this experiment
**Question:** What happens to speed when many requests arrive at once?

**Why it matters:** One weight read can serve a whole batch of requests, so total throughput and per-user speed should behave differently. llama.cpp on one user does not show this; vLLM is built for it.

**What I expected:** Total tokens per second rises with more simultaneous requests while each user gets slower. The open point was where that stops being cheap.

**What depends on the answer:** Nothing for the edge version of this project. It is here to understand serving. vLLM does not run natively on Windows, so it ran on a Colab T4.

## How
- Server: `vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ --dtype half --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000`
  (`--dtype half` because a T4 has no bf16). This is the stock AWQ model, not the fine-tune.
- Client: `stage5_concurrency.py` fires N simultaneous requests, each asking for exactly 200 tokens, 1 warm-up,
  median of 3 runs per level, levels 1, 2, 4, 8, 16, 32. Writes `stage5_concurrency.json` and `.png`.

## Results (Colab T4)
| concurrent | total tok/s | per-user tok/s | latency | efficiency |
|---|---|---|---|---|
| 1 | 135.8 | 136.0 | 1.47 s | 100% |
| 2 | 277.0 | 139.0 | 1.44 s | 102% |
| 4 | 520.9 | 130.6 | 1.53 s | 96% |
| 8 | 925.4 | 116.4 | 1.72 s | 85% |
| 16 | 1462.6 | 92.1 | 2.17 s | 67% |
| 32 | 1929.5 | 61.2 | 3.27 s | 44% |

Run-to-run noise was under 1% (a repeat run gave 135.1 and 1928.6 tok/s at 1 and 32).

## What it means
- Up to about 4 users the extra requests are almost free: each step reads the weights once for the whole batch.
- Past 8 it bends: a step takes about 16 ms at 32 requests instead of about 7 ms. Hypotheses, not measured:
  AWQ dequantization and compute, scheduler and sampling overhead.
- The trade-off: 32 users get 14x the total throughput, but each user gets 45% of the single-user speed and 2.2x the latency.

## Caveats
Different GPU, runtime and quantization format from Stages 2 to 4, so 136 tok/s here must not be compared with 77 tok/s
there. Short test (1.5 to 3 s per level), one identical prompt. The planned check of vLLM's reported KV-cache size
against the calculator was skipped on purpose (the log lines were not saved).
