# Stage 5 (optional): AWQ 4-bit served with vLLM

## Why
llama.cpp is built for one user on one device. vLLM is built for many users at once: continuous batching and
PagedAttention keep the GPU busy with several requests per step. This stage measures how total throughput grows
with the number of simultaneous requests. vLLM does not run natively on Windows, so this ran on a Colab T4.
For the edge / embodied goal of this project, llama.cpp and ONNX matter more; this stage is for understanding serving.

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
