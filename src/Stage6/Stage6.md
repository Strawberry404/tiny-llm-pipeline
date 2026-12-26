# Stage 6: one benchmark table and one trade-off plot

## Why
Numbers from five stages are only useful side by side. This stage puts every configuration in one CSV with the same
columns, and draws the picture that answers "which version do I ship?".

## How
- `results/benchmark.csv`: one row per configuration. Columns: stage, config, hardware, file_gb, predicted weights /
  KV / tok/s, measured memory / tok/s, p50 and p95 ms per token, format_ok and field_acc on the test split, notes.
- `stage6_bench_4bit.py`: the Stage 2 benchmark loop on the 4-bit NF4 base + unmerged adapter (HF, bitsandbytes),
  same prompts, same 250 tokens, 3 warm-ups, 30 runs. Fills row 3.
- `stage6_plot.py`: reads the CSV and writes `results/stage6_tradeoff.png` (left: decode tok/s per row, grey bars =
  not comparable hardware; right: format_ok against tok/s, marker size = memory or file size).

## Results
| Row | Config | tok/s | Memory / file | format_ok | field_acc |
|---|---|---|---|---|---|
| 2 | FP16 base, HF Transformers | 19.2 | 3.29 GB | 0.007 | 0.842 |
| 3 | 4-bit NF4 + unmerged adapter, HF | **8.3** (p50 121.1 ms, p95 136.8 ms) | 1.29 GB (peak 1.36) | **1.000** | **1.000** |
| 4 | merged + Q4_K_M GGUF, llama.cpp (Vulkan) | **77.3** | 0.986 GB file | 0.820 | 0.940 |
| 5 | AWQ, vLLM, Colab T4 (not comparable) | 135.8 | - | - | - |

(Row 2 quality is the base model without the fine-tune; the FP16 base was never fine-tuned.)

## What it means
- The 4-bit + adapter model has the best quality and is the slowest, 2.3x slower than FP16. Likely reasons (not isolated):
  bitsandbytes dequantizes the weights to bf16 on every token, so the memory saving does not become a speed saving;
  the unmerged adapter adds two small matrix multiplications to each of 7 modules in 28 layers (about 200 extra
  kernel launches per token), which hurts at batch size 1; and HF `generate` has Python overhead.
  A test that would split these: run the same benchmark inside `with model.disable_adapter():`.
- llama.cpp Q4_K_M is 9x faster than that and 4x faster than FP16, but has the `city` quality gap (Stage 4).
- The real trade-off of the project: the best-quality configuration is the slowest, and the fastest local one has a
  quality gap. That is why Stage 7 adds validation and a retry in front of the Q4 model.

## Caveats
Row 4 speed is from server timings during the eval, not the formal benchmark. Row 3 memory is peak allocated after the
benchmark; the load-time GPU delta was not captured (the timing lines were placed after the model load).
