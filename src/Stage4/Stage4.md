# Stage 4: merge, convert to GGUF, quantize to Q4_K_M, serve

## Why this experiment
**Question:** What does shrinking the fine-tuned model for a small device cost in quality, and what does it buy in speed?

**Why it matters:** llama.cpp with GGUF files is how a model runs on laptops and edge devices. A speed gain is only useful if the task still works, so the same test and metrics are run again.

**What I expected:** About 4x fewer bytes read per token than FP16, so much faster decoding, and ideally the same scores as Stage 3.

**What depends on the answer:** Which file gets served. The speed gain came; the quality did not fully hold (see the `city` issue below).

## How
1. Merge (`stage4_merge.py`): the LoRA adapter is merged into the FP16 base on the CPU (`results/merged-model-fp16`, 1.5437 B params, 3.10 GB).
2. Convert: `convert_hf_to_gguf.py` from the llama.cpp source repo -> `results/model-f16.gguf` (338 tensors, 3.09 GB).
   (The Windows `llama.exe` app has no converter; it only runs and quantizes GGUF.)
3. Quantize: `llama.exe quantize results\model-f16.gguf results\model-q4_k_m.gguf Q4_K_M` -> 0.986 GB.
   Q4_K_M = about 4 bits per weight, K = k-quant (block-wise scales), M = medium mix (the sensitive tensors keep more bits).
4. Serve: `llama.exe serve -m results\model-q4_k_m.gguf --port 8081` (router mode: the request's `model` must be the
   file name without `.gguf`, here `model-q4_k_m`).
5. Evaluate: `python src/Stage4/stage4_eval.py --tag q4` sends val and test through `/v1/chat/completions` (greedy,
   100 new tokens) and scores them with the same code as Stage 3. Writes `results/stage4_q4.json`.

## Results
| | val | test |
|---|---|---|
| format_ok | 0.840 | 0.820 |
| field_acc | 0.947 | 0.940 |
| decode tok/s (server timings during the eval) | 77.0 | 77.6 |

Size: 3.09 GB (F16) -> 0.986 GB (Q4_K_M). Speed: about 77 tok/s versus 19.2 tok/s for the Stage 2 HF FP16 baseline.
The speed comes from the server's own timings during short requests, not the formal p50/p95 benchmark, and it is a
different runtime, so it is not a pure quantization-only comparison.

## The open issue: the model drops `city`
- 24 of 150 val replies and 27 of 150 test replies fail `format_ok`.
- All 51 are valid JSON with only `name` and `role`. No wrong values, no extra text, no fences, nothing else.
- Every reply that has all three keys has all three values right. 1 - 24/450 = 0.9467 = the val field_acc.
- Reading: the model sometimes closes the object after `role`. It is a one-token decision, not missing knowledge.

Three things changed between the 1.000 model (Stage 3) and this one: the merge, the GGUF conversion, the Q4_K_M
quantization. Not yet separated. The one-variable test is to serve `model-f16.gguf` and run the same eval:
`python src/Stage4/stage4_eval.py --url http://localhost:8082 --model model-f16 --tag f16`.
F16 about 1.0 means quantization is the cause (then try Q5_K_M / Q6_K / Q8_0); F16 also dropping means the merge or
conversion is the cause. The full ordered plan is in the project notes. Stage 7 works around the problem in the API
with a retry (see `src/Stage7/Stage7.md`); that is a mitigation, not a diagnosis.
