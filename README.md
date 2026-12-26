# Tiny LLM, Real Numbers: Fine-Tune, Quantize, Serve and Benchmark Qwen2.5-1.5B on a 6 GB Laptop GPU

**An end-to-end LLM pipeline on a laptop GPU where every memory and speed number is predicted first, then measured.**

[![CI](https://github.com/Strawberry404/tiny-llm-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Strawberry404/tiny-llm-pipeline/actions)

Qwen2.5-1.5B-Instruct goes from training to a service on an RTX 3060 laptop (6 GB VRAM): QLoRA fine-tune for a
JSON-extraction task, merge, GGUF conversion, Q4_K_M quantization, llama.cpp serving, a FastAPI wrapper with
validation and retry, Docker, tests and CI. Before each stage the memory and decode speed are predicted from first
principles (weights, KV cache, memory bandwidth); then the real values are measured and the gap is explained.

## Why this project
Robots and edge devices run models with little memory and no data centre behind them. This project asks what it
takes to make a small LLM useful there: what fits, how fast it runs, what compression costs in quality, and whether
my predictions match the measurements. Each stage write-up starts with the question it tests.

## Results

Task: extract `{"name", "role", "city"}` from a short paragraph and answer with JSON only (150 test examples).

| Configuration | Decode tok/s | Memory / file | format_ok | field_acc |
|---|---|---|---|---|
| FP16 base, HF Transformers | 19.2 | 3.29 GB | 0.007 | 0.842 |
| 4-bit NF4 + LoRA adapter, HF | 8.3 | 1.29 GB | **1.000** | **1.000** |
| Merged + Q4_K_M GGUF, llama.cpp (Vulkan) | **77.3** | 0.99 GB | 0.820 | 0.940 |

- The fine-tune fixes the format: the base model wraps all 150 val replies in a code fence (`format_ok` about 0).
- The best-quality configuration is the slowest, and the fastest one has a quality gap: the Q4_K_M model sometimes
  drops the `city` key (51 of 300 replies). The cause is not isolated yet (merge, conversion or quantization).
- Behind the API (`/extract`, one retry when a key is missing) the Q4_K_M model gives a valid answer with all three fields correct on 100% of val and test; 15 to 19% of requests needed the retry.
- Full table: `results/benchmark.csv`. Plot: `results/stage6_tradeoff.png`.
- Stage 5 (vLLM AWQ on a Colab T4) reached 1930 tok/s total at 32 simultaneous requests; it is a different GPU, so it
  is not in the table above.

**What I'd ship today:** _TODO (write 1 to 2 sentences: which configuration, and why)._

**What I still can't say:** _TODO (write 1 to 2 sentences: e.g. whether the `city` drop comes from quantization or the merge, and how the model does on phrasings it has not seen)._

## The stages (each write-up: question, method, results)

| Stage | What | Write-up |
|---|---|---|
| 0 | Setup and project layout | `src/Stage0/Stage0.md` |
| 1 | Memory calculator and hardware facts | `src/Stage1/Stage1.Md` |
| 2 | FP16 baseline: memory, prefill, decode p50/p95 | `src/Stage2/Stage2.md` |
| 3 | QLoRA fine-tune and evaluation | `src/Stage3/Stage3.md` |
| 4 | Merge, GGUF, Q4_K_M, llama.cpp, the open `city` issue | `src/Stage4/Stage4.md` |
| 5 | vLLM + AWQ and concurrency (optional) | `src/Stage5/Stage5.md` |
| 6 | Benchmark table and trade-off plot | `src/Stage6/Stage6.md` |
| 7 | API, Docker, tests, CI/CD | `src/Stage7/Stage7.md` |

## Quickstart

```powershell
# install CUDA torch first (see requirements.txt), then:
pip install -r requirements.txt
python scripts/make_dataset.py        # rebuilds data/ (seed 42)
python -m pytest                      # no GPU needed
```

Serve and call the model (needs `results/model-q4_k_m.gguf`, not in the repo):

```powershell
llama.exe serve -m results\model-q4_k_m.gguf --port 8081
cd src; uvicorn Stage7.app:app --port 8000
curl.exe -X POST localhost:8000/extract -H "Content-Type: application/json" -d "{\"text\": \"Amina Alaoui works as a nurse. Amina Alaoui lives in Rabat.\"}"
```

With Docker: `docker build -t tiny-llm-api .`, then see `src/Stage7/Stage7.md`.

## Repo layout

```
src/Stage0 ... Stage7/   one folder per stage: code + a StageN.md write-up
src/utils/               bench_utils.py (timing), eval_utils.py (metrics)
scripts/                 make_dataset.py, prompts.json
tests/                   pytest (runs without a GPU)
results/                 benchmark.csv, plots, small result files (model files are git-ignored)
.github/workflows/       ci.yml (lint, tests, docker build), release.yml (image + release on a v* tag)
```

Tags: LLM inference, quantization, QLoRA, GGUF, llama.cpp, Hugging Face, PyTorch, Docker, FastAPI, benchmarking.
