

# **Title:** Tiny LLM, Real Numbers: Fine-Tune, Quantize, Serve and Benchmark Qwen2.5-1.5B on a 6 GB Laptop GPU

## **Repo name:** `tiny-llm-pipeline`

### **One-line tagline:** An end-to-end LLM pipeline on a laptop GPU where every memory and speed number is predicted first, then measured.

## **Description (README intro or LinkedIn project blurb):**
This project takes a small open model, Qwen2.5-1.5B-Instruct, through the full path from training to production on an RTX 3060 laptop with 6 GB of VRAM. I fine-tune it with QLoRA on [task], merge the adapter, convert it to GGUF with llama.cpp and quantize it to Q4_K_M. I then serve it behind an API [llama-server / FastAPI]. Before each stage, I predict memory and decode speed from first principles (weights, KV cache, memory bandwidth) with a small calculator, then measure the real values and compare. The benchmark covers FP16, the fine-tuned model and the quantized one, with memory, tokens per second, p50/p95 latency and a quality score, and ends with a tradeoff plot and a decision rule for which version to ship [and why].

## **What it shows (3 to 4 bullets for the top of the README):**
- Memory math you can check: a calculator for weights and KV cache, validated against measurements, with the gap explained.
- A proper fine-tuning evaluation: held-out loss before and after, and a check that quality survives quantization.
- A reproducible benchmark with p50/p95 latency, warm-up and a results table.
- A served, containerized API and a tests/CI setup [once you've added them].

### **Tags (for the repo and LinkedIn):** LLM inference, quantization, QLoRA, GGUF, llama.cpp, Hugging Face, PyTorch, Docker, FastAPI, benchmarking.

Two honest notes. The "predicted first, then measured" angle is what makes this stand out from the many "I quantized a model" repos, so keep it in the title area. And the part about tests, CI and the container depends on the course work reaching the repo, so leave those lines out until they exist.