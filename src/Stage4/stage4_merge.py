"""Stage 4, step 1: merge the LoRA adapter into the FP16 base model and save one normal model.

    python src/Stage4/stage4_merge.py

Reads  results/adapter            (from stage3_train.py)
Writes results/merged-model-fp16  (about 3 GB, delete it after the GGUF conversion)
Runs on the CPU so it needs no VRAM and does not compete with Ollama or the llama server.
"""
import os
import time
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "results/adapter"
OUT = "results/merged-model-fp16"


def folder_gb(path):
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)
    return total / 1e9


def main():
    assert os.path.isdir(ADAPTER), f"{ADAPTER} not found, run stage3_train.py first"
    t0 = time.perf_counter()

    # 1. base model in FP16 (NOT 4-bit: merging into a quantized model would be lossy)
    print("loading base model in FP16 on CPU ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cpu")

    # 2. attach the adapter, then add its changes into the base weights
    print("attaching adapter and merging ...")
    model = PeftModel.from_pretrained(base, ADAPTER)
    merged = model.merge_and_unload()

    # sanity checks: a plain model again, same size as the base, still FP16
    assert not any("lora" in name for name, _ in merged.named_parameters()), "LoRA layers remain"
    n_params = sum(p.numel() for p in merged.parameters())
    dtype = next(merged.parameters()).dtype
    print(f"parameters: {n_params/1e9:.4f} B (base had 1.5437 B), dtype: {dtype}")
    assert dtype == torch.float16

    # 3. save model + tokenizer (the tokenizer carries the chat template the GGUF needs)
    os.makedirs(OUT, exist_ok=True)
    merged.save_pretrained(OUT, safe_serialization=True)
    tokenizer.save_pretrained(OUT)
    print(f"saved {OUT}: {folder_gb(OUT):.2f} GB in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()