import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig , AutoTokenizer
import os, json, time
import numpy as np
import torch
from utils.bench_utils import (load_prompts, encode, generate, decode,
                         decode_ms_per_token, percentiles)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
prompts, settings = load_prompts()
system, N = settings["system"], settings["max_new_tokens"]

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                            device_map="cuda", use_kernels=False)
model = PeftModel.from_pretrained(base, "results/adapter").eval()






free, total = torch.cuda.mem_get_info()
used_before = (total - free) / 1e9
tokenizer = AutoTokenizer.from_pretrained(MODEL)
t0 = time.perf_counter()
torch.cuda.synchronize()

print(f"load: {time.perf_counter() - t0:.2f} s")
free, total = torch.cuda.mem_get_info(); used_after = (total - free) / 1e9
print(next(model.parameters()).dtype,
      f"{torch.cuda.memory_allocated()/1e9:.3f} GB allocated,",
      f"{sum(p.numel() for p in model.parameters())/1e9:.4f} B params,",
      f"GPU delta {used_after - used_before:.2f} GB")




results = []
for pid, text in prompts.items():
    inputs = encode(tokenizer, text, system)
    dt, out = generate(model, inputs, N, force=False)
    results.append({"id": pid, "seconds": dt, "text": decode(tokenizer, out, inputs)})
os.makedirs("results", exist_ok=True)
json.dump(results, open("results/bench_4bit_adapter_outputs.json", "w"), indent=2)


# --- benchmark ---
long_in = encode(tokenizer, prompts["long_summary"], system)
dec_in = encode(tokenizer, prompts["weights_arithmetic"], system)
print("prefill prompt tokens:", long_in["input_ids"].shape[1])
for _ in range(3):
    generate(model, dec_in, 20)                      # warm-up

prefill_ms, ms_tok = [], []
t_start = time.perf_counter()
for i in range(30):
    prefill_ms.append(generate(model, long_in, 1)[0] * 1000)
    ms_tok.append(decode_ms_per_token(model, dec_in, N))
    print(f"run {i+1}/30, {time.perf_counter() - t_start:.0f} s elapsed", flush=True)

p50, p95 = percentiles(prefill_ms); print(f"prefill ms  p50 {p50:.1f}  p95 {p95:.1f}")
p50, p95 = percentiles(ms_tok)
print(f"decode ms/tok p50 {p50:.2f}  p95 {p95:.2f}  ->  {1000/p50:.1f} tok/s (slow tail {1000/p95:.1f})")
print(f"peak allocated {torch.cuda.max_memory_allocated()/1e9:.3f} GB")