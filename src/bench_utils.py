import time, json, torch
import numpy as np

def load_prompts(path="scripts/prompts.json"):
    cfg = json.load(open(path))
    return {p["id"]: p["text"] for p in cfg["prompts"]}, cfg["settings"]

def encode(tokenizer, text, system):
    m = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(
        m, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")

def generate(model, inputs, n_tokens, force=True):
    """The only timed step. Returns (seconds, output_ids).
    force=True: always generate exactly n_tokens (for speed tests).
    force=False: the model may stop at its end-of-text token (for real outputs)."""
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=n_tokens,
                         min_new_tokens=n_tokens if force else 0,
                         do_sample=False, temperature=None, top_p=None,
                         top_k=None, repetition_penalty=1.0)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out

def decode(tokenizer, out, inputs):
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def decode_ms_per_token(model, inputs, n):
    t1, _ = generate(model, inputs, 1)
    tn, _ = generate(model, inputs, n)
    return 1000 * (tn - t1) / (n - 1)

def percentiles(values):
    a = np.array(values)
    return np.percentile(a, 50), np.percentile(a, 95)