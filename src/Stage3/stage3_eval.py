"""Stage 3 evaluation: BEFORE (base FP16) then AFTER (4-bit base + adapter), then a comparison.

    python src/stage3_eval.py            # runs "before" if its file is missing, then "after"
    python src/stage3_eval.py --redo     # forces both to run again

Each model is loaded, evaluated, saved to results/, then deleted and the GPU cache cleared
before the next one loads, so the two never sit in memory together.
Needs data/val.jsonl, data/test.jsonl and (for "after") results/adapter from stage3_train.py.
"""
import os, sys, json, gc, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from utils.bench_utils import encode, generate, decode
from utils.eval_utils import score_reply, answer_loss
from Stage3.stage3_data import SYSTEM, INSTRUCTION, load_jsonl

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "results/adapter"
MAX_NEW = 100
REDO = "--redo" in sys.argv
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def build_messages(user_text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]


# ---------------- loading (one function per model) ----------------
def load_base_fp16():
    return AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16).to("cuda").eval()


def load_adapter_4bit():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    # if stage3_train.py needed an extra argument to load (for example use_kernels=False),
    # put the same one here
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="cuda", use_kernels=False)    
    return PeftModel.from_pretrained(base, ADAPTER).eval()


def release_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    log(f"GPU after cleanup: {torch.cuda.memory_allocated()/1e9:.2f} GB still allocated")


# ---------------- evaluation ----------------
def run_split(model, tokenizer, rows, name):
    examples, loss_sum, n_tok, fmt, acc = [], 0.0, 0, 0, 0.0
    for i, ex in enumerate(rows):
        user = INSTRUCTION.format(text=ex["input"])
        inputs = encode(tokenizer, user, SYSTEM)
        _, out = generate(model, inputs, MAX_NEW, force=False)
        reply = decode(tokenizer, out, inputs)

        ok, f = score_reply(reply, ex["reference"])
        answer = json.dumps(ex["reference"], ensure_ascii=False)
        ls, n = answer_loss(model, tokenizer, build_messages(user), answer)

        fmt += ok; acc += f; loss_sum += ls; n_tok += n
        examples.append({"id": ex["id"], "reply": reply, "format_ok": bool(ok), "field_acc": f})
        if (i + 1) % 25 == 0:
            log(f"    {name}: {i+1}/{len(rows)}")
    summary = {"n": len(rows), "format_ok": fmt / len(rows),
               "field_acc": acc / len(rows), "loss": loss_sum / n_tok}
    return {"summary": summary, "examples": examples}


def evaluate(model, tokenizer, tag):
    results = {}
    for split in ["val", "test"]:
        log(f"  evaluating {tag} on {split}")
        results[split] = run_split(model, tokenizer, load_jsonl(f"data/{split}.jsonl"), split)
        log(f"  {tag} {split}: {results[split]['summary']}")
    path = f"results/stage3_{tag}.json"
    json.dump(results, open(path, "w"), indent=2, ensure_ascii=False)
    log(f"  saved {path}")
    return results


def compare():
    before = json.load(open("results/stage3_before.json"))
    after = json.load(open("results/stage3_after.json"))
    rows = []
    print(f"\n{'split':<6}{'metric':<11}{'before':>10}{'after':>10}{'change':>10}")
    for split in ["val", "test"]:
        for m in ["format_ok", "field_acc", "loss"]:
            b, a = before[split]["summary"][m], after[split]["summary"][m]
            print(f"{split:<6}{m:<11}{b:>10.3f}{a:>10.3f}{a-b:>+10.3f}")
            rows.append({"split": split, "metric": m, "before": b, "after": a})
    json.dump(rows, open("results/stage3_compare.json", "w"), indent=2)
    print("\nsaved results/stage3_compare.json")
    print("note: before = FP16 base, after = 4-bit base + adapter (Stage 4 re-evaluates after merge)")


def main():
    os.makedirs("results", exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    # ---- BEFORE: base model in FP16 ----
    if REDO or not os.path.exists("results/stage3_before.json"):
        log("BEFORE: loading base model FP16")
        model = load_base_fp16()
        evaluate(model, tokenizer, "before")
        model = None                      # drop the only reference, then free the GPU
        release_gpu()
    else:
        log("BEFORE: results/stage3_before.json exists, skipping (use --redo to rerun)")

    # ---- AFTER: 4-bit base + LoRA adapter ----
    if not os.path.isdir(ADAPTER):
        log(f"AFTER: {ADAPTER} not found, run stage3_train.py first")
        return
    if REDO or not os.path.exists("results/stage3_after.json"):
        log("AFTER: loading 4-bit base + adapter")
        model = load_adapter_4bit()
        evaluate(model, tokenizer, "after")
        model = None
        release_gpu()
    else:
        log("AFTER: results/stage3_after.json exists, skipping (use --redo to rerun)")

    compare()


if __name__ == "__main__":
    main()