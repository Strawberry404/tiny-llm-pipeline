"""Stage 4: score the quantized GGUF model with the SAME val/test examples and metric code.

1. Start the server on the Q4_K_M file (see scripts/stage4_build.ps1, last lines):
       llama-server.exe -m model-q4_k_m.gguf --port 8081 -ngl 99 -c 4096
2. In another terminal, from the repo root, with the project .venv active:
       python src/stage4_eval.py
       python src/stage4_eval.py --url http://localhost:8081 --tag q4 --model model-q4_k_m

The server applies the chat template stored inside the GGUF. Decoding is greedy (temperature 0).
Writes results/stage4_<tag>.json and prints a before / after / quantized comparison.
"""
import json
import sys
import time
import requests
from utils.eval_utils import score_reply
from Stage3.stage3_data import SYSTEM, INSTRUCTION, load_jsonl

MAX_NEW = 100


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


URL = arg("--url", "http://localhost:8081")
TAG = arg("--tag", "q4")
MODEL = arg("--model", "model-q4_k_m")  # router mode: the name is the GGUF file name without .gguf


def ask(user_text):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user_text}],
        "temperature": 0,
        "max_tokens": MAX_NEW,
    }
    r = requests.post(f"{URL}/v1/chat/completions", json=body, timeout=120)
    if not r.ok:
        raise SystemExit(f"{r.status_code} from {URL}: {r.text}")
    data = r.json()
    return data["choices"][0]["message"]["content"], data.get("timings", {})


def run_split(split):
    rows = load_jsonl(f"data/{split}.jsonl")
    examples, fmt, acc, speeds = [], 0, 0.0, []
    for i, ex in enumerate(rows):
        reply, timings = ask(INSTRUCTION.format(text=ex["input"]))
        ok, f = score_reply(reply, ex["reference"])
        fmt += ok
        acc += f
        if timings.get("predicted_per_second"):
            speeds.append(timings["predicted_per_second"])
        examples.append({"id": ex["id"], "reply": reply, "format_ok": bool(ok), "field_acc": f})
        if (i + 1) % 25 == 0:
            print(f"  {split}: {i+1}/{len(rows)}", flush=True)
    summary = {"n": len(rows), "format_ok": fmt / len(rows), "field_acc": acc / len(rows)}
    if speeds:
        summary["decode_tok_s_mean"] = sum(speeds) / len(speeds)
    return {"summary": summary, "examples": examples}


def main():
    try:
        requests.get(f"{URL}/health", timeout=5)
    except requests.RequestException:
        raise SystemExit(f"cannot reach {URL}: start llama-server first (see the docstring)")
    results = {}
    t0 = time.perf_counter()
    for split in ["val", "test"]:
        print(f"evaluating {split} ...", flush=True)
        results[split] = run_split(split)
        print(f"  {split}: {results[split]['summary']}")
    json.dump(results, open(f"results/stage4_{TAG}.json", "w"), indent=2, ensure_ascii=False)
    print(f"saved results/stage4_{TAG}.json ({time.perf_counter() - t0:.0f} s)")

    # comparison with Stage 3 (loss is not available through the server, so it is skipped)
    try:
        before = json.load(open("results/stage3_before.json"))
        after = json.load(open("results/stage3_after.json"))
    except FileNotFoundError:
        print("Stage 3 result files not found, skipping the comparison table")
        return
    print(f"\n{'split':<6}{'metric':<11}{'base FP16':>11}{'4bit+adapter':>14}{'Q4_K_M GGUF':>13}")
    for split in ["val", "test"]:
        for m in ["format_ok", "field_acc"]:
            print(f"{split:<6}{m:<11}{before[split]['summary'][m]:>11.3f}"
                  f"{after[split]['summary'][m]:>14.3f}{results[split]['summary'][m]:>13.3f}")


if __name__ == "__main__":
    main()