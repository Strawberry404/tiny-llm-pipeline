"""Stage 5: how total throughput grows with the number of simultaneous requests.

Works with any OpenAI-compatible server (vLLM, llama.cpp server). Every request asks for exactly
the same number of new tokens, so the runs are comparable.

    python stage5_concurrency.py --url http://localhost:8000 --model Qwen/Qwen2.5-1.5B-Instruct-AWQ
    python stage5_concurrency.py --levels 1,2,4,8,16,32 --tokens 200 --repeats 3

Writes stage5_concurrency.json and stage5_concurrency.png in the current folder.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

PROMPT = ("Explain in detail how a KV cache works in a transformer language model, "
          "and why it makes generation faster.")


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


URL = arg("--url", "http://localhost:8000")
MODEL = arg("--model", "Qwen/Qwen2.5-1.5B-Instruct-AWQ")
TOKENS = int(arg("--tokens", "200"))
LEVELS = [int(x) for x in arg("--levels", "1,2,4,8,16,32").split(",")]
REPEATS = int(arg("--repeats", "3"))


def one_request(_):
    """Send one request, return (generated tokens, seconds)."""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": TOKENS,
        "min_tokens": TOKENS,  # vLLM extension: do not stop early, so every request has the same length
    }
    t0 = time.perf_counter()
    r = requests.post(f"{URL}/v1/chat/completions", json=body, timeout=600)
    if not r.ok:
        raise SystemExit(f"{r.status_code} from {URL}: {r.text}")
    seconds = time.perf_counter() - t0
    return r.json()["usage"]["completion_tokens"], seconds


def run_level(n):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(one_request, range(n)))
    wall = time.perf_counter() - t0
    total_tokens = sum(t for t, _ in results)
    return {
        "concurrency": n,
        "total_tok_s": total_tokens / wall,                        # what the server delivers overall
        "per_request_tok_s": sum(t / s for t, s in results) / n,   # what one user feels
        "mean_latency_s": sum(s for _, s in results) / n,
        "wall_s": wall,
    }


def main():
    print(f"server {URL}, model {MODEL}, {TOKENS} tokens per request, levels {LEVELS}, repeats {REPEATS}")
    one_request(0)  # warm-up (first request is slower: caches, CUDA graphs)
    rows = []
    for n in LEVELS:
        runs = [run_level(n) for _ in range(REPEATS)]
        best = sorted(runs, key=lambda r: r["total_tok_s"])[len(runs) // 2]  # median run
        rows.append(best)
        print(f"  {n:>3} concurrent: total {best['total_tok_s']:7.1f} tok/s | "
              f"per request {best['per_request_tok_s']:5.1f} tok/s | latency {best['mean_latency_s']:5.1f} s",
              flush=True)
    json.dump(rows, open("stage5_concurrency.json", "w", encoding="utf-8"), indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r["concurrency"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(xs, [r["total_tok_s"] for r in rows], "o-", label="total tok/s (server)")
        ax.plot(xs, [r["per_request_tok_s"] for r in rows], "s--", label="tok/s per request (one user)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(xs)
        ax.set_xlabel("simultaneous requests")
        ax.set_ylabel("tokens per second")
        ax.set_title("Throughput vs concurrency")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig("stage5_concurrency.png", dpi=150)
        print("saved stage5_concurrency.json and stage5_concurrency.png")
    except ImportError:
        print("saved stage5_concurrency.json (matplotlib not installed, no plot)")


if __name__ == "__main__":
    main()