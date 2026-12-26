"""Stage 7: score the whole service (model + parsing + retry) on the val and test sets.

Start the llama.cpp server and the API first, then from the repo root:
    python src/Stage7/stage7_eval_api.py --url http://localhost:8000 --tag api

Reports: how many replies are valid, how many needed the retry, and field accuracy.
Compare with Stage 4 (format_ok 0.84 / 0.82 without the retry). Writes results/stage7_<tag>.json.
"""
import json
import sys
import time

import requests


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


URL, TAG = arg("--url", "http://localhost:8000"), arg("--tag", "api")


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def run(split):
    rows, t0 = load(f"data/{split}.jsonl"), time.perf_counter()
    valid = retried = correct = 0
    for ex in rows:
        r = requests.post(f"{URL}/extract", json={"text": ex["input"]}, timeout=120)
        if r.status_code not in (200, 422):
            raise SystemExit(f"{r.status_code} from {URL}: {r.text}")
        body = r.json()
        valid += body["valid"]
        retried += body["attempts"] > 1
        correct += sum(body.get(k) == v for k, v in ex["reference"].items())
    n = len(rows)
    return {"n": n, "valid": valid / n, "needed_retry": retried / n,
            "field_acc": correct / (3 * n), "seconds": round(time.perf_counter() - t0, 1)}


results = {split: run(split) for split in ("val", "test")}
json.dump(results, open(f"results/stage7_{TAG}.json", "w", encoding="utf-8"), indent=2)
for split, m in results.items():
    print(f"{split}: valid {m['valid']:.3f} | needed retry {m['needed_retry']:.3f} | "
          f"field_acc {m['field_acc']:.3f} | {m['seconds']} s")
