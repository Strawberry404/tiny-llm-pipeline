"""scripts/make_dataset.py: sizes, keys, no leakage between splits, same output every run."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_dataset.py"


def build(tmp_path):
    subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path, check=True, capture_output=True)
    return {s: [json.loads(line) for line in open(tmp_path / "data" / f"{s}.jsonl", encoding="utf-8")]
            for s in ("train", "val", "test")}


def test_sizes_and_keys(tmp_path):
    data = build(tmp_path)
    assert {s: len(r) for s, r in data.items()} == {"train": 1000, "val": 150, "test": 150}
    for rows in data.values():
        for r in rows:
            assert set(r["reference"]) == {"name", "role", "city"}
            assert r["reference"]["name"] in r["input"]


def test_no_leakage_between_splits(tmp_path):
    data = build(tmp_path)
    texts = {s: {r["input"] for r in rows} for s, rows in data.items()}
    people = {s: {r["reference"]["name"] for r in rows} for s, rows in data.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not texts[a] & texts[b]
        assert not people[a] & people[b]


def test_reproducible(tmp_path):
    first = build(tmp_path / "a") if (tmp_path / "a").mkdir() is None else None
    second = build(tmp_path / "b") if (tmp_path / "b").mkdir() is None else None
    assert first == second
