"""Stage 6: tradeoff plot from results/benchmark.csv (speed, quality, size).

    python src/stage6_plot.py

Rows with missing numbers are skipped in the panel that needs them (and listed at the end),
so the plot grows automatically as you fill the CSV.
Writes results/stage6_tradeoff.png.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "results/benchmark.csv"
OUT = "results/stage6_tradeoff.png"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
for r in rows:
    r["tps"] = num(r["meas_tps"])
    r["fmt"] = num(r["format_ok_test"])
    r["acc"] = num(r["field_acc_test"])
    r["gb"] = num(r["file_gb"]) or num(r["meas_mem_gb"])
    r["label"] = f"{r['stage']}: {r['config'].split('(')[0].strip()}"
    r["foreign"] = "not comparable" in r["hardware"]  # other hardware (Colab)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

# Panel 1: decode speed per config
speed = [r for r in rows if r["tps"] is not None]
ax1.barh([r["label"] for r in speed], [r["tps"] for r in speed],
         color=["#bbbbbb" if r["foreign"] else "#1f77b4" for r in speed])
for i, r in enumerate(speed):
    ax1.text(r["tps"] + 2, i, f"{r['tps']:.0f}", va="center", fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel("decode tokens per second (1 request)")
ax1.set_title("Speed (grey = other hardware, not comparable)")
ax1.grid(axis="x", alpha=0.3)

# Panel 2: quality vs speed, marker size = memory/file size
both = [r for r in rows if r["tps"] is not None and r["fmt"] is not None]
for r in both:
    ax2.scatter(r["tps"], r["fmt"], s=80 + 120 * (r["gb"] or 1), alpha=0.7)
    ax2.annotate(r["label"], (r["tps"], r["fmt"]), textcoords="offset points",
                 xytext=(8, 6), fontsize=8)
if both:
    ax2.set_xlim(0, max(r["tps"] for r in both) * 1.7)
ax2.set_xlabel("decode tokens per second")
ax2.set_ylabel("format_ok on the test set")
ax2.set_ylim(-0.05, 1.1)
ax2.set_title("Quality vs speed (marker size = size in GB)")
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"saved {OUT}")
print("missing a speed value:", [r["label"] for r in rows if r["tps"] is None])
print("missing a quality value:", [r["label"] for r in rows if r["fmt"] is None])