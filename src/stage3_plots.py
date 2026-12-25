"""Stage 3 plots. Run after stage3_train.py (full run) and stage3_eval.py:

    python src/stage3_plots.py

Writes results/stage3_loss.png (train vs val loss) and results/stage3_before_after.png.
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss(log_path="results/stage3_log.json", out="results/stage3_loss.png"):
    log = json.load(open(log_path))
    train = [(e["step"], e["loss"]) for e in log if "loss" in e]
    val = [(e["step"], e["eval_loss"]) for e in log if "eval_loss" in e]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*train), label="train loss", marker="o", ms=3)
    if val:
        ax.plot(*zip(*val), label="val loss", marker="s", ms=4)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy on answer tokens")
    ax.set_title("QLoRA training: train vs validation loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def plot_before_after(path="results/stage3_compare.json", out="results/stage3_before_after.png"):
    rows = json.load(open(path))
    metrics = [("format_ok", "format_ok (higher is better)"),
               ("field_acc", "field_acc (higher is better)"),
               ("loss", "loss (lower is better)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (m, title) in zip(axes, metrics):
        sub = [r for r in rows if r["metric"] == m]
        x = range(len(sub))
        w = 0.38
        ax.bar([i - w / 2 for i in x], [r["before"] for r in sub], w, label="before (FP16 base)")
        ax.bar([i + w / 2 for i in x], [r["after"] for r in sub], w, label="after (4-bit + adapter)")
        ax.set_xticks(list(x))
        ax.set_xticklabels([r["split"] for r in sub])
        ax.set_title(title, fontsize=10)
        if m != "loss":
            ax.set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    if os.path.exists("results/stage3_log.json"):
        plot_loss()
    else:
        print("no results/stage3_log.json yet (needs the full training run)")
    if os.path.exists("results/stage3_compare.json"):
        plot_before_after()
    else:
        print("no results/stage3_compare.json yet (needs stage3_eval.py with the adapter)")