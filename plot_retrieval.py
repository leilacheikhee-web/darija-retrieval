"""plot_retrieval.py: draws results/retrieval.png from results/retrieval.csv."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["arabizi -> arabic", "arabizi -> english", "arabic -> english"]
LABELS = ["Arabizi question,\nArabic-script answer", "Arabizi question,\nEnglish answer", "Arabic-script question,\nEnglish answer"]
DENSE = ["paraphrase-multilingual-MiniLM-L12-v2", "LaBSE", "multilingual-e5-small", "multilingual-e5-base",
         "multilingual-e5-large", "bge-m3"]


def main() -> None:
    with open(os.path.join(HERE, "results", "retrieval.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    r1 = {(r["task"], r["method"]): float(r["recall_at_1"]) for r in rows}
    series = [
        ("Keyword search (BM25, character n-grams)", "#9a9a9a", [r1[(t, "BM25 character n-grams")] for t in TASKS]),
        ("Best off-the-shelf embedding model", "#257de0", [max(r1[(t, m)] for m in DENSE) for t in TASKS]),
        ("multilingual-e5-small fine-tuned on DODa", "#f47230", [r1[(t, "multilingual-e5-small fine-tuned on DODa train")] for t in TASKS]),
        ("Learned transliteration + BM25", "#2c8c88", [r1[("arabizi -> arabic", "transliterate + BM25 character n-grams")], None, None]),
    ]
    best_name = {t: max(DENSE, key=lambda m: r1[(t, m)]) for t in TASKS}
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=150)
    w = 0.2
    for k, (name, color, vals) in enumerate(series):
        for i, v in enumerate(vals):
            if v is None:
                continue
            x = i + (k - 1.5) * (w + 0.02)
            ax.bar(x, v, width=w, color=color, zorder=3, label=name if i == 0 or (k < 3 and i == 0) else None)
            ax.text(x, v + 0.015, f"{v:.0%}" if v >= 0.01 else f"{v:.1%}", ha="center", fontsize=8, color=ink)
    for i, t in enumerate(TASKS):
        ax.text(i - 0.5 * (w + 0.02), -0.13, f"best: {best_name[t]}", ha="center", fontsize=7, color=ink2, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels(LABELS, color=ink, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Right answer ranked first (recall@1)", color=ink2, fontsize=10)
    ax.tick_params(axis="y", colors=ink2, labelsize=9)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Finding the right sentence among 4,881 held-out DODa rows", color=ink, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=ink, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "retrieval.png"), facecolor="white")


if __name__ == "__main__":
    main()
