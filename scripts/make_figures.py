"""Draw the README figures from the files in results/, and save the example images."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cxr_llm.data import load_split
from cxr_llm.evidence import analyse
from cxr_llm.model import load_model

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LLMS = {"qwen2.5-0.5b-instruct": "Qwen2.5 0.5B", "qwen2.5-1.5b-instruct": "Qwen2.5 1.5B"}
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_roc():
    r = json.loads((ROOT / "results/classifier.json").read_text())
    m = r["metrics"]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], color=BLUE, lw=2)
    x, y = 1 - m["specificity"]["value"], m["sensitivity"]["value"]
    ax.plot(x, y, "o", ms=9, color=BLUE, mec="white", mew=2)
    ax.annotate(f"Threshold {r['threshold']:.2f}\nsensitivity {y:.1%}\nspecificity {1 - x:.1%}",
                (x, y), xytext=(14, -14), textcoords="offset points", va="top")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-0.02, 1), ylim=(0, 1.02))
    ax.set_title(f"Test ROC curve, AUC {m['auc']['value']:.3f}", loc="left", fontsize=11)
    save(fig, "roc.png")


def draw_checks():
    found = [(label, ROOT / f"results/reports_{key}.json") for key, label in LLMS.items()]
    data = [(label, json.loads(path.read_text())) for label, path in found if path.exists()]
    series = [
        ("Prompt with rules, 1 attempt", BLUE, 0),
        ("After 1 correction", ORANGE, 1),
        ("After 2 corrections", AQUA, 2),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for s, (name, color, attempt) in enumerate(series):
        x = np.arange(len(data)) + (s - 1) * 0.25
        y = [d["grounded+check"]["llm_passed_by_attempt"][attempt] * 100 for _, d in data]
        ax.bar(x, y, width=0.235, color=color, label=name)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 1.5, f"{yi:.0f}%", ha="center")
    ax.set_xticks(range(len(data)), [label for label, _ in data])
    ax.tick_params(length=0)
    ax.set(ylim=(0, 108), ylabel="Reports passing all checks (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"LLM reports that pass every check, {data[0][1]['images']} test images per model", loc="left", fontsize=11, pad=34)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=9, handlelength=1, columnspacing=1.2)
    save(fig, "report_checks.png")


def draw_heatmaps():
    """The first image of each confusion-matrix cell in a random order, not hand-picked ones."""
    images, labels = load_split("test")
    model, meta = load_model()
    order = np.random.default_rng(0).permutation(len(images))
    evidence, cams = analyse(model, meta, images[order])
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.2))
    cells = [(1, "pneumonia"), (0, "normal"), (0, "pneumonia"), (1, "normal")]
    for column, (truth, predicted) in enumerate(cells):
        k = next((i for i, e in enumerate(evidence) if labels[order[i]] == truth and e.label == predicted), None)
        for ax in axes[:, column]:
            ax.axis("off")
        if k is None:
            continue
        gray = images[order[k]]
        for ax in axes[:, column]:
            ax.imshow(gray, cmap="gray")
        axes[1, column].imshow(cams[k], cmap="inferno", alpha=0.55 * cams[k])
        axes[0, column].set_title(
            f"True: {'pneumonia' if truth else 'normal'}\nPredicted: {predicted} ({evidence[k].probability}%)",
            fontsize=10, loc="left",
        )
        if truth == (predicted == "pneumonia"):
            (ROOT / "examples").mkdir(exist_ok=True)
            Image.fromarray(gray).save(ROOT / "examples" / f"{predicted}.png")
    fig.tight_layout()
    save(fig, "heatmaps.png")


if __name__ == "__main__":
    draw_roc()
    draw_checks()
    draw_heatmaps()
