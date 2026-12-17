"""Generate reliability plots from aggregate experiment JSON."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def panel(axis, title, raw, calibrated):
    axis.plot([0, 1], [0, 1], linestyle="--", color="#64746d", linewidth=1)
    for label, measurements, color in (("Raw", raw, "#ad5b32"), ("Temperature scaled", calibrated, "#225943")):
        points = measurements["reliability"]
        axis.plot([row["avg_score"] for row in points], [row["positive_rate"] for row in points],
                  marker="o", markersize=3, linewidth=1.5, color=color,
                  label=f"{label}, ECE {measurements['ece_10']:.3f}")
    axis.set(title=title, xlim=(0, 1), ylim=(0, 1), xlabel="Mean score", ylabel="Observed positive rate")
    axis.legend(loc="upper left", fontsize=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    roots = args.reports
    jigsaw = json.loads((roots / "jigsaw_linear.json").read_text())
    textdetox = json.loads((roots / "textdetox_linear.json").read_text())
    spam_path = roots / "spam_super_sms.json"
    if not spam_path.is_file():
        spam_path = roots / "spam_release.json"
    spam = json.loads(spam_path.read_text())
    spam_candidate = spam["models"]["word_char_handmade"]
    ukrainian = textdetox["per_language"]["uk"]
    fig, grid = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    panel(grid[0, 0], f"Spam · {spam['dataset']}", spam_candidate["uncalibrated"], spam_candidate["clean"])
    panel(grid[0, 1], "Jigsaw · Toxic", jigsaw["labels"]["toxic"]["raw"], jigsaw["labels"]["toxic"]["calibrated"])
    panel(grid[1, 0], "Jigsaw · Threat", jigsaw["labels"]["threat"]["raw"], jigsaw["labels"]["threat"]["calibrated"])
    panel(grid[1, 1], "TextDetox · Ukrainian", ukrainian["uncalibrated"], ukrainian["multilingual"])
    (roots / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(roots / "figures" / "reliability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
