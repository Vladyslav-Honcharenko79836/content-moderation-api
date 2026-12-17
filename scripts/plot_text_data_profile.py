"""Render Jigsaw training label co-occurrence and WordPiece length figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=Path("reports/text_data_profile.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/jigsaw_training_profile.png"))
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())["jigsaw"]
    counts = np.asarray(profile["cooccurrence_counts"])
    labels = [label.replace("_", " ") for label in profile["labels"]]
    histogram = profile["log_token_bins"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)

    image = left.imshow(np.log10(counts + 1), cmap="Blues", interpolation="none")
    left.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels,
             title="Jigsaw training label co-occurrence")
    left.set_xticklabels(labels, rotation=28, ha="right")
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = counts[row, column]
            color = "white" if image.norm(np.log10(value + 1)) > 0.62 else "#13243a"
            left.text(column, row, f"{value:,}", ha="center", va="center", fontsize=7, color=color)

    bars = right.bar(histogram.keys(), histogram.values(), color=["#395e73"] * 5 + ["#9a552d"] * 2)
    right.bar_label(bars, labels=[f"{value:,}" for value in histogram.values()], fontsize=7, padding=4)
    right.set(title="WordPiece counts with special tokens", ylabel="Training comments",
              xlabel="Tokens per comment", ylim=(0, max(histogram.values()) * 1.14))
    right.tick_params(axis="x", labelrotation=25)
    right.axvline(4.5, color="#723f25", linestyle="--", linewidth=1)
    right.spines[["top", "right"]].set_visible(False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
