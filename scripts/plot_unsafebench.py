"""Plot the measured UnsafeBench source results and calibration diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/unsafebench.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/unsafebench_results.png"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)

    groups = ("all", "Laion5B", "Lexica")
    offsets = np.arange(len(groups), dtype=float)
    models = (("zero_shot", "Zero-shot CLIP", "#787e91"), ("calibrated_head", "Trained head", "#275741"))
    for offset, (key, label, colour) in zip((-0.15, 0.15), models, strict=True):
        values = [report[key][group]["safety"] for group in groups]
        scores = np.array([item["f1"] for item in values])
        intervals = np.array([item["f1_ci95"] for item in values])
        errors = np.maximum(0, np.stack((scores - intervals[:, 0], intervals[:, 1] - scores)))
        left.errorbar(offsets + offset, scores, yerr=errors, fmt="o", capsize=4, color=colour, label=label)
    left.set(xticks=offsets, xticklabels=("All test", "LAION-5B\n(real)", "Lexica\n(generated)"),
             ylabel="Unsafe-class F1", ylim=(0, 1), title="Safety performance by source")
    left.legend(loc="lower right", fontsize=8)
    left.grid(axis="y", alpha=0.25)

    right.plot([0, 1], [0, 1], linestyle="--", color="#6a6d6c", label="Ideal")
    calibration = report["calibration"]["safety"]
    for stage, label, colour in (("raw", "Before scaling", "#8d5126"), ("calibrated", "Temperature scaled", "#275741")):
        values = calibration[stage]["reliability"]
        probs = [row["avg_score"] for row in values]
        observed = [row["positive_rate"] for row in values]
        right.plot(probs, observed, marker="o", color=colour,
                   label=f"{label} (ECE {calibration[stage]['ece_10']:.3f})")
    right.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted unsafe probability",
              ylabel="Observed unsafe fraction", title="Binary safety calibration")
    right.legend(loc="upper left", fontsize=8)
    right.grid(alpha=0.25)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
