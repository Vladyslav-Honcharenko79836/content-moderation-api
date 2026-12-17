"""Train the specified Jigsaw baseline and an auxiliary multilingual text model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.evaluation import metrics, paired_intervals, save_artifact, write_json
from scripts.fetch_assets import digest
from src.calibration import f1_threshold, fit_temperature, probabilities
from src.linear import JIGSAW_LABELS, binary_toxicity_model, toxicity_features
from src.toxicity_data import jigsaw_splits, textdetox_splits


def evaluate(model, validation, calibration, test, column, transform=lambda x: x):
    val, cal, gold = validation[column], calibration[column], test[column]
    val_logits = model.decision_function(transform(validation.text))
    cal_logits = model.decision_function(transform(calibration.text))
    test_logits = model.decision_function(transform(test.text))
    temperature = fit_temperature(cal_logits, cal)
    threshold = f1_threshold(val, probabilities(val_logits, temperature))
    raw_threshold = f1_threshold(val, probabilities(val_logits))
    report = {
        "temperature": temperature, "threshold": threshold,
        "raw": metrics(gold, probabilities(test_logits), raw_threshold),
        "calibrated": metrics(gold, probabilities(test_logits, temperature), threshold, bootstrap=True),
    }
    return report


def jigsaw(root, artifact, report_path):
    parts, audit = jigsaw_splits(root)
    fit, val, cal, test = (parts[name] for name in ("train", "validation", "calibration", "test"))
    features = toxicity_features(character=False)
    fit_vectors = features.fit_transform(fit.text)
    cached = [(frame.text, features.transform(frame.text)) for frame in (val, cal, test)]

    def transform(texts):
        for key, matrix in cached:
            if key.equals(texts):
                return matrix
        raise ValueError("Unexpected evaluation partition")

    classifiers, results = {}, {}
    for label in JIGSAW_LABELS:
        model = LogisticRegression(solver="liblinear", C=5, max_iter=500)
        model.fit(fit_vectors, fit[label])
        classifiers[label] = model
        results[label] = evaluate(model, val, cal, test, label, transform)
        print(f"Jigsaw {label}: {results[label]['calibrated']['f1']:.3f}", flush=True)
    f1 = np.mean([result["calibrated"]["f1"] for result in results.values()])
    write_json(report_path, {
        "dataset": "Jigsaw official labelled test", "macro_f1": float(f1), "labels": results, **audit,
        "sha256": {file.name: digest(file) for file in sorted(root.glob("*.csv"))},
    })
    save_artifact(artifact, {"kind": "jigsaw-linear-v1", "features": features, "classifiers": classifiers,
                             "temperatures": {k: v["temperature"] for k, v in results.items()},
                             "thresholds": {k: v["threshold"] for k, v in results.items()}})
    return set.union(*(set(split["_key"]) for split in parts.values()))


def multilingual(root, artifact, report_path, excluded_keys):
    parts, audit = textdetox_splits(root, excluded_keys=excluded_keys)
    all_train = pd.concat([part["train"] for part in parts.values()], ignore_index=True)
    model = binary_toxicity_model().fit(all_train.text, all_train.label)
    all_val = pd.concat([part["validation"] for part in parts.values()], ignore_index=True)
    all_cal = pd.concat([part["calibration"] for part in parts.values()], ignore_index=True)
    temperature = fit_temperature(model.decision_function(all_cal.text), all_cal.label)
    threshold = f1_threshold(all_val.label, probabilities(model.decision_function(all_val.text), temperature))
    en = parts["en"]
    baseline = binary_toxicity_model().fit(en["train"].text, en["train"].label)
    en_threshold = f1_threshold(en["validation"].label, probabilities(baseline.decision_function(en["validation"].text)))
    per_language = {}
    for language, part in parts.items():
        test = part["test"]
        y = test.label
        scores = probabilities(model.decision_function(test.text), temperature)
        reference = probabilities(baseline.decision_function(test.text))
        per_language[language] = {
            "multilingual": metrics(y, scores, threshold, bootstrap=True),
            "uncalibrated": metrics(y, probabilities(model.decision_function(test.text)), 0.5),
            "english_only": metrics(y, reference, en_threshold, bootstrap=True),
            "paired_delta_ci95": paired_intervals(y, scores >= threshold, reference >= en_threshold),
        }
        print(f"TextDetox {language}: {per_language[language]['multilingual']['f1']:.3f}", flush=True)
    write_json(report_path, {"dataset": "TextDetox", "temperature": temperature, "threshold": threshold,
                             "per_language": per_language, "audit": audit,
                             "sha256": {file.name: digest(file) for file in sorted(root.glob("*.parquet"))}})
    save_artifact(artifact, {"kind": "textdetox-linear-v1", "model": model,
                             "temperature": temperature, "threshold": threshold})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    excluded = jigsaw(args.data_dir / "jigsaw", args.models_dir / "jigsaw_linear.joblib",
                      args.reports_dir / "jigsaw_linear.json")
    multilingual(args.data_dir / "textdetox", args.models_dir / "textdetox_linear.joblib",
                 args.reports_dir / "textdetox_linear.json", excluded)


if __name__ == "__main__":
    main()
