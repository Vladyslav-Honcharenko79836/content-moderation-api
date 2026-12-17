"""Common metrics and deterministic, leakage-aware split helpers."""

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.calibration import reliability


def canonical(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def deduplicate(frame, label_columns, key_function=canonical):
    frame = frame.dropna(subset=["text"]).copy()
    frame["_key"] = frame["text"].map(key_function)
    frame = frame[frame["_key"] != ""]
    counts = frame.groupby("_key", sort=False)[list(label_columns)].nunique()
    conflicts = counts.index[(counts > 1).any(axis=1)]
    cleaned = frame[~frame["_key"].isin(conflicts)].drop_duplicates("_key").reset_index(drop=True)
    return cleaned, {"rows_removed": len(frame) - len(cleaned), "conflicting_keys_removed": len(conflicts)}


def partitions(frame, stratify="label", seed=42, test_size=0.1, validation_size=0.1, calibration_size=0.1):
    labels = frame[stratify]
    held_size = test_size + validation_size + calibration_size
    train, remainder = train_test_split(frame, test_size=round(held_size, 8), stratify=labels, random_state=seed)
    validation, remainder = train_test_split(
        remainder, test_size=(test_size + calibration_size) / held_size, stratify=remainder[stratify], random_state=seed + 1,
    )
    calibration, test = train_test_split(
        remainder, test_size=test_size / (test_size + calibration_size), stratify=remainder[stratify], random_state=seed + 2,
    )
    items = {"train": train, "validation": validation, "calibration": calibration, "test": test}
    return items, split_audit(items)


def split_audit(items):
    keys = {name: set(value["_key"]) for name, value in items.items()}
    names = list(keys)
    overlaps = {
        f"{left}:{right}": len(keys[left] & keys[right])
        for i, left in enumerate(names) for right in names[i + 1:]
    }
    if any(overlaps.values()):
        raise ValueError(f"Canonical overlap across splits: {overlaps}")
    return {"size": {name: len(split) for name, split in items.items()}, "canonical_overlap": overlaps}


def paired_intervals(labels, prediction, reference=None, seed=42, draws=600):
    y = np.asarray(labels, dtype=bool)
    candidate = np.asarray(prediction, dtype=bool)
    rng = np.random.default_rng(seed)
    scores = []

    def f1(gold, pred):
        return 2 * np.count_nonzero(gold & pred) / max(np.count_nonzero(gold) + np.count_nonzero(pred), 1)

    for _ in range(draws):
        sample = rng.integers(len(y), size=len(y))
        score = f1(y[sample], candidate[sample])
        if reference is not None:
            score -= f1(y[sample], np.asarray(reference, dtype=bool)[sample])
        scores.append(score)
    return np.percentile(scores, [2.5, 97.5]).tolist()


def metrics(labels, scores, threshold, bootstrap=False, bootstrap_draws=600):
    y, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    bins = reliability(y, scores)
    both_classes = np.unique(y).size == 2
    result = {
        "n": len(y), "positives": int(y.sum()), "threshold": float(threshold),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "auroc": roc_auc_score(y, scores) if both_classes else None,
        "average_precision": average_precision_score(y, scores) if both_classes else None,
        "brier": brier_score_loss(y, scores),
        "nll": log_loss(y, scores, labels=[0, 1]),
        "ece_10": sum(x["n"] * abs(x["avg_score"] - x["positive_rate"]) for x in bins) / len(y),
        "reliability": bins,
    }
    if bootstrap:
        result["f1_ci95"] = paired_intervals(y, pred, draws=bootstrap_draws)
    return result


def write_json(path, data):
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_artifact(path, artifact):
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(artifact, temporary, compress=3)
    temporary.replace(path)
