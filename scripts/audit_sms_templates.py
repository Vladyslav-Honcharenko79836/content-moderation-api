"""Sensitivity check for template overlap beyond exact normalized SMS deduplication."""

import argparse
import re
from pathlib import Path

import joblib

from scripts.evaluation import deduplicate, metrics, partitions, write_json
from scripts.fetch_assets import digest
from src.calibration import probabilities
from src.data import load_super_sms
from src.preprocessing import clean_for_spam


def template(text):
    return " ".join(re.findall(r"\w+", re.sub(r"\d+", " NUMBER ", clean_for_spam(text))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/super_sms/super_sms_dataset.csv"))
    parser.add_argument("--artifact", type=Path, default=Path("models/spam_release.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/spam_template_audit.json"))
    args = parser.parse_args()
    frame, _ = deduplicate(load_super_sms(args.data, "SMSes", "Labels", "latin-1"), ["label"], clean_for_spam)
    parts, _ = partitions(frame, validation_size=0.05, calibration_size=0.05)
    model = joblib.load(args.artifact)
    if model["dataset"] != "super-sms":
        raise ValueError("This audit expects a trained Super SMS artifact")
    upstream = {template(text) for name in ("train", "calibration", "validation") for text in parts[name].text}
    test = parts["test"].copy()
    overlap = test.text.map(template).isin(upstream)
    values = probabilities(model["model"].decision_function(test.text), model["temperature"])
    write_json(args.report, {
        "dataset_sha256": digest(args.data),
        "test_rows": len(test), "matching_template_rows": int(overlap.sum()),
        "matching_template_spam": int(test.loc[overlap, "label"].sum()),
        "template": "Shared spam normalization, collapse remaining digit runs, drop punctuation",
        "matching_template": metrics(test.loc[overlap, "label"], values[overlap], model["threshold"], True)
        if overlap.any() else None,
        "distinct_template": metrics(test.loc[~overlap, "label"], values[~overlap], model["threshold"], True),
    })


if __name__ == "__main__":
    main()
