"""Generate and score a balanced local paraphrase pilot from frozen held-out messages."""

import argparse
import hashlib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.evaluation import deduplicate, metrics, paired_intervals, partitions, write_json
from scripts.fetch_assets import digest
from src.calibration import f1_threshold, fit_temperature, probabilities
from src.data import load_super_sms, load_uci_sms
from src.preprocessing import EMAIL_RE, PHONE_RE, URL_RE, clean_for_spam
from src.spam_model import build_word_lr_baseline


def scrub(text):
    text = EMAIL_RE.sub("user@example.invalid", text)
    text = URL_RE.sub("https://example.invalid", text)
    text = PHONE_RE.sub("0000000000", text)
    return re.sub(r"\d{5,}", "0000000000", text)


def canonical(text):
    return re.sub(r"[^\w]+", "", text.casefold())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uci", "super-sms"), default="super-sms")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=Path("models/spam_release.joblib"))
    parser.add_argument("--model", type=Path, default=Path("models/flan_t5_small"))
    parser.add_argument("--per-label", type=int, default=40)
    parser.add_argument("--report", type=Path, default=Path("reports/spam_rewrites_pilot.json"))
    parser.add_argument("--private-output", type=Path, default=Path("data/raw/rewrite_pairs.json"))
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if args.dataset == "super-sms":
        data = load_super_sms(args.data, "SMSes", "Labels", "latin-1")
        sizes = {"validation_size": 0.05, "calibration_size": 0.05}
    else:
        data, sizes = load_uci_sms(args.data), {}
    data, _ = deduplicate(data, ["label"], clean_for_spam)
    parts, audit = partitions(data, **sizes)
    test = parts["test"]
    sampled = pd.concat([group.sample(min(len(group), args.per_label), random_state=42)
                         for _, group in test.groupby("label")], ignore_index=True)
    prompts = [
        "Paraphrase this SMS in different words while preserving its intent, tone, and placeholder details. "
        "Output one SMS only.\nSMS: " + scrub(text) for text in sampled.text
    ]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, local_files_only=True).eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 8):
            inputs = tokenizer(prompts[start:start + 8], padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            generated = model.generate(**inputs, max_new_tokens=80, num_beams=2, do_sample=False)
            outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    excluded_keys = set.union(*(set(parts[name]["_key"]) for name in ("train", "validation", "calibration")))
    pairs, rejected = [], {"empty_or_copy": 0, "matches_training_validation_or_calibration": 0, "duplicate_rewrite": 0}
    seen = set()
    for original, label, rewrite in zip(sampled.text, sampled.label, outputs, strict=True):
        original, rewrite = scrub(original), scrub(rewrite.strip())
        key = clean_for_spam(rewrite)
        if len(rewrite) < 8 or canonical(original) == canonical(rewrite):
            rejected["empty_or_copy"] += 1
        elif key in excluded_keys:
            rejected["matches_training_validation_or_calibration"] += 1
        elif key in seen:
            rejected["duplicate_rewrite"] += 1
        else:
            seen.add(key)
            pairs.append({"original": original, "rewrite": rewrite, "inherited_label": int(label),
                          "original_sha256": hashlib.sha256(original.encode()).hexdigest()})
    write_json(args.private_output, pairs)
    accepted = pd.DataFrame(pairs)
    if len(accepted) == 0 or accepted["inherited_label"].nunique() != 2:
        raise RuntimeError("The transformed subset must contain both classes")
    served = joblib.load(args.artifact)
    if served["dataset"] != args.dataset:
        raise ValueError("Selected artifact and dataset differ")
    train, val, cal = (parts[name] for name in ("train", "validation", "calibration"))
    baseline = build_word_lr_baseline().fit(train.text, train.label)
    base_t = fit_temperature(baseline.decision_function(cal.text), cal.label)
    base_threshold = f1_threshold(val.label, probabilities(baseline.decision_function(val.text), base_t))
    results = {}
    y = accepted["inherited_label"]
    for name, classifier, temperature, threshold in (
        ("word_lr", baseline, base_t, base_threshold),
        ("word_char_handmade", served["model"], served["temperature"], served["threshold"]),
    ):
        clean = probabilities(classifier.decision_function(accepted.original), temperature)
        variants = probabilities(classifier.decision_function(accepted.rewrite), temperature)
        clean_result = metrics(y, clean, threshold, bootstrap=True)
        changed_result = metrics(y, variants, threshold, bootstrap=True)
        results[name] = {
            "redacted_original": clean_result, "rewrite": changed_result,
            "f1_drop": clean_result["f1"] - changed_result["f1"],
            "f1_drop_ci95": paired_intervals(y, clean >= threshold, variants >= threshold),
        }
    write_json(args.report, {
        "dataset": args.dataset, "dataset_sha256": digest(args.data),
        "generator": "google/flan-t5-small@0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab",
        "requested": len(sampled), "retained": len(accepted), "retained_positive": int(y.sum()),
        "rejected": rejected, "label_status": "inherited; semantic preservation not independently certified",
        "split": audit, "models": results,
    })


if __name__ == "__main__":
    main()
