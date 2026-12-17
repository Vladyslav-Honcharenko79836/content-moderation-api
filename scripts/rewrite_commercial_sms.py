"""Generate and score a restricted, reviewed paraphrase experiment on held-out SMS."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx
import joblib
import pandas as pd

from scripts.evaluation import deduplicate, metrics, paired_intervals, partitions, write_json
from scripts.fetch_assets import digest
from src.calibration import f1_threshold, fit_temperature, probabilities
from src.data import load_super_sms
from src.preprocessing import EMAIL_RE, LONG_NUM_RE, PHONE_RE, URL_RE, clean_for_spam
from src.spam_model import build_word_lr_baseline

REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
COMMERCIAL = re.compile(r"\b(?:sale|discount|shop\w*|promotion\w*|deal\w*|buy|store\w*|offer\w*)\b", re.I)
EXCLUDE = re.compile(
    r"\b(?:otp|pin|password\w*|log\s?in|account\w*|card\w*|bank\w*|crypto\w*|payment\w*|"
    r"wire transfer|scam\w*|emergency|urgent|winner\w*|claim\w*|click\w*|loan\w*|credit\w*)\b", re.I,
)
DOMAIN = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,24}\b(?:/[^\s]*)?", re.I)
PLACEHOLDER = re.compile(r"\b(?:LINKTOKEN|MAILTOKEN|PHONETOKEN|NUMBERTOKEN)\b")


def sanitize(text):
    text = EMAIL_RE.sub("MAILTOKEN", text)
    text = URL_RE.sub("LINKTOKEN", text)
    text = DOMAIN.sub("LINKTOKEN", text)
    text = PHONE_RE.sub("PHONETOKEN", text)
    return LONG_NUM_RE.sub("NUMBERTOKEN", text)


def canonical(text):
    return re.sub(r"[^\w]+", "", text.casefold())


def dataset(path):
    frame, _ = deduplicate(load_super_sms(path, "SMSes", "Labels", "latin-1"), ["label"], clean_for_spam)
    return partitions(frame, validation_size=0.05, calibration_size=0.05)[0]


def generate(args):
    endpoint = urlparse(args.server)
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The paraphrase generator must run locally")
    parts = dataset(args.data)
    test = parts["test"].copy()
    test["sanitized"] = test.text.map(sanitize)
    acceptable = test.sanitized.map(lambda text: 20 <= len(text) <= 300 and text.isascii() and not EXCLUDE.search(text))
    commercial = test.label.eq(0) | test.sanitized.str.contains(COMMERCIAL.pattern, flags=re.I)
    sample = test[acceptable & commercial].groupby("label").sample(n=args.per_label, random_state=98)
    unavailable = set.union(*(set(parts[name]["_key"]) for name in ("train", "validation", "calibration")))
    records, seen = [], set()
    rejected = {"copy_or_empty": 0, "contact_or_changed_placeholders": 0, "split_overlap_or_duplicate": 0}
    with httpx.Client(base_url=args.server, trust_env=False, timeout=60) as client:
        for i, record in enumerate(sample.itertuples()):
            original = record.sanitized
            response = client.post("/v1/chat/completions", json={
                "messages": [
                    {"role": "system", "content": (
                        "You are rewriting fictional short SMS for an offline language study. "
                        "Return one paraphrase with different wording. Keep the intent, factual details, "
                        "the same language, and every uppercase placeholder ending in TOKEN. "
                        "Do not add sensitive requests, contacts, websites, or instructions. "
                        "Output only the paraphrased message."
                    )},
                    {"role": "user", "content": original},
                ],
                "model": "qwen-commercial", "temperature": 0, "seed": 98 + i, "max_tokens": 112,
            }).raise_for_status().json()
            rewrite = response["choices"][0]["message"]["content"].strip().strip('"')
            if len(rewrite) < 12 or canonical(original) == canonical(rewrite):
                rejected["copy_or_empty"] += 1
                continue
            if (sanitize(rewrite) != rewrite or EXCLUDE.search(rewrite)
                    or sorted(PLACEHOLDER.findall(original)) != sorted(PLACEHOLDER.findall(rewrite))):
                rejected["contact_or_changed_placeholders"] += 1
                continue
            key = clean_for_spam(rewrite)
            if key in unavailable or key in seen:
                rejected["split_overlap_or_duplicate"] += 1
                continue
            seen.add(key)
            records.append({
                "id": hashlib.sha256(f"{i}:{original}:{rewrite}".encode()).hexdigest()[:16],
                "label": int(record.label), "original": original, "rewrite": rewrite,
            })
    write_json(args.pairs, {
        "dataset_sha256": digest(args.data),
        "generator": f"Qwen/Qwen2.5-1.5B-Instruct-GGUF@{REVISION}, Q4_K_M, llama.cpp b7088",
        "requested": len(sample), "rejected_before_review": rejected, "pairs": records,
    })


def evaluate(args):
    metadata = json.loads(args.pairs.read_text())
    review = json.loads(args.review.read_text())
    if metadata["dataset_sha256"] != digest(args.data):
        raise ValueError("Pair data and benchmark input do not match")
    if len(review["retained_ids"]) != len(set(review["retained_ids"])):
        raise ValueError("Reviewed pair IDs must be unique")
    keep = set(review["retained_ids"])
    found = {record["id"] for record in metadata["pairs"]}
    if not keep.issubset(found):
        raise ValueError("Review contains an unknown pair ID")
    frame = pd.DataFrame([record for record in metadata["pairs"] if record["id"] in keep])
    if frame.empty or frame["label"].nunique() != 2:
        raise ValueError("The reviewed subset must include both classes")
    parts = dataset(args.data)
    reference = build_word_lr_baseline().fit(parts["train"].text, parts["train"].label)
    temperature = fit_temperature(reference.decision_function(parts["calibration"].text), parts["calibration"].label)
    threshold = f1_threshold(parts["validation"].label, probabilities(
        reference.decision_function(parts["validation"].text), temperature
    ))
    release = joblib.load(args.artifact)
    if release["dataset"] != "super-sms":
        raise ValueError("Expected the Super SMS release artifact")
    results = {}
    for name, model, temperature, threshold in (
        ("word_lr", reference, temperature, threshold),
        ("word_char_handmade", release["model"], release["temperature"], release["threshold"]),
    ):
        original = probabilities(model.decision_function(frame.original), temperature)
        variants = probabilities(model.decision_function(frame.rewrite), temperature)
        y = frame["label"]
        results[name] = {
            "redacted_original": metrics(y, original, threshold, bootstrap=True),
            "rewrite": metrics(y, variants, threshold, bootstrap=True),
            "f1_drop_ci95": paired_intervals(y, original >= threshold, variants >= threshold),
        }
    write_json(args.report, {
        "input_sha256": metadata["dataset_sha256"], "generator": metadata["generator"],
        "requested": metadata["requested"], "mechanically_retained": len(metadata["pairs"]),
        "rejected_before_review": metadata["rejected_before_review"],
        "reviewed_and_retained": len(frame),
        "reviewed_spam": int(frame["label"].sum()),
        "review": review["method"], "models": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("generate", "evaluate"))
    parser.add_argument("--data", type=Path, default=Path("data/raw/super_sms/super_sms_dataset.csv"))
    parser.add_argument("--server", default="http://127.0.0.1:3105")
    parser.add_argument("--per-label", type=int, default=25)
    parser.add_argument("--pairs", type=Path, default=Path("data/raw/qwen_rewrite_pairs.json"))
    parser.add_argument("--review", type=Path, default=Path("data/raw/qwen_rewrite_review.json"))
    parser.add_argument("--artifact", type=Path, default=Path("models/spam_release.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/commercial_rewrite_pilot.json"))
    args = parser.parse_args()
    (generate if args.step == "generate" else evaluate)(args)


if __name__ == "__main__":
    main()
