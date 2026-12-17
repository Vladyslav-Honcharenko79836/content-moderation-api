"""Measure parity and latency for two local API revisions using the same model artifacts."""

import argparse
from pathlib import Path
from statistics import median

import httpx
import joblib
import numpy as np

from scripts.benchmark_api import TEXTS, benchmark
from scripts.evaluation import deduplicate, partitions, write_json
from scripts.fetch_assets import digest
from src.data import load_super_sms
from src.obfuscate import obfuscate_text
from src.preprocessing import clean_for_spam
from src.spam_model import freeze_spam_selection


def text_request(client, index):
    return client.post("/v1/moderate/text", json={"text": TEXTS[index % len(TEXTS)]})


def parity(baseline, candidate):
    cases = (*TEXTS, "рrіzе", "ＢＵＹ nоw", "🌿 Test message", "Вітаю! Дякую.")
    for text in cases:
        results = []
        for app in (baseline, candidate):
            result = app.post("/v1/moderate/text", json={"text": text, "explain": True})
            data = result.raise_for_status().json()
            del data["latency_ms"]
            results.append(data)
        if results[0] != results[1]:
            raise RuntimeError("The two revisions did not produce identical moderation evidence")
    return len(cases)


def corpus_parity(path, artifact):
    original = joblib.load(artifact)
    if original["kind"] != "spam-v1" or original["dataset"] != "super-sms":
        raise ValueError("Expected the Super SMS release artifact")
    baseline = original["model"]
    candidate = joblib.load(artifact)["model"]
    freeze_spam_selection(candidate)
    frame, _ = deduplicate(load_super_sms(path, "SMSes", "Labels", "latin-1"), ["label"], clean_for_spam)
    splits, _ = partitions(frame, validation_size=0.05, calibration_size=0.05)
    test = splits["test"].text.tolist()
    obfuscated = [obfuscate_text(text, p=0.3, seed=42 + i) for i, text in enumerate(test)]
    for cohort in (test, obfuscated):
        np.testing.assert_array_equal(baseline.decision_function(cohort), candidate.decision_function(cohort))
    return {"dataset_sha256": digest(path), "artifact_sha256": digest(artifact),
            "identical_clean_logits": len(test), "identical_obfuscated_logits": len(obfuscated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="http://127.0.0.1:3103")
    parser.add_argument("--candidate", default="http://127.0.0.1:3104")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--report", default="reports/spam_serving_comparison.json")
    parser.add_argument("--super-sms", type=Path)
    parser.add_argument("--artifact", type=Path, default=Path("models/spam_release.joblib"))
    args = parser.parse_args()
    with httpx.Client(base_url=args.baseline, trust_env=False, timeout=20) as baseline, \
         httpx.Client(base_url=args.candidate, trust_env=False, timeout=20) as candidate:
        cases = parity(baseline, candidate)
        raw = {"baseline": {}, "candidate": {}}
        apps = (("baseline", baseline), ("candidate", candidate))
        for workers in (1, 2):
            for name in raw:
                raw[name][str(workers)] = []
            for index in range(args.rounds):
                order = apps if index % 2 == 0 else apps[::-1]
                for name, app in order:
                    run = benchmark(app, args.requests, workers, text_request)
                    if run["successful"] != args.requests:
                        raise RuntimeError(f"Unsuccessful requests in {name}")
                    raw[name][str(workers)].append(run)
    report = {
        "conditions": "Same Cloud CPU, artifacts, policy and Uvicorn settings, loopback HTTP",
        "explanation_parity_cases": cases,
        "rounds": raw,
        "median_round_metrics": {
            name: {
                workers: {
                    "p95_ms": median(r["latency_ms"]["p95"] for r in repeats),
                    "p50_ms": median(r["latency_ms"]["p50"] for r in repeats),
                    "requests_per_second": median(r["successful_requests_per_second"] for r in repeats),
                }
                for workers, repeats in results.items()
            }
            for name, results in raw.items()
        },
    }
    if args.super_sms:
        report["held_out_logit_parity"] = corpus_parity(args.super_sms, args.artifact)
    write_json(args.report, report)


if __name__ == "__main__":
    main()
