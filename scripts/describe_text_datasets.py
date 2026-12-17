"""Summarize training data without using the official test for exploratory analysis."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from tokenizers import Tokenizer

from scripts.evaluation import deduplicate, partitions, write_json
from scripts.fetch_assets import digest
from src.data import load_super_sms
from src.linear import JIGSAW_LABELS
from src.preprocessing import PHONE_RE, URL_RE, clean_for_spam, clean_for_toxicity
from src.toxicity_data import jigsaw_splits


def distribution(values):
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 90, 95, 99)}


def describe_jigsaw(data_dir, tokenizer_path):
    pages, audit = jigsaw_splits(data_dir)
    train = pages["train"]
    labels = train[list(JIGSAW_LABELS)].to_numpy(dtype=np.int64)
    cooccurrence = labels.T @ labels
    clean = [clean_for_toxicity(text) for text in train.text]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    token_counts = np.concatenate([
        np.fromiter((len(item.ids) for item in tokenizer.encode_batch(clean[start:start + 256])),
                    dtype=np.int64)
        for start in range(0, len(clean), 256)
    ])
    character_counts = train.text.str.len().to_numpy()
    vectorizer = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=30, max_features=40_000)
    ngrams = vectorizer.fit_transform(clean)
    vocabulary = vectorizer.get_feature_names_out()
    per_label = {}
    groups = {"no_positive_label": labels.sum(axis=1) == 0}
    groups.update({label: labels[:, index] != 0 for index, label in enumerate(JIGSAW_LABELS)})
    for label, mask in groups.items():
        support = np.asarray(ngrams[mask].sum(axis=0)).ravel()
        common = np.argsort(-support, kind="stable")[:10]
        per_label[label] = {
            "rows": int(mask.sum()),
            "characters_raw": distribution(character_counts[mask]),
            "wordpieces_with_special_tokens": distribution(token_counts[mask]),
            "over_256_tokens": int((token_counts[mask] > 256).sum()),
            "most_common_doc_ngrams": [
                {"ngram": vocabulary[index], "documents": int(support[index])}
                for index in common if support[index] >= 30
            ],
        }
    return {
        "train_rows": len(clean),
        "partition_audit": audit,
        "tokenizer_sha256": digest(tokenizer_path),
        "labels": list(JIGSAW_LABELS),
        "cooccurrence_counts": cooccurrence.tolist(),
        "wordpiece_distribution": distribution(token_counts),
        "over_256_tokens": int((token_counts > 256).sum()),
        "over_256_fraction": float((token_counts > 256).mean()),
        "log_token_bins": dict(zip(
            ("0–16", "17–32", "33–64", "65–128", "129–256", "257–512", "513 or more"),
            np.histogram(token_counts, bins=[0, 17, 33, 65, 129, 257, 513, np.inf])[0].tolist(),
            strict=True,
        )),
        "per_label": per_label,
    }


def describe_spam(path):
    frame, _ = deduplicate(load_super_sms(path, "SMSes", "Labels", "latin-1"), ["label"], clean_for_spam)
    parts, _ = partitions(frame, validation_size=0.05, calibration_size=0.05)
    train = parts["train"]
    results = {}
    for value, name in ((0, "ham"), (1, "spam")):
        texts = train.loc[train.label == value, "text"]
        results[name] = {
            "rows": len(texts),
            "characters": distribution(texts.str.len()),
            "share_url": float(texts.map(lambda text: URL_RE.search(text) is not None).mean()),
            "share_phone_pattern": float(texts.map(lambda text: PHONE_RE.search(text) is not None).mean()),
            "share_with_a_digit": float(texts.str.contains(r"\d").mean()),
        }
    return {"dataset_sha256": digest(path), "train_rows": len(train), "per_label": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jigsaw", type=Path, default=Path("data/raw/jigsaw"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/distilbert_base/tokenizer.json"))
    parser.add_argument("--spam", type=Path, default=Path("data/raw/super_sms/super_sms_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/text_data_profile.json"))
    args = parser.parse_args()
    write_json(args.output, {
        "scope": "training partitions only",
        "jigsaw": describe_jigsaw(args.jigsaw, args.tokenizer),
        "super_sms": describe_spam(args.spam),
    })


if __name__ == "__main__":
    main()
