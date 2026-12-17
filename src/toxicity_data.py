"""Load official Jigsaw and per-language TextDetox validation partitions."""

from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.model_selection import train_test_split

from scripts.evaluation import deduplicate, split_audit
from src.linear import JIGSAW_LABELS
from src.preprocessing import clean_for_toxicity


def text_key(text):
    return clean_for_toxicity(text).casefold()


def jigsaw_splits(root, seed=42):
    root = Path(root)
    train = pd.read_csv(root / "train.csv").rename(columns={"comment_text": "text"})
    test = pd.read_csv(root / "test.csv").merge(
        pd.read_csv(root / "test_labels.csv"), on="id", validate="one_to_one"
    ).rename(columns={"comment_text": "text"})
    labels = list(JIGSAW_LABELS)
    test = test[test[labels].isin([0, 1]).all(axis=1)]
    test, test_cleaning = deduplicate(test, labels, text_key)
    train, train_cleaning = deduplicate(train, labels, text_key)
    overlap = train["_key"].isin(test["_key"])
    train = train[~overlap].reset_index(drop=True)
    split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    fit_ids, held_ids = next(split.split(train, train[labels]))
    held = train.iloc[held_ids]
    split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
    val_ids, cal_ids = next(split.split(held, held[labels]))
    parts = {"train": train.iloc[fit_ids], "validation": held.iloc[val_ids],
             "calibration": held.iloc[cal_ids], "test": test}
    return parts, {"split": split_audit(parts), "training_cleanup": train_cleaning,
                   "test_cleanup": test_cleaning, "official_test_overlap_filtered": int(overlap.sum())}


def textdetox_splits(root, seed=42, excluded_keys=()):
    seen = set(excluded_keys)
    all_parts, audit = {}, {}
    for path in sorted(Path(root).glob("*.parquet")):
        raw = pd.read_parquet(path, columns=["text", "toxic"]).rename(columns={"toxic": "label"})
        frame, report = deduplicate(raw, ["label"], text_key)
        overlap = frame["_key"].isin(seen)
        frame = frame[~overlap]
        seen.update(frame["_key"])
        train, held = train_test_split(frame, test_size=0.4, stratify=frame.label, random_state=seed)
        val, test = train_test_split(held, test_size=0.5, stratify=held.label, random_state=seed + 1)
        val, cal = train_test_split(val, test_size=0.5, stratify=val.label, random_state=seed + 2)
        parts = {"train": train, "validation": val, "calibration": cal, "test": test}
        all_parts[path.stem] = parts
        audit[path.stem] = {"split": split_audit(parts), "cleanup": report, "external_overlap": int(overlap.sum())}
    return all_parts, audit
