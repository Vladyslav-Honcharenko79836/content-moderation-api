"""
First experiment for the spam branch.
Trains our spam model and the two baselines from Table 10 on the UCI SMS
dataset (the Super SMS dataset is not added yet) and evaluates them on:
  - clean test set
  - obfuscated test set (robustness, Eq. 27)

Run from the repo root:
    python -m scripts.train_spam
"""

import json
import os

import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, ConfusionMatrixDisplay)

from src.data import load_uci_sms, clean_and_split
from src.spam_model import build_spam_model, build_nb_baseline, build_word_lr_baseline
from src.obfuscate import obfuscate_text

SEED = 42
os.makedirs("models", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
    }


def bootstrap_f1(model, X, y, n=1000, seed=SEED):
    # 95% bootstrap confidence interval of test F1 (section 6)
    rng = np.random.default_rng(seed)
    pred = model.predict(X)
    y = np.asarray(y)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        scores.append(f1_score(y[idx], pred[idx], zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main():
    df = load_uci_sms()
    train, val, test = clean_and_split(df, seed=SEED)
    print("train / val / test:", len(train), len(val), len(test))
    print("spam share in train: %.3f" % train["label"].mean())

    # robustness set made from the test messages only
    test_obf = [obfuscate_text(t, p=0.3, seed=i) for i, t in enumerate(test["text"])]

    models = {
        "nb_baseline": build_nb_baseline(),
        "word_lr_baseline": build_word_lr_baseline(),
        "our_spam_model": build_spam_model(),
    }

    results = {}
    for name, model in models.items():
        model.fit(train["text"], train["label"])
        clean = evaluate(model, test["text"], test["label"])
        attack = evaluate(model, test_obf, test["label"])
        clean["f1_95ci"] = bootstrap_f1(model, test["text"], test["label"])
        clean["val_f1"] = f1_score(val["label"], model.predict(val["text"]))
        results[name] = {
            "clean": clean,
            "obfuscated": attack,
            "delta_f1": clean["f1"] - attack["f1"],  # Eq. 27
        }
        print(f"\n{name}")
        print("  clean F1 = %.3f  (95%% CI %.3f-%.3f)" % (clean["f1"], *clean["f1_95ci"]))
        print("  obfuscated F1 = %.3f   delta F1 = %.3f" % (attack["f1"], results[name]["delta_f1"]))

    # NOTE: test set used here only for this first report. When we start tuning
    # (Optuna) we must use only val and run the test once at the end (Figure 5).
    with open("reports/spam_results_uci.json", "w") as f:
        json.dump(results, f, indent=2)

    best = models["our_spam_model"]
    joblib.dump(best, "models/spam_model.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    ConfusionMatrixDisplay.from_estimator(best, test["text"], test["label"],
                                          display_labels=["ham", "spam"], ax=axes[0], colorbar=False)
    axes[0].set_title("clean test")
    ConfusionMatrixDisplay.from_predictions(test["label"], best.predict(test_obf),
                                            display_labels=["ham", "spam"], ax=axes[1], colorbar=False)
    axes[1].set_title("obfuscated test")
    plt.tight_layout()
    plt.savefig("reports/figures/spam_confusion_matrix.png", dpi=120)
    print("\nsaved models/spam_model.joblib and reports/")


if __name__ == "__main__":
    main()
