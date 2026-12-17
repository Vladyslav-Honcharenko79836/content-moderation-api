"""Train and evaluate the spam branch while retaining the historical script."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.metrics import f1_score

from scripts.evaluation import deduplicate, metrics, paired_intervals, partitions, save_artifact, write_json
from scripts.fetch_assets import digest
from src.calibration import f1_threshold, fit_temperature, probabilities
from src.data import load_super_sms, load_uci_sms
from src.obfuscate import obfuscate_text
from src.preprocessing import clean_for_spam
from src.spam_model import build_nb_baseline, build_spam_model, build_word_lr_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uci", "super-sms"), default="uci")
    parser.add_argument("--data", type=Path, default=Path("data/raw/SMSSpamCollection"))
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--trials", type=int, default=0, help="Enable Optuna TPE for the given trial count")
    parser.add_argument("--artifact", type=Path, default=Path("models/spam_release.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/spam_release.json"))
    args = parser.parse_args()
    raw = load_uci_sms(args.data) if args.dataset == "uci" else load_super_sms(
        args.data, args.text_column, args.label_column, args.encoding
    )
    frame, cleaning = deduplicate(raw, ["label"], clean_for_spam)
    sizes = {"validation_size": 0.05, "calibration_size": 0.05} if args.dataset == "super-sms" else {}
    splits, audit = partitions(frame, **sizes)
    train, val, cal, test = (splits[name] for name in ("train", "validation", "calibration", "test"))
    obfuscated = [obfuscate_text(text, p=0.3, seed=42 + i) for i, text in enumerate(test.text)]
    result = {"dataset": args.dataset, "sha256": digest(args.data), "seed": 42,
              "cleanup": cleaning, "split": audit, "models": {}}
    if args.dataset == "super-sms":
        uci = args.data.parent.parent / "SMSSpamCollection"
        if uci.is_file():
            known = {clean_for_spam(text) for text in load_uci_sms(uci).text.dropna()}
            result["uci_canonical_overlap"] = len(known & set(frame["_key"]))
            result["uci_independent_holdout"] = False
    if args.trials:
        import optuna

        def objective(trial):
            parameters = {
                "C": trial.suggest_float("C", 0.01, 100, log=True),
                "k": trial.suggest_int("k", 20_000, 200_000, step=20_000),
                "word_ngrams": (1, trial.suggest_int("max_word_ngram", 1, 2)),
                "char_ngrams": (
                    trial.suggest_int("min_char_ngram", 2, 3),
                    trial.suggest_int("max_char_ngram", 4, 5),
                ),
                "min_df": trial.suggest_int("min_df", 1, 5),
            }
            trial.set_user_attr("parameters", parameters)
            model = build_spam_model(**parameters).fit(train.text, train.label)
            score = probabilities(model.decision_function(val.text))
            return f1_score(val.label, score >= f1_threshold(val.label, score), average="macro")

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=args.trials)
        candidate = build_spam_model(**study.best_trial.user_attrs["parameters"]).fit(train.text, train.label)
        result["optuna_validation_macro_f1"] = study.best_value
        result["optuna_parameters"] = study.best_trial.user_attrs["parameters"]
    else:
        validation = {}
        candidate = None
        best = -1.0
        for c in (0.25, 1.0, 4.0, 16.0):
            model = build_spam_model(C=c, k=20000).fit(train.text, train.label)
            scores = probabilities(model.decision_function(val.text))
            value = metrics(val.label, scores, f1_threshold(val.label, scores))["f1"]
            validation[str(c)] = value
            if value > best:
                best, candidate = value, model
        result["validation_grid"] = validation
    result["selected_c"] = candidate.named_steps["clf"].C
    predictions = {}
    for name, model in {
        "naive_bayes": build_nb_baseline().fit(train.text, train.label),
        "word_logistic_regression": build_word_lr_baseline().fit(train.text, train.label),
        "word_char_handmade": candidate,
    }.items():
        def logits(texts):
            if name == "naive_bayes":
                logs = model.predict_log_proba(texts)
                return logs[:, 1] - logs[:, 0]
            return model.decision_function(texts)

        temperature = fit_temperature(logits(cal.text), cal.label)
        threshold = f1_threshold(val.label, probabilities(logits(val.text), temperature))
        test_logits = logits(test.text)
        scores = probabilities(test_logits, temperature)
        robust_scores = probabilities(logits(obfuscated), temperature)
        clean = metrics(test.label, scores, threshold, bootstrap=True)
        robust = metrics(test.label, robust_scores, threshold, bootstrap=True)
        predictions[name] = scores >= threshold
        result["models"][name] = {
            "temperature": temperature, "clean": clean, "obfuscated": robust,
            "uncalibrated": metrics(test.label, probabilities(test_logits), float(probabilities(
                logit(threshold) * temperature
            ))),
            "f1_drop": clean["f1"] - robust["f1"],
            "f1_drop_ci95": paired_intervals(test.label, scores >= threshold, robust_scores >= threshold),
            "changed_robustness_inputs": sum(x != y for x, y in zip(test.text, obfuscated)),
        }
        if name == "word_char_handmade":
            save_artifact(args.artifact, {"kind": "spam-v1", "model": model, "temperature": temperature,
                                         "threshold": threshold, "dataset": args.dataset,
                                         "background": np.asarray(model.named_steps["features"].transform(
                                             train.text).mean(axis=0)).ravel()})
    result["paired_f1_delta_ci95_vs_word_lr"] = paired_intervals(
        test.label, predictions["word_char_handmade"], predictions["word_logistic_regression"]
    )
    write_json(args.report, result)


if __name__ == "__main__":
    main()
