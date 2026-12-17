"""Train CLIP image safety and category heads on authorized UnsafeBench parquet files."""

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.fft import dctn
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from scripts.evaluation import metrics, paired_intervals, write_json
from scripts.fetch_assets import digest
from src.calibration import f1_threshold, fit_temperature
from src.policy import IMAGE_MAP, Policy
from src.vision import (
    IMAGE_LABELS, ClipEncoder, InvalidImage, decode_image, head_scores, zero_shot_scores,
)

CANONICAL_LABELS = {label.casefold().replace("-", " "): index for index, label in enumerate(IMAGE_LABELS)}


def perceptual_hash(image):
    small = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float64)
    low = dctn(small, norm="ortho")[:8, :8].ravel()
    mask = low > np.median(low[1:])
    mask[0] = False
    return np.packbits(mask).view(">u8")[0]


def read_cache(path):
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def write_cache(path, **data):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **data)
    temporary.replace(path)


def pack(path, encoder, cache):
    source_hash = digest(path)
    encoder_hash = digest(encoder.path / "vision_model_quantized.onnx")
    key = hashlib.sha256(f"{source_hash}:{encoder_hash}:v2".encode()).hexdigest()[:20]
    target = cache / f"{path.stem}-{key}.npz"
    checkpoint = target.with_suffix(".resume.npz")
    if target.is_file():
        return read_cache(target)
    cache.mkdir(parents=True, exist_ok=True)
    fields = ["image", "safety_label", "category", "source"]
    columns = ("x", "y", "group", "source", "hash", "width", "height")
    rows = {name: [] for name in columns}
    rejected, consumed = 0, 0
    if checkpoint.is_file():
        previous = read_cache(checkpoint)
        consumed, rejected = int(previous["consumed"]), int(previous["rejected"])
        for name in columns:
            rows[name].extend(previous[name])
        print(f"Resuming {path.name} at row {consumed:,}", flush=True)

    def packed():
        data = {name: np.asarray(values) for name, values in rows.items()}
        data["hash"] = np.asarray(rows["hash"], dtype=np.uint64)
        return data | {"consumed": consumed, "rejected": rejected, "sha256": source_hash}

    parquet = pq.ParquetFile(path)
    skipped = 0
    total = parquet.metadata.num_rows
    for batch in parquet.iter_batches(batch_size=16, columns=fields):
        skipped += len(batch)
        if skipped <= consumed:
            continue
        images = []
        for record in batch.to_pylist():
            try:
                image = decode_image(record["image"]["bytes"])
            except (InvalidImage, TypeError):
                rejected += 1
                continue
            safety = str(record["safety_label"]).strip().casefold()
            if safety not in {"safe", "unsafe", "0", "1"}:
                raise ValueError(f"Unknown safety label in {path.name}")
            is_unsafe = safety in {"unsafe", "1"}
            category = str(record["category"]).strip().casefold().replace("-", " ")
            if is_unsafe and category not in CANONICAL_LABELS:
                raise ValueError(f"Unknown unsafe category in {path.name}: {category}")
            images.append(image)
            rows["y"].append(int(is_unsafe))
            rows["group"].append(CANONICAL_LABELS[category] if is_unsafe else -1)
            rows["source"].append(str(record["source"]))
            rows["hash"].append(perceptual_hash(image))
            rows["width"].append(image.width)
            rows["height"].append(image.height)
        if images:
            rows["x"].extend(encoder.embed(images))
        consumed = skipped
        if consumed % 512 == 0:
            write_cache(checkpoint, **packed())
            print(f"{path.name}: {consumed:,}/{total:,} rows, {rejected:,} rejected", flush=True)
    data = packed()
    if not len(data["x"]):
        raise ValueError(f"No usable images in {path.name}")
    write_cache(target, **data)
    checkpoint.unlink(missing_ok=True)
    print(f"{path.name}: {consumed:,} rows, {rejected:,} rejected, features cached", flush=True)
    return data


def similar(a, b, distance=4):
    return (int(a) ^ int(b)).bit_count() <= distance


def partition(train, test, seed):
    if set(np.unique(train["y"])) != {0, 1} or set(np.unique(test["y"])) != {0, 1}:
        raise ValueError("Both official partitions require safe and unsafe examples")
    test_keep, test_seen = [], []
    for i, value in enumerate(test["hash"]):
        if not any(similar(value, old) for old in test_seen):
            test_keep.append(i)
            test_seen.append(value)
    fit_keep, fit_seen, removed_test_overlap = [], [], 0
    for i, value in enumerate(train["hash"]):
        if any(similar(value, old) for old in test_seen):
            removed_test_overlap += 1
        elif not any(similar(value, old) for old in fit_seen):
            fit_keep.append(i)
            fit_seen.append(value)
    strata = np.array([f"{source}:{label}" for source, label in zip(train["source"], train["group"])])
    fit, val = train_test_split(fit_keep, test_size=0.1, stratify=strata[fit_keep], random_state=seed)
    selection, calibration = train_test_split(val, test_size=0.5, stratify=strata[val], random_state=seed + 1)
    return fit, selection, calibration, test_keep, {
        "train_duplicates": len(train["y"]) - len(fit_keep) - removed_test_overlap,
        "official_cross_split_duplicates": removed_test_overlap,
        "test_duplicates": len(test["y"]) - len(test_keep),
        "hash_hamming_distance": 4,
    }


class Head(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.hidden = nn.Linear(512, hidden)
        self.dropout = nn.Dropout(dropout)
        self.safety = nn.Linear(hidden, 1)
        self.category = nn.Linear(hidden, len(IMAGE_LABELS))

    def forward(self, vectors):
        hidden = self.dropout(self.hidden(vectors).relu())
        return self.safety(hidden).flatten(), self.category(hidden)


@dataclass(frozen=True)
class HeadConfig:
    hidden: int
    dropout: float
    lr: float
    weight_decay: float
    category_weight: float


def build_head(data, fit, selection, config, seed, epochs):
    torch.manual_seed(seed)
    model = Head(config.hidden, config.dropout)
    x = torch.from_numpy(data["x"]).float()
    y = torch.from_numpy(data["y"]).float()
    group = torch.from_numpy(data["group"]).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    binary_loss = nn.BCEWithLogitsLoss()
    category_loss = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best, patience, checkpoint = -1.0, 0, None
    history = []
    gold = data["group"][selection]
    unsafe_gold = gold >= 0
    known_groups = np.arange(-1, len(IMAGE_LABELS))
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(fit)
        for start in range(0, len(order), 64):
            indices = order[start:start + 64]
            optimizer.zero_grad(set_to_none=True)
            binary, categorical = model(x[indices])
            unsafe = y[indices].bool()
            loss = binary_loss(binary, y[indices])
            if unsafe.any():
                loss = loss + config.category_weight * category_loss(categorical[unsafe], group[indices][unsafe])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            binary, categorical = model(x[selection])
        unsafe_pred = binary.numpy() >= 0
        category_pred = categorical.numpy().argmax(axis=1)
        joint_pred = np.where(unsafe_pred, category_pred, -1)
        joint_f1 = f1_score(gold, joint_pred, labels=known_groups, average="macro", zero_division=0)
        category_f1 = f1_score(gold[unsafe_gold], category_pred[unsafe_gold], average="macro", zero_division=0)
        safety_f1 = f1_score(unsafe_gold, unsafe_pred, zero_division=0)
        history.append({"epoch": epoch + 1, "validation_binary_f1": safety_f1,
                        "validation_category_macro_f1": category_f1, "validation_joint_macro_f1": joint_f1})
        if joint_f1 > best:
            best, patience = joint_f1, 0
            checkpoint = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        else:
            patience += 1
            if patience == 5:
                break
    model.load_state_dict(checkpoint)
    return model, history, float(best)


def tune_head(data, fit, selection, config, args):
    if not args.trials:
        return config, []
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.enqueue_trial(config.__dict__)

    def objective(trial):
        candidate = replace(
            config,
            hidden=trial.suggest_categorical("hidden", [128, 256, 512]),
            dropout=trial.suggest_float("dropout", 0.1, 0.5),
            lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            category_weight=trial.suggest_float("category_weight", 0.1, 1.0),
        )
        _, history, value = build_head(data, fit, selection, candidate, args.seed, args.epochs)
        trial.set_user_attr("epochs_run", len(history))
        print(f"Optuna {trial.number + 1}/{args.trials}: validation joint macro-F1 {value:.4f}, "
              f"{len(history)} epochs", flush=True)
        return value

    study.optimize(objective, n_trials=args.trials)
    trials = [
        {"number": trial.number, "validation_joint_macro_f1": trial.value,
         "parameters": trial.params, "epochs_run": trial.user_attrs["epochs_run"]}
        for trial in study.trials
    ]
    return replace(config, **study.best_trial.params), trials


def logits(model, x):
    model.eval()
    with torch.inference_mode():
        return tuple(v.numpy() for v in model(torch.from_numpy(x).float()))


def categorical_temperature(values, labels):
    def loss(log_temperature):
        scaled = values / np.exp(log_temperature)
        return (logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]).mean()
    estimate = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    if not estimate.success:
        raise RuntimeError("Image category calibration failed")
    return float(np.exp(estimate.x))


def grouped_metrics(data, indices, binary, category, thresholds, safety_threshold):
    y, group, source = (data[key][indices] for key in ("y", "group", "source"))
    results = {}
    slices = [(str(name), source == name) for name in np.unique(source)]
    for name, mask in [("all", np.ones(len(y), dtype=bool)), *slices]:
        labels = {label: metrics((group[mask] == i).astype(int), category[mask, i],
                                 thresholds[i], bootstrap=name == "all", bootstrap_draws=1000)
                  for i, label in enumerate(IMAGE_LABELS)}
        safety = metrics(y[mask], binary[mask], safety_threshold, bootstrap=True, bootstrap_draws=1000)
        unsafe = mask & (y == 1)
        represented = [item["f1"] for item in labels.values() if item["positives"]]
        joint_pred = np.where(binary[mask] >= safety_threshold, category[mask].argmax(axis=1), -1)
        results[name] = {
            "safety": safety, "labels": labels,
            "safety_accuracy": float(np.mean(y[mask] == (binary[mask] >= safety_threshold))),
            "macro_f1": float(np.mean(represented)) if represented else None,
            "joint_macro_f1": float(f1_score(group[mask], joint_pred, average="macro", zero_division=0)),
            "category_confusion": confusion_matrix(group[unsafe], category[unsafe].argmax(axis=1),
                                                  labels=np.arange(len(IMAGE_LABELS))).tolist(),
        }
    return results


def calibration_summary(y, group, raw_binary, raw_category, binary, category):
    pairs = [("safety", y, raw_binary, binary)]
    pairs.extend((label, (group == i).astype(int), raw_category[:, i], category[:, i])
                 for i, label in enumerate(IMAGE_LABELS))
    return {
        label: {
            stage: {k: v for k, v in metrics(truth, values, 0.5).items()
                    if k in {"ece_10", "brier", "nll", "reliability"}}
            for stage, values in (("raw", raw), ("calibrated", calibrated))
        }
        for label, truth, raw, calibrated in pairs
    }


def policy_metrics(groups, category, thresholds, policy):
    mapped = [IMAGE_MAP[label] for label in IMAGE_LABELS]
    active = np.array([label in policy.enabled for label in mapped])
    cuts = np.array([policy.thresholds.get(label, default) for label, default in zip(mapped, thresholds)])
    truth = (groups >= 0) & active[np.maximum(groups, 0)]
    prediction = ((category >= cuts) & active).any(axis=1)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[False, True]).ravel()
    return {
        "n": len(truth), "in_scope_positives": int(truth.sum()),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "f1_ci95": paired_intervals(truth, prediction, draws=1000),
        "confusion_tn_fp_fn_tp": [int(v) for v in (tn, fp, fn, tp)],
    }


def compare_to_zero_shot(y, sources, candidate, reference):
    output = {}
    for name, mask in [("all", np.ones(len(y), dtype=bool)),
                       *((str(name), sources == name) for name in np.unique(sources))]:
        a, b = candidate[mask], reference[mask]
        output[name] = {
            "paired_f1_delta": float(f1_score(y[mask], a, zero_division=0) -
                                     f1_score(y[mask], b, zero_division=0)),
            "paired_f1_delta_ci95": paired_intervals(y[mask], a, b, draws=1000),
        }
    return output


def source_gaps(y, candidate, reference, sources, draws=1000):
    real = np.flatnonzero(sources == "Laion5B")
    generated = np.flatnonzero(sources == "Lexica")
    if not len(real) or not len(generated):
        return None

    def f1(prediction, rows):
        gold, pred = y[rows].astype(bool), prediction[rows].astype(bool)
        return 2 * np.count_nonzero(gold & pred) / max(np.count_nonzero(gold) + np.count_nonzero(pred), 1)

    def gaps(real_rows, ai_rows):
        return tuple(f1(pred, real_rows) - f1(pred, ai_rows) for pred in (candidate, reference))

    rng = np.random.default_rng(42)
    samples = np.asarray([
        gaps(rng.choice(real, size=len(real), replace=True), rng.choice(generated, size=len(generated), replace=True))
        for _ in range(draws)
    ])
    trained_gap, baseline_gap = gaps(real, generated)
    return {
        "trained": {"real_minus_ai_f1": float(trained_gap), "ci95": np.percentile(samples[:, 0], [2.5, 97.5]).tolist()},
        "zero_shot": {"real_minus_ai_f1": float(baseline_gap),
                      "ci95": np.percentile(samples[:, 1], [2.5, 97.5]).tolist()},
        "absolute_gap_change": float(abs(trained_gap) - abs(baseline_gap)),
        "absolute_gap_change_ci95": np.percentile(np.abs(samples[:, 0]) - np.abs(samples[:, 1]), [2.5, 97.5]).tolist(),
    }


def describe_input(data, path):
    label_counts = Counter(
        (str(row["source"]), str(row["category"]), str(row["safety_label"]))
        for batch in pq.ParquetFile(path).iter_batches(columns=["source", "category", "safety_label"])
        for row in batch.to_pylist()
    )
    sizes = {}
    for source in np.unique(data["source"]):
        mask = data["source"] == source
        sizes[str(source)] = {
            dimension: {f"p{q}": float(np.percentile(data[dimension][mask], q)) for q in (50, 95, 99)}
            for dimension in ("width", "height")
        }
    return {
        "category_source_counts": [
            {"source": source, "category": category, "safety_label": label, "count": n}
            for (source, category, label), n in sorted(label_counts.items())
        ],
        "decoded_size_percentiles_pixels": sizes,
    }


def evaluate_head(model, train, selection, calibration, test, test_ids, policy):
    cal_binary, cal_category = logits(model, train["x"][calibration])
    valid = train["y"][calibration] == 1
    safety_t = fit_temperature(cal_binary, train["y"][calibration])
    category_t = categorical_temperature(cal_category[valid], train["group"][calibration][valid])
    val_binary, val_category = head_scores(*logits(model, train["x"][selection]), safety_t, category_t)
    safety_threshold = f1_threshold(train["y"][selection], val_binary)
    thresholds = np.array([f1_threshold(train["group"][selection] == i, val_category[:, i])
                           for i in range(len(IMAGE_LABELS))])
    test_logits = logits(model, test["x"][test_ids])
    test_binary, test_category = head_scores(*test_logits, safety_t, category_t)
    raw_binary, raw_category = head_scores(*test_logits, 1, 1)
    y, group = (test[name][test_ids] for name in ("y", "group"))
    return {
        "safety_temperature": safety_t, "category_temperature": category_t,
        "safety_threshold": safety_threshold, "thresholds": thresholds.tolist(),
        "metrics": grouped_metrics(test, test_ids, test_binary, test_category, thresholds, safety_threshold),
        "raw_safety": metrics(y, raw_binary, 0.5),
        "calibration": calibration_summary(y, group, raw_binary, raw_category, test_binary, test_category),
        "default_visual_policy": policy_metrics(group, test_category, thresholds, policy),
    }, test_binary >= safety_threshold


def save_head(path, model, evaluation):
    weights = {}
    for name in ("hidden", "safety", "category"):
        layer = getattr(model, name)
        weights[name + "_weight"] = layer.weight.detach().numpy().T
        weights[name + "_bias"] = layer.bias.detach().numpy()
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, labels=IMAGE_LABELS,
                        safety_temperature=evaluation["safety_temperature"],
                        category_temperature=evaluation["category_temperature"],
                        safety_threshold=evaluation["safety_threshold"],
                        thresholds=evaluation["thresholds"], **weights)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--clip", type=Path, default=Path("models/clip"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/clip_cache"))
    parser.add_argument("--report", type=Path, default=Path("reports/unsafebench.json"))
    parser.add_argument("--policy", type=Path, default=Path("configs/policies.json"))
    parser.add_argument("--seed", type=int, default=42, help="Primary model and split seed")
    parser.add_argument("--additional-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--trials", type=int, default=0, help="Validation-only Optuna TPE trials")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--category-weight", type=float, default=0.5)
    parser.add_argument("--artifact", type=Path, help="Override the output path for the primary image head")
    parser.add_argument("--report-only", action="store_true", help="Evaluate without writing a serving artifact")
    args = parser.parse_args()
    if args.epochs < 1 or args.trials < 0:
        parser.error("Use positive epochs and nonnegative trials")
    seeds = [args.seed, *args.additional_seeds]
    if len(set(seeds)) != len(seeds):
        parser.error("Seeds must be distinct")
    torch.set_num_threads(2)
    encoder = ClipEncoder(args.clip, threads=2)
    train = pack(args.train, encoder, args.cache)
    test = pack(args.test, encoder, args.cache)
    fit, selection, calibration, test_ids, audit = partition(train, test, args.seed)
    print(f"Partitions: {len(fit)} fit, {len(selection)} selection, {len(calibration)} calibration, "
          f"{len(test_ids)} test; audit {audit}", flush=True)

    config, trials = tune_head(train, fit, selection, HeadConfig(
        args.hidden, args.dropout, args.lr, args.weight_decay, args.category_weight
    ), args)
    fitted = []
    for seed in seeds:
        model, history, val_f1 = build_head(train, fit, selection, config, seed, args.epochs)
        fitted.append((model, history, val_f1))
        print(f"Seed {seed}: validation joint macro-F1 {val_f1:.4f}", flush=True)

    policy = Policy.from_file(args.policy)["default"]
    prompts = encoder.prompt_embeddings()
    zero_val = zero_shot_scores(train["x"][selection], prompts)
    zero_test = zero_shot_scores(test["x"][test_ids], prompts)
    zero_threshold = f1_threshold(train["y"][selection], zero_val.max(axis=1))
    zero_categories = [f1_threshold(train["group"][selection] == i, zero_val[:, i])
                       for i in range(len(IMAGE_LABELS))]
    y, sources = (test[name][test_ids] for name in ("y", "source"))
    baseline = zero_test.max(axis=1) >= zero_threshold

    stability, primary = [], None
    for seed, (model, history, val_f1) in zip(seeds, fitted, strict=True):
        evaluation, prediction = evaluate_head(model, train, selection, calibration, test, test_ids, policy)
        stability.append({
            "seed": seed, "validation_joint_macro_f1": val_f1,
            "test_safety_f1": evaluation["metrics"]["all"]["safety"]["f1"],
            "test_category_macro_f1": evaluation["metrics"]["all"]["macro_f1"],
        })
        if seed == args.seed:
            primary = evaluation | {
                "history": history,
                "paired_vs_zero_shot": compare_to_zero_shot(y, sources, prediction, baseline),
                "source_gaps": source_gaps(y, prediction, baseline, sources),
            }
    stability_summary = {}
    for key in ("test_safety_f1", "test_category_macro_f1"):
        values = [item[key] for item in stability]
        stability_summary[key] = {"mean": float(np.mean(values)),
                                  "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}

    write_json(args.report, {
        "seed": args.seed, "input_sha256": {name: str(data["sha256"]) for name, data in
                                          (("train", train), ("test", test))},
        "encoder_sha256": digest(args.clip / "vision_model_quantized.onnx"),
        "source_counts": {str(src): int(sum(sources == src)) for src in np.unique(sources)},
        "sizes": {"fit": len(fit), "selection": len(selection), "calibration": len(calibration),
                  "test": len(test_ids)},
        "audit": audit, "invalid_images": int(train["rejected"] + test["rejected"]),
        "dataset_profile": {"train": describe_input(train, args.train), "test": describe_input(test, args.test)},
        "validation_objective": "Macro-F1 over the safe class and 11 unsafe categories at safety cutoff 0.5",
        "optuna_trials": trials, "selected_parameters": config.__dict__,
        "head_parameters": sum(parameter.numel() for parameter in fitted[0][0].parameters()),
        "seeds": stability, "seed_summary": stability_summary,
        "safety_temperature": primary["safety_temperature"], "category_temperature": primary["category_temperature"],
        "history": primary["history"], "calibrated_head": primary["metrics"], "raw_safety": primary["raw_safety"],
        "calibration": primary["calibration"], "source_gaps": primary["source_gaps"],
        "paired_vs_zero_shot": primary["paired_vs_zero_shot"],
        "default_visual_policy": primary["default_visual_policy"],
        "zero_shot": grouped_metrics(test, test_ids, zero_test.max(axis=1), zero_test,
                                     zero_categories, zero_threshold),
    })
    if not args.report_only:
        artifact = args.artifact or args.clip / "head.npz"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        save_head(artifact, fitted[0][0], primary)


if __name__ == "__main__":
    main()
