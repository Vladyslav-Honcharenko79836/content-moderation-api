"""Weighted multi-label DistilBERT training and Ukrainian transfer evaluation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from scripts.evaluation import metrics, paired_intervals, write_json
from src.calibration import f1_threshold, fit_temperature, probabilities
from src.linear import JIGSAW_LABELS
from src.preprocessing import clean_for_toxicity
from src.toxicity_data import jigsaw_splits, textdetox_splits


def limit(frame, maximum, seed):
    if maximum and len(frame) > maximum:
        return frame.sample(n=maximum, random_state=seed)
    return frame


def batches(frame, tokenizer, columns, device, args, shuffle=False, seed=0):
    if shuffle:
        frame = frame.sample(frac=1, random_state=seed)
    for start in range(0, len(frame), args.batch):
        part = frame.iloc[start:start + args.batch]
        tokens = tokenizer(part.text.map(clean_for_toxicity).tolist(), padding=True,
                           truncation=True, max_length=args.max_length, return_tensors="pt")
        labels = torch.tensor(part[list(columns)].to_numpy(dtype=np.float32), device=device)
        yield {key: value.to(device) for key, value in tokens.items()}, labels


def infer(model, frame, tokenizer, columns, device, args):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(**tokens).logits.cpu().numpy()
                               for tokens, _ in batches(frame, tokenizer, columns, device, args)])


def fit(model, train, val, tokenizer, columns, device, args, binary=False):
    model.config.problem_type = "multi_label_classification"
    model.to(device)
    if args.freeze_encoder:
        model.distilbert.requires_grad_(False)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(steps * args.warmup)), steps)
    positive = train[list(columns)].sum().to_numpy()
    weight = torch.tensor(np.clip((len(train) - positive) / np.maximum(positive, 1), 1, 200),
                          dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, checkpoint = -1.0, None
    history = []
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_encoder:
            model.distilbert.eval()
        total_loss = 0.0
        for tokens, labels in batches(train, tokenizer, columns, device, args, True, args.seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(**tokens).logits
                loss = criterion(logits[:, :1] if binary else logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.detach()) * len(labels)
        logits = infer(model, val, tokenizer, columns, device, args)
        if binary:
            logits = logits[:, :1]
        f1 = f1_score(val[list(columns)], logits >= 0, average="macro" if not binary else "binary", zero_division=0)
        history.append({"epoch": epoch + 1, "validation_f1_at_0_5": float(f1), "mean_loss": total_loss / len(train)})
        print(history[-1], flush=True)
        if f1 <= best:
            break
        best = f1
        checkpoint = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
                      if not args.freeze_encoder or not name.startswith("distilbert.")}
    model.load_state_dict(checkpoint, strict=not args.freeze_encoder)
    return history


class EncoderForOnnx(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(model, tokenizer, output, config, quantize):
    model.to("cpu").eval()
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output)
    model.save_pretrained(output)
    inputs = tokenizer("Moderation sample", return_tensors="pt")
    path = output / "model.onnx"
    torch.onnx.export(
        EncoderForOnnx(model).eval(), (inputs["input_ids"], inputs["attention_mask"]), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    config["onnx"] = path.name
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantized = output / "model_int8.onnx"
        quantize_dynamic(path, quantized, weight_type=QuantType.QInt8)
        config["onnx"] = quantized.name
    write_json(output / "moderation.json", config)


def jigsaw_evaluation(model, parts, tokenizer, device, args):
    labels = list(JIGSAW_LABELS)
    logits = {name: infer(model, parts[name], tokenizer, labels, device, args)
              for name in ("validation", "calibration", "test")}
    results, temperatures, thresholds = {}, {}, {}
    for i, label in enumerate(labels):
        val, cal, test = (parts[name][label] for name in ("validation", "calibration", "test"))
        temperature = fit_temperature(logits["calibration"][:, i], cal)
        raw_threshold = f1_threshold(val, probabilities(logits["validation"][:, i]))
        threshold = f1_threshold(val, probabilities(logits["validation"][:, i], temperature))
        calibrated = probabilities(logits["test"][:, i], temperature)
        temperatures[label], thresholds[label] = temperature, threshold
        results[label] = {"raw": metrics(test, probabilities(logits["test"][:, i]), raw_threshold),
                          "calibrated": metrics(test, calibrated, threshold, bootstrap=True)}
    return results, {"labels": labels, "max_length": args.max_length, "temperatures": temperatures,
                     "thresholds": thresholds}


def ukrainian_evaluation(model, parts, tokenizer, device, args, zero_threshold, temperature):
    columns = ["label"]
    parts = {k: limit(v, args.uk_limit, args.seed) for k, v in parts.items()}
    y = parts["test"]["label"]
    reference = probabilities(infer(model, parts["test"], tokenizer, columns, device, args)[:, 0], temperature)
    history = fit(model, parts["train"], parts["validation"], tokenizer, columns, device, args, binary=True)
    cal_logits = infer(model, parts["calibration"], tokenizer, columns, device, args)[:, 0]
    val_logits = infer(model, parts["validation"], tokenizer, columns, device, args)[:, 0]
    test_logits = infer(model, parts["test"], tokenizer, columns, device, args)[:, 0]
    calibrated = fit_temperature(cal_logits, parts["calibration"]["label"])
    threshold = f1_threshold(parts["validation"]["label"], probabilities(val_logits, calibrated))
    scores = probabilities(test_logits, calibrated)
    return {
        "zero_shot": metrics(y, reference, zero_threshold, bootstrap=True),
        "adapted": metrics(y, scores, threshold, bootstrap=True),
        "paired_delta_ci95": paired_intervals(y, scores >= threshold, reference >= zero_threshold),
        "train_history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("models/distilbert_base"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/toxicity"))
    parser.add_argument("--report", type=Path, default=Path("reports/distilbert.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--uk-limit", type=int, default=0)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-ua", action="store_true")
    parser.add_argument("--fp32-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full, audit = jigsaw_splits(args.data_dir / "jigsaw", args.seed)
    parts = {k: limit(v, args.train_limit if k == "train" else args.eval_limit, args.seed)
             for k, v in full.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=6, seq_classif_dropout=0.1, attn_implementation="eager", local_files_only=True,
        id2label=dict(enumerate(JIGSAW_LABELS)), label2id={label: i for i, label in enumerate(JIGSAW_LABELS)},
    )
    history = fit(model, parts["train"], parts["validation"], tokenizer, JIGSAW_LABELS, device, args)
    results, config = jigsaw_evaluation(model, parts, tokenizer, device, args)
    report = {
        "profile": "pilot" if args.train_limit or args.eval_limit or args.freeze_encoder else "full",
        "seed": args.seed, "device": str(device), "freeze_encoder": args.freeze_encoder,
        "evaluated_rows": {k: len(v) for k, v in parts.items()}, "audit": audit, "history": history,
        "jigsaw": results, "macro_f1": float(np.mean([v["calibrated"]["f1"] for v in results.values()])),
    }
    write_json(args.report, report)
    if not args.skip_export:
        export(model, tokenizer, args.models_dir, config, not args.fp32_only)
        model.to(device)
    if not args.skip_ua:
        excluded = set.union(*(set(split["_key"]) for split in full.values()))
        ua, audit = textdetox_splits(args.data_dir / "textdetox", args.seed, excluded)
        report["ukrainian"] = ukrainian_evaluation(
            model, ua["uk"], tokenizer, device, args, config["thresholds"]["toxic"], config["temperatures"]["toxic"]
        )
        report["ukrainian_split"] = audit["uk"]
        write_json(args.report, report)


if __name__ == "__main__":
    main()
