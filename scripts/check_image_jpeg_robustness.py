"""Measure the effect of JPEG re-encoding on matched, held-out UnsafeBench images."""

import argparse
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scripts.evaluation import metrics, paired_intervals, write_json
from scripts.fetch_assets import digest
from scripts.train_image import pack, partition, perceptual_hash
from src.vision import ClipEncoder, InvalidImage, decode_image, head_logits, head_scores


def matched_embeddings(path, selected, test_hashes, encoder, quality):
    wanted = set(selected)
    originals, reencodings = {}, {}
    pending = []
    position = 0

    def flush():
        if pending:
            ids, clean, jpeg = zip(*pending)
            originals.update(zip(ids, encoder.embed(clean), strict=True))
            reencodings.update(zip(ids, encoder.embed(jpeg), strict=True))
            pending.clear()

    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
        for record in batch.to_pylist():
            try:
                image = decode_image(record["image"]["bytes"])
            except (InvalidImage, TypeError):
                continue
            index = position
            position += 1
            if index not in wanted:
                continue
            if perceptual_hash(image) != test_hashes[index]:
                raise ValueError(f"Image order disagrees with the verified cache at {index}")
            stream = io.BytesIO()
            image.save(stream, format="JPEG", quality=quality, optimize=False)
            pending.append((index, image, decode_image(stream.getvalue())))
            if len(pending) == 16:
                flush()
        if position > max(wanted):
            break
    flush()
    if wanted != set(originals) or wanted != set(reencodings):
        raise ValueError("Some selected test images were not recovered")
    return tuple(np.stack([result[index] for index in selected]) for result in (originals, reencodings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--clip", type=Path, default=Path("models/clip"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/clip_cache"))
    parser.add_argument("--report", type=Path, default=Path("reports/unsafebench_jpeg.json"))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--sample-seed", type=int, default=108)
    parser.add_argument("--per-stratum", type=int, default=64)
    parser.add_argument("--jpeg-quality", type=int, default=35)
    args = parser.parse_args()
    if args.per_stratum < 1 or not 1 <= args.jpeg_quality <= 95:
        parser.error("Use positive sample counts and JPEG quality in [1, 95]")

    encoder = ClipEncoder(args.clip, threads=2)
    train, test = (pack(path, encoder, args.cache) for path in (args.train, args.test))
    _, _, _, official, _ = partition(train, test, args.split_seed)
    indices = np.asarray(official, dtype=int)
    rng = np.random.default_rng(args.sample_seed)
    selected = []
    for source in np.unique(test["source"][indices]):
        for label in (0, 1):
            cells = indices[(test["source"][indices] == source) & (test["y"][indices] == label)]
            selected.extend(rng.choice(cells, min(len(cells), args.per_stratum), replace=False))
    selected = np.asarray(sorted(selected), dtype=int)
    with np.load(args.artifact, allow_pickle=False) as compressed:
        weights = dict(compressed)

    def safety(embedding):
        return head_scores(*head_logits(embedding, weights),
                           weights["safety_temperature"], weights["category_temperature"])[0]

    clean_features, jpeg_features = matched_embeddings(args.test, selected, test["hash"], encoder, args.jpeg_quality)
    original, reencoded = safety(clean_features), safety(jpeg_features)
    y, sources = (test[name][selected] for name in ("y", "source"))
    threshold = float(weights["safety_threshold"])
    slices = [(str(name), sources == name) for name in np.unique(sources)]
    results = {}
    for name, mask in [("all", np.ones(len(y), dtype=bool)), *slices]:
        clean = metrics(y[mask], original[mask], threshold, bootstrap=True, bootstrap_draws=1000)
        jpeg = metrics(y[mask], reencoded[mask], threshold, bootstrap=True, bootstrap_draws=1000)
        results[name] = {
            "original": clean,
            "jpeg": jpeg,
            "jpeg_minus_original_f1": jpeg["f1"] - clean["f1"],
            "jpeg_minus_original_f1_ci95": paired_intervals(y[mask], reencoded[mask] >= threshold,
                                                           original[mask] >= threshold, draws=1000),
            "flipped_decisions": int(np.count_nonzero((original[mask] >= threshold) !=
                                                      (reencoded[mask] >= threshold))),
        }
    write_json(args.report, {
        "test_sha256": str(test["sha256"]), "artifact_sha256": digest(args.artifact),
        "split_seed": args.split_seed, "sample_seed": args.sample_seed, "jpeg_quality": args.jpeg_quality,
        "max_per_source_and_safety_stratum": args.per_stratum,
        "embedding_batch_size": 16, "batch_members_matched": True, "results": results,
    })


if __name__ == "__main__":
    main()
