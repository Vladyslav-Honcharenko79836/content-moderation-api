"""Regression tests for the resumable image embedding cache."""

import io

import numpy as np
import pytest
from PIL import Image

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("torch")

from scripts.train_image import pack


class FakeEncoder:
    def __init__(self, path, fail_after=None):
        self.path = path
        self.fail_after = fail_after
        self.seen = 0

    def embed(self, images):
        if self.fail_after is not None and self.seen >= self.fail_after:
            raise RuntimeError("Interrupted extraction")
        self.seen += len(images)
        return np.ones((len(images), 512), dtype=np.float32)


def test_image_embedding_cache_resumes_at_completed_batch(tmp_path):
    stream = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(stream, "PNG")
    row = {
        "image": {"bytes": stream.getvalue()},
        "category": "Deception",
        "source": "Lexica",
        "safety_label": "Unsafe",
    }
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([row] * 520), source)
    (tmp_path / "vision_model_quantized.onnx").write_bytes(b"fixture")
    cache = tmp_path / "cache"

    with pytest.raises(RuntimeError, match="Interrupted extraction"):
        pack(source, FakeEncoder(tmp_path, fail_after=512), cache)
    resumed = FakeEncoder(tmp_path)
    data = pack(source, resumed, cache)
    assert resumed.seen == 8
    assert data["x"].shape == (520, 512)
    assert int(data["consumed"]) == 520
    assert np.all(data["width"] == 16)
    assert pack(source, FakeEncoder(tmp_path, fail_after=0), cache)["x"].shape == (520, 512)


def test_saved_image_head_matches_torch_logits(tmp_path):
    from scripts.train_image import Head, logits, save_head
    from src.vision import IMAGE_LABELS, head_logits

    model = Head(hidden=8, dropout=0.3)
    sample = np.random.default_rng(42).normal(size=(3, 512)).astype(np.float32)
    expected = logits(model, sample)
    output = tmp_path / "head.npz"
    save_head(output, model, {"safety_temperature": 1.2, "category_temperature": 0.9,
                              "safety_threshold": 0.5, "thresholds": [0.2] * len(IMAGE_LABELS)})
    with np.load(output, allow_pickle=False) as archive:
        weights = dict(archive)
    assert tuple(weights["labels"]) == IMAGE_LABELS
    assert float(weights["safety_threshold"]) == 0.5
    for actual, reference in zip(head_logits(sample, weights), expected, strict=True):
        np.testing.assert_allclose(actual, reference, atol=1e-6)
