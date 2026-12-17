"""Verify export and attribution on a small synthetic DistilBERT fixture."""

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("transformers")
pytest.importorskip("captum")

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast

from scripts.train_distilbert import export
from src.integrated_gradients import TokenExplainer
from src.linear import JIGSAW_LABELS
from src.neural_text import DistilBert, NeuralToxicity
from src.preprocessing import clean_for_toxicity


def test_neural_export_int8_and_attributions(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "short", "message", "another",
             "Вітаю", "всіх", "!", "світ"]
    ids = {term: i for i, term in enumerate(vocab)}
    backend = Tokenizer(models.WordPiece(ids, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
        model_input_names=["input_ids", "attention_mask"],
    )
    config = DistilBertConfig(
        vocab_size=len(ids), num_labels=6, n_layers=1, n_heads=2, dim=16, hidden_dim=32,
        max_position_embeddings=32, id2label=dict(enumerate(JIGSAW_LABELS)),
    )
    config._attn_implementation = "eager"
    torch.manual_seed(42)
    model = DistilBertForSequenceClassification(config).eval()

    words = ["short message", "Вітаю всіх світ!", "another"]
    settings = {
        "labels": list(JIGSAW_LABELS), "max_length": 24,
        "temperatures": dict.fromkeys(JIGSAW_LABELS, 1.0), "thresholds": dict.fromkeys(JIGSAW_LABELS, 0.5),
    }
    export(model, tokenizer, tmp_path, settings, quantize=True)
    assert not model.training
    inputs = tokenizer([clean_for_toxicity(text) for text in words], padding=True, return_tensors="pt")
    with torch.inference_mode():
        expected = model(**inputs).logits.numpy()

    fp32 = DistilBert(tmp_path, max_length=24)
    quantized = NeuralToxicity(tmp_path)
    assert quantized.config["onnx"] == "model_int8.onnx"
    np.testing.assert_allclose(fp32.logits(words), expected, atol=1e-6)
    np.testing.assert_allclose(quantized.logits(words), expected, atol=5e-4)
    assert quantized.logits(words[:1]).shape == (1, 6)

    explanation = TokenExplainer(tmp_path, 24).explain(words[1], 0, 1.0)
    assert explanation["method"] == "integrated_gradients"
    assert abs(explanation["convergence_delta"]) < 1e-5
    assert {item["feature"] for item in explanation["features"]} == {"Вітаю", "всіх", "світ", "!"}
