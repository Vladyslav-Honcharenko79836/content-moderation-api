"""CPU DistilBERT consumption with explicitly ordered category labels."""

import json

import numpy as np
from tokenizers import Tokenizer

from src.linear import JIGSAW_LABELS
from src.preprocessing import clean_for_toxicity
from src.vision import onnx_session


class DistilBert:
    def __init__(self, directory, threads=1, filename="model.onnx", max_length=256):
        self.session = onnx_session(directory / filename, threads)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()

    def logits(self, texts):
        encoded = self.tokenizer.encode_batch([clean_for_toxicity(text) for text in texts])
        inputs = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
        }
        return self.session.run(["logits"], inputs)[0]


class NeuralToxicity(DistilBert):
    def __init__(self, directory, threads=1):
        self.config = json.loads((directory / "moderation.json").read_text())
        labels = self.config["labels"]
        if len(labels) != len(JIGSAW_LABELS) or set(labels) != set(JIGSAW_LABELS):
            raise ValueError("Invalid DistilBERT label configuration")
        super().__init__(directory, threads, self.config["onnx"], self.config["max_length"])
