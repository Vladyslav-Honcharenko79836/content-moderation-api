"""Optional Captum explanations for the PyTorch counterpart of the ONNX model."""

from captum.attr import IntegratedGradients
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocessing import clean_for_toxicity


class TokenExplainer:
    def __init__(self, path, max_length):
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        self.max_length = max_length
        self.embedding = self.model.get_input_embeddings()

    def explain(self, text, label, temperature):
        text = clean_for_toxicity(text)
        encoded = self.tokenizer(text, max_length=self.max_length, truncation=True, return_tensors="pt",
                                 return_offsets_mapping=True)
        ids = encoded["input_ids"]
        attention = encoded["attention_mask"]
        with torch.no_grad():
            inputs = self.embedding(ids)
            baseline = self.embedding(torch.full_like(ids, self.tokenizer.pad_token_id))

        def forward(embeddings, mask):
            return self.model(inputs_embeds=embeddings, attention_mask=mask).logits[:, label] / temperature

        values, delta = IntegratedGradients(forward).attribute(
            inputs, baselines=baseline, additional_forward_args=(attention,),
            n_steps=50, internal_batch_size=4, return_convergence_delta=True,
        )
        contributions = values.sum(dim=-1)[0].detach()
        spans = encoded["offset_mapping"][0].tolist()
        items = [{"feature": text[start:end], "start": start, "end": end, "contribution": float(value)}
                 for (start, end), value in zip(spans, contributions) if end > start]
        items.sort(key=lambda item: -abs(item["contribution"]))
        return {"method": "integrated_gradients", "reference": "all_padding_embeddings",
                "offsets": "normalized_text", "convergence_delta": float(delta[0]), "features": items[:8]}
