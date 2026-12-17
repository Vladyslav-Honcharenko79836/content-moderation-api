"""Load trusted local artifacts and produce a common result across modalities."""

import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import joblib

from src.calibration import probabilities
from src.linear import JIGSAW_LABELS, attribution
from src.neural_text import NeuralToxicity
from src.ocr import OCR
from src.policy import IMAGE_MAP, TEXT_MAP, Score, decision_for
from src.spam_model import freeze_spam_selection
from src.vision import ImageModel, decode_image

LOGGER = logging.getLogger("moderation")
MAX_TEXT_LENGTH = 4096


def load_artifact(path, kind):
    if not path.is_file():
        return None
    data = joblib.load(path)
    if data["kind"] != kind:
        raise ValueError(f"Incorrect artifact version for {path.name}")
    return data


class ModerationService:
    def __init__(self, models_dir, ocr_engine, ocr_languages, threads=1, integrated_gradients=False):
        path = Path(models_dir)
        self.spam = load_artifact(path / "spam_release.joblib", "spam-v1")
        if self.spam:
            freeze_spam_selection(self.spam["model"])
        self.jigsaw = load_artifact(path / "jigsaw_linear.joblib", "jigsaw-linear-v1")
        self.multilingual = load_artifact(path / "textdetox_linear.joblib", "textdetox-linear-v1")
        self.neural = self._initialize(
            "distilbert", lambda: NeuralToxicity(path / "toxicity", threads)
        ) if (path / "toxicity" / "moderation.json").is_file() else None
        self.token_explainer = None
        if self.neural and integrated_gradients:
            from src.integrated_gradients import TokenExplainer
            self.token_explainer = self._initialize(
                "integrated_gradients",
                lambda: TokenExplainer(path / "toxicity", self.neural.config["max_length"]),
            )
        self.image = self._initialize("clip", lambda: ImageModel(path / "clip", threads))
        self.ocr = self._initialize("ocr", lambda: OCR(ocr_engine, path / "easyocr", ocr_languages))
        self.spam_names = self.spam["model"].named_steps["features"].get_feature_names_out() if self.spam else None
        self.jigsaw_names = self.jigsaw["features"].get_feature_names_out() if self.jigsaw else None
        self.multilingual_names = (
            self.multilingual["model"].named_steps["features"].get_feature_names_out()
            if self.multilingual else None
        )

    @staticmethod
    def _initialize(name, create):
        try:
            return create()
        except Exception as error:
            LOGGER.warning("component_unavailable name=%s type=%s", name, type(error).__name__)
            return None

    def health(self):
        return {
            "spam": self.spam is not None,
            "toxicity": "distilbert" if self.neural else ("linear" if self.jigsaw else "unavailable"),
            "multilingual": self.multilingual is not None or self.neural is not None,
            "image": ("trained" if self.image.weights is not None else "zero_shot") if self.image else "unavailable",
            "ocr": self.ocr.engine if self.ocr else "unavailable",
        }

    @staticmethod
    def _add(scores, category, label, score, threshold, kind, source):
        scores.setdefault(category, []).append(Score(source=source, native_label=label,
                                                      score=float(score), threshold=float(threshold),
                                                      score_type=kind))

    def text_scores(self, text, source, scores, explain):
        missing, explanations = [], {}
        if self.spam:
            data = self.spam
            model = data["model"]
            feature_space = model.named_steps["features"]
            features = feature_space.transform([text])
            classifier = model.named_steps["clf"]
            score = probabilities(classifier.decision_function(features)[0], data["temperature"])
            self._add(scores, "spam_scam", "spam", score, data["threshold"], "temperature_scaled", source + ":spam")
            if explain:
                explanations["spam_scam"] = attribution(features, self.spam_names, classifier, data["temperature"],
                                                        background=data.get("background"))
        else:
            missing.append("spam")

        if self.neural:
            config = self.neural.config
            logits = self.neural.logits([text])[0]
            for index, (label, logit) in enumerate(zip(config["labels"], logits, strict=True)):
                value = probabilities(logit, config["temperatures"][label])
                self._add(scores, TEXT_MAP[label], label, value, config["thresholds"][label],
                          "temperature_scaled", source + ":distilbert")
                if explain and self.token_explainer and value >= config["thresholds"][label]:
                    explanations[TEXT_MAP[label]] = self.token_explainer.explain(
                        text, index, config["temperatures"][label]
                    )
        elif self.jigsaw:
            data = self.jigsaw
            features = data["features"].transform([text])
            for label in JIGSAW_LABELS:
                classifier = data["classifiers"][label]
                temperature = data["temperatures"][label]
                score = probabilities(classifier.decision_function(features)[0], temperature)
                self._add(scores, TEXT_MAP[label], label, score, data["thresholds"][label],
                          "temperature_scaled", source + ":jigsaw")
                if explain:
                    explanations[TEXT_MAP[label]] = attribution(features, self.jigsaw_names, classifier, temperature)
        else:
            missing.append("toxicity")

        if self.multilingual:
            data = self.multilingual
            model = data["model"]
            features = model.named_steps["features"].transform([text])
            classifier = model.named_steps["clf"]
            score = probabilities(classifier.decision_function(features)[0], data["temperature"])
            self._add(scores, "toxicity", "toxic", score, data["threshold"], "temperature_scaled",
                      source + ":textdetox")
            evidence = scores["toxicity"]
            if explain and evidence[-1].score == max(item.score for item in evidence):
                explanations["toxicity"] = attribution(features, self.multilingual_names, classifier,
                                                       data["temperature"])
        return missing, explanations

    def _response(self, policy, scores, missing, explanations, ocr, started):
        action, triggered, provisional = decision_for(policy, scores, missing)
        return {
            "action": action,
            "triggered_categories": triggered,
            "provisional_categories": provisional,
            "scores": {category: {
                "score": max(item.score for item in items),
                "enabled": category in policy.enabled,
                "evidence": [item.model_dump() | {"threshold": policy.thresholds.get(category, item.threshold)}
                             for item in items],
            } for category, items in scores.items()},
            "unavailable_checks": sorted(set(missing)),
            "explanations": explanations,
            "ocr": ocr,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
        }

    def moderate_text(self, text, policy, explain):
        started = perf_counter()
        scores = {}
        missing, explanations = self.text_scores(text, "text", scores, explain)
        return self._response(policy, scores, missing, explanations, None, started)

    def moderate_image(self, image_bytes, policy, explain):
        started = perf_counter()
        image = decode_image(image_bytes)
        scores, missing, explanations, ocr_output = {}, [], {}, None
        if self.image:
            raw, kind, thresholds = self.image.score(image)
            if kind == "zero_shot" and policy.enabled.intersection(IMAGE_MAP.values()):
                missing.append("calibrated_image_head")
            for label, value in raw.items():
                self._add(scores, IMAGE_MAP[label], label, value, thresholds.get(label, 0.65), kind, "image:clip")
        elif policy.enabled.intersection(IMAGE_MAP.values()):
            missing.append("image")
        if self.ocr:
            try:
                result = self.ocr.read(image)
            except Exception as error:
                LOGGER.warning("ocr_request_failed type=%s", type(error).__name__)
                missing.append("ocr")
            else:
                text = result.text[:MAX_TEXT_LENGTH]
                ocr_output = {"status": "text" if text else "empty", "truncated": len(result.text) > len(text)}
                if text:
                    failures, explanations = self.text_scores(text, "ocr", scores, explain)
                    missing.extend(failures)
                    if explain:
                        ocr_output.update(text=text, spans=[asdict(span) for span in result.spans[:150]],
                                          coordinates=result.unit, coordinate_image_size=result.image_size)
        else:
            missing.append("ocr")
        return self._response(policy, scores, missing, explanations, ocr_output, started)
