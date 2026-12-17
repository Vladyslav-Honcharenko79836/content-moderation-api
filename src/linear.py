"""Word and character representations and exact linear logit attributions."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.preprocessing import clean_for_toxicity


JIGSAW_LABELS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")


def toxicity_features(character=True):
    word = TfidfVectorizer(preprocessor=clean_for_toxicity, ngram_range=(1, 2),
                           min_df=3, max_features=45_000, dtype=np.float64)
    if not character:
        return word
    chars = TfidfVectorizer(preprocessor=clean_for_toxicity, analyzer="char_wb",
                            ngram_range=(3, 5), min_df=4, max_features=55_000, dtype=np.float64)
    return FeatureUnion([("word", word), ("char", chars)])


def binary_toxicity_model(character=True):
    return Pipeline([
        ("features", toxicity_features(character)),
        ("clf", LogisticRegression(solver="liblinear", C=5, max_iter=500)),
    ])


def attribution(features, names, classifier, temperature=1.0, limit=8, background=None):
    """Exact interventional linear SHAP on the scaled logit."""
    vector = features.tocsr()
    coefficients = classifier.coef_[0] / temperature
    baseline = float(classifier.intercept_[0] / temperature)
    if background is None:
        indices = vector.indices
        weights = vector.data * coefficients[indices]
        reference = "zero_feature_vector"
    else:
        indices = np.arange(len(coefficients))
        expected = coefficients * background
        weights = -expected.copy()
        weights[vector.indices] += vector.data * coefficients[vector.indices]
        baseline += float(expected.sum())
        reference = "training_feature_mean"
    ranked = np.argsort(-np.abs(weights), kind="stable")[:limit]
    return {
        "method": "linear_shap",
        "reference": reference,
        "base_logit": baseline,
        "other_contribution": float(weights.sum() - weights[ranked].sum()),
        "features": [{"feature": str(names[indices[i]]), "contribution": float(weights[i])}
                     for i in ranked if weights[i] != 0],
    }
