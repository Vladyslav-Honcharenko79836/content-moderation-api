"""
Spam model (section 4.4, 4.5, Table 7):
TF-IDF word 1-2 grams + char 2-5 grams -> chi2 top-k -> + hand-made features
-> logistic regression (liblinear).

Baselines from Table 10:
  - Multinomial Naive Bayes + TF-IDF
  - word-only TF-IDF + LR (no char n-grams, no de-obfuscation)
"""

import numpy as np

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import clean_for_spam
from src.features import handmade_features, handmade_feature_names


def build_spam_model(C=1.0, k=20000, word_ngrams=(1, 2), char_ngrams=(2, 5), min_df=2):
    # tf-idf part (Eq. 2-3, sublinear_tf off, norm l2 is default)
    tfidf = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=clean_for_spam, analyzer="word",
                                 ngram_range=word_ngrams, min_df=min_df)),
        ("char", TfidfVectorizer(preprocessor=clean_for_spam, analyzer="char_wb",
                                 ngram_range=char_ngrams, min_df=min_df)),
    ])
    # chi2 (Eq. 4) only works on non-negative values, so it is applied
    # to tf-idf only and not to the z-scored features
    text_part = Pipeline([
        ("tfidf", tfidf),
        ("chi2", SelectKBest(chi2, k=k)),
    ])
    handmade_part = Pipeline([
        ("extract", FunctionTransformer(handmade_features, feature_names_out=handmade_feature_names)),
        ("scale", StandardScaler()),  # Eq. 1, fitted on train only
    ])
    features = FeatureUnion([("text", text_part), ("handmade", handmade_part)])

    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(C=C, solver="liblinear", max_iter=1000)),
    ])


def freeze_spam_selection(model):
    """Reuse the fitted chi-square feature order for inference."""
    selector = model.get_params()["features__text__chi2"]
    indices = selector.get_support(indices=True)

    def select_columns(features):
        return features[:, indices]

    def selected_names(_transformer, names):
        return np.asarray(names)[indices]

    model.set_params(
        features__text__chi2=FunctionTransformer(select_columns, feature_names_out=selected_names)
    )


def build_nb_baseline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 1))),
        ("clf", MultinomialNB()),
    ])


def build_word_lr_baseline(C=1.0):
    # no char n-grams and no de-obfuscation, only lowercase
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)),
        ("clf", LogisticRegression(C=C, solver="liblinear", max_iter=1000)),
    ])
