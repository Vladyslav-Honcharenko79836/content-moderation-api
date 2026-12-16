"""
Hand-made features for the spam model (section 4.4):
number of URLs, digit ratio, uppercase ratio, number of currency and
percent signs, message length and number of "!".
They are scaled with z-score later (Eq. 1) using StandardScaler.
"""

import re
import numpy as np

from src.preprocessing import deobfuscate, URL_RE

FEATURE_NAMES = ["n_urls", "digit_ratio", "upper_ratio", "n_money", "length", "n_excl"]


def handmade_features(texts):
    rows = []
    for t in texts:
        t = deobfuscate(t)
        n = max(len(t), 1)
        n_urls = len(URL_RE.findall(t))
        digit_ratio = sum(c.isdigit() for c in t) / n
        letters = [c for c in t if c.isalpha()]
        upper_ratio = sum(c.isupper() for c in letters) / max(len(letters), 1)
        n_money = len(re.findall(r"[£$€%]|zł|pln", t, flags=re.I))
        n_excl = t.count("!")
        rows.append([n_urls, digit_ratio, upper_ratio, n_money, len(t), n_excl])
    return np.array(rows, dtype=float)


def handmade_feature_names(transformer, input_features):
    # needed so that get_feature_names_out() works inside the pipeline
    return np.array(FEATURE_NAMES)
