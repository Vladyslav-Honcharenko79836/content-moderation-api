"""
Builds the obfuscated robustness set (section 4.1): random homoglyph swaps,
leetspeak, extra spaces and zero-width characters.
Only made from TEST messages, never used for training.
"""

import random

from src.preprocessing import LAT_TO_CYR

LEET_REVERSE = {"o": "0", "i": "1", "e": "3", "a": "4", "s": "5", "t": "7"}


def obfuscate_word(word, rng):
    trick = rng.choice(["homoglyph", "leet", "spaces", "zero_width"])
    if trick == "homoglyph":
        return "".join(LAT_TO_CYR.get(c, c) if rng.random() < 0.5 else c for c in word)
    if trick == "leet":
        return "".join(LEET_REVERSE.get(c, c) if rng.random() < 0.5 else c for c in word)
    if trick == "spaces" and len(word) > 3:
        return " ".join(word)
    # zero width space inside the word
    pos = rng.randint(1, max(1, len(word) - 1))
    return word[:pos] + "​" + word[pos:]


def obfuscate_text(text, p=0.3, seed=None):
    rng = random.Random(seed)
    words = text.split(" ")
    out = [obfuscate_word(w, rng) if len(w) > 2 and rng.random() < p else w for w in words]
    return " ".join(out)
