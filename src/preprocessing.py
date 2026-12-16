"""
Text preprocessing (Table 6 in our Proposed Solution document).

Shared cleaning steps for all text:
  1. Unicode NFKC normalisation
  2. remove zero-width and control characters
  3. mixed-script homoglyph mapping (Latin / Cyrillic)
  4. leetspeak + repeated letters fix
  5. placeholders for URLs, e-mails, phones, long numbers

Lowercasing is done only in the spam branch (DistilBERT keeps CAPS).
"""

import re
import unicodedata

# zero-width space, zero-width non-joiner, zero-width joiner, word joiner, BOM, soft hyphen
ZERO_WIDTH = ["​", "‌", "‍", "⁠", "﻿", "­"]

# Cyrillic letters that look the same as Latin ones
CYR_TO_LAT = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "к": "k", "м": "m", "т": "t", "н": "h",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
}
LAT_TO_CYR = {v: k for k, v in CYR_TO_LAT.items()}

LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(com|net|org|co\.uk|ly|io|ru|ua|pl)\b\S*)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE_RE = re.compile(r"(\+?\d[\d\s-]{8,}\d)")
LONG_NUM_RE = re.compile(r"\b\d{5,}\b")
REPEAT_RE = re.compile(r"(.)\1{2,}")  # 3 or more same chars


def normalize_unicode(text):
    # NFKC turns "ｆｒｅｅ" into "free", ligatures into normal letters, etc.
    return unicodedata.normalize("NFKC", text)


def remove_invisible(text):
    for ch in ZERO_WIDTH:
        text = text.replace(ch, "")
    # remove other control chars but keep \n and \t
    return "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")


def _is_cyrillic(ch):
    return "CYRILLIC" in unicodedata.name(ch, "")


def _is_latin(ch):
    return "LATIN" in unicodedata.name(ch, "")


def fix_homoglyphs(text):
    """Map a word that mixes Latin and Cyrillic letters to one script.
    The script with more letters in the word wins. Pure Ukrainian or pure
    English words are not changed."""
    words = text.split(" ")
    out = []
    for w in words:
        n_lat = sum(_is_latin(c) for c in w)
        n_cyr = sum(_is_cyrillic(c) for c in w)
        if n_lat > 0 and n_cyr > 0:
            if n_lat >= n_cyr:
                w = "".join(CYR_TO_LAT.get(c, c) for c in w)
            else:
                w = "".join(LAT_TO_CYR.get(c, c) for c in w)
        out.append(w)
    return " ".join(out)


def fix_leetspeak(text):
    """fr33 -> free. Only tokens that have letters AND leet symbols are
    changed, so normal numbers like 2005 or 87121 stay the same."""
    tokens = text.split(" ")
    out = []
    for tok in tokens:
        has_letter = any(c.isalpha() for c in tok)
        has_leet = any(c in LEET for c in tok)
        # e-mails and links are already replaced by placeholders at this point
        if has_letter and has_leet:
            tok = "".join(LEET.get(c, c) for c in tok)
        out.append(tok)
    text = " ".join(out)
    # looooser -> looser (keep 2 letters, like in the document)
    text = REPEAT_RE.sub(r"\1\1", text)
    return text


def add_placeholders(text):
    # e-mail first, otherwise the URL regex eats "gmail.com" from the address
    text = EMAIL_RE.sub(" EMAIL ", text)
    text = URL_RE.sub(" URL ", text)
    text = PHONE_RE.sub(" PHONE ", text)
    text = LONG_NUM_RE.sub(" NUMBER ", text)
    return re.sub(r"\s+", " ", text).strip()


def deobfuscate(text):
    """Steps 1-4 (shared for both branches). Placeholders are added later,
    because the hand-made spam features need the original URLs and digits."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = normalize_unicode(text)
    text = remove_invisible(text)
    text = fix_homoglyphs(text)
    return text


def clean_for_spam(text):
    """Branch B (spam model): shared cleaning + placeholders + lowercase."""
    text = deobfuscate(text)
    text = add_placeholders(text)
    text = fix_leetspeak(text)
    return text.lower()


def clean_for_toxicity(text):
    """Branch A (DistilBERT): shared cleaning + placeholders, case is kept."""
    text = deobfuscate(text)
    text = add_placeholders(text)
    text = fix_leetspeak(text)
    return text
