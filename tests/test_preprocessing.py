from src.preprocessing import clean_for_spam, clean_for_toxicity, fix_homoglyphs, remove_invisible
from src.obfuscate import obfuscate_text


def test_fullwidth_letters():
    assert clean_for_spam("ｆｒｅｅ") == "free"


def test_zero_width_removed():
    assert remove_invisible("fr​ee") == "free"


def test_mixed_script_word_is_fixed():
    # "frее" with two Cyrillic "е"
    assert fix_homoglyphs("frее") == "free"


def test_ukrainian_word_not_changed():
    assert fix_homoglyphs("Привіт друже") == "Привіт друже"


def test_leetspeak_and_repeated_letters():
    assert clean_for_spam("fr33 looooser") == "free looser"


def test_normal_numbers_stay():
    assert "2005" in clean_for_spam("final on 21st May 2005")


def test_placeholders():
    out = clean_for_spam("go to www.win-prize.com or mail me at a.b@gmail.com")
    assert "url" in out and "email" in out


def test_toxicity_branch_keeps_case():
    assert clean_for_toxicity("YOU are STUPID") == "YOU are STUPID"


def test_obfuscation_is_undone_mostly():
    text = "win a free prize now"
    obf = obfuscate_text(text, p=1.0, seed=1)
    assert obf != text
    # spaces trick ("f r e e") can't be undone by cleaning, char n-grams handle it
    assert clean_for_spam(obf).replace(" ", "") == text.replace(" ", "")
