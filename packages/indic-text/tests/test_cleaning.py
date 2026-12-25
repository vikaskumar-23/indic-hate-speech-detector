import re
import unicodedata

import pytest
from indic_text import clean_text, has_letters, match_key

HINDI = "नमस्ते दुनिया, आप कैसे हैं?"
MARATHI = "तू कोण आहेस? मला माहित नाही."
BENGALI = "আমি তোমাকে ভালোবাসি।"
VOWEL_SIGN_CATEGORIES = {"Mn", "Mc"}


def _vowel_signs(text: str) -> int:
    return sum(unicodedata.category(ch) in VOWEL_SIGN_CATEGORIES for ch in text)


def test_naive_punctuation_regex_destroys_matras() -> None:
    # The bug this module exists to avoid: \w does not match combining marks.
    naive = re.sub(r"[^\w\s]", "", HINDI)
    assert _vowel_signs(naive) < _vowel_signs(HINDI)


@pytest.mark.parametrize("text", [HINDI, MARATHI, BENGALI])
def test_clean_text_keeps_indic_text_intact(text: str) -> None:
    assert clean_text(text) == text


def test_clean_text_keeps_english_punctuation_and_case() -> None:
    assert clean_text("You are NOT welcome here!") == "You are NOT welcome here!"


def test_clean_text_removes_urls_and_mentions() -> None:
    raw = "@user123 @PawarSpeaks तू कोण https://t.co/abc www.example.com/x"
    assert clean_text(raw) == "तू कोण"


def test_clean_text_unescapes_html_and_collapses_whitespace() -> None:
    assert clean_text("  rock &amp; roll \n\n\t now  ") == "rock & roll now"


def test_clean_text_folds_lookalike_unicode_letters() -> None:
    # Mathematical bold letters are a common filter-evasion trick.
    assert clean_text("𝐢𝐝𝐢𝐨𝐭") == "idiot"  # noqa: RUF001


def test_clean_text_caps_character_runs() -> None:
    assert clean_text("noooooo!!!!!!! 😂😂😂😂😂") == "nooo!!! 😂😂😂"


def test_clean_text_keeps_zero_width_joiners_but_drops_other_invisibles() -> None:
    bengali_with_zwj = "র\u200d্যাব"
    assert clean_text(bengali_with_zwj) == bengali_with_zwj
    assert clean_text("hate\u200bful\ufeff") == "hateful"


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "https://only.a/link", "@only_mention"])
def test_clean_text_can_return_empty(text: str) -> None:
    assert clean_text(text) == ""


def test_match_key_ignores_case_punctuation_digits_and_emoji() -> None:
    assert match_key("Hello!!  WORLD 123 😂") == "hello world"


def test_match_key_keeps_vowel_signs() -> None:
    assert match_key("नमस्ते, दुनिया!!") == "नमस्ते दुनिया"


def test_match_key_matches_digit_stripped_copy_of_a_post() -> None:
    original = "देश के 8 प्रमुख सेक्टर्स में से 7 में गिरावट #News https://t.co/x"
    stripped = "देश के  प्रमुख सेक्टर्स में से  में गिरावट News"
    assert match_key(original) == match_key(stripped)


def test_invisible_characters_cannot_hide_links_or_mentions() -> None:
    assert clean_text("@\u200buser h\u200bttps://x.co/a नमस्ते") == "नमस्ते"


@pytest.mark.parametrize("text", ["hi", "tum pagal ho", HINDI, MARATHI, BENGALI, "ok 👍"])
def test_has_letters_finds_words_in_every_script(text: str) -> None:
    assert has_letters(clean_text(text))


@pytest.mark.parametrize(
    "text", ["", "   ", "😂😂😂", "12345 !!!", "https://example.com/hate", "@someone", "❤️🔥 100%"]
)
def test_has_letters_is_false_when_nothing_is_left_to_judge(text: str) -> None:
    assert not has_letters(clean_text(text))
