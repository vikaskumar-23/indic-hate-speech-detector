import random

import pytest
from indic_hate_ml.romanise import romanise


@pytest.mark.parametrize(
    ("devanagari", "roman"),
    [
        ("मस्त है रे", "mast hai re"),
        ("क्या बात है", "kya baat hai"),
        ("नमस्ते", "namaste"),
        ("कमला", "kamlaa"),
        ("लड़का", "ladkaa"),
        ("बहुत अच्छा गाना", "bahut accha gaanaa"),
        ("दिल", "dil"),
        ("न", "na"),
        ("ज़िंदगी", "zindagee"),
        ("तुम पागल हो", "tum paagal ho"),
        ("एक", "ek"),
        ("आज", "aaj"),
    ],
)
def test_romanise_writes_hindi_the_way_people_type_it(devanagari: str, roman: str) -> None:
    assert romanise(devanagari) == roman


def test_non_devanagari_text_is_left_alone() -> None:
    assert romanise("hello 123 😂") == "hello 123 😂"


def test_variants_are_reproducible_and_varied() -> None:
    text = "है नहीं बहुत अच्छा"
    spellings = {romanise(text, random.Random(seed)) for seed in range(30)}
    assert len(spellings) > 3
    assert romanise(text, random.Random(5)) == romanise(text, random.Random(5))


def test_a_stray_vowel_sign_after_a_vowel_is_romanised_not_left_in_devanagari():
    out = romanise("अा")  # a vowel sign typed after a full vowel, common in scraped text
    assert out.isascii()
