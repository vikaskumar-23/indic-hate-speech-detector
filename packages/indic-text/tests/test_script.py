import pytest
from indic_text import detect_script


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("you are a disgrace", "Latin"),
        ("तुम बहुत बुरे हो", "Devanagari"),
        ("तू कोण आहेस", "Devanagari"),
        ("আমি তোমাকে ভালোবাসি", "Bengali"),
        ("yaar तुम बहुत बुरे हो", "Devanagari"),
        ("this is so bad yaar बुरा", "Latin"),
        ("ab कख", "Devanagari"),
        ("ab কখ", "Bengali"),
        ("😂😂 123 !!", "Other"),
        ("", "Other"),
        ("Привет", "Other"),
    ],
)
def test_detect_script(text: str, expected: str) -> None:
    assert detect_script(text) == expected
