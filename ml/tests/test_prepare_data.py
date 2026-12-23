import pandas as pd
import pytest
from indic_hate_ml.prepare_data import assign_split, dedupe, naive_split_leakage
from indic_hate_ml.sources import constraint_label, macd_label
from indic_text import clean_text, match_key


def _frame(rows: list[tuple[str, int, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["raw", "label", "language"])
    df["text"] = df["raw"].map(clean_text)
    df["key"] = df["raw"].map(match_key)
    return df


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ("non-hostile", 0),
        ("hate", 1),
        ("offensive", 1),
        ("hate,offensive", 1),
        ("defamation,fake,hate", 1),
        ("fake", None),
        ("defamation", None),
        ("defamation,fake", None),
    ],
)
def test_constraint_label_keeps_only_hate_or_offensive(tags: str, expected: int | None) -> None:
    assert constraint_label(tags) == expected


def test_macd_label_is_inverted() -> None:
    # MACD uses 0 for abusive and 1 for non-abusive.
    assert macd_label(0) == 1
    assert macd_label(1) == 0


def test_dedupe_counts_exact_and_normalised_duplicates() -> None:
    df = _frame(
        [
            ("you are vermin", 1, "en"),
            ("you are vermin", 1, "en"),
            ("You are VERMIN!!", 1, "en"),
            ("nice match today", 0, "en"),
        ]
    )
    out, stats = dedupe(df)
    assert len(out) == 2
    assert stats == {
        "exact_duplicate_rows": 1,
        "normalised_duplicate_rows": 1,
        "conflicting_groups": 0,
        "conflicting_rows": 0,
    }


def test_dedupe_drops_every_row_of_a_group_with_conflicting_labels() -> None:
    df = _frame([("तू कोण आहेस", 1, "mr"), ("तू कोण आहेस?", 0, "mr"), ("छान", 0, "mr")])
    out, stats = dedupe(df)
    assert out["text"].tolist() == ["छान"]
    assert stats["conflicting_groups"] == 1
    assert stats["conflicting_rows"] == 2


def test_assign_split_is_deterministic_and_salted() -> None:
    keys = [f"comment number {chr(97 + i % 26)} {i}" for i in range(4000)]
    first = [assign_split(k, salt="s1") for k in keys]
    assert first == [assign_split(k, salt="s1") for k in keys]
    assert first != [assign_split(k, salt="s2") for k in keys]
    shares = pd.Series(first).value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.8, abs=0.03)
    assert shares["val"] == pytest.approx(0.1, abs=0.02)
    assert shares["test"] == pytest.approx(0.1, abs=0.02)


def test_naive_split_leakage_counts_test_rows_seen_in_train() -> None:
    unique = [(f"unique {i} x{'y' * i}", i % 2, "en") for i in range(50)]
    rows = [("same text", 1, "en")] * 50 + unique
    leak = naive_split_leakage(_frame(rows), seed=0)
    assert leak["test_rows"] > 0
    assert leak["exact_in_train"] >= 1
    assert leak["exact_in_train"] + leak["normalised_in_train"] <= leak["test_rows"]


def test_build_splits_keeps_every_copy_of_a_text_in_one_split() -> None:
    from indic_hate_ml.prepare_data import build_splits

    rows = []
    for i in range(300):
        text = f"comment {'x' * (i % 97)} number {chr(97 + i % 26)}{chr(97 + i // 26 % 26)}"
        rows += [(text, i % 2, "en", "s"), (text.upper() + "!!", i % 2, "en", "s")]
    rows += [("12345 !!", 1, "en", "s"), ("https://only.a/link", 0, "en", "s")]
    df = pd.DataFrame(rows, columns=["raw", "label", "language", "source"])
    out, report = build_splits(df)
    assert report["empty_after_cleaning"] == {"en": 2}
    assert out["key"].is_unique
    assert out["id"].is_unique
    assert set(out["split"]) <= {"train", "val", "test"}
    assert report["duplicates"]["normalised_duplicate_rows"] > 0
