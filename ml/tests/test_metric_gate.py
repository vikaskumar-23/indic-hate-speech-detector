from indic_hate_ml.metric_gate import compare


def _report(overall: float, by_language: dict[str, float], primary: str = "muril-v2") -> dict:
    return {
        "primary_model": primary,
        "models": {
            primary: {
                "test": {
                    "overall": {"macro_f1": overall},
                    "by_language": {k: {"macro_f1": v} for k, v in by_language.items()},
                }
            }
        },
    }


BASE = _report(0.90, {"en": 0.85, "hi": 0.80})


def test_equal_or_better_reports_pass() -> None:
    assert compare(BASE, BASE) == []
    assert compare(BASE, _report(0.91, {"en": 0.86, "hi": 0.85})) == []


def test_drops_within_one_point_pass() -> None:
    assert compare(BASE, _report(0.891, {"en": 0.841, "hi": 0.791})) == []


def test_overall_drop_fails() -> None:
    failures = compare(BASE, _report(0.88, {"en": 0.85, "hi": 0.80}))
    assert failures == ["overall macro-F1 0.9000 -> 0.8800"]


def test_single_language_drop_fails() -> None:
    failures = compare(BASE, _report(0.90, {"en": 0.85, "hi": 0.78}))
    assert failures == ["hi macro-F1 0.8000 -> 0.7800"]


def test_missing_language_fails() -> None:
    assert compare(BASE, _report(0.90, {"en": 0.85})) == ["hi macro-F1 missing from new report"]


def test_base_without_primary_model_passes() -> None:
    assert compare({"primary_model": "muril-v2", "models": {}}, BASE) == []
