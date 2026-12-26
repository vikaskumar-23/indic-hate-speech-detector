from indic_hate_ml.golive_check import verdict


def side(rom=10.0, short=8.0, en=0.80, hi=0.86, mr=0.89, bn=0.89):
    return {
        "normal_flagged_pct": {"romanised": rom, "short_1_to_5_words": short},
        "v2_test_macro_f1": {"en": en, "hi": hi, "mr": mr, "bn": bn},
    }


def test_passes_when_both_rates_fall_and_no_old_language_drops_more_than_0_01():
    result = verdict(side(), side(rom=5.0, short=6.0, en=0.791))
    assert result["passes"] is True


def test_an_old_language_down_more_than_0_01_is_a_trade_off():
    result = verdict(side(), side(rom=5.0, short=6.0, en=0.785))
    assert result["passes"] is False
    assert result["old_language_change"]["en"] == -0.015


def test_short_comments_must_improve_too():
    assert verdict(side(), side(rom=5.0, short=8.5))["passes"] is False


def test_paired_bootstrap_brackets_a_clear_improvement():
    import numpy as np
    from indic_hate_ml.golive_check import paired_bootstrap

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    old = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1)
    new = np.clip(y * 0.6 + rng.random(400) * 0.4, 0, 1)
    low, high = paired_bootstrap(y, old, 0.5, new, 0.5, n=300)
    assert 0 < low < high


def test_the_report_states_the_rule_itself():
    from indic_hate_ml.golive_check import RULE

    assert RULE.startswith("A v3 model replaces the live one")
    assert "0.01 macro-F1" in RULE
    assert RULE.endswith("trade-off for the author to decide.")
