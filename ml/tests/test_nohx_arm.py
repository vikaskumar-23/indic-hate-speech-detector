from indic_hate_ml.nohx_arm import judge, median_run


def arm(en=0.81, hi=0.88, mr=0.90, bn=0.90, rom=0.91, short=7.0):
    return {
        "english_original_rows": en,
        "hi": hi,
        "mr": mr,
        "bn": bn,
        "rom": rom,
        "short_normal_flagged_pct": short,
    }


def test_passes_only_when_english_is_back_and_nothing_else_slips():
    v2, syn = arm(en=0.810, rom=0.76, short=11.0), arm(en=0.801, rom=0.91, short=7.0)
    assert judge(v2, syn, arm(en=0.812, rom=0.905, short=7.8))["passes"]
    assert not judge(v2, syn, arm(en=0.808))["passes"]  # English still below v2
    assert not judge(v2, syn, arm(en=0.812, rom=0.89))["passes"]  # romanised fell 0.02
    assert not judge(v2, syn, arm(en=0.812, short=8.5))["passes"]  # short flags +1.5 points


def test_the_finalist_is_the_median_run():
    def scores(x):
        return {
            "english_original_rows": x,
            "macro_f1_by_group": {g: x for g in ("hi", "mr", "bn", "rom")},
        }

    assert median_run({"s1": scores(0.80), "s2": scores(0.82), "s3": scores(0.81)}) == "s3"
