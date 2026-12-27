from indic_hate_ml.select_next import GRID, choose_arms, choose_finalists, choose_settings


def score(selection, en=0.80, hi=0.87, mr=0.91, bn=0.89, threshold=0.6):
    return {
        "selection": selection,
        "threshold": threshold,
        "english_original_rows": en,
        "macro_f1_by_group": {"hi": hi, "mr": mr, "bn": bn, "en": en, "rom": 0.9},
    }


def phase_a(v3_en=0.80, rom_en=0.80):
    runs = {}
    for model in ("muril", "xlmr"):
        for seed in (1, 2, 3):
            runs[f"a-{model}-v2-s{seed}"] = score(0.82, en=0.81)
            runs[f"a-{model}-v3-s{seed}"] = score(0.877, en=v3_en)
            runs[f"b-{model}-v3rom-s{seed}"] = score(0.878, en=rom_en)
    return runs


def test_an_arm_that_drops_old_english_by_more_than_0_01_fails():
    decision = choose_arms(phase_a(v3_en=0.795, rom_en=0.802))
    assert decision["arms"]["v3"]["passes"] is False  # English -0.015
    assert decision["arms"]["v3-rom"]["passes"] is True  # English -0.008
    assert decision["chosen"] == ["v3-rom"]


def test_when_no_arm_passes_the_best_two_are_tuned_and_flagged():
    decision = choose_arms(phase_a(v3_en=0.79, rom_en=0.79))
    assert decision["rule_passed"] is False
    assert decision["chosen"] == ["v3-rom", "v3"]


def test_best_setting_breaks_ties_with_fewer_epochs_then_lower_lr():
    scores = {
        "c-muril-v3rom-lr3e-05-e4-frz-s1": score(0.880),
        "c-muril-v3rom-lr3e-05-e3-frz-s1": score(0.880),
        "c-muril-v3rom-lr2e-05-e3-frz-s1": score(0.880),
        "c-muril-v3rom-lr5e-05-e3-emb-s1": score(0.870),
    }
    assert choose_settings(scores)["muril"]["setting"] == "c-muril-v3rom-lr2e-05-e3-frz"


def test_the_finalist_is_the_median_seed_not_the_luckiest():
    best = {"muril": {"setting": "c-muril-v3rom-lr2e-05-e3-frz"}}
    scores = {
        f"c-muril-v3rom-lr2e-05-e3-frz-s{s}": score(v) for s, v in ((1, 0.88), (2, 0.86), (3, 0.89))
    }
    assert choose_finalists(scores, best)["muril"]["run"].endswith("-s1")


def test_the_grid_has_twelve_settings():
    assert len(GRID) == 12


def test_prune_deletes_only_finished_runs_outside_the_keep_set(tmp_path, monkeypatch):
    from indic_hate_ml import select_next

    models, preds = tmp_path / "models", tmp_path / "predictions"
    for name in ("c-a-s1", "c-b-s1", "c-running-s1", "a-keep-me"):
        (models / name).mkdir(parents=True)
    for name in ("c-a-s1", "c-b-s1", "a-keep-me"):
        (preds / name).mkdir(parents=True)
        (preds / name / "meta.json").write_text("{}")
    monkeypatch.setattr(select_next, "PREDICTIONS_DIR", preds)
    gone = select_next.prune_models(("c-",), keep={"c-a-s1"}, models_dir=models)
    assert gone == ["c-b-s1"]
    assert sorted(p.name for p in models.iterdir()) == ["a-keep-me", "c-a-s1", "c-running-s1"]


def test_split_gives_the_two_gpu_job_two_runs_of_every_three():
    from indic_hate_ml.select_next import split_lines

    first, second = split_lines([str(i) for i in range(7)])
    assert first == ["0", "1", "3", "4", "6"]
    assert second == ["2", "5"]


def test_clean_must_beat_its_own_arm_for_both_models():
    from indic_hate_ml.select_next import clean_verdict

    runs = phase_a(rom_en=0.805)
    for model, sel in (("muril", 0.881), ("xlmr", 0.876)):
        for seed in (1, 2, 3):
            runs[f"b-{model}-v3clean-s{seed}"] = score(sel, en=0.805)
    verdict = clean_verdict(runs, "v3-rom")
    assert verdict["beats_base"] == {"muril": True, "xlmr": False}
    assert verdict["passes"] is False


def test_the_weighted_arm_is_scored_by_the_same_rule_and_not_mixed_with_the_old_one():
    runs = phase_a(rom_en=0.79)
    for model in ("muril", "xlmr"):
        for seed in (1, 2, 3):
            runs[f"b-{model}-v3romw-s{seed}"] = score(0.879, en=0.805)
    decision = choose_arms(runs, arms=("v3-rom", "v3-romw"))
    assert decision["arms"]["v3-rom"]["models"]["muril"]["seeds"] == 3
    assert decision["arms"]["v3-rom"]["passes"] is False
    assert decision["chosen"] == ["v3-romw"]
