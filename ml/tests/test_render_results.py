import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "render_results.py"
spec = importlib.util.spec_from_file_location("render_results", SCRIPT)
render_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_results)


def test_flagged_share_is_rounded_as_the_site_rounds_it() -> None:
    path = Path(__file__).with_name("latin_cutoff_reference.json")
    report = json.loads(path.read_text("utf-8"))
    # 228 of 2,981 normal comments is 7.648%; the report holds 7.65, which must not become 7.7
    assert report["finalists"]["xlmr"]["groups"]["romanised"]["normal_flagged_pct"] == 7.65
    assert "28.8% → 7.6%" in render_results.golive(report)


def test_data_block_says_who_checked_the_english_comments() -> None:
    split = {  # the numbers of ml/reports/data/split_report_v2.json
        "final_rows": {"en": {"0": 7494, "1": 7498}},
        "split_totals": {"train": 90624, "val": 11499, "test": 11281},
        "duplicates": {
            "exact_duplicate_rows": 580,
            "normalised_duplicate_rows": 699,
            "conflicting_groups": 88,
        },
        "naive_split_counterfactual": {"exact_in_train": 97, "normalised_in_train": 106},
    }
    assert "checked all 14,992 English comments" in render_results.data_table(split)
