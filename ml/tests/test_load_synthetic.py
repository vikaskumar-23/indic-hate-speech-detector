import pandas as pd
from indic_hate_ml.sources import load_synthetic


def test_unreviewed_rows_keep_the_proposed_label_and_reviewed_rows_the_authors(tmp_path) -> None:
    synthetic = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "text": ["tu pagal hai", "mast hai", "bro is a beast", "kya baat", "teri kahani"],
            "group": [
                "hinglish-offensive",
                "hinglish-normal",
                "english-normal",
                "hinglish-normal",
                "hinglish-normal",
            ],
            "proposed_label": ["hateful", "normal", "normal", "normal", "normal"],
            "seed_id": ["s0100", "s0101", "s0102", "s0103", "s0005"],
        }
    )
    answers = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "reviewer_label": ["normal", "", "unsure", None, ""],
        }
    )
    synthetic.to_csv(tmp_path / "syn.csv", index=False)
    answers.to_csv(tmp_path / "ans.csv", index=False)

    out = load_synthetic(tmp_path / "syn.csv", tmp_path / "ans.csv").set_index("raw")

    assert out.loc["tu pagal hai", "label"] == 0  # the author changed it to normal
    assert out.loc["mast hai", "label"] == 0  # not reviewed: proposed label
    assert out.loc["kya baat", "label"] == 0
    assert "bro is a beast" not in out.index  # unsure is dropped
    assert "teri kahani" not in out.index  # seed s0005 holds a reported mistake
    assert out.loc["mast hai", "language"] == "rom"
