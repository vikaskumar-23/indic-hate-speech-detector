import pandas as pd
from indic_hate_ml.prepare_v3 import clean_train


def test_clean_train_applies_the_authors_labels_and_drops_the_other_doubtful_rows(tmp_path):
    pd.DataFrame(
        {
            "id": ["d1", "d2", "r1", "u1"],
            "reviewer_label": ["normal", "hateful", "normal", "unsure"],
        }
    ).to_csv(tmp_path / "review_answers_doubtful-1.csv", index=False)
    pd.DataFrame({"id": ["d1", "d2", "u1", "d3"]}).to_csv(
        tmp_path / "doubtful_all.csv", index=False
    )
    train = pd.DataFrame({"id": ["d1", "d2", "r1", "u1", "d3", "ok"], "label": [1, 0, 0, 1, 1, 1]})
    out = clean_train(train, labels_dir=tmp_path).set_index("id")["label"].to_dict()
    # d1 flipped to normal, d2 to hateful, r1 kept; unsure u1 and unreviewed doubtful d3 dropped
    assert out == {"d1": 0, "d2": 1, "r1": 0, "ok": 1}
