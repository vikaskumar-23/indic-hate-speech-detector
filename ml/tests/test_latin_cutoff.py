import numpy as np
from indic_hate_ml.latin_cutoff import choose, cutoffs


def test_the_lowest_step_within_the_limit_is_chosen():
    flagged = {0.2: 13.7, 0.25: 13.1, 0.3: 12.2}
    assert choose(flagged, limit=13.3) == 0.25


def test_only_rows_in_english_letters_get_the_lower_cut_off():
    texts = ["get out", "निकल जाओ", "চলে যাও", "nikal jao"]
    assert np.array_equal(cutoffs(texts, 0.6, 0.25), [0.25, 0.6, 0.6, 0.25])
