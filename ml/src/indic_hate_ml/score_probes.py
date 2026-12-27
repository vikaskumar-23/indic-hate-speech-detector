"""Score serving bundles on the hard probe sets, the romanised test and the reported mistakes.

    uv run python -m indic_hate_ml.score_probes <bundle-dir> [<bundle-dir> ...]

The v3 finalists' reports (finalize_v3.py) score these for the new models only; this scores any
8-bit bundle, the live one included, in exactly the same way: each at its own threshold. Writes
ml/reports/v3/probe_sets_cleaned.json. Light: about 1,500 texts per bundle, CPU only. The older
probe_sets_by_bundle.json and finalist_*.json scored the same texts without the cleaning step.
"""

import argparse
import json
from pathlib import Path

from indic_hate_ml.export_onnx import SCORING_THREADS, onnx_probs, serving_tokenizer, session
from indic_hate_ml.finalize_v3 import REPORTED_MISTAKES, report
from indic_hate_ml.predictions import load_test_file
from indic_hate_ml.select_next import CHAIN_DIR


def score(bundle: Path) -> dict:
    meta = json.loads((bundle / "model_meta.json").read_text("utf-8"))
    tok = serving_tokenizer(bundle / "tokenizer.json", meta["pad_id"], meta["pad_token"])
    sess = session(bundle / "model.onnx", SCORING_THREADS)
    t = meta["threshold"]
    tests = {}
    for key, name in (("probe_sets", "everyday_test"), ("romanised_test", "romanised_test")):
        frame = load_test_file(name)
        prob = onnx_probs(sess, tok, frame["text"].tolist())
        tests[key] = {"all": report(frame, prob, t)}
        for group, sub in frame.groupby("group"):
            tests[key][group] = report(sub, prob[sub.index.to_numpy()], t)
    mistakes = onnx_probs(sess, tok, list(REPORTED_MISTAKES))
    return {
        "threshold": t,
        **tests,
        "reported_mistakes": {
            s: round(float(p), 3) for s, p in zip(REPORTED_MISTAKES, mistakes, strict=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    out = {}
    for bundle in parser.parse_args().bundles:
        version = json.loads((bundle / "model_meta.json").read_text("utf-8"))["version"]
        out[version] = score(bundle)
    path = CHAIN_DIR / "probe_sets_cleaned.json"
    path.write_text(json.dumps(out, indent=2) + "\n", "utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
