"""Zero-shot evaluation of the published CNERG abusive-speech model on our splits.

    uv run python -m indic_hate_ml.eval_cnerg --data v2 [--model-path DIR]

The model predicts Normal/Abusive, not hate/offensive, and may have been trained
on some of the same public datasets, so it is a reference point rather than a
like-for-like competitor. Its threshold is tuned on our validation set like
every other model.
"""

import argparse
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PretrainedConfig

from indic_hate_ml.gpu_lock import gpu_lock
from indic_hate_ml.inference import batched_probs
from indic_hate_ml.predictions import eval_splits, save_predictions

MODEL_ID = "Hate-speech-CNERG/indic-abusive-allInOne-MuRIL"


def run(data: str, model_path: str) -> None:
    name = f"cnerg-{data}"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, use_kernels=False)
    # The checkpoint ships only label2id, which Transformers 5 replaces with LABEL_i names.
    abusive = PretrainedConfig.get_config_dict(model_path)[0]["label2id"]["Abusive"]
    frames = eval_splits(data)
    with gpu_lock():
        model.to("cuda")
        started = time.monotonic()
        probs = {
            split: df[["id"]].assign(
                prob=batched_probs(model, tokenizer, df["text"].tolist(), positive_index=abusive)
            )
            for split, df in frames.items()
        }
        seconds = time.monotonic() - started
        del model
        torch.cuda.empty_cache()
    save_predictions(
        name,
        {
            "run": name,
            "kind": "published",
            "model": MODEL_ID,
            "data_version": data,
            "mlflow_run_id": None,
            "label_note": "Predicts Normal/Abusive; P(Abusive) is used as P(hate).",
            "inference_seconds": round(seconds),
        },
        probs,
    )
    print(f"{name}: scored {sum(len(f) for f in frames.values())} rows in {seconds:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", choices=["v1", "v2"], required=True)
    parser.add_argument("--model-path", default=MODEL_ID, help="Hub id or a local copy")
    args = parser.parse_args()
    run(args.data, args.model_path)


if __name__ == "__main__":
    main()
