"""Fine-tune a multilingual encoder as a binary hate/offensive classifier.

    uv run python -m indic_hate_ml.train --model muril --data v2

Keeps the checkpoint with the best validation macro-F1, logs the run to MLflow,
saves the model to ``ml/artifacts/models/<run>/`` and writes validation and test
probabilities for ``evaluate.py``.
"""

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, SequentialSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)

from indic_hate_ml.gpu_lock import gpu_lock
from indic_hate_ml.inference import batched_probs
from indic_hate_ml.metrics import SELECTION_RULE, binary_report, selection_score
from indic_hate_ml.paths import ARTIFACTS_DIR, MODELS_DIR
from indic_hate_ml.predictions import eval_splits, load_split, save_predictions
from indic_hate_ml.tracking import setup_mlflow

MODELS = {"muril": "google/muril-base-cased", "xlmr": "FacebookAI/xlm-roberta-base"}
ID2LABEL = {0: "not_hate", 1: "hate"}


class EncodedDataset(Dataset):
    def __init__(
        self,
        encodings: dict[str, list[list[int]]],
        labels: list[int],
        weights: list[float] | None = None,
    ) -> None:
        self.encodings = encodings
        self.labels = labels
        self.weights = weights

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, list[int] | int | float]:
        item: dict[str, list[int] | int | float] = {k: v[index] for k, v in self.encodings.items()}
        item["labels"] = self.labels[index]
        if self.weights is not None:
            item["weight"] = self.weights[index]
        return item


def hate_probability(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted[:, 1] / shifted.sum(axis=1)


FOLDS = 5


def fold_of(row_id: str) -> int:
    """Stable fold of a training row, from its id."""
    return int(hashlib.sha1(f"fold:{row_id}".encode()).hexdigest()[:8], 16) % FOLDS


def make_compute_metrics(val_groups: np.ndarray):
    """Validation metrics in dataset order (SequentialEvalTrainer keeps that order), including
    the selection number from metrics.SELECTION_RULE that picks the best checkpoint."""

    def compute_metrics(prediction: EvalPrediction) -> dict[str, float]:
        prob = hate_probability(prediction.predictions)
        report = binary_report(prediction.label_ids, prob, 0.5)
        return {
            "macro_f1": report["macro_f1"],
            "hate_f1": report["hate_f1"],
            "selection": selection_score(prediction.label_ids, prob, val_groups),
        }

    return compute_metrics


class SequentialEvalTrainer(Trainer):
    """Transformers 5 length-groups evaluation batches too when training uses
    group_by_length; evaluation here must keep row order so per-group metrics line up."""

    def _get_eval_sampler(self, eval_dataset):
        return SequentialSampler(eval_dataset) if eval_dataset is not None else None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Cross-entropy with optional per-row weights: the copies of one source comment (for
        example its romanised spellings) share a total weight of about one."""
        weights = inputs.pop("weight", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        losses = torch.nn.functional.cross_entropy(outputs.logits, labels, reduction="none")
        if weights is None:
            loss = losses.mean()
        else:
            weights = weights.to(losses.dtype)
            loss = (losses * weights).sum() / weights.sum()
        return (loss, outputs) if return_outputs else loss


def split_probabilities(
    model: torch.nn.Module, tokenizer: PreTrainedTokenizerBase, frame: pd.DataFrame, max_len: int
) -> pd.DataFrame:
    """P(hate) for every row of a split, as `id, prob`, in the split's own row order.

    Not `Trainer.predict`: with `train_sampling_strategy="group_by_length"`, Transformers 5
    also length-groups prediction batches, so its output rows no longer match the input rows.
    """
    probs = batched_probs(model, tokenizer, frame["text"].tolist(), batch_size=64, max_len=max_len)
    return frame[["id"]].assign(prob=probs)


def resumable(checkpoint_dir: Path, run_args: dict) -> bool:
    """True when a checkpoint from a run with the same arguments exists. A checkpoint from
    different arguments would resume the old optimizer and schedule, so refuse it."""
    args_file = checkpoint_dir / "run_args.json"
    wanted = json.dumps(run_args, sort_keys=True, default=str)
    if any(checkpoint_dir.glob("checkpoint-*/trainer_state.json")):
        if args_file.exists() and args_file.read_text("utf-8") != wanted:
            raise SystemExit(
                f"{checkpoint_dir} holds a checkpoint from different arguments; "
                "delete it to start over."
            )
        return True
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args_file.write_text(wanted, "utf-8")
    return False


def check_against_trainer(recomputed: float, trainer_best: float, tolerance: float = 0.005) -> None:
    """Fail if the saved validation predictions do not reproduce the Trainer's own score."""
    if abs(recomputed - trainer_best) > tolerance:
        raise RuntimeError(
            f"Validation macro-F1 from saved predictions ({recomputed:.4f}) does not match "
            f"the Trainer's best metric ({trainer_best:.4f}); predictions may be misaligned."
        )


def training_options(args: argparse.Namespace, run: str, train_rows: int) -> dict:
    steps_per_epoch = math.ceil(train_rows / (args.batch_size * args.grad_accum))
    twice_per_epoch = max(1, steps_per_epoch // 2)  # a tiny --limit has one step per epoch
    return {
        "output_dir": str(ARTIFACTS_DIR / "checkpoints" / run),
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": 0.01,
        "warmup_steps": 0.06,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": 64,
        "gradient_accumulation_steps": args.grad_accum,
        "fp16": True,
        "train_sampling_strategy": "group_by_length",
        # By default the Trainer drops every column the model's forward does not name, and with it
        # the row weights that compute_loss needs.
        "remove_unused_columns": False,
        "eval_strategy": "steps",
        "eval_steps": twice_per_epoch,
        # Full checkpoints (with optimizer state) at every evaluation, keeping the best and the
        # latest, so a run cut off by a restart resumes where it stopped.
        "save_strategy": "steps",
        "save_steps": twice_per_epoch,
        "save_total_limit": 2,
        "metric_for_best_model": "selection",
        "greater_is_better": True,
        "load_best_model_at_end": True,
        "logging_steps": 100,
        "report_to": ["mlflow"],
        "run_name": run,
        "seed": args.seed,
        "dataloader_num_workers": 0,
    }


def train(args: argparse.Namespace) -> None:
    run = args.run_name or f"{args.model}-{args.data}"
    set_seed(args.seed)
    model_name = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    frames = {"train": load_split(args.data, "train"), **eval_splits(args.data)}
    if args.fold is not None:
        # Out-of-fold run for the doubtful-label search: train without one fifth of the training
        # split and score that fifth (English, Hindi and romanised rows only).
        train = frames["train"]
        in_fold = train["id"].map(fold_of) == args.fold
        held = train[in_fold & train["language"].isin(["en", "hi", "rom"])]
        frames = {"train": train[~in_fold], "val": frames["val"], "oof": held}
    if args.limit:  # smoke tests only: a small random sample of every split
        frames = {k: v.sample(min(args.limit, len(v)), random_state=0) for k, v in frames.items()}
    datasets = {
        split: EncodedDataset(
            dict(tokenizer(df["text"].tolist(), truncation=True, max_length=args.max_len)),
            df["label"].tolist(),
            df["weight"].tolist() if split == "train" and "weight" in df else None,
        )
        for split, df in frames.items()
        if split in ("train", "val")
    }
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id={v: k for k, v in ID2LABEL.items()},
        # Transformers 5 swaps in Hub kernels when available; keep the stock modules.
        use_kernels=False,
    )
    # The token embedding matrix is most of each model's parameters (151M of 237M
    # for MuRIL); freezing it saves ~2 GB of gradient and Adam state on a 6 GB GPU.
    model.base_model.embeddings.word_embeddings.weight.requires_grad_(args.train_embeddings)
    checkpoint_dir = ARTIFACTS_DIR / "checkpoints" / run
    training_args = TrainingArguments(**training_options(args, run, len(datasets["train"])))
    # Downloads and tokenisation happen above, so the shared GPU is held only while training.
    with gpu_lock():
        setup_mlflow()
        with mlflow.start_run(run_name=run) as active_run:
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "data_version": args.data,
                    "frozen_word_embeddings": not args.train_embeddings,
                }
            )
            trainer = SequentialEvalTrainer(
                model=model,
                args=training_args,
                train_dataset=datasets["train"],
                eval_dataset=datasets["val"],
                processing_class=tokenizer,
                data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
                compute_metrics=make_compute_metrics(frames["val"]["language"].to_numpy()),
            )
            started = time.monotonic()
            resume = resumable(checkpoint_dir, vars(args))
            trainer.train(resume_from_checkpoint=resume or None)
            train_seconds = time.monotonic() - started
            probs = {
                split: split_probabilities(trainer.model, tokenizer, frames[split], args.max_len)
                for split in frames
                if split != "train"
            }
            val_score = selection_score(
                frames["val"]["label"].to_numpy(),
                probs["val"]["prob"].to_numpy(),
                frames["val"]["language"].to_numpy(),
            )
            check_against_trainer(val_score, trainer.state.best_metric)
            trainer.save_model(str(MODELS_DIR / run))
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            mlflow.log_metrics({"train_seconds": train_seconds, "peak_gpu_memory_gb": peak_gb})
            save_predictions(
                run,
                {
                    "run": run,
                    "kind": "transformer",
                    "model": model_name,
                    "data_version": args.data,
                    "mlflow_run_id": active_run.info.run_id,
                    "best_val_selection_at_0.5": trainer.state.best_metric,
                    "selection_rule": SELECTION_RULE,
                    "train_seconds": round(train_seconds),
                    "peak_gpu_memory_gb": round(peak_gb, 2),
                    "params": {k: v for k, v in vars(args).items() if k not in ("model", "data")},
                    "gpu": torch.cuda.get_device_name(0),
                },
                probs,
            )
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--data", required=True, help="a folder in ml/data/processed, e.g. v2")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", help="default: <model>-<data>")
    parser.add_argument("--train-embeddings", action="store_true", help="unfreeze word embeddings")
    parser.add_argument("--limit", type=int, help="rows per split, for smoke tests only")
    parser.add_argument("--fold", type=int, choices=range(FOLDS), help="out-of-fold run")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
