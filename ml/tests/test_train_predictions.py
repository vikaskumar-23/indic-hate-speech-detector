"""Regression test: saved predictions must line up with the rows they belong to.

Transformers 5 also applies `train_sampling_strategy="group_by_length"` to evaluation
and prediction, so `Trainer.predict` returns rows in length-grouped order. Pairing that
output with the split's ids in file order silently scrambled every saved prediction.
Needs the `train` extra (PyTorch, Transformers); skipped in CI.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from indic_hate_ml.metrics import selection_score  # noqa: E402
from indic_hate_ml.train import (  # noqa: E402
    EncodedDataset,
    SequentialEvalTrainer,
    check_against_trainer,
    make_compute_metrics,
    resumable,
    split_probabilities,
    training_options,
)

WORDS = ["alpha", "beta", "gamma", "delta", "omega", "kappa", "sigma", "theta"]


class LengthModel(torch.nn.Module):
    """P(hate) grows with the number of real tokens, so any reordering of rows by length
    shows up as wrong probabilities. (A randomly initialised tiny BERT is useless here: its
    outputs are almost constant, so a scrambled order still passes.)"""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        score = attention_mask.sum(dim=1).float() * self.scale - 3
        logits = torch.stack([torch.zeros_like(score), score], dim=1)
        loss = torch.nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return transformers.modeling_outputs.SequenceClassifierOutput(loss=loss, logits=logits)


def test_split_probabilities_follow_input_order(tmp_path: Path) -> None:
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(WORDS, size=rng.integers(1, 30))) for _ in range(48)]
    frame = pd.DataFrame({"id": [f"row{i}" for i in range(48)], "text": texts})
    encodings = tokenizer(texts, truncation=True, max_length=64)
    trainer = transformers.Trainer(
        model=LengthModel(),
        args=transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"),
            per_device_eval_batch_size=4,
            train_sampling_strategy="group_by_length",
            use_cpu=True,
            report_to=[],
        ),
        processing_class=tokenizer,
        data_collator=transformers.DataCollatorWithPadding(tokenizer),
    )

    got = split_probabilities(trainer.model, tokenizer, frame, max_len=64)

    lengths = np.array([len(ids) for ids in encodings["input_ids"]])
    expected = 1 / (1 + np.exp(-(lengths * 0.2 - 3)))
    assert got["id"].tolist() == frame["id"].tolist()
    assert got["prob"].to_numpy() == pytest.approx(expected, abs=1e-4)


def test_evaluation_keeps_row_order_so_group_metrics_line_up(tmp_path: Path) -> None:
    # Per-group validation metrics pair predictions with a group array in dataset order.
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    rng = np.random.default_rng(1)
    texts = [" ".join(rng.choice(WORDS, size=rng.integers(1, 30))) for _ in range(40)]
    encodings = dict(tokenizer(texts, truncation=True, max_length=64))
    dataset = EncodedDataset(encodings, [0] * len(texts))
    trainer = SequentialEvalTrainer(
        model=LengthModel(),
        args=transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"),
            per_device_eval_batch_size=4,
            train_sampling_strategy="group_by_length",
            use_cpu=True,
            report_to=[],
        ),
        processing_class=tokenizer,
        data_collator=transformers.DataCollatorWithPadding(tokenizer),
    )
    logits = trainer.predict(dataset).predictions
    lengths = np.array([len(ids) for ids in encodings["input_ids"]])
    assert logits[:, 1] == pytest.approx(lengths * 0.2 - 3, abs=1e-4)


def test_selection_score_averages_groups_equally() -> None:
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.1, 0.9])
    groups = np.array(["big"] * 6 + ["small"] * 2)
    # big is perfect (1.0), small is all wrong (0.0): the plain average is 0.5.
    assert selection_score(y, p, groups) == pytest.approx(0.5)


def test_check_against_trainer_rejects_a_mismatch() -> None:
    check_against_trainer(recomputed=0.8833, trainer_best=0.8830)
    with pytest.raises(RuntimeError, match="does not match"):
        check_against_trainer(recomputed=0.3200, trainer_best=0.8833)


def test_resume_only_from_a_checkpoint_made_with_the_same_arguments(tmp_path: Path) -> None:
    args = {"lr": 2e-5, "epochs": 3}
    assert resumable(tmp_path, args) is False  # nothing saved yet; remembers the arguments
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-10" / "trainer_state.json").write_text("{}")
    assert resumable(tmp_path, args) is True
    with pytest.raises(SystemExit, match="different arguments"):
        resumable(tmp_path, {"lr": 5e-5, "epochs": 3})


def test_row_weights_scale_each_rows_share_of_the_loss(tmp_path: Path) -> None:
    trainer = SequentialEvalTrainer(
        model=LengthModel(),
        args=transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
    )
    batch = {
        "input_ids": torch.ones(2, 3, dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 0, 0]]),
        "labels": torch.tensor([1, 0]),
    }
    unweighted = trainer.compute_loss(trainer.model, dict(batch))
    only_first = trainer.compute_loss(trainer.model, {**batch, "weight": torch.tensor([1.0, 0.0])})
    logits = trainer.model(batch["input_ids"], batch["attention_mask"]).logits
    first_loss = torch.nn.functional.cross_entropy(logits[:1], batch["labels"][:1])
    assert only_first.item() == pytest.approx(first_loss.item(), abs=1e-6)
    assert unweighted.item() != pytest.approx(only_first.item(), abs=1e-6)


def _options(tmp_path: Path, train_rows: int) -> dict:
    args = argparse.Namespace(batch_size=2, grad_accum=2, epochs=1, lr=1e-3, seed=0)
    laptop = {"output_dir": str(tmp_path / "out"), "fp16": False, "use_cpu": True, "report_to": []}
    return {**training_options(args, "toy", train_rows), **laptop}


def test_row_weights_reach_the_loss_through_the_trainer(tmp_path: Path) -> None:
    # The Trainer used to drop the weight column on the way from the dataset to compute_loss.
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    encodings = dict(tokenizer(["alpha beta", "gamma"] * 4, truncation=True, max_length=64))
    seen = []

    class Recording(SequentialEvalTrainer):
        def compute_loss(self, model, inputs, *args, **kwargs):
            seen.append((model.training, inputs["weight"].tolist() if "weight" in inputs else None))
            return super().compute_loss(model, inputs, *args, **kwargs)

    trainer = Recording(
        model=LengthModel(),
        args=transformers.TrainingArguments(**_options(tmp_path, train_rows=8)),
        train_dataset=EncodedDataset(encodings, [0, 1] * 4, [0.5] * 8),
        eval_dataset=EncodedDataset(encodings, [0, 1] * 4),
        processing_class=tokenizer,
        data_collator=transformers.DataCollatorWithPadding(tokenizer),
        compute_metrics=make_compute_metrics(np.array(["en"] * 8)),
    )
    trainer.train()  # evaluation runs too, on rows without a weight
    assert [weights for training, weights in seen if training] == [[0.5, 0.5]] * 4
    assert {weights for training, weights in seen if not training} == {None}


def test_a_tiny_sample_still_evaluates_and_saves(tmp_path: Path) -> None:
    options = _options(tmp_path, train_rows=3)
    assert (options["eval_steps"], options["save_steps"]) == (1, 1)
