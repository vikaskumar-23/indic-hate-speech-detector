"""ONNX export for models whose tokenizer gives no token_type_ids (XLM-R).

Needs the `train` extra (PyTorch, Transformers, ONNX Runtime); skipped in CI.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("onnxruntime")

from indic_hate_ml.export_onnx import (  # noqa: E402
    encode,
    export_fp32,
    onnx_logits,
    onnx_probs,
    session,
)
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

WORDS = ["[PAD]", "[UNK]", "you", "are", "nice", "vermin", "a", "short", "example", "text"]


def _xlmr_like() -> tuple[torch.nn.Module, transformers.PreTrainedTokenizerFast, Tokenizer]:
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.enable_padding(pad_id=0, pad_token="[PAD]")
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        model_input_names=["input_ids", "attention_mask"],
    )
    config = transformers.XLMRobertaConfig(
        vocab_size=len(WORDS) + 2,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=0,
        num_labels=2,
    )
    torch.manual_seed(0)
    return transformers.XLMRobertaForSequenceClassification(config).eval(), tokenizer, raw


def test_a_model_without_token_type_ids_exports_and_matches_pytorch(tmp_path: Path) -> None:
    model, tokenizer, raw = _xlmr_like()
    path = tmp_path / "model.onnx"
    export_fp32(model, tokenizer, path)
    sess = session(path, threads=1)
    assert {i.name for i in sess.get_inputs()} == {"input_ids", "attention_mask"}
    texts = ["you are nice", "you are vermin a short example text"]
    got = onnx_probs(sess, raw, texts)
    with torch.no_grad():
        batch = tokenizer(texts, return_tensors="pt", padding=True)
        logits = model(**batch).logits
    expected = torch.softmax(logits, dim=1)[:, 1].numpy()
    assert got == pytest.approx(expected, abs=1e-4)
    assert np.all((got >= 0) & (got <= 1))


def test_one_batch_with_token_type_ids_runs_on_a_graph_without_them(tmp_path: Path) -> None:
    # The timing steps of export_onnx.py and benchmark_latency.py run these batches.
    model, tokenizer, raw = _xlmr_like()
    export_fp32(model, tokenizer, tmp_path / "model.onnx")
    batch = encode(raw, ["you are nice"])
    assert "token_type_ids" in batch
    assert onnx_logits(session(tmp_path / "model.onnx", threads=1), batch).shape == (1, 2)
