"""The classifier behind the API: an INT8 ONNX model run with ONNX Runtime on CPU.

The serving bundle (written by ``ml/src/indic_hate_ml/export_onnx.py``) holds
``model.onnx``, ``tokenizer.json`` and ``model_meta.json`` (version, decision
threshold, max length, padding id).
"""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

logger = logging.getLogger("indic_hate_api")

BATCH_SIZE = 64

# Cut-off for comments in English letters, by model version; every other comment, and every model
# not listed, uses the bundle's own threshold. Chosen by ml/src/indic_hate_ml/latin_cutoff.py.
LATIN_THRESHOLDS = {"e-xlmr-v3synnohx-s2-int8-d2d1ee87": 0.25}


def warn_if_cut_off_is_lost(version: str) -> None:
    """A new export of a listed model gets a new hash, so its cut-off no longer applies."""
    runs = {listed.rsplit("-", 1)[0] for listed in LATIN_THRESHOLDS}
    if version not in LATIN_THRESHOLDS and version.rsplit("-", 1)[0] in runs:
        logger.warning("%s has no cut-off for English letters; run latin_cutoff.py again", version)


class Classifier(Protocol):
    version: str
    threshold: float

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        """P(hate) for each already-cleaned text."""
        ...


class OnnxClassifier:
    def __init__(self, model_dir: Path, threads: int = 0) -> None:
        meta = json.loads((model_dir / "model_meta.json").read_text("utf-8"))
        self.version: str = meta["version"]
        warn_if_cut_off_is_lost(self.version)
        self.threshold: float = meta["threshold"]
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=meta["max_len"])
        self.tokenizer.enable_padding(pad_id=meta["pad_id"], pad_token=meta["pad_token"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # The arena keeps its largest size for good. Without it two scans at once stay under 2 GB
        # (1.8 against 2.3 GB for XLM-R), with the same scores and about 4% more time.
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {node.name for node in self.session.get_inputs()}

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        # Length-sorted batches pad less; results are put back in input order.
        order = np.argsort([len(text) for text in texts], kind="stable")
        probs = np.empty(len(texts), dtype=np.float32)
        for start in range(0, len(texts), BATCH_SIZE):
            index = order[start : start + BATCH_SIZE]
            encodings = self.tokenizer.encode_batch([texts[i] for i in index])
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            }
            logits = self.session.run(
                ["logits"], {k: v for k, v in feeds.items() if k in self.input_names}
            )[0]
            shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs[index] = shifted[:, 1] / shifted.sum(axis=1)
        return probs.tolist()
