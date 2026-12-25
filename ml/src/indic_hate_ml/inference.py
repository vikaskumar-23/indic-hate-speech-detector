"""Batched PyTorch inference shared by the CNERG evaluation and the ONNX parity check."""

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def batched_probs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    positive_index: int = 1,
    batch_size: int = 128,
    max_len: int = 128,
) -> np.ndarray:
    """P(class ``positive_index``) for each text, in input order. Texts are sorted
    by length so each batch pads as little as possible."""
    device = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    probs = np.empty(len(texts), dtype=np.float32)
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for start in range(0, len(texts), batch_size):
            index = order[start : start + batch_size]
            batch = tokenizer(
                [texts[i] for i in index],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**batch).logits.float()
            probs[index] = torch.softmax(logits, dim=-1)[:, positive_index].cpu().numpy()
    return probs
