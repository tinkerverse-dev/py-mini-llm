"""Autoregressive text generation with temperature, top-k, top-p, and repetition penalty."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .layers import softmax
from .model import MiniLLM
from .tokenizer import CharTokenizer


def generate(
    model: MiniLLM,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.8,
    top_k: Optional[int] = 10,
    top_p: Optional[float] = 0.9,
    repetition_penalty: float = 1.0,
    do_sample: bool = True,
    seed: Optional[int] = None,
    return_full_text: bool = True,
) -> str:
    if isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be a finite number >= 0")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty must be a finite number > 0")
    if top_k is not None and (isinstance(top_k, bool) or top_k < 1):
        raise ValueError("top_k must be >= 1 or None")
    if top_p is not None and (not math.isfinite(top_p) or not (0.0 < top_p <= 1.0)):
        raise ValueError("top_p must be a finite number in (0, 1] or None")

    rng = np.random.default_rng(seed)
    encoded = tokenizer.encode(prompt)
    tokens = list(encoded) if encoded else [0]
    prompt_len = len(tokens)

    for _ in range(max_new_tokens):
        logits = model.forward(tokens[-model.max_seq_len :])[-1].astype(np.float64, copy=True)
        if not np.all(np.isfinite(logits)):
            raise ValueError("Model produced non-finite logits")
        if repetition_penalty != 1.0:
            limit = 1e150
            for tid in set(tokens):
                if 0 <= tid < len(logits):
                    val = float(logits[tid])
                    if val > 0.0:
                        logits[tid] = max(-limit, min(limit, val / repetition_penalty))
                    else:
                        if repetition_penalty > 1.0 and abs(val) > limit / repetition_penalty:
                            logits[tid] = -limit
                        else:
                            logits[tid] = max(-limit, min(limit, val * repetition_penalty))

        if not do_sample or temperature < 1e-4:
            next_id = int(np.argmax(logits))
            tokens.append(next_id)
            continue

        # Shift by max logit before temperature scaling so softmax stays overflow-free on extreme logits.
        shifted = np.clip(logits - float(np.max(logits)), -1e12, 0.0)
        scaled = shifted / max(1e-4, temperature)
        if top_k is not None and top_k < len(scaled):
            top_indices = np.argpartition(scaled, -top_k)[-top_k:]
            masked = np.full_like(scaled, -np.inf)
            masked[top_indices] = scaled[top_indices]
            scaled = masked

        probs = softmax(scaled)
        if top_p is not None and top_p < 1.0:
            order = np.argsort(-probs)
            sorted_probs = probs[order]
            cum = np.cumsum(sorted_probs)
            keep = cum - sorted_probs < top_p
            keep[0] = True
            filtered = np.zeros_like(probs)
            filtered[order[keep]] = probs[order[keep]]
            probs = filtered / np.sum(filtered)
        else:
            probs = probs / np.sum(probs)

        next_id = int(rng.choice(len(probs), p=probs))
        tokens.append(next_id)

    out_tokens = tokens if return_full_text else tokens[prompt_len:]
    return tokenizer.decode(out_tokens)
