"""AdamW optimizer, gradient clipping, and corpus training loop."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .model import MiniLLM
from .tokenizer import CharTokenizer


class AdamW:
    """Decoupled weight decay Adam optimizer operating directly on NumPy parameter pairs."""

    def __init__(
        self,
        params: List[Tuple[np.ndarray, np.ndarray]],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if not all(math.isfinite(v) for v in (lr, beta1, beta2, eps, weight_decay)):
            raise ValueError("AdamW hyperparameters must be finite numbers")
        if lr <= 0.0 or eps <= 0.0 or weight_decay < 0.0:
            raise ValueError("AdamW requires lr > 0, eps > 0, and weight_decay >= 0")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("AdamW requires 0 <= beta1, beta2 < 1")
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_num = 0
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]

    def clip_grad_norm(self, max_norm: float = 1.0) -> float:
        if not math.isfinite(max_norm) or max_norm < 0.0:
            raise ValueError("max_norm must be a finite non-negative number")
        total_sq = sum(float(np.sum(g * g)) for _, g in self.params)
        norm = math.sqrt(total_sq)
        if norm > max_norm:
            scale = 0.0 if max_norm == 0.0 else (max_norm / (norm + 1e-12))
            for _, g in self.params:
                g *= scale
        return norm

    def step(self) -> None:
        self.step_num += 1
        b1_corr = 1.0 - (self.beta1 ** self.step_num)
        b2_corr = 1.0 - (self.beta2 ** self.step_num)
        for idx, (param, grad) in enumerate(self.params):
            if self.weight_decay > 0.0 and param.ndim >= 2:
                param *= 1.0 - self.lr * self.weight_decay
            self.m[idx] = self.beta1 * self.m[idx] + (1.0 - self.beta1) * grad
            self.v[idx] = self.beta2 * self.v[idx] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[idx] / b1_corr
            v_hat = self.v[idx] / b2_corr
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train_on_text(
    model: MiniLLM,
    tokenizer: CharTokenizer,
    text: str,
    epochs: int = 30,
    lr: float = 1e-2,
    seq_len: Optional[int] = None,
) -> List[float]:
    """Train model on text chunks using analytical backprop + AdamW; return epoch mean losses."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be a finite positive number")
    if seq_len is not None and seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    token_ids = tokenizer.encode(text)
    if len(token_ids) < 2:
        raise ValueError("Training corpus must contain at least 2 tokens")

    chunk_len = min(seq_len or model.max_seq_len, model.max_seq_len, len(token_ids) - 1)
    optimizer = AdamW(model.parameters(), lr=lr)
    history: List[float] = []

    for _ in range(epochs):
        epoch_loss = 0.0
        steps = 0
        for start in range(0, len(token_ids) - 1, chunk_len):
            x_ids = token_ids[start : start + chunk_len]
            y_ids = token_ids[start + 1 : start + chunk_len + 1]
            if len(x_ids) > len(y_ids):
                x_ids = x_ids[: len(y_ids)]
            if not x_ids:
                break
            model.zero_grad()
            logits = model.forward(x_ids)
            loss = model.compute_loss_and_grads(logits, y_ids)
            optimizer.clip_grad_norm(1.0)
            optimizer.step()
            epoch_loss += loss
            steps += 1
        history.append(epoch_loss / max(1, steps))
    return history
