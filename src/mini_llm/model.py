"""Decoder-only MiniLLM model with analytical forward/backward and JSON checkpoints."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .layers import LayerNorm, Linear, TransformerBlock, softmax


class MiniLLM:
    """Compact GPT-style autoregressive Transformer language model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 2,
        num_layers: int = 2,
        max_seq_len: int = 64,
        d_ff: int = 64,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.d_ff = d_ff

        rng = np.random.default_rng(seed)
        self.token_emb = (rng.standard_normal((vocab_size, d_model)) * 0.05).astype(np.float64)
        self.d_token_emb = np.zeros_like(self.token_emb)
        self.pos_emb = (rng.standard_normal((max_seq_len, d_model)) * 0.05).astype(np.float64)
        self.d_pos_emb = np.zeros_like(self.pos_emb)

        self.blocks = [TransformerBlock(d_model, num_heads, d_ff, rng) for _ in range(num_layers)]
        self.ln_f = LayerNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size, rng, scale=0.05, bias=False)
        self._last_ids: np.ndarray | None = None

    def parameters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        params: List[Tuple[np.ndarray, np.ndarray]] = [
            (self.token_emb, self.d_token_emb),
            (self.pos_emb, self.d_pos_emb),
        ]
        for blk in self.blocks:
            params.extend(blk.parameters())
        params.extend(self.ln_f.parameters())
        params.extend(self.lm_head.parameters())
        return params

    def zero_grad(self) -> None:
        for _, grad in self.parameters():
            grad.fill(0.0)

    def count_parameters(self) -> int:
        return sum(p.size for p, _ in self.parameters())

    def forward(self, token_ids: List[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids[-self.max_seq_len :], dtype=np.int64)
        self._last_ids = ids
        seq_len = len(ids)
        x = self.token_emb[ids] + self.pos_emb[:seq_len]
        for blk in self.blocks:
            x = blk.forward(x)
        x = self.ln_f.forward(x)
        return self.lm_head.forward(x)

    def compute_loss_and_grads(self, logits: np.ndarray, target_ids: List[int] | np.ndarray) -> float:
        """Compute cross-entropy loss and propagate analytical gradients to all parameters."""
        targets = np.asarray(target_ids[-len(logits) :], dtype=np.int64)
        if len(targets) != len(logits) or len(logits) == 0:
            raise ValueError("Logits length must match non-empty targets")
        if np.any((targets < 0) | (targets >= self.vocab_size)):
            raise ValueError("Target token ID out of vocabulary range")

        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))
        nll = -(shifted[np.arange(len(targets)), targets] - log_sum_exp)
        loss = float(np.mean(nll))

        probs = softmax(logits, axis=-1)
        dlogits = probs
        dlogits[np.arange(len(targets)), targets] -= 1.0
        dlogits /= float(len(targets))

        dx = self.ln_f.backward(self.lm_head.backward(dlogits))
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)

        assert self._last_ids is not None
        seq_len = len(self._last_ids)
        self.d_pos_emb[:seq_len] += dx
        np.add.at(self.d_token_emb, self._last_ids, dx)
        return loss

    def compute_loss(self, logits: np.ndarray, target_ids: List[int]) -> float:
        targets = np.asarray(target_ids[-len(logits) :], dtype=np.int64)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=-1))
        return float(np.mean(-(shifted[np.arange(len(targets)), targets] - lse)))

    def compute_perplexity(self, logits: np.ndarray, target_ids: List[int]) -> float:
        return math.exp(self.compute_loss(logits, target_ids))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": {
                "vocab_size": self.vocab_size,
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "max_seq_len": self.max_seq_len,
                "d_ff": self.d_ff,
            },
            "weights": [p.tolist() for p, _ in self.parameters()],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        arrays = state["weights"]
        params = self.parameters()
        if len(arrays) != len(params):
            raise ValueError("Checkpoint weight tensor count mismatch")
        for (p, _), data in zip(params, arrays):
            arr = np.asarray(data, dtype=np.float64)
            if arr.shape != p.shape:
                raise ValueError(f"Shape mismatch: expected {p.shape}, got {arr.shape}")
            p[...] = arr

    def save_checkpoint(self, filepath: str) -> None:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.state_dict(), f)

    @classmethod
    def load_checkpoint(cls, filepath: str) -> "MiniLLM":
        with open(filepath, "r", encoding="utf-8") as f:
            state = json.load(f)
        cfg = state["config"]
        model = cls(**cfg)
        model.load_state_dict(state)
        return model
