"""Decoder-only MiniLLM model with analytical forward/backward and JSON checkpoints."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .layers import LayerNorm, Linear, TransformerBlock, softmax

CONFIG_KEYS = ("vocab_size", "d_model", "num_heads", "num_layers", "max_seq_len", "d_ff")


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
        dims = (vocab_size, d_model, num_heads, num_layers, max_seq_len, d_ff)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in dims):
            raise ValueError("All MiniLLM architectural dimensions must be positive integers")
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
        self._last_ids: Optional[np.ndarray] = None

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

    @staticmethod
    def _coerce_token_ids(values: Union[Sequence[int], np.ndarray], label: str) -> np.ndarray:
        arr = np.asarray(values)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError(f"{label} must be a non-empty 1D integer sequence")
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{label} must contain integer token IDs")
        return arr.astype(np.int64, copy=False)

    def forward(self, token_ids: Union[Sequence[int], np.ndarray]) -> np.ndarray:
        raw_ids = self._coerce_token_ids(token_ids, "token_ids")
        ids = raw_ids[-self.max_seq_len :]
        if np.any((ids < 0) | (ids >= self.vocab_size)):
            raise ValueError("Input token ID out of vocabulary range")
        self._last_ids = ids
        seq_len = len(ids)
        x = self.token_emb[ids] + self.pos_emb[:seq_len]
        for blk in self.blocks:
            x = blk.forward(x)
        x = self.ln_f.forward(x)
        return self.lm_head.forward(x)

    def _validate_logits_and_targets(
        self, logits: np.ndarray, target_ids: Union[Sequence[int], np.ndarray]
    ) -> np.ndarray:
        if logits.ndim != 2 or len(logits) == 0 or logits.shape[1] != self.vocab_size:
            raise ValueError(
                f"Expected logits shape (seq_len, {self.vocab_size}) with seq_len > 0, got {logits.shape}"
            )
        if not np.all(np.isfinite(logits)):
            raise ValueError("Logits must contain only finite values")
        targets = self._coerce_token_ids(target_ids, "target_ids")
        if len(targets) < len(logits):
            raise ValueError("Targets must be a 1D sequence at least as long as logits")
        targets = targets[-len(logits) :]
        if np.any((targets < 0) | (targets >= self.vocab_size)):
            raise ValueError("Target token ID out of vocabulary range")
        return targets

    def compute_loss_and_grads(self, logits: np.ndarray, target_ids: Union[Sequence[int], np.ndarray]) -> float:
        """Compute cross-entropy loss and propagate analytical gradients to all parameters."""
        if self._last_ids is None:
            raise RuntimeError("compute_loss_and_grads() called before forward()")
        targets = self._validate_logits_and_targets(logits, target_ids)
        if len(logits) != len(self._last_ids):
            raise ValueError("Logits length must match the most recent forward() sequence length")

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

        seq_len = len(self._last_ids)
        self.d_pos_emb[:seq_len] += dx
        np.add.at(self.d_token_emb, self._last_ids, dx)
        return loss

    def compute_loss(self, logits: np.ndarray, target_ids: Union[Sequence[int], np.ndarray]) -> float:
        targets = self._validate_logits_and_targets(logits, target_ids)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=-1))
        return float(np.mean(-(shifted[np.arange(len(targets)), targets] - lse)))

    def compute_perplexity(self, logits: np.ndarray, target_ids: Union[Sequence[int], np.ndarray]) -> float:
        loss = self.compute_loss(logits, target_ids)
        return float("inf") if loss > 709.0 else math.exp(loss)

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
        if not isinstance(state, dict) or "weights" not in state or not isinstance(state["weights"], list):
            raise ValueError("Invalid checkpoint state dictionary: missing 'weights' list")
        arrays = state["weights"]
        params = self.parameters()
        if len(arrays) != len(params):
            raise ValueError("Checkpoint weight tensor count mismatch")

        # Validate every tensor before mutating weights so failed loads are atomic.
        validated: List[np.ndarray] = []
        for (p, _), data in zip(params, arrays):
            arr = np.asarray(data, dtype=np.float64)
            if arr.shape != p.shape:
                raise ValueError(f"Shape mismatch: expected {p.shape}, got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError("Checkpoint contains non-finite (NaN or Inf) weights")
            validated.append(arr)

        for (p, _), arr in zip(params, validated):
            p[...] = arr

    def save_checkpoint(self, filepath: str) -> None:
        dest = Path(filepath)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
        try:
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(self.state_dict(), f, allow_nan=False)
            tmp.replace(dest)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise

    @classmethod
    def load_checkpoint(cls, filepath: str) -> "MiniLLM":
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                state = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt JSON checkpoint: {exc}") from exc
        if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
            raise ValueError("Invalid checkpoint format: missing 'config' object")
        cfg = state["config"]
        missing = [k for k in CONFIG_KEYS if k not in cfg]
        if missing:
            raise ValueError(f"Checkpoint config missing required keys: {missing}")
        parsed_cfg: Dict[str, int] = {}
        for k in CONFIG_KEYS:
            val = cfg[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Checkpoint config key {k!r} must be an integer, got {val!r}")
            parsed_cfg[k] = val
        model = cls(**parsed_cfg)
        model.load_state_dict(state)
        return model
