"""Vectorized NumPy neural network layers with exact analytical backward passes."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def gelu_forward(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def gelu_backward(dout: np.ndarray, x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(u)
    dt_dx = (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * (x * x))
    return dout * (0.5 * (1.0 + t) + 0.5 * x * dt_dx)


class Linear:
    """Affine layer y = x @ W + b (optional bias)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rng: np.random.Generator,
        scale: Optional[float] = None,
        bias: bool = True,
    ) -> None:
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError(f"Linear dimensions must be positive, got ({in_dim}, {out_dim})")
        std = scale if scale is not None else (1.0 / math.sqrt(in_dim))
        self.w = (rng.standard_normal((in_dim, out_dim)) * std).astype(np.float64)
        self.dw = np.zeros_like(self.w)
        self.b = np.zeros(out_dim, dtype=np.float64) if bias else None
        self.db = np.zeros_like(self.b) if bias else None
        self._x: Optional[np.ndarray] = None

    def parameters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        params = [(self.w, self.dw)]
        if self.b is not None and self.db is not None:
            params.append((self.b, self.db))
        return params

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        out = x @ self.w
        if self.b is not None:
            out = out + self.b
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("Linear.backward() called before forward()")
        self.dw += self._x.T @ dout
        if self.db is not None:
            self.db += np.sum(dout, axis=0)
        return dout @ self.w.T


class LayerNorm:
    """Last-axis Layer Normalization with learnable gamma and beta."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        if dim <= 0 or eps <= 0.0:
            raise ValueError(f"LayerNorm requires dim > 0 and eps > 0, got dim={dim}, eps={eps}")
        self.eps = eps
        self.gamma = np.ones(dim, dtype=np.float64)
        self.beta = np.zeros(dim, dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self._x_hat: Optional[np.ndarray] = None
        self._inv_std: Optional[np.ndarray] = None

    def parameters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mean) * inv_std
        self._x_hat = x_hat
        self._inv_std = inv_std
        return x_hat * self.gamma + self.beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._x_hat is None or self._inv_std is None:
            raise RuntimeError("LayerNorm.backward() called before forward()")
        d = dout.shape[-1]
        self.dgamma += np.sum(dout * self._x_hat, axis=0)
        self.dbeta += np.sum(dout, axis=0)
        dx_hat = dout * self.gamma
        sum_dxh = np.sum(dx_hat, axis=-1, keepdims=True)
        sum_dxh_xh = np.sum(dx_hat * self._x_hat, axis=-1, keepdims=True)
        return (self._inv_std / d) * (d * dx_hat - sum_dxh - self._x_hat * sum_dxh_xh)


class CausalSelfAttention:
    """Multi-head causal scaled dot-product self-attention."""

    def __init__(self, d_model: int, num_heads: int, rng: np.random.Generator) -> None:
        if d_model <= 0 or num_heads <= 0:
            raise ValueError(f"d_model and num_heads must be positive, got ({d_model}, {num_heads})")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, rng, bias=False)
        self.k_proj = Linear(d_model, d_model, rng, bias=False)
        self.v_proj = Linear(d_model, d_model, rng, bias=False)
        self.o_proj = Linear(d_model, d_model, rng, bias=False)
        self._cache: Dict[str, np.ndarray] = {}

    def parameters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return (
            self.q_proj.parameters()
            + self.k_proj.parameters()
            + self.v_proj.parameters()
            + self.o_proj.parameters()
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        seq_len, _ = x.shape
        q = self.q_proj.forward(x).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        k = self.k_proj.forward(x).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        v = self.v_proj.forward(x).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 2, 1)) * scale
        mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))
        masked = np.where(mask[None, :, :], scores, -np.inf)
        attn = softmax(masked, axis=-1)
        attn = np.where(mask[None, :, :], attn, 0.0)
        context = (attn @ v).transpose(1, 0, 2).reshape(seq_len, self.d_model)

        self._cache = {"q": q, "k": k, "v": v, "attn": attn, "mask": mask}
        return self.o_proj.forward(context)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if not self._cache:
            raise RuntimeError("CausalSelfAttention.backward() called before forward()")
        q = self._cache["q"]
        k = self._cache["k"]
        v = self._cache["v"]
        attn = self._cache["attn"]
        mask = self._cache["mask"]
        seq_len = q.shape[1]

        d_context = self.o_proj.backward(dout).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        d_attn = d_context @ v.transpose(0, 2, 1)
        dv = attn.transpose(0, 2, 1) @ d_context

        d_scores = attn * (d_attn - np.sum(d_attn * attn, axis=-1, keepdims=True))
        d_scores = np.where(mask[None, :, :], d_scores, 0.0) * (1.0 / math.sqrt(self.head_dim))

        dq = d_scores @ k
        dk = d_scores.transpose(0, 2, 1) @ q

        dq_flat = dq.transpose(1, 0, 2).reshape(seq_len, self.d_model)
        dk_flat = dk.transpose(1, 0, 2).reshape(seq_len, self.d_model)
        dv_flat = dv.transpose(1, 0, 2).reshape(seq_len, self.d_model)

        return (
            self.q_proj.backward(dq_flat)
            + self.k_proj.backward(dk_flat)
            + self.v_proj.backward(dv_flat)
        )


class FeedForward:
    """Two-layer MLP with GELU nonlinearity."""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        self.fc1 = Linear(d_model, d_ff, rng)
        self.fc2 = Linear(d_ff, d_model, rng)
        self._h1: Optional[np.ndarray] = None

    def parameters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return self.fc1.parameters() + self.fc2.parameters()

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._h1 = self.fc1.forward(x)
        return self.fc2.forward(gelu_forward(self._h1))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._h1 is None:
            raise RuntimeError("FeedForward.backward() called before forward()")
        dh2 = self.fc2.backward(dout)
        dh1 = gelu_backward(dh2, self._h1)
        return self.fc1.backward(dh1)


class TransformerBlock:
    """Pre-LN Transformer Decoder block with residual skip connections."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, rng: np.random.Generator) -> None:
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, rng)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, rng)

    def parameters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return self.ln1.parameters() + self.attn.parameters() + self.ln2.parameters() + self.ffn.parameters()

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dffn = self.ln2.backward(self.ffn.backward(dout))
        dx1 = dout + dffn
        dattn = self.ln1.backward(self.attn.backward(dx1))
        return dx1 + dattn
