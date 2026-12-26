# py-mini-llm

[![CI](https://github.com/tinkerverse-dev/py-mini-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/tinkerverse-dev/py-mini-llm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A compact decoder-only GPT-style Transformer implemented in Python 3.11 and NumPy, featuring exact analytical backpropagation, AdamW optimization, global L2 gradient clipping, safe JSON checkpointing, and autoregressive sampling.

Every projection, multi-head causal self-attention block, LayerNorm, and GELU feed-forward layer caches forward activations and computes analytical gradients end to end. The test suite verifies both per-layer and full-model analytical gradients against central finite differences.

## Architecture

```text
Token IDs [t_0 .. t_{T-1}]
         |
         v
+---------------------------+
| Token Emb + Positional Emb|  (T, d_model)
+---------------------------+
         |
         v  x N Pre-LN Decoder Blocks
+-----------------------------------------------------------+
|  x -> LayerNorm -> CausalSelfAttention (-inf upper mask)  |
|    + residual skip                                        |
|    -> LayerNorm -> Linear -> GELU -> Linear               |
|    + residual skip                                        |
+-----------------------------------------------------------+
         |
         v
+---------------------------+     Forward: Cross-Entropy Loss
| Final LayerNorm -> LM Head| -----------------------------> Logits (T, V)
+---------------------------+                                     |
         ^                                                        v
         | Analytical Backward (dlogits -> blocks -> embeddings)  |
         +--------------------- AdamW + L2 Clip <-----------------+
```

```text
src/mini_llm/
|-- tokenizer.py   # Deterministic character-level vocabulary and encode/decode helpers
|-- layers.py      # Linear, LayerNorm, GELU FFN, and Causal Self-Attention with backward()
|-- model.py       # Pre-LN decoder stack, cross-entropy/perplexity, atomic JSON checkpoints
|-- trainer.py     # Decoupled AdamW optimizer, L2 gradient clipping, and corpus loop
|-- generator.py   # Greedy, temperature, top-k, top-p (nucleus), and repetition-penalty decoding
`-- cli.py         # End-to-end CLI demo: train on corpus and sample continuation
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

Run a quick training demo from the command line:

```bash
PYTHONPATH=src python -m mini_llm.cli --epochs 40 --prompt "to be "
```

Sample output:

```text
Params: 19008 | Loss: 2.5240 -> 0.6749
Sample: 'to be o ise o whe t wsthes'
```

## Design Trade-Offs and Scope

- **Pure NumPy single-sequence execution**: Forward and backward passes operate on `(seq_len, d_model)` `float64` NumPy arrays without PyTorch, CUDA, or autograd frameworks. Double precision keeps finite-difference gradient checks tight (`< 1e-4` relative error) while making every matrix derivation explicit.
- **Safe JSON checkpoints**: Model weights and hyperparameters serialize atomically to UTF-8 JSON (`allow_nan=False`) rather than Python `pickle`. Loading validates tensor counts, shapes, and finiteness before mutating weights in memory.
- **Exact causal masking**: Attention scores above the diagonal are masked with `-inf`, enforcing zero leakage from future positions during both forward inference and backward gradient flow.
- **Educational scale**: Character-level tokenization and CPU-only execution target small corpora and algorithmic clarity rather than large-scale BPE pretraining.

## License

MIT License. See [LICENSE](LICENSE).
