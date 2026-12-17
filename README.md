# py-mini-llm

A compact decoder-only GPT-style Transformer implemented in Python 3.11 and NumPy, featuring exact analytical backpropagation, AdamW optimization, gradient clipping, JSON checkpointing, and autoregressive text generation.

Unlike inference-only skeletons, every linear projection, multi-head causal attention block, LayerNorm, and GELU feed-forward layer tracks its forward activations and propagates gradients end to end. Analytical gradients are verified against central finite differences inside the automated test suite.

## Architecture

```text
src/mini_llm/
|-- tokenizer.py   # Character-level vocabulary and encode/decode helpers
|-- layers.py      # Linear, LayerNorm, GELU FFN, and Causal Self-Attention with backward()
|-- model.py       # Pre-LN Transformer decoder stack, cross-entropy loss, and checkpoints
|-- trainer.py     # AdamW optimizer, global L2 gradient clipping, and corpus training loop
|-- generator.py   # Temperature, top-k, top-p (nucleus), and repetition-penalty decoding
`-- cli.py         # End-to-end CLI demo: train on corpus and sample continuation
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run a quick training demo from the command line:

```bash
PYTHONPATH=src python -m mini_llm.cli --epochs 40 --prompt "to be "
```

## Scope Boundaries

The model uses single-sequence `(seq_len, d_model)` NumPy arrays rather than batched GPU tensors or CUDA kernels, keeping every matrix operation easy to follow for small corpora and educational benchmarks. Training convergence and perplexity reductions are tested directly on synthetic and prose corpora.

## License

MIT License. See [LICENSE](LICENSE).
