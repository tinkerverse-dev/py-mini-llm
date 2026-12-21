"""CLI demonstration for training and sampling MiniLLM."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .generator import generate
from .model import MiniLLM
from .tokenizer import CharTokenizer
from .trainer import train_on_text

SAMPLE_CORPUS = (
    "to be or not to be that is the question "
    "to be wise is to know what you do not know "
) * 3


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train MiniLLM with NumPy backprop and generate text")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--prompt", default="to be ")
    parser.add_argument("--tokens", type=int, default=20)
    args = parser.parse_args(argv)

    try:
        tok = CharTokenizer.from_corpus(SAMPLE_CORPUS)
        model = MiniLLM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, num_layers=2, max_seq_len=32, d_ff=64)
        losses = train_on_text(model, tok, SAMPLE_CORPUS, epochs=args.epochs, lr=args.lr)
        sample = generate(model, tok, args.prompt, max_new_tokens=args.tokens, do_sample=False)
        print(f"Params: {model.count_parameters()} | Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
        print(f"Sample: {sample!r}")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
