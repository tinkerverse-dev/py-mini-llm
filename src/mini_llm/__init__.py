"""NumPy decoder-only Transformer with analytical backpropagation."""

from .generator import generate
from .model import MiniLLM
from .tokenizer import CharTokenizer
from .trainer import AdamW, train_on_text

__all__ = ["AdamW", "CharTokenizer", "MiniLLM", "generate", "train_on_text"]
