"""Character-level tokenizer with deterministic vocabulary ordering."""

from __future__ import annotations

from typing import Dict, List


class CharTokenizer:
    """Maps characters to dense integer token IDs."""

    def __init__(self, chars: str = "") -> None:
        if not chars:
            chars = "\n" + "".join(chr(i) for i in range(32, 127))
        self.chars: List[str] = sorted(set(chars))
        self.char_to_id: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.id_to_char: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_corpus(cls, text: str) -> "CharTokenizer":
        return cls(chars=text)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def unk_id(self) -> int:
        return self.char_to_id.get(" ", 0)

    def encode(self, text: str) -> List[int]:
        return [self.char_to_id.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.id_to_char.get(int(i), "") for i in ids)
