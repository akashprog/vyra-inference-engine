"""Thin wrapper around a Hugging Face tokenizer.

Week 1 uses a pretrained BPE tokenizer so encode and decode match a real
vocabulary. A from-scratch BPE trainer can replace `from_pretrained` later
without changing call sites.
"""

from __future__ import annotations

from transformers import PreTrainedTokenizerBase, AutoTokenizer


class Tokenizer:
    """Encode text to ids and decode ids back to text."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, model_id: str) -> Tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        return cls(tokenizer)

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.vocab_size)

    @property
    def eos_token_id(self) -> int | None:
        eos = self._tokenizer.eos_token_id
        return int(eos) if eos is not None else None

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def token_strings(self, token_ids: list[int]) -> list[str]:
        """Surface form of each id, including leading space markers."""
        return [self._tokenizer.decode([token_id]) for token_id in token_ids]
