"""Token and absolute position embeddings."""

from __future__ import annotations

import torch
from torch import nn


class TokenPositionalEmbedding(nn.Module):
    """Look up token rows and add a learned position row."""

    def __init__(self, vocab_size: int, d_model: int, max_seq_len: int) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(max_seq_len, d_model)
        self.max_seq_len = max_seq_len

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map `(batch, seq)` ids to `(batch, seq, d_model)`."""
        seq_len = token_ids.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        positions = torch.arange(seq_len, device=token_ids.device)
        return self.token(token_ids) + self.position(positions)
