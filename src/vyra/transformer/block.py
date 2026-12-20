"""One pre-norm decoder block."""

from __future__ import annotations

import torch
from torch import nn

from vyra.transformer.attention import CausalSelfAttention
from vyra.transformer.mlp import MLP


class TransformerBlock(nn.Module):
    """Residual attention, then residual MLP. Both sublayers are pre-norm."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attn(self.norm_attn(hidden))
        hidden = hidden + self.mlp(self.norm_mlp(hidden))
        return hidden
