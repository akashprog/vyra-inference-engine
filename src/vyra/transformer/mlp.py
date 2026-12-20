"""Position-wise feed-forward network."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Expand by 4x, GELU, then project back to `d_model`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        hidden = 4 * d_model
        self.fc_in = nn.Linear(d_model, hidden)
        self.fc_out = nn.Linear(hidden, d_model)
        self.act = nn.GELU()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.act(self.fc_in(hidden)))
