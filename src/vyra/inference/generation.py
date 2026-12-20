"""Autoregressive decode that appends one sampled id per step.

Each step feeds the full id sequence back into `forward_fn`. That matches
the reference transformer, which does not keep a KV cache yet.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vyra.config import GenerateConfig
from vyra.inference.sampling import sample_token


LogitsFn = Callable[[torch.Tensor], torch.Tensor]


def generate(
    token_ids: torch.Tensor,
    forward_fn: LogitsFn,
    config: GenerateConfig,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Extend `token_ids` of shape `(batch, seq)` by up to `max_new_tokens`."""
    generated = token_ids
    for _ in range(config.max_new_tokens):
        logits = forward_fn(generated)
        next_id = sample_token(
            logits[:, -1, :],
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
        )
        generated = torch.cat([generated, next_id.unsqueeze(-1)], dim=-1)
        if eos_token_id is not None and bool(torch.all(next_id == eos_token_id)):
            break
    return generated
