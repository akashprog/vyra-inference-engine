"""Tie a tokenizer and a causal LM into one generate call."""

from __future__ import annotations

import torch
from transformers import PreTrainedModel

from vyra.config import GenerateConfig
from vyra.inference.generation import generate
from vyra.tokenization.tokenizer import Tokenizer


class InferenceEngine:
    """Prefill-and-decode loop over a Hugging Face causal LM."""

    def __init__(self, model: PreTrainedModel, tokenizer: Tokenizer, device: torch.device | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device

    @torch.inference_mode()
    def complete(self, prompt: str, config: GenerateConfig) -> str:
        """Return prompt plus newly generated text."""
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError("prompt encoded to an empty token list")
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)

        def forward_fn(token_ids: torch.Tensor) -> torch.Tensor:
            return self.model(token_ids).logits

        out = generate(tokens, forward_fn, config, eos_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0].tolist())
