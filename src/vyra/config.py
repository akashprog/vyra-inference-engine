"""Runtime defaults shared by scripts, notebooks, and the inference loop."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GenerateConfig:
    """Sampling and length limits for a single completion."""

    max_new_tokens: int = 32
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0


@dataclass(frozen=True)
class ModelConfig:
    """Shape of the reference decoder. Hugging Face checkpoints carry their own."""

    vocab_size: int = 50257
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_seq_len: int = 1024
    dropout: float = 0.0


DEFAULT_MODEL_ID = "gpt2"
DEFAULT_GENERATE = GenerateConfig()
DEFAULT_MODEL = ModelConfig()
