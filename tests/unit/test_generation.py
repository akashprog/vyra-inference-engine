import torch

from vyra.config import GenerateConfig
from vyra.inference.generation import generate
from vyra.inference.sampling import sample_token


def test_greedy_generation_appends_one_token_per_step():
    prompt = torch.tensor([[1, 2]], dtype=torch.long)
    calls = []

    def forward_fn(token_ids: torch.Tensor) -> torch.Tensor:
        calls.append(token_ids.clone())
        batch, seq = token_ids.shape
        logits = torch.zeros((batch, seq, 5), dtype=torch.float32)
        logits[:, :, 3] = 1.0
        return logits

    config = GenerateConfig(max_new_tokens=3, temperature=0.0)
    result = generate(prompt, forward_fn, config)

    assert result.tolist() == [[1, 2, 3, 3, 3]]
    assert [call.shape[1] for call in calls] == [2, 3, 4]


def test_generation_stops_when_all_rows_emit_eos():
    prompt = torch.tensor([[1]], dtype=torch.long)

    def forward_fn(token_ids: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((token_ids.shape[0], token_ids.shape[1], 4))
        logits[:, :, 2] = 10.0
        return logits

    config = GenerateConfig(max_new_tokens=5, temperature=0.0)
    result = generate(prompt, forward_fn, config, eos_token_id=2)

    assert result.tolist() == [[1, 2]]


def test_temperature_zero_uses_argmax():
    logits = torch.tensor([[0.1, 0.9, -0.2], [4.0, 3.0, 2.0]])
    assert sample_token(logits, temperature=0.0).tolist() == [1, 0]
