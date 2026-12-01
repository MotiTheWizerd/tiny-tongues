"""Autoregressive text generation for trained Tiny Tongues models."""

from dataclasses import dataclass

import torch

from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    stop_reason: str


@torch.no_grad()
def greedy_generate(
    model: TinyLanguageModel,
    tokenizer: CharacterTokenizer,
    *,
    prompt: str = "",
    maximum_new_tokens: int = 64,
    device: torch.device | str = "cpu",
) -> GenerationResult:
    """Generate by repeatedly selecting the highest-logit next token."""
    if maximum_new_tokens <= 0:
        raise ValueError("maximum new tokens must be positive")

    lookup = tokenizer.token_to_id
    token_ids = [lookup["<bos>"], *tokenizer.encode(prompt, boundaries=False)]
    if len(token_ids) > model.config.maximum_sequence_length:
        raise ValueError("prompt exceeds model maximum sequence length")

    device = torch.device(device)
    model.to(device)
    was_training = model.training
    model.eval()
    generated: list[int] = []
    stop_reason = "maximum_new_tokens"

    try:
        for _ in range(maximum_new_tokens):
            if len(token_ids) >= model.config.maximum_sequence_length:
                stop_reason = "maximum_sequence_length"
                break
            inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
            next_token = int(model(inputs)[0, -1].argmax().item())
            token_ids.append(next_token)
            generated.append(next_token)
            if next_token == lookup["<eos>"]:
                stop_reason = "eos"
                break
    finally:
        model.train(was_training)

    return GenerationResult(
        text=tokenizer.decode(token_ids),
        token_ids=tuple(token_ids),
        generated_token_ids=tuple(generated),
        stop_reason=stop_reason,
    )
