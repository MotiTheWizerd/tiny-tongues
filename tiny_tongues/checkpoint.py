"""Portable, self-describing checkpoints for Tiny Tongues experiments."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from tiny_tongues.model import ModelConfig, TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer


CHECKPOINT_FORMAT_VERSION = 1


def _copy_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _copy_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_to_cpu(item) for item in value)
    return value


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: TinyLanguageModel
    tokenizer: CharacterTokenizer
    optimizer_state: dict[str, Any] | None
    epoch: int
    step: int
    seed: int
    metrics: dict[str, float | int | None]


def save_checkpoint(
    path: Path,
    *,
    model: TinyLanguageModel,
    tokenizer: CharacterTokenizer,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    step: int,
    seed: int,
    metrics: dict[str, float | int | None],
) -> None:
    """Atomically save model and experiment state using CPU tensors."""
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": asdict(model.config),
        "model_state": _copy_to_cpu(model.state_dict()),
        "tokenizer_tokens": tokenizer.tokens,
        "optimizer_state": (
            _copy_to_cpu(optimizer.state_dict()) if optimizer is not None else None
        ),
        "epoch": epoch,
        "step": step,
        "seed": seed,
        "metrics": dict(metrics),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> LoadedCheckpoint:
    """Rebuild a model and tokenizer from a checkpoint on the requested device."""
    device = torch.device(device)
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format version")

    config = ModelConfig(**payload["model_config"])
    model = TinyLanguageModel(**asdict(config)).to(device)
    model.load_state_dict(payload["model_state"])
    tokenizer = CharacterTokenizer(tuple(payload["tokenizer_tokens"]))
    return LoadedCheckpoint(
        model=model,
        tokenizer=tokenizer,
        optimizer_state=payload["optimizer_state"],
        epoch=payload["epoch"],
        step=payload["step"],
        seed=payload["seed"],
        metrics=payload["metrics"],
    )
