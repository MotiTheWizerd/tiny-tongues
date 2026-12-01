"""Loss and optimization utilities for Tiny Tongues."""

import random
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F
from torch import nn

from tiny_tongues.data import TARGET_IGNORE_ID
from tiny_tongues.data import NextTokenBatch


def next_token_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    ignore_id: int = TARGET_IGNORE_ID,
) -> torch.Tensor:
    """Return mean cross-entropy over non-padding next-token targets."""
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocabulary)")
    if target_ids.ndim != 2:
        raise ValueError("targets must have shape (batch, sequence)")
    if logits.shape[:2] != target_ids.shape:
        raise ValueError("logit and target batch/sequence dimensions must match")
    if not torch.any(target_ids != ignore_id):
        raise ValueError("at least one target must not be ignored")

    vocabulary_size = logits.shape[-1]
    return F.cross_entropy(
        logits.reshape(-1, vocabulary_size),
        target_ids.reshape(-1),
        ignore_index=ignore_id,
    )


def set_random_seed(seed: int) -> None:
    """Seed Python and PyTorch so small experiments can be reproduced."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_steps(
    model: nn.Module,
    batches: Iterable[NextTokenBatch],
    *,
    number_of_steps: int,
    learning_rate: float,
    device: torch.device | str = "cpu",
) -> list[float]:
    """Optimize a model for an exact number of steps and return every loss."""
    if number_of_steps <= 0:
        raise ValueError("number of steps must be positive")
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")

    device = torch.device(device)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses: list[float] = []

    while len(losses) < number_of_steps:
        made_progress = False
        for batch in batches:
            made_progress = True
            input_ids = batch.input_ids.to(device)
            target_ids = batch.target_ids.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model(input_ids), target_ids)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())

            if len(losses) == number_of_steps:
                break

        if not made_progress:
            raise ValueError("training batches must not be empty")

    return losses


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    batches: Iterable[NextTokenBatch],
    *,
    device: torch.device | str = "cpu",
) -> float:
    """Measure token-weighted loss without changing model parameters or mode."""
    device = torch.device(device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    try:
        for batch in batches:
            input_ids = batch.input_ids.to(device)
            target_ids = batch.target_ids.to(device)
            valid_tokens = int((target_ids != TARGET_IGNORE_ID).sum().item())
            if valid_tokens == 0:
                continue
            loss = next_token_loss(model(input_ids), target_ids)
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("evaluation batches must contain valid targets")
    return total_loss / total_tokens


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    step: int
    train_loss: float
    validation_loss: float
    learning_rate: float
    elapsed_seconds: float
    tokens_processed: int = 0
    tokens_per_second: float = 0.0
    peak_memory_bytes: int | None = None


def append_metrics(path: Path, metrics: EpochMetrics) -> None:
    """Append one dashboard-readable epoch record as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(asdict(metrics), sort_keys=True) + "\n")


def train_epochs(
    model: nn.Module,
    train_batches: Iterable[NextTokenBatch],
    validation_batches: Iterable[NextTokenBatch],
    *,
    training_evaluation_batches: Iterable[NextTokenBatch] | None = None,
    number_of_epochs: int,
    learning_rate: float,
    device: torch.device | str = "cpu",
    metrics_path: Path | None = None,
    on_epoch_end: (
        Callable[[nn.Module, torch.optim.Optimizer, EpochMetrics], None] | None
    ) = None,
) -> list[EpochMetrics]:
    """Train over complete epochs and measure train/validation loss each time."""
    if number_of_epochs <= 0:
        raise ValueError("number of epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")

    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history: list[EpochMetrics] = []
    step = 0
    tokens_processed = 0
    started_at = time.perf_counter()
    if training_evaluation_batches is None:
        training_evaluation_batches = train_batches

    for epoch in range(1, number_of_epochs + 1):
        model.train()
        made_progress = False
        epoch_tokens = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        epoch_started_at = time.perf_counter()
        for batch in train_batches:
            made_progress = True
            input_ids = batch.input_ids.to(device)
            target_ids = batch.target_ids.to(device)
            epoch_tokens += int((target_ids != TARGET_IGNORE_ID).sum().item())
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model(input_ids), target_ids)
            loss.backward()
            optimizer.step()
            step += 1
        if not made_progress:
            raise ValueError("training batches must not be empty")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_training_seconds = time.perf_counter() - epoch_started_at
        tokens_processed += epoch_tokens

        metrics = EpochMetrics(
            epoch=epoch,
            step=step,
            train_loss=evaluate_loss(
                model,
                training_evaluation_batches,
                device=device,
            ),
            validation_loss=evaluate_loss(model, validation_batches, device=device),
            learning_rate=optimizer.param_groups[0]["lr"],
            elapsed_seconds=time.perf_counter() - started_at,
            tokens_processed=tokens_processed,
            tokens_per_second=epoch_tokens / max(epoch_training_seconds, 1e-12),
            peak_memory_bytes=(
                torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None
            ),
        )
        history.append(metrics)
        if metrics_path is not None:
            append_metrics(metrics_path, metrics)
        if on_epoch_end is not None:
            on_epoch_end(model, optimizer, metrics)

    return history
