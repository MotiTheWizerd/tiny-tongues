"""Training examples and padded batches for next-token prediction."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from tiny_tongues.tokenizer import CharacterTokenizer


TARGET_IGNORE_ID = -100


class NextTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Turn complete sentences into one-position-shifted input/target pairs."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: CharacterTokenizer,
        reply_starts: Sequence[int] | None = None,
    ) -> None:
        self.texts = tuple(texts)
        self.tokenizer = tokenizer
        self.reply_starts = tuple(reply_starts) if reply_starts is not None else (0,) * len(texts)

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        tokenizer: CharacterTokenizer,
    ) -> "NextTokenDataset":
        texts: list[str] = []
        reply_starts: list[int] = []
        with path.open(encoding="utf-8") as corpus:
            for line_number, line in enumerate(corpus, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("text")
                if not isinstance(text, str):
                    raise ValueError(f"line {line_number} has no string 'text' field")
                start = row.get("reply_start", 0)
                if type(start) is not int or not 0 <= start < max(1, len(text)):
                    raise ValueError(f"line {line_number} has an invalid reply_start")
                texts.append(text)
                reply_starts.append(start)
        return cls(texts, tokenizer, reply_starts)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = self.tokenizer.encode(self.texts[index])
        inputs = torch.tensor(token_ids[:-1], dtype=torch.long)
        targets = torch.tensor(token_ids[1:], dtype=torch.long)
        targets[:self.reply_starts[index]] = TARGET_IGNORE_ID
        return inputs, targets


@dataclass(frozen=True)
class NextTokenBatch:
    input_ids: torch.Tensor
    target_ids: torch.Tensor


class NextTokenCollator:
    """Pad shifted examples to a common length inside one batch."""

    def __init__(self, pad_id: int, target_ignore_id: int = TARGET_IGNORE_ID) -> None:
        self.pad_id = pad_id
        self.target_ignore_id = target_ignore_id

    def __call__(
        self,
        examples: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> NextTokenBatch:
        if not examples:
            raise ValueError("cannot collate an empty batch")

        maximum_length = max(inputs.shape[0] for inputs, _ in examples)
        batch_size = len(examples)
        input_ids = torch.full(
            (batch_size, maximum_length),
            self.pad_id,
            dtype=torch.long,
        )
        target_ids = torch.full(
            (batch_size, maximum_length),
            self.target_ignore_id,
            dtype=torch.long,
        )

        for row, (inputs, targets) in enumerate(examples):
            if inputs.shape != targets.shape:
                raise ValueError("input and target lengths must match")
            length = inputs.shape[0]
            input_ids[row, :length] = inputs
            target_ids[row, :length] = targets

        return NextTokenBatch(input_ids=input_ids, target_ids=target_ids)


def make_data_loader(
    dataset: NextTokenDataset,
    *,
    batch_size: int,
    pad_id: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[NextTokenBatch]:
    """Build a reproducibly ordered loader for next-token batches."""
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=NextTokenCollator(pad_id),
        generator=generator,
    )
