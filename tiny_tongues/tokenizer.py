"""A small, deterministic character tokenizer.

The vocabulary is learned from training text only. Four special tokens make
sequence boundaries, future batching, and unseen characters explicit.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


@dataclass(frozen=True)
class CharacterTokenizer:
    tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError(f"vocabulary must begin with {SPECIAL_TOKENS}")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary tokens must be unique")

    @classmethod
    def train(cls, texts: Iterable[str]) -> "CharacterTokenizer":
        characters = sorted({character for text in texts for character in text})
        return cls(SPECIAL_TOKENS + tuple(characters))

    @property
    def token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.tokens)}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    def encode(self, text: str, *, boundaries: bool = True) -> list[int]:
        lookup = self.token_to_id
        unknown = lookup["<unk>"]
        ids = [lookup.get(character, unknown) for character in text]
        if boundaries:
            ids = [lookup["<bos>"], *ids, lookup["<eos>"]]
        return ids

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> str:
        pieces: list[str] = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.tokens):
                raise ValueError(f"token id out of range: {token_id}")
            token = self.tokens[token_id]
            if skip_special and token in SPECIAL_TOKENS:
                continue
            pieces.append(token)
        return "".join(pieces)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"type": "character", "tokens": self.tokens}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CharacterTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("type") != "character":
            raise ValueError("not a character tokenizer")
        return cls(tuple(payload["tokens"]))

