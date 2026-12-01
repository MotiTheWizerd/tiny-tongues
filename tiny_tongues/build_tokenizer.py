"""Build a tokenizer from the training split, never validation or test."""

import argparse
import json
from pathlib import Path

from tiny_tongues.tokenizer import CharacterTokenizer


def training_texts(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line)["text"] for line in stream]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/baseline"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tokenizer.json"))
    args = parser.parse_args()

    tokenizer = CharacterTokenizer.train(training_texts(args.corpus / "train.jsonl"))
    tokenizer.save(args.output)
    print(f"Saved {len(tokenizer.tokens)} tokens to {args.output}")


if __name__ == "__main__":
    main()

