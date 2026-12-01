"""Generate the baseline Luma corpus as JSON Lines."""

import argparse
import json
from pathlib import Path

from tiny_tongues.language import split_examples


def write_corpus(output: Path) -> dict[str, int]:
    output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for split, examples in split_examples().items():
        destination = output / f"{split}.jsonl"
        with destination.open("w", encoding="utf-8") as stream:
            for example in examples:
                stream.write(json.dumps(example.record(), ensure_ascii=False) + "\n")
        counts[split] = len(examples)

    manifest = {"language": "luma-v0", "counts": counts}
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/baseline"))
    args = parser.parse_args()
    counts = write_corpus(args.output)
    print("Generated", ", ".join(f"{name}={count}" for name, count in counts.items()))


if __name__ == "__main__":
    main()

