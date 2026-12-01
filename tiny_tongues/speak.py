"""Load a checkpoint and generate one deterministic Luma sample."""

import argparse
from pathlib import Path

import torch

from tiny_tongues.checkpoint import load_checkpoint
from tiny_tongues.generation import greedy_generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--maximum-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    checkpoint = load_checkpoint(args.checkpoint, device=device)
    result = greedy_generate(
        checkpoint.model,
        checkpoint.tokenizer,
        prompt=args.prompt,
        maximum_new_tokens=args.maximum_new_tokens,
        device=device,
    )
    print(result.text)
    print(f"stop_reason={result.stop_reason}")


if __name__ == "__main__":
    main()
