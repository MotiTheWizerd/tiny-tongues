"""Evaluate a saved checkpoint on all Luma v0 splits and held-out pairs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from tiny_tongues.checkpoint import load_checkpoint
from tiny_tongues.data import NextTokenDataset, make_data_loader
from tiny_tongues.evaluation import (
    evaluate_held_out_completions,
    measure_token_predictions,
)
from tiny_tongues.language import split_examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("data/baseline"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    checkpoint = load_checkpoint(args.checkpoint, device=device)
    token_metrics = {}
    for split in ("train", "validation", "test"):
        dataset = NextTokenDataset.from_jsonl(
            args.corpus / f"{split}.jsonl",
            checkpoint.tokenizer,
        )
        loader = make_data_loader(
            dataset,
            batch_size=args.batch_size,
            pad_id=checkpoint.tokenizer.pad_id,
            shuffle=False,
            seed=checkpoint.seed,
        )
        token_metrics[split] = asdict(
            measure_token_predictions(checkpoint.model, loader, device=device)
        )

    examples = split_examples()
    report = {
        "checkpoint": {
            "epoch": checkpoint.epoch,
            "step": checkpoint.step,
            "seed": checkpoint.seed,
        },
        "token_metrics": token_metrics,
        "held_out_completions": {
            split: asdict(
                evaluate_held_out_completions(
                    checkpoint.model,
                    checkpoint.tokenizer,
                    examples[split],
                    device=device,
                )
            )
            for split in ("validation", "test")
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
