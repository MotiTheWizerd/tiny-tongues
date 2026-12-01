"""Run a small, reproducible Tiny Tongues baseline experiment."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from tiny_tongues.data import NextTokenDataset, make_data_loader
from tiny_tongues.checkpoint import save_checkpoint
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer
from tiny_tongues.training import set_random_seed, train_epochs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/baseline"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("artifacts/tokenizer.json"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("artifacts/runs/baseline-smoke/metrics.jsonl"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/runs/baseline-smoke/checkpoint.pt"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.metrics.exists():
        raise FileExistsError(
            f"metrics file already exists; choose a new run path: {args.metrics}"
        )
    if args.checkpoint.exists():
        raise FileExistsError(
            f"checkpoint already exists; choose a new run path: {args.checkpoint}"
        )

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    set_random_seed(args.seed)
    tokenizer = CharacterTokenizer.load(args.tokenizer)
    train_dataset = NextTokenDataset.from_jsonl(
        args.corpus / "train.jsonl",
        tokenizer,
    )
    validation_dataset = NextTokenDataset.from_jsonl(
        args.corpus / "validation.jsonl",
        tokenizer,
    )
    loader_arguments = {
        "batch_size": args.batch_size,
        "pad_id": tokenizer.pad_id,
        "seed": args.seed,
    }
    train_loader = make_data_loader(
        train_dataset,
        shuffle=True,
        **loader_arguments,
    )
    train_evaluation_loader = make_data_loader(
        train_dataset,
        shuffle=False,
        **loader_arguments,
    )
    validation_loader = make_data_loader(
        validation_dataset,
        shuffle=False,
        **loader_arguments,
    )
    model = TinyLanguageModel(
        vocabulary_size=len(tokenizer.tokens),
        embedding_size=16,
        maximum_sequence_length=64,
        number_of_blocks=2,
    )

    def save_latest_checkpoint(model, optimizer, metrics) -> None:
        save_checkpoint(
            args.checkpoint,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            epoch=metrics.epoch,
            step=metrics.step,
            seed=args.seed,
            metrics={
                "train_loss": metrics.train_loss,
                "validation_loss": metrics.validation_loss,
                "learning_rate": metrics.learning_rate,
                "elapsed_seconds": metrics.elapsed_seconds,
            },
        )

    history = train_epochs(
        model,
        train_loader,
        validation_loader,
        training_evaluation_batches=train_evaluation_loader,
        number_of_epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=device,
        metrics_path=args.metrics,
        on_epoch_end=save_latest_checkpoint,
    )
    for record in history:
        print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()
