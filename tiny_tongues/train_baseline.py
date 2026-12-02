"""Run a small, reproducible Tiny Tongues baseline experiment."""

import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

from tiny_tongues.data import NextTokenDataset, make_data_loader
from tiny_tongues.checkpoint import save_checkpoint
from tiny_tongues.experiments import ExperimentManifest, ExperimentStore
from tiny_tongues.model import TinyLanguageModel
from tiny_tongues.tokenizer import CharacterTokenizer
from tiny_tongues.training import set_random_seed, train_epochs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/baseline"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("artifacts/tokenizer.json"),
    )
    parser.add_argument("--run-id", default="baseline-smoke")
    parser.add_argument("--run-name", default="Luma v0 baseline")
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--embedding-size", type=int, default=16)
    parser.add_argument("--number-of-blocks", type=int, default=2)
    parser.add_argument("--number-of-heads", type=int, default=1)
    parser.add_argument("--expansion-factor", type=int, default=4)
    parser.add_argument("--maximum-sequence-length", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    store = ExperimentStore(args.runs_root)
    run_directory = store.run_directory(args.run_id)
    metrics_path = run_directory / "metrics.jsonl"
    checkpoint_path = run_directory / "checkpoint.pt"
    if metrics_path.exists():
        raise FileExistsError(
            f"metrics file already exists; choose a new run ID: {metrics_path}"
        )
    if checkpoint_path.exists():
        raise FileExistsError(
            f"checkpoint already exists; choose a new run ID: {checkpoint_path}"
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
        embedding_size=args.embedding_size,
        maximum_sequence_length=args.maximum_sequence_length,
        number_of_blocks=args.number_of_blocks,
        number_of_heads=args.number_of_heads,
        expansion_factor=args.expansion_factor,
    )

    try:
        project_root = Path(__file__).resolve().parents[1]
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            cwd=project_root,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                cwd=project_root,
                text=True,
            ).stdout.strip()
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = None
        dirty = None

    corpus_manifest_path = args.corpus / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    manifest = ExperimentManifest.create(
        run_id=args.run_id,
        name=args.run_name,
        code={"revision": revision, "dirty": dirty},
        environment={
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "platform": platform.platform(),
            "device": str(device),
            "cuda": torch.version.cuda,
            "gpu": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
        dataset={
            "path": args.corpus.as_posix(),
            "tokenizer": args.tokenizer.as_posix(),
            **corpus_manifest,
        },
        model={
            **asdict(model.config),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        },
        training={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        },
    )
    store.create(manifest)

    def save_latest_checkpoint(model, optimizer, metrics) -> None:
        nonlocal manifest
        save_checkpoint(
            checkpoint_path,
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
                "tokens_processed": metrics.tokens_processed,
                "tokens_per_second": metrics.tokens_per_second,
                "peak_memory_bytes": metrics.peak_memory_bytes,
            },
        )
        manifest = manifest.with_progress(asdict(metrics))
        store.save(manifest)

    try:
        history = train_epochs(
            model,
            train_loader,
            validation_loader,
            training_evaluation_batches=train_evaluation_loader,
            number_of_epochs=args.epochs,
            learning_rate=args.learning_rate,
            device=device,
            metrics_path=metrics_path,
            on_epoch_end=save_latest_checkpoint,
        )
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        manifest = manifest.finish(
            status=status,
            failure={"type": type(error).__name__, "message": str(error)},
        )
        store.save(manifest)
        raise
    manifest = manifest.finish()
    store.save(manifest)
    for record in history:
        print(json.dumps(asdict(record), sort_keys=True))


if __name__ == "__main__":
    main()
