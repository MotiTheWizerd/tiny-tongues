"""Read-only HTTP boundary between experiment files and Tiny Tongues Lab."""

import json
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from tiny_tongues.experiments import EXPERIMENT_SCHEMA_VERSION, ExperimentStore


DEFAULT_LAB_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "http://localhost:5173",
    "http://localhost:5174",
)
DATASET_SPLITS = ("train", "validation", "test")


def create_app(
    runs_root: Path = Path("artifacts/runs"),
    *,
    allowed_origins: tuple[str, ...] = DEFAULT_LAB_ORIGINS,
    datasets_root: Path = Path("data"),
) -> FastAPI:
    """Create a read-only API over one Tiny Tongues runs directory."""
    store = ExperimentStore(runs_root)
    app = FastAPI(
        title="Tiny Tongues Lab API",
        version="0.1.0",
        description="Read-only experiment metadata, metrics, and evaluations.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(allowed_origins),
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    def ensure_run_exists(run_id: str) -> None:
        try:
            store.load(run_id)
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=404, detail="experiment not found") from error

    @app.get("/api/health")
    def health() -> dict[str, int | str]:
        return {"status": "ok", "schema_version": EXPERIMENT_SCHEMA_VERSION}

    @app.get("/api/datasets")
    def list_datasets() -> dict[str, object]:
        datasets = []
        root = datasets_root.resolve()
        for manifest_path in sorted(datasets_root.glob("*/manifest.json")):
            folder = manifest_path.parent
            files = [folder / f"{split}.jsonl" for split in DATASET_SPLITS]
            try:
                if not all(
                    path.is_file() and path.resolve().is_relative_to(root)
                    for path in (manifest_path, *files)
                ):
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                counts = {split: manifest["counts"][split] for split in DATASET_SPLITS}
                if not isinstance(manifest["language"], str) or any(
                    type(count) is not int or count < 0 for count in counts.values()
                ):
                    continue
                with files[0].open(encoding="utf-8") as rows:
                    samples = [json.loads(line)["text"] for line in islice(rows, 3)]
                if not all(isinstance(sample, str) for sample in samples):
                    continue
                datasets.append({
                    "path": folder.as_posix(),
                    "language": manifest["language"],
                    "counts": counts,
                    "samples": samples,
                })
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return {"datasets": datasets}

    @app.get("/api/experiments")
    def list_experiments() -> dict[str, object]:
        return {
            "schema_version": EXPERIMENT_SCHEMA_VERSION,
            "experiments": [asdict(manifest) for manifest in store.list()],
        }

    @app.get("/api/experiments/{run_id}")
    def get_experiment(run_id: str) -> dict[str, object]:
        ensure_run_exists(run_id)
        return store.snapshot(run_id)

    @app.get("/api/experiments/{run_id}/metrics")
    def get_metrics(run_id: str) -> dict[str, object]:
        ensure_run_exists(run_id)
        return {"run_id": run_id, "metrics": store.read_metrics(run_id)}

    @app.get("/api/experiments/{run_id}/evaluation")
    def get_evaluation(run_id: str) -> dict[str, object]:
        ensure_run_exists(run_id)
        return {"run_id": run_id, "evaluation": store.read_evaluation(run_id)}

    return app


app = create_app()
