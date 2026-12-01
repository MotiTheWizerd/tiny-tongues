"""Serve experiment files and teacher generation to Tiny Tongues Lab."""

import json
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from tiny_tongues.experiments import EXPERIMENT_SCHEMA_VERSION, ExperimentStore
from tiny_tongues.teacher import (
    generate_examples, openrouter_models, openrouter_settings, teacher_settings,
)


DEFAULT_LAB_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "http://localhost:5173",
    "http://localhost:5174",
)
DATASET_SPLITS = ("train", "validation", "test")


class TeacherPrompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    model: str | None = Field(default=None, max_length=180, pattern=r"^[\w.-]+/[\w.:-]+$")


def create_app(
    runs_root: Path = Path("artifacts/runs"),
    *,
    allowed_origins: tuple[str, ...] = DEFAULT_LAB_ORIGINS,
    datasets_root: Path = Path("data"),
) -> FastAPI:
    """Create the Lab API over one Tiny Tongues runs directory."""
    store = ExperimentStore(runs_root)
    app = FastAPI(
        title="Tiny Tongues Lab API",
        version="0.1.0",
        description="Experiment metrics, corpus previews, and teacher generation.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/teacher")
    def get_teacher() -> dict[str, str | bool | None]:
        settings = teacher_settings()
        return {
            "model": settings[1] if settings else None,
            "openrouter_ready": openrouter_settings("openrouter/auto") is not None,
        }

    @app.get("/api/teacher/models")
    def list_teacher_models() -> dict[str, list[dict[str, str]]]:
        try:
            return {"models": openrouter_models()}
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(status_code=502, detail="OpenRouter catalog unavailable") from error

    @app.post("/api/teacher/generate")
    def generate_batch(body: TeacherPrompt, request: Request) -> dict[str, str]:
        if request.headers.get("origin") not in (None, *allowed_origins):
            raise HTTPException(status_code=403, detail="Origin is not allowed")
        settings = openrouter_settings(body.model) if body.model else teacher_settings()
        if settings is None:
            raise HTTPException(status_code=503, detail="Teacher is not configured")
        try:
            return {"model": settings[1], "text": generate_examples(settings, body.prompt)}
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise HTTPException(status_code=502, detail="Teacher request failed") from error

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
