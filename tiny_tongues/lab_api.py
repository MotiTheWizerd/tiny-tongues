"""Serve experiment files and teacher generation to Tiny Tongues Lab."""

import json
import subprocess
import sys
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from tiny_tongues.experiments import EXPERIMENT_SCHEMA_VERSION, ExperimentStore, write_json_atomic
from tiny_tongues.pilot import check_examples, prompt_for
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


class PilotExample(BaseModel):
    user: str = Field(min_length=1, max_length=500)
    assistant: str = Field(min_length=1, max_length=300)
    teacher: str | None = Field(default=None, max_length=180)


class PilotRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    examples: list[PilotExample] = Field(min_length=1, max_length=2000)
    epochs: int = Field(default=15, ge=1, le=100)
    number_only: bool = False


class ChatQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def create_app(
    runs_root: Path = Path("artifacts/runs"),
    *,
    allowed_origins: tuple[str, ...] = DEFAULT_LAB_ORIGINS,
    datasets_root: Path = Path("data"),
) -> FastAPI:
    """Create the Lab API over one Tiny Tongues runs directory."""
    store = ExperimentStore(runs_root)
    pilot_lock = Lock()
    active_pilot: tuple[str, subprocess.Popen] | None = None
    app = FastAPI(
        title="Tiny Tongues Lab API",
        version="0.1.0",
        description="Experiment metrics, corpus previews, and teacher generation.",
    )

    @app.post("/api/pilots", status_code=202)
    def start_pilot(body: PilotRequest, request: Request) -> dict:
        nonlocal active_pilot
        if request.headers.get("origin") not in (None, *allowed_origins):
            raise HTTPException(status_code=403, detail="Origin is not allowed")
        accepted, rejected = check_examples([example.model_dump() for example in body.examples])
        if len(accepted) < 4:
            raise HTTPException(status_code=422, detail={
                "message": "Need at least four verified examples to start a pilot.", "rejected": rejected,
            })
        with pilot_lock:
            if active_pilot is not None and active_pilot[1].poll() is None:
                raise HTTPException(status_code=409, detail="A pilot is already running")
            run_id = f"pilot-{uuid4().hex}"
            job = store.run_directory(run_id).resolve() / "pilot"
            job.mkdir(parents=True, exist_ok=False)
            state = {"run_id": run_id, "status": "preparing", "rejected": rejected}
            write_json_atomic(job / "request.json", {
                "name": body.name, "epochs": body.epochs, "examples": accepted, "rejected": rejected,
                "number_only": body.number_only,
            })
            write_json_atomic(job / "status.json", state)
            try:
                with (job / "worker.log").open("wb") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-m", "tiny_tongues.pilot", str(job)],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                active_pilot = (run_id, process)
            except OSError as error:
                write_json_atomic(job / "status.json", {**state, "status": "failed", "error": "Could not launch pilot worker"})
                raise HTTPException(status_code=500, detail="Could not launch pilot worker") from error
        return state

    @app.get("/api/pilots/{run_id}")
    def get_pilot(run_id: str) -> dict:
        try:
            path = store.run_directory(run_id) / "pilot" / "status.json"
            state = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=404, detail="Pilot not found") from error
        with pilot_lock:
            if active_pilot and active_pilot[0] == run_id and active_pilot[1].poll() not in (None, 0):
                state.update(status="failed", error="Pilot worker exited unexpectedly. See the run's pilot/worker.log.")
                write_json_atomic(path, state)
        return state

    @app.post("/api/pilots/{run_id}/chat")
    def chat_with_pilot(run_id: str, body: ChatQuestion, request: Request) -> dict[str, str]:
        if request.headers.get("origin") not in (None, *allowed_origins):
            raise HTTPException(status_code=403, detail="Origin is not allowed")
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Enter a question")
        try:
            manifest = store.load(run_id)
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=404, detail="Pilot run not found") from error
        if manifest.status != "completed" or manifest.dataset.get("format") != "assistant-reply":
            raise HTTPException(status_code=409, detail="Select a completed conversation pilot")

        import torch

        from tiny_tongues.checkpoint import load_checkpoint
        from tiny_tongues.generation import greedy_generate

        device = "cuda" if torch.cuda.is_available() else "cpu"
        path = store.run_directory(run_id) / "checkpoint.pt"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Checkpoint file is missing")
        checkpoint = load_checkpoint(path, device=device)
        prompt = prompt_for(question)
        remaining = checkpoint.model.config.maximum_sequence_length - len(prompt) - 1
        if remaining < 1:
            raise HTTPException(status_code=422, detail="Question is too long for this checkpoint")
        result = greedy_generate(checkpoint.model, checkpoint.tokenizer, prompt=prompt,
                                 device=device, maximum_new_tokens=min(48, remaining))
        return {"reply": checkpoint.tokenizer.decode(result.generated_token_ids).strip()}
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
