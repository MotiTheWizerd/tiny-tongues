"""Read-only HTTP boundary between experiment files and Tiny Tongues Lab."""

from dataclasses import asdict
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


def create_app(
    runs_root: Path = Path("artifacts/runs"),
    *,
    allowed_origins: tuple[str, ...] = DEFAULT_LAB_ORIGINS,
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
