"""Stable, read-only-friendly experiment records for Tiny Tongues Lab."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPERIMENT_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
METRICS_FILENAME = "metrics.jsonl"
CHECKPOINT_FILENAME = "checkpoint.pt"
EVALUATION_FILENAME = "evaluation.json"
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_STATUSES = frozenset({"running", "completed", "failed", "interrupted"})


def utc_now() -> str:
    """Return a sortable UTC timestamp in the portable ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_run_id(run_id: str) -> None:
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run ID must start with an alphanumeric character and contain only "
            "letters, digits, dots, underscores, or hyphens"
        )


def _validate_artifact_path(path: str) -> None:
    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("artifact paths must be relative and stay inside the run")


@dataclass(frozen=True)
class ExperimentManifest:
    """The durable identity and configuration of one experiment run."""

    schema_version: int
    run_id: str
    name: str
    status: str
    created_at: str
    updated_at: str
    completed_at: str | None
    code: dict[str, Any]
    environment: dict[str, Any]
    dataset: dict[str, Any]
    model: dict[str, Any]
    training: dict[str, Any]
    artifacts: dict[str, str]
    latest_metrics: dict[str, int | float | None] | None = None
    failure: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self.schema_version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported experiment schema version: {self.schema_version}"
            )
        _validate_run_id(self.run_id)
        if not self.name.strip():
            raise ValueError("experiment name must not be empty")
        if self.status not in _STATUSES:
            raise ValueError(f"unsupported experiment status: {self.status}")
        for artifact_path in self.artifacts.values():
            _validate_artifact_path(artifact_path)

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        name: str,
        code: dict[str, Any],
        environment: dict[str, Any],
        dataset: dict[str, Any],
        model: dict[str, Any],
        training: dict[str, Any],
        created_at: str | None = None,
    ) -> ExperimentManifest:
        timestamp = created_at or utc_now()
        return cls(
            schema_version=EXPERIMENT_SCHEMA_VERSION,
            run_id=run_id,
            name=name,
            status="running",
            created_at=timestamp,
            updated_at=timestamp,
            completed_at=None,
            code=dict(code),
            environment=dict(environment),
            dataset=dict(dataset),
            model=dict(model),
            training=dict(training),
            artifacts={
                "metrics": METRICS_FILENAME,
                "checkpoint": CHECKPOINT_FILENAME,
                "evaluation": EVALUATION_FILENAME,
            },
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentManifest:
        try:
            return cls(**payload)
        except TypeError as error:
            raise ValueError(f"invalid experiment manifest: {error}") from error

    def with_progress(
        self,
        metrics: dict[str, int | float | None],
        *,
        updated_at: str | None = None,
    ) -> ExperimentManifest:
        if self.status != "running":
            raise ValueError("only a running experiment can record progress")
        return replace(
            self,
            latest_metrics=dict(metrics),
            updated_at=updated_at or utc_now(),
        )

    def finish(
        self,
        *,
        status: str = "completed",
        failure: dict[str, str] | None = None,
        completed_at: str | None = None,
    ) -> ExperimentManifest:
        if status not in {"completed", "failed", "interrupted"}:
            raise ValueError("finished status must be completed, failed, or interrupted")
        timestamp = completed_at or utc_now()
        return replace(
            self,
            status=status,
            updated_at=timestamp,
            completed_at=timestamp,
            failure=dict(failure) if failure is not None else None,
        )


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Replace a JSON document atomically so readers never see half a write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def read_json_lines(path: Path) -> list[dict[str, Any]]:
    """Read append-only JSONL, ignoring only a partial final live-write line."""
    if not path.exists():
        return []
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            is_partial_final_line = index == len(lines) - 1 and not content.endswith("\n")
            if is_partial_final_line:
                break
            raise
        if not isinstance(record, dict):
            raise ValueError(f"expected a JSON object on line {index + 1} of {path}")
        records.append(record)
    return records


class ExperimentStore:
    """Own run manifests and expose artifacts without loading model weights."""

    def __init__(self, runs_root: Path) -> None:
        self.runs_root = Path(runs_root)

    def run_directory(self, run_id: str) -> Path:
        _validate_run_id(run_id)
        return self.runs_root / run_id

    def create(self, manifest: ExperimentManifest) -> Path:
        path = self.run_directory(manifest.run_id) / MANIFEST_FILENAME
        if path.exists():
            raise FileExistsError(f"experiment already exists: {manifest.run_id}")
        write_json_atomic(path, asdict(manifest))
        return path

    def save(self, manifest: ExperimentManifest) -> None:
        path = self.run_directory(manifest.run_id) / MANIFEST_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"unknown experiment: {manifest.run_id}")
        write_json_atomic(path, asdict(manifest))

    def load(self, run_id: str) -> ExperimentManifest:
        path = self.run_directory(run_id) / MANIFEST_FILENAME
        return ExperimentManifest.from_dict(read_json_object(path))

    def list(self) -> list[ExperimentManifest]:
        if not self.runs_root.exists():
            return []
        manifests = []
        for path in self.runs_root.iterdir():
            manifest_path = path / MANIFEST_FILENAME
            if path.is_dir() and manifest_path.is_file():
                manifests.append(
                    ExperimentManifest.from_dict(read_json_object(manifest_path))
                )
        return sorted(manifests, key=lambda manifest: manifest.created_at, reverse=True)

    def read_metrics(self, run_id: str) -> list[dict[str, Any]]:
        manifest = self.load(run_id)
        return read_json_lines(
            self.run_directory(run_id) / manifest.artifacts["metrics"]
        )

    def read_evaluation(self, run_id: str) -> dict[str, Any] | None:
        manifest = self.load(run_id)
        path = self.run_directory(run_id) / manifest.artifacts["evaluation"]
        return read_json_object(path) if path.is_file() else None

    def snapshot(self, run_id: str) -> dict[str, Any]:
        manifest = self.load(run_id)
        return {
            "manifest": asdict(manifest),
            "metrics": self.read_metrics(run_id),
            "evaluation": self.read_evaluation(run_id),
        }
