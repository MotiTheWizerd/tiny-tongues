import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from tiny_tongues.experiments import (
    ExperimentManifest,
    ExperimentStore,
    read_json_lines,
)


def make_manifest(run_id: str = "baseline-001") -> ExperimentManifest:
    return ExperimentManifest.create(
        run_id=run_id,
        name="Baseline",
        code={"revision": "abc123", "dirty": False},
        environment={"device": "cpu"},
        dataset={"name": "baseline", "counts": {"train": 324}},
        model={"embedding_size": 16, "parameter_count": 8214},
        training={"epochs": 5, "seed": 7},
        created_at="2026-12-01T12:00:00Z",
    )


class ExperimentManifestTests(unittest.TestCase):
    def test_progress_and_completion_preserve_identity(self) -> None:
        manifest = make_manifest()
        progressed = manifest.with_progress(
            {"epoch": 1, "step": 21, "train_loss": 1.9},
            updated_at="2026-12-01T12:01:00Z",
        )
        completed = progressed.finish(completed_at="2026-12-01T12:02:00Z")

        self.assertEqual(completed.run_id, manifest.run_id)
        self.assertEqual(completed.latest_metrics["step"], 21)
        self.assertEqual(completed.status, "completed")
        self.assertEqual(completed.completed_at, "2026-12-01T12:02:00Z")

    def test_unsafe_run_and_artifact_paths_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "run ID"):
            make_manifest("../escape")

        payload = asdict(make_manifest())
        payload["artifacts"]["metrics"] = "../metrics.jsonl"
        with self.assertRaisesRegex(ValueError, "artifact paths"):
            ExperimentManifest.from_dict(payload)


class ExperimentStoreTests(unittest.TestCase):
    def test_store_lists_and_reads_complete_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ExperimentStore(Path(directory))
            manifest = make_manifest()
            store.create(manifest)
            run_directory = store.run_directory(manifest.run_id)
            (run_directory / "metrics.jsonl").write_text(
                json.dumps({"epoch": 1, "train_loss": 1.9}) + "\n",
                encoding="utf-8",
            )
            (run_directory / "evaluation.json").write_text(
                json.dumps({"token_metrics": {"test": {"accuracy": 0.86}}}),
                encoding="utf-8",
            )

            snapshot = store.snapshot(manifest.run_id)

            self.assertEqual(
                [item.run_id for item in store.list()], [manifest.run_id]
            )

        self.assertEqual(snapshot["manifest"]["name"], "Baseline")
        self.assertEqual(snapshot["metrics"][0]["epoch"], 1)
        self.assertEqual(
            snapshot["evaluation"]["token_metrics"]["test"]["accuracy"],
            0.86,
        )

    def test_create_refuses_to_replace_existing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ExperimentStore(Path(directory))
            store.create(make_manifest())
            with self.assertRaises(FileExistsError):
                store.create(make_manifest())

    def test_live_metrics_ignore_only_a_partial_last_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"epoch": 1}\n{"epoch":', encoding="utf-8")
            records = read_json_lines(path)
            self.assertEqual(records, [{"epoch": 1}])

            path.write_text('{"epoch":\n{"epoch": 2}\n', encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                read_json_lines(path)


if __name__ == "__main__":
    unittest.main()
