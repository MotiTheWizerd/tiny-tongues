import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from tiny_tongues.experiments import ExperimentManifest, ExperimentStore
from tiny_tongues.lab_api import create_app


class LabApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.runs_root = Path(self.temporary_directory.name)
        self.store = ExperimentStore(self.runs_root)
        manifest = ExperimentManifest.create(
            run_id="baseline-001",
            name="Baseline",
            code={"revision": "abc123", "dirty": False},
            environment={"device": "cpu"},
            dataset={"language": "luma-v0"},
            model={"parameter_count": 8214},
            training={"epochs": 5, "seed": 7},
            created_at="2026-12-01T12:00:00Z",
        ).with_progress(
            {"epoch": 1, "train_loss": 1.9, "validation_loss": 1.92},
            updated_at="2026-12-01T12:01:00Z",
        )
        self.store.create(manifest)
        run_directory = self.store.run_directory(manifest.run_id)
        (run_directory / "metrics.jsonl").write_text(
            json.dumps(
                {"epoch": 1, "train_loss": 1.9, "validation_loss": 1.92}
            )
            + "\n",
            encoding="utf-8",
        )
        (run_directory / "evaluation.json").write_text(
            json.dumps({"token_metrics": {"test": {"accuracy": 0.86}}}),
            encoding="utf-8",
        )
        # The API must never deserialize checkpoint contents to serve dashboards.
        (run_directory / "checkpoint.pt").write_bytes(b"not a real checkpoint")
        self.client = TestClient(create_app(self.runs_root))

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_health_reports_the_file_schema_version(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "schema_version": 1})

    def test_list_returns_dashboard_identity_without_loading_checkpoint(self) -> None:
        response = self.client.get("/api/experiments")
        self.assertEqual(response.status_code, 200)
        experiments = response.json()["experiments"]
        self.assertEqual(len(experiments), 1)
        self.assertEqual(experiments[0]["run_id"], "baseline-001")
        self.assertEqual(experiments[0]["model"]["parameter_count"], 8214)

    def test_detail_combines_manifest_metrics_and_evaluation(self) -> None:
        response = self.client.get("/api/experiments/baseline-001")
        self.assertEqual(response.status_code, 200)
        snapshot = response.json()
        self.assertEqual(snapshot["metrics"][0]["epoch"], 1)
        self.assertEqual(
            snapshot["evaluation"]["token_metrics"]["test"]["accuracy"],
            0.86,
        )

    def test_metrics_and_evaluation_can_be_polled_independently(self) -> None:
        metrics = self.client.get("/api/experiments/baseline-001/metrics")
        evaluation = self.client.get("/api/experiments/baseline-001/evaluation")
        self.assertEqual(metrics.json()["metrics"][0]["train_loss"], 1.9)
        self.assertEqual(
            evaluation.json()["evaluation"]["token_metrics"]["test"]["accuracy"],
            0.86,
        )

    def test_unknown_experiment_is_not_found(self) -> None:
        response = self.client.get("/api/experiments/missing")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "experiment not found")

    def test_api_exposes_no_mutating_experiment_method(self) -> None:
        response = self.client.post("/api/experiments", json={"run_id": "bad"})
        self.assertEqual(response.status_code, 405)

    def test_teacher_generation_uses_server_configuration(self) -> None:
        settings = ("https://teacher.example/chat/completions", "teacher-model", "secret")
        with patch("tiny_tongues.lab_api.teacher_settings", return_value=settings), patch(
            "tiny_tongues.lab_api.generate_examples", return_value="teacher reply"
        ) as generate:
            blocked = self.client.post(
                "/api/teacher/generate", json={"prompt": "Invent one pair"},
                headers={"Origin": "https://untrusted.example"},
            )
            self.assertEqual(blocked.status_code, 403)
            generate.assert_not_called()
            response = self.client.post(
                "/api/teacher/generate", json={"prompt": "Invent one pair"},
                headers={"Origin": "http://127.0.0.1:5173"},
            )
            generate.assert_called_once_with(settings, "Invent one pair")
        self.assertEqual(response.json(), {"model": "teacher-model", "text": "teacher reply"})

    def test_selected_openrouter_model_is_used_for_generation(self) -> None:
        settings = ("https://openrouter.ai/api/v1/chat/completions", "vendor/model:free", "secret")
        with patch("tiny_tongues.lab_api.openrouter_settings", return_value=settings) as configure, patch(
            "tiny_tongues.lab_api.generate_examples", return_value="teacher reply"
        ) as generate:
            response = self.client.post("/api/teacher/generate", json={
                "prompt": "Invent one pair", "model": "vendor/model:free",
            })
        configure.assert_called_once_with("vendor/model:free")
        generate.assert_called_once_with(settings, "Invent one pair")
        self.assertEqual(response.json()["model"], "vendor/model:free")

    def test_vite_development_origins_are_allowed_for_gets(self) -> None:
        response = self.client.options(
            "/api/experiments",
            headers={
                "Origin": "http://localhost:5174",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://localhost:5174",
        )


if __name__ == "__main__":
    unittest.main()
