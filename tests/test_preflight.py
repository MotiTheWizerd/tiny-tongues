import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tiny_tongues.preflight import (
    collect_preflight,
    query_nvidia_smi,
    readiness_message,
    render_text,
)


class NvidiaSmiTests(unittest.TestCase):
    @patch("tiny_tongues.preflight.shutil.which", return_value=None)
    def test_missing_command_is_reported_without_raising(self, _which) -> None:
        report = query_nvidia_smi()
        self.assertFalse(report["available"])
        self.assertEqual(report["error"], "not found")

    @patch("tiny_tongues.preflight.shutil.which", return_value="nvidia-smi")
    @patch("tiny_tongues.preflight.subprocess.run")
    def test_driver_rows_are_parsed(self, run, _which) -> None:
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="NVIDIA RTX 5060, 591.44, 8192\n",
            stderr="",
        )
        report = query_nvidia_smi()
        self.assertTrue(report["available"])
        self.assertEqual(report["gpus"][0]["name"], "NVIDIA RTX 5060")
        self.assertEqual(report["gpus"][0]["memory_mib"], 8192)


class PreflightReportTests(unittest.TestCase):
    @patch("tiny_tongues.preflight.query_nvidia_smi")
    @patch("tiny_tongues.preflight.torch.cuda")
    def test_cuda_device_is_reported_as_ready(self, cuda, nvidia_smi) -> None:
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        cuda.get_device_properties.return_value = SimpleNamespace(
            name="NVIDIA RTX 5060",
            total_memory=8 * 1024**3,
        )
        cuda.get_device_capability.return_value = (12, 0)
        nvidia_smi.return_value = {
            "available": True,
            "path": "nvidia-smi",
            "gpus": [
                {
                    "name": "NVIDIA RTX 5060",
                    "driver_version": "591.44",
                    "memory_mib": 8192,
                }
            ],
            "error": None,
        }

        report = collect_preflight()

        self.assertTrue(report["ready"])
        self.assertEqual(report["cuda_devices"][0]["compute_capability"], [12, 0])
        self.assertIn("CUDA ready", readiness_message(report))

    def test_cpu_only_message_explains_the_pytorch_build(self) -> None:
        report = {
            "ready": False,
            "pytorch_cuda_build": None,
            "nvidia_smi": {
                "available": True,
                "gpus": [],
            },
        }
        self.assertIn("CPU-only", readiness_message(report))

    def test_text_report_contains_the_decision_inputs(self) -> None:
        report = {
            "python": "3.12.3",
            "platform": "Windows-11",
            "pytorch": "2.15.0+cu128",
            "pytorch_cuda_build": "12.8",
            "cuda_available": True,
            "cuda_devices": [
                {
                    "index": 0,
                    "name": "NVIDIA RTX 5060",
                    "compute_capability": [12, 0],
                    "memory_bytes": 8 * 1024**3,
                }
            ],
            "nvidia_smi": {
                "available": True,
                "path": "nvidia-smi",
                "gpus": [
                    {
                        "name": "NVIDIA RTX 5060",
                        "driver_version": "591.44",
                        "memory_mib": 8192,
                    }
                ],
                "error": None,
            },
            "ready": True,
        }
        rendered = render_text(report)
        self.assertIn("driver 591.44", rendered)
        self.assertIn("CUDA ready", rendered)


if __name__ == "__main__":
    unittest.main()
