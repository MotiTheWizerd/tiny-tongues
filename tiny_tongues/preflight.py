"""Inspect a machine before running Tiny Tongues on CUDA."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from typing import Any

import torch


def query_nvidia_smi() -> dict[str, Any]:
    """Return driver-visible GPU rows without assuming nvidia-smi is installed."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "path": None, "gpus": [], "error": "not found"}

    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        return {
            "available": False,
            "path": executable,
            "gpus": [],
            "error": type(error).__name__,
        }

    gpus = []
    for row in result.stdout.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if len(fields) == 3:
            name, driver_version, memory_mib = fields
            gpus.append(
                {
                    "name": name,
                    "driver_version": driver_version,
                    "memory_mib": int(memory_mib),
                }
            )
    return {"available": True, "path": executable, "gpus": gpus, "error": None}


def collect_preflight() -> dict[str, Any]:
    """Collect driver and PyTorch views of the machine in a JSON-safe report."""
    cuda_available = torch.cuda.is_available()
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "compute_capability": list(torch.cuda.get_device_capability(index)),
                    "memory_bytes": properties.total_memory,
                }
            )

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "pytorch_cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": devices,
        "nvidia_smi": query_nvidia_smi(),
        "ready": cuda_available and bool(devices),
    }


def readiness_message(report: dict[str, Any]) -> str:
    if report["ready"]:
        device = report["cuda_devices"][0]
        memory_gib = device["memory_bytes"] / 1024**3
        return f"CUDA ready: {device['name']} ({memory_gib:.1f} GiB)"
    if not report["nvidia_smi"]["available"]:
        return "CUDA not ready: nvidia-smi did not report a usable NVIDIA driver"
    if report["pytorch_cuda_build"] is None:
        return "CUDA not ready: the installed PyTorch build is CPU-only"
    return "CUDA not ready: PyTorch cannot access a driver-visible GPU"


def render_text(report: dict[str, Any]) -> str:
    smi = report["nvidia_smi"]
    driver = (
        ", ".join(
            f"{gpu['name']} / driver {gpu['driver_version']} / {gpu['memory_mib']} MiB"
            for gpu in smi["gpus"]
        )
        if smi["gpus"]
        else f"unavailable ({smi['error']})"
    )
    return "\n".join(
        [
            "Tiny Tongues work-machine preflight",
            f"Python: {report['python']}",
            f"Platform: {report['platform']}",
            f"PyTorch: {report['pytorch']}",
            f"PyTorch CUDA build: {report['pytorch_cuda_build'] or 'none'}",
            f"nvidia-smi: {driver}",
            readiness_message(report),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    report = collect_preflight()
    print(json.dumps(report, indent=2, sort_keys=True) if args.as_json else render_text(report))
    return 2 if args.require_cuda and not report["ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
