"""Provenance of a run: git commit, dirty tree, configuration hash, Python/package versions, hardware.

Pipeline position: every extraction summary, calibration file, training run and evaluation report
records `collect_run_provenance()`, so a result can be traced to the exact code and settings.
Standard library only (torch and mediapipe versions are read only when already importable).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPOSITORY_ROOT_FOLDER = Path(__file__).resolve().parents[2]
RELEVANT_PACKAGES = ("numpy", "torch", "mediapipe", "opencv-contrib-python", "opencv-python", "protobuf", "pyyaml",
                     "matplotlib", "gradio")


def compute_json_hash(value) -> str:
    """sha256 of the canonical JSON form (sorted keys) of any JSON-serialisable value."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_sha256(path: str | Path, chunk_size_in_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size_in_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_git_state(repository_folder: Path = REPOSITORY_ROOT_FOLDER) -> dict:
    """{'commit': full SHA or None, 'dirty': bool or None, 'branch': name or None}. Never raises."""
    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(["git", "-C", str(repository_folder), *arguments], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = os.environ.get("RAABTA_REPOSITORY_COMMIT") or git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status), "branch": git("rev-parse", "--abbrev-ref", "HEAD")}


def read_package_versions(names: tuple[str, ...] = RELEVANT_PACKAGES) -> dict:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def describe_hardware() -> dict:
    hardware = {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                "cpu_count": os.cpu_count(), "cuda_available": None, "gpu_names": []}
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        hardware["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            hardware["gpu_names"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return hardware


def collect_run_provenance(configuration: dict | None = None, extra: dict | None = None) -> dict:
    """Everything needed to trace a run. `configuration` is hashed, not copied."""
    provenance = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": read_git_state(),
        "python_version": sys.version.split()[0],
        "package_versions": read_package_versions(),
        "hardware": describe_hardware(),
    }
    if configuration is not None:
        provenance["configuration_hash"] = compute_json_hash(configuration)
    if extra:
        provenance.update(extra)
    return provenance
