"""Environment probing (torch / CUDA / triton / python interpreter).

The web server and CLI must stay importable even when ``torch`` is missing from
the interpreter that launched them, therefore the probe runs in a throw-away
child process and is cached for the lifetime of the process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .curriculum import REPO_ROOT

_PROBE_SCRIPT = r"""
import json, sys
info = {"python": sys.version.split()[0], "executable": sys.executable}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda"] = bool(torch.cuda.is_available())
    if info["cuda"]:
        info["cuda_version"] = torch.version.cuda
        info["device_name"] = torch.cuda.get_device_name(0)
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu_memory_mb"] = round(props.total_memory / (1024 * 1024), 1)
            info["device_capability"] = f"{props.major}.{props.minor}"
        except Exception:
            pass
    else:
        info["device_name"] = None
except Exception as exc:  # noqa: BLE001
    info["torch_error"] = f"{type(exc).__name__}: {exc}"
try:
    import triton  # noqa: F401
    info["triton"] = getattr(triton, "__version__", "unknown")
except Exception as exc:  # noqa: BLE001
    info["triton_error"] = f"{type(exc).__name__}: {exc}"
print("__HCLK_ENV__" + json.dumps(info))
"""


@dataclass
class EnvironmentInfo:
    python_executable: str = sys.executable
    python_version: str = ""
    torch_version: str | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    device_name: str | None = None
    gpu_memory_mb: float | None = None
    device_capability: str | None = None
    triton_version: str | None = None
    torch_error: str | None = None
    triton_error: str | None = None
    repo_root: str = str(REPO_ROOT)

    @property
    def gpu_label(self) -> str:
        if self.cuda_available and self.device_name:
            memory = f" · {self.gpu_memory_mb / 1024:.1f} GB" if self.gpu_memory_mb else ""
            return f"{self.device_name} (CUDA {self.cuda_version}){memory}"
        return "CPU 回退模式（T0-T3 全量开启，Track 4 Triton 题优雅跳过）"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gpu_label"] = self.gpu_label
        data["triton_ready"] = bool(self.triton_version and self.cuda_available)
        return data


def _candidate_pythons() -> list[str]:
    override = os.environ.get("HCLK_PYTHON")
    candidates: list[str] = []
    if override:
        candidates.append(override)
    candidates.append(sys.executable)
    venv_python = REPO_ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if venv_python.is_file():
        candidates.append(str(venv_python))
    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _run_probe(python_executable: str) -> EnvironmentInfo | None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        completed = subprocess.run(
            [python_executable, "-c", _PROBE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=180,
            cwd=str(REPO_ROOT),
            env=env,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (completed.stdout or "").splitlines():
        if line.startswith("__HCLK_ENV__"):
            try:
                raw = json.loads(line[len("__HCLK_ENV__") :])
            except json.JSONDecodeError:
                return None
            info = EnvironmentInfo(
                python_executable=python_executable,
                python_version=str(raw.get("python", "")),
                torch_version=raw.get("torch"),
                cuda_available=bool(raw.get("cuda", False)),
                cuda_version=raw.get("cuda_version"),
                device_name=raw.get("device_name"),
                gpu_memory_mb=raw.get("gpu_memory_mb"),
                device_capability=raw.get("device_capability"),
                triton_version=raw.get("triton"),
                torch_error=raw.get("torch_error"),
                triton_error=raw.get("triton_error"),
            )
            return info
    return None


_LOCK = threading.Lock()
_CACHED: EnvironmentInfo | None = None


def probe_environment(refresh: bool = False) -> EnvironmentInfo:
    """Detect a torch-capable interpreter and its CUDA/triton status (cached)."""
    global _CACHED
    with _LOCK:
        if _CACHED is not None and not refresh:
            return _CACHED
        best: EnvironmentInfo | None = None
        for candidate in _candidate_pythons():
            info = _run_probe(candidate)
            if info is None:
                continue
            if best is None:
                best = info
            if info.torch_version:
                best = info
                break
        if best is None:
            best = EnvironmentInfo(torch_error="无法探测到可用的 Python 解释器")
        _CACHED = best
        return best


def python_executable() -> str:
    return probe_environment().python_executable


def cuda_available() -> bool:
    return probe_environment().cuda_available


def triton_ready() -> bool:
    env = probe_environment()
    return bool(env.triton_version and env.cuda_available)


def clear_cache() -> None:
    global _CACHED
    with _LOCK:
        _CACHED = None
