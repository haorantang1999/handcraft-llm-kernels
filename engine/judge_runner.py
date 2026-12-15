"""Four-gate judge runner (parent side).

User code is **never** imported in this process. Each submission is written to a
throw-away directory and executed by ``python -m engine.worker`` with a hard
wall-clock timeout, so infinite loops / CUDA OOM / illegal memory accesses can
never take down the FastAPI server or the CLI.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .curriculum import (
    REPO_ROOT,
    TMP_DIR,
    Problem,
    get_problem,
    problem_map,
)
from .envprobe import EnvironmentInfo, probe_environment
from .results import blank_result
from .sanitize import sanitize_buggy_source

JUDGE_DIR = TMP_DIR / "judge"

#: Extra wall clock granted on top of the compute budget for interpreter start,
#: torch import and the Gate 4 benchmark.
STARTUP_BUDGET_SEC = 60
BENCHMARK_BUDGET_SEC = 25

_RESULT_MARKER = "__HCLK_RESULT__"


@dataclass
class JudgeOptions:
    benchmark: bool = True
    timeout_sec: float | None = None
    benchmark_repeats: int | None = None
    keep_artifacts: bool = False
    device_hint: str | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalise_mode(mode: str, variant: int | None) -> tuple[str, int | None]:
    mode = (mode or "handcraft").strip().lower()
    if mode in ("handcraft", "whiteboard", "白板"):
        return "handcraft", None
    if mode in ("bughunt", "bug_hunt", "bug-hunt", "硅谷排错", "排错"):
        variant = variant or 1
        return f"bug_hunt_{variant}", variant
    if mode in ("bug_hunt_1", "bug_hunt_2"):
        return mode, int(mode[-1])
    if mode == "mock":
        return "mock", None
    return mode, variant


def _base_meta(problem: Problem, mode: str, variant: int | None) -> dict[str, Any]:
    return {
        "problem_id": problem.id,
        "title": problem.title,
        "track": problem.track,
        "mode": mode,
        "variant": variant,
        "requires_grad": problem.requires_grad,
        "requires_cuda": problem.requires_cuda,
    }


def _enrich(result: dict[str, Any], problem: Problem, mode: str, variant: int | None) -> dict[str, Any]:
    result.update(
        {
            "problem_id": problem.id,
            "title": problem.title,
            "track": problem.track,
            "mode": mode,
            "variant": variant,
            "requires_grad": problem.requires_grad,
            "requires_cuda": problem.requires_cuda,
            "judge_id": uuid.uuid4().hex[:12],
            "judged_at": _now_iso(),
        }
    )
    return result


def _skipped_result(problem: Problem, mode: str, variant: int | None, detail: str) -> dict[str, Any]:
    result = blank_result(_base_meta(problem, mode, variant))
    result["verdict"] = "SKIPPED_CUDA"
    for key in ("gate2", "gate3", "gate4"):
        result["gates"][key]["status"] = "SKIPPED"
        result["gates"][key]["detail"] = detail
    result["error_summary"] = detail
    return _enrich(result, problem, mode, variant)


def _run_worker(
    problem: Problem,
    code: str,
    mode: str,
    variant: int | None,
    options: JudgeOptions,
) -> tuple[dict[str, Any] | None, str, float]:
    """Spawn the sandboxed worker. Returns (raw_result, console_output, wall_sec)."""
    JAVA_DIR = JUDGE_DIR
    JAVA_DIR.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    run_dir = JAVA_DIR / f"{problem.id}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = run_dir / "candidate.py"
    candidate_path.write_text(code, encoding="utf-8")
    result_path = run_dir / "result.json"
    payload_path = run_dir / "payload.json"

    env_info: EnvironmentInfo = probe_environment()
    timeout_sec = float(options.timeout_sec if options.timeout_sec is not None else problem.timeout_sec)
    repeats = int(options.benchmark_repeats or 5)
    payload = {
        "problem_id": problem.id,
        "problem_dir": str(problem.problem_dir),
        "candidate_path": str(candidate_path),
        "result_path": str(result_path),
        "repo_root": str(REPO_ROOT),
        "mode": mode,
        "variant": variant,
        "banned_calls": list(problem.banned_calls),
        "requires_grad": bool(problem.requires_grad),
        "requires_cuda": bool(problem.requires_cuda),
        "timeout_sec": timeout_sec,
        "benchmark": bool(options.benchmark),
        "benchmark_repeats": repeats,
        "torch_threads": int(os.environ.get("HCLK_TORCH_THREADS", "1")),
        "run_id": run_id,
    }
    payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    env = dict(os.environ)
    python_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + python_path if python_path else "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONHASHSEED"] = "0"
    # Judge cases use tiny tensors: single-threaded BLAS is both faster and far
    # more predictable when several judges run in parallel (avoids oversubscription).
    for thread_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env.setdefault(thread_var, "1")
    env.pop("PYTHONSTARTUP", None)

    wall_budget = timeout_sec + STARTUP_BUDGET_SEC + (BENCHMARK_BUDGET_SEC if options.benchmark else 0)
    python = env_info.python_executable or sys.executable
    started = time.perf_counter()
    stdout = ""
    stderr = ""
    timed_out = False
    try:
        process = subprocess.Popen(
            [python, "-m", "engine.worker", str(payload_path)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            stdout, stderr = process.communicate(timeout=wall_budget)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            try:
                stdout, stderr = process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
    except OSError as exc:
        stderr = f"failed to spawn judge worker: {exc}"
    wall_sec = time.perf_counter() - started

    logger_output = ((stdout or "") + "\n" + (stderr or "")).strip()
    raw: dict[str, Any] | None = None
    if result_path.is_file():
        try:
            raw = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raw = None
    if timed_out:
        raw = raw or blank_result(_base_meta(problem, mode, variant))
        raw["verdict"] = "TIMEOUT"
        raw["error_summary"] = (
            f"硬超时：进程在 {wall_budget:.0f}s 内未完成，已强制终止（计算预算 {timeout_sec:g}s）"
        )
        for gate in raw.get("gates", {}).values():
            if gate.get("status") == "PENDING":
                gate["status"] = "SKIPPED"
                gate["detail"] = "硬超时终止，门禁未完成"
        raw["timeout"] = True
    if not options.keep_artifacts:
        shutil.rmtree(run_dir, ignore_errors=True)
    return raw, logger_output, wall_sec


def judge_code(
    problem_id: str,
    code: str,
    mode: str = "handcraft",
    variant: int | None = None,
    options: JudgeOptions | None = None,
) -> dict[str, Any]:
    """Judge ``code`` for ``problem_id`` and return the structured verdict."""
    options = options or JudgeOptions()
    problem = get_problem(problem_id)
    mode, variant = _normalise_mode(mode, variant)
    started = time.perf_counter()

    if not isinstance(code, str) or not code.strip():
        result = blank_result(_base_meta(problem, mode, variant))
        result["verdict"] = "RUNTIME_ERROR"
        result["error_summary"] = "提交内容为空"
        result["gates"]["gate1"]["status"] = "SKIPPED"
        result["gates"]["gate1"]["detail"] = "空提交"
        for key in ("gate2", "gate3", "gate4"):
            result["gates"][key]["status"] = "SKIPPED"
        result["duration_sec"] = 0
        return _enrich(result, problem, mode, variant)

    env_info = probe_environment()
    if problem.requires_cuda and not env_info.cuda_available:
        result = _skipped_result(
            problem,
            mode,
            variant,
            "当前环境无 NVIDIA CUDA / Triton，Track 4 按规范标记为 [需要 CUDA 环境] 并跳过执行",
        )
        result["duration_sec"] = 0
        return _enrich(result, problem, mode, variant)

    raw, console, wall_sec = _run_worker(problem, code, mode, variant, options)
    if raw is None:
        result = blank_result(_base_meta(problem, mode, variant))
        result["verdict"] = "RUNTIME_ERROR"
        tail = "\n".join(console.splitlines()[-25:]) if console else "worker 未产出 result.json 且无输出"
        result["error_summary"] = f"判题子进程异常退出：\n{tail}"[-2000:]
        for gate in result["gates"].values():
            gate["status"] = "SKIPPED"
            gate["detail"] = "判题子进程异常退出"
        result["duration_sec"] = round(wall_sec)
        return _enrich(result, problem, mode, variant)

    # Fill missing pieces defensively.
    result = blank_result(_base_meta(problem, mode, variant)) | raw
    result.setdefault("gates", blank_result()["gates"])
    result["verdict"] = result.get("verdict") or "RUNTIME_ERROR"
    result["console_output"] = console[-4000:]
    result["duration_sec"] = round(wall_sec)
    result["compute_elapsed_sec"] = result.get("compute_elapsed_sec") or 0.0
    result["environment"] = {
        **(raw.get("environment") or {}),
        "python": env_info.python_executable,
        "torch": env_info.torch_version,
        "cuda_available": env_info.cuda_available,
        "device_name": env_info.device_name,
        "triton": env_info.triton_version,
    }
    result["code_sha256"] = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    result["code_lines"] = len(code.splitlines())
    return _enrich(result, problem, mode, variant)


def judge_file(
    problem_id: str,
    path: str | Path,
    mode: str = "handcraft",
    variant: int | None = None,
    options: JudgeOptions | None = None,
) -> dict[str, Any]:
    return judge_code(problem_id, Path(path).read_text(encoding="utf-8"), mode, variant, options)


# ---------------------------------------------------------------------------
# asset helpers shared by CLI / server / self-check
# ---------------------------------------------------------------------------
def read_source(problem: Problem, which: str) -> str:
    """``which`` ∈ starter | reference | buggy_1 | buggy_2 | test_suite."""
    mapping = {
        "starter": problem.starter_path,
        "reference": problem.reference_path,
        "buggy_1": problem.buggy_paths[0],
        "buggy_2": problem.buggy_paths[1],
        "test_suite": problem.test_suite_path,
    }
    path = mapping.get(which)
    if path is None:
        raise KeyError(f"unknown asset {which!r}")
    return path.read_text(encoding="utf-8")


def code_for_mode(problem: Problem, mode: str = "handcraft", variant: int | None = None) -> tuple[str, int | None]:
    """Return the source a learner should start from for the requested mode."""
    mode_norm, variant_norm = _normalise_mode(mode, variant)
    if mode_norm.startswith("bug_hunt"):
        variant_norm = variant_norm or 1
        which = "buggy_1" if variant_norm == 1 else "buggy_2"
        # Never leak the injected root cause through the buggy file's docstring.
        return sanitize_buggy_source(read_source(problem, which), problem.id), variant_norm
    return read_source(problem, "starter"), None


def judge_reference(problem_id: str, options: JudgeOptions | None = None) -> dict[str, Any]:
    problem = get_problem(problem_id)
    return judge_code(problem_id, read_source(problem, "reference"), "handcraft", None, options)


def judge_buggy(problem_id: str, variant: int, options: JudgeOptions | None = None) -> dict[str, Any]:
    problem = get_problem(problem_id)
    which = "buggy_1" if variant == 1 else "buggy_2"
    mode = f"bug_hunt_{1 if variant == 1 else 2}"
    return judge_code(problem_id, read_source(problem, which), mode, variant, options)


def all_problem_ids() -> list[str]:
    return list(problem_map().keys())
