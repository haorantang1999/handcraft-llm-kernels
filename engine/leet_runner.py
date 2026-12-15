"""Local runner for the imported LeetCode Hot 100 bank (``library/leetcode_hot100``).

Public API (see ``docs/LIBRARY_CONTRACT.md`` §2)::

    hot100_ids() -> list[str]
    load_hot100_meta(problem_id: str) -> dict
    run_hot100(problem_id, code=None, mode="reference", timeout_sec=10.0) -> dict

Design constraints:

* **User code is never imported in this process.**  Both reference and candidate
  runs are executed by a one-shot child process
  ``python -m engine.leet_worker <payload.json>``; the parent only reads
  ``meta.yaml`` / ``tests.json`` / ``solution.py`` as plain files and applies a
  hard wall-clock timeout (``timeout_sec + 10s``).
* The module is lightweight: only the standard library + PyYAML.  It must not
  import torch (the learning center imports it during server start-up).
* Each run gets a fresh directory under ``.tmp/leet/<uuid>/`` that is removed
  afterwards (set ``keep=True`` or ``HOT100_KEEP_TMP=1`` to inspect it).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

#: Repository root (``.../handcraft-llm-kernels``).
REPO_ROOT = Path(__file__).resolve().parent.parent
#: Root of the imported Hot 100 bank.
LIBRARY_DIR = REPO_ROOT / "library" / "leetcode_hot100"
#: Scratch root for one-shot child runs.
TMP_ROOT = REPO_ROOT / ".tmp" / "leet"
#: Worker entry point (executed as ``python -m engine.leet_worker``).
WORKER_MODULE = "engine.leet_worker"
#: Extra wall-clock budget on top of ``timeout_sec`` (contract §2.1).
HARD_TIMEOUT_MARGIN_SEC = 10.0
#: Supported comparison modes (contract §2.2 item 10).
COMPARE_MODES = ("exact", "unordered", "unordered_deep", "topo_order")
#: Verdicts returned by :func:`run_hot100`.
VERDICTS = ("PASSED", "WRONG_ANSWER", "RUNTIME_ERROR", "TIMEOUT", "NOT_FOUND", "ASSET_ERROR")
#: Case failure kinds reported internally by the worker.
_RUNTIME_KINDS = ("runtime",)
_ASSET_KINDS = ("asset",)
#: Max bytes of child stderr we read for crash diagnostics.
_STDERR_TAIL = 2000


class _AssetError(Exception):
    """Raised while loading/validating the on-disk problem assets."""

    def __init__(self, message: str, total: int = 0) -> None:
        super().__init__(message)
        self.message = message
        self.total = int(total)


# ---------------------------------------------------------------------------
# discovery helpers
# ---------------------------------------------------------------------------
def _normalize_id(problem_id: Any) -> str:
    """Normalise ``LC001`` / ``lc1`` / ``1``-like ids to ``LC<3+ digits>``."""
    text = str(problem_id).strip() if problem_id is not None else ""
    if not text:
        return ""
    upper = text.upper()
    if upper.startswith("LC") and upper[2:].isdigit():
        return "LC" + upper[2:].zfill(3)
    if upper.isdigit():
        return "LC" + upper.zfill(3)
    return upper


def _normalize_mode(mode: Any) -> str:
    value = str(mode or "").strip().lower()
    if value not in ("reference", "candidate"):
        raise ValueError(f"mode must be 'reference' or 'candidate', got {mode!r}")
    return value


def _scan_problem_dirs() -> dict[str, Path]:
    """Map ``LCxxx`` -> problem directory, sorted by LeetCode number."""
    found: dict[str, Path] = {}
    if not LIBRARY_DIR.is_dir():
        return found
    for path in LIBRARY_DIR.iterdir():
        if not path.is_dir():
            continue
        name = path.name
        if name.startswith("_") or name.startswith("."):
            continue
        prefix = name.split("_", 1)[0]
        if not prefix.isdigit():
            continue
        pid = "LC" + prefix.zfill(3)
        # First directory wins (duplicates are reported by validate_hot100.py).
        found.setdefault(pid, path)
    return found


def hot100_ids() -> list[str]:
    """Return the available Hot 100 item ids (``LC001`` … ``LC1143``), sorted."""
    return sorted(_scan_problem_dirs(), key=lambda pid: (int(pid[2:]), pid))


def load_hot100_meta(problem_id: str) -> dict:
    """Load ``meta.yaml`` for one Hot 100 item.

    Raises ``KeyError`` for an unknown id and ``FileNotFoundError`` when the
    directory exists but ``meta.yaml`` is missing.
    """
    pid = _normalize_id(problem_id)
    dirs = _scan_problem_dirs()
    problem_dir = dirs.get(pid)
    if problem_dir is None:
        raise KeyError(f"unknown hot100 problem_id: {problem_id!r}")
    meta_path = problem_dir / "meta.yaml"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing meta.yaml for {pid}: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    if not isinstance(meta, dict):
        raise ValueError(f"meta.yaml for {pid} is not a mapping")
    return meta


# ---------------------------------------------------------------------------
# result helpers
# ---------------------------------------------------------------------------
def _blank_result(problem_id: str, mode: str) -> dict:
    return {
        "problem_id": problem_id,
        "mode": mode,
        "verdict": "ASSET_ERROR",
        "passed": False,
        "total": 0,
        "passed_count": 0,
        "elapsed_ms": 0.0,
        "error_summary": None,
        "cases": [],
    }


def _public_case(entry: dict) -> dict:
    """Keep exactly the contract fields for one case record."""
    actual = entry.get("actual")
    if actual is not None and not isinstance(actual, str):
        actual = json.dumps(actual, ensure_ascii=False)
    return {
        "index": int(entry.get("index", 0)),
        "passed": bool(entry.get("passed", False)),
        "input": str(entry.get("input") or ""),
        "expected": str(entry.get("expected") or ""),
        "actual": actual,
        "error": entry.get("error"),
    }


def _placeholder_cases(core: dict, tests: list, message: str) -> list[dict]:
    """Build failed case records when the worker never produced a result."""
    cases: list[dict] = []
    for idx, case in enumerate(tests):
        try:
            if core.get("kind") == "ops":
                input_text = "ops=" + json.dumps(case.get("ops"), ensure_ascii=False) + ", args=" + json.dumps(
                    case.get("args"), ensure_ascii=False
                )
            else:
                params = core.get("params") or []
                names = [str(p.get("name", f"arg{i}")) for i, p in enumerate(params)]
                args = case.get("args") or []
                chunks = []
                for i, raw in enumerate(args):
                    if isinstance(raw, str) and raw.startswith("intersectB:"):
                        continue
                    name = names[i] if i < len(names) else f"arg{i}"
                    chunks.append(f"{name}=" + json.dumps(raw, ensure_ascii=False))
                input_text = ", ".join(chunks)
            expected_text = json.dumps(case.get("expected"), ensure_ascii=False)
        except Exception:  # noqa: BLE001 - placeholders must never raise
            input_text, expected_text = "", ""
        cases.append(
            {
                "index": idx,
                "passed": False,
                "input": input_text[:1000],
                "expected": expected_text[:1000],
                "actual": None,
                "error": message,
            }
        )
    return cases


def _first_line(text: str | None, limit: int = 500) -> str | None:
    if not text:
        return None
    line = str(text).strip().splitlines()[0].strip() if str(text).strip() else ""
    return line[:limit] if line else None


# ---------------------------------------------------------------------------
# asset loading
# ---------------------------------------------------------------------------
def _load_assets(problem_dir: Path, pid: str, mode: str, code: str | None) -> dict:
    """Read meta/tests/solution and validate the minimum runner contract."""
    meta_path = problem_dir / "meta.yaml"
    if not meta_path.is_file():
        raise _AssetError(f"missing asset: {meta_path.name}")
    try:
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise _AssetError(f"cannot parse meta.yaml: {type(exc).__name__}: {exc}") from exc
    if not isinstance(meta, dict):
        raise _AssetError("meta.yaml is not a mapping")
    if _normalize_id(meta.get("id")) != pid:
        raise _AssetError(f"meta.yaml id {meta.get('id')!r} does not match directory id {pid!r}")

    core = meta.get("core")
    if not isinstance(core, dict):
        raise _AssetError("meta.yaml is missing the 'core' mapping")
    kind = core.get("kind")
    if kind not in ("function", "ops"):
        raise _AssetError(f"unsupported core.kind: {kind!r}")
    if kind == "function":
        if not isinstance(core.get("method"), str) or not core.get("method"):
            raise _AssetError("core.method is missing for kind=function")
        if not isinstance(core.get("params"), list):
            raise _AssetError("core.params is missing for kind=function")
    else:
        if not isinstance(core.get("className"), str) or not core.get("className"):
            raise _AssetError("core.className is missing for kind=ops")

    tests_path = problem_dir / "tests.json"
    if not tests_path.is_file():
        raise _AssetError("missing asset: tests.json")
    try:
        tests_doc = json.loads(tests_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise _AssetError(f"cannot parse tests.json: {type(exc).__name__}: {exc}") from exc
    if not isinstance(tests_doc, dict):
        raise _AssetError("tests.json is not an object with core/acm keys")
    cases = tests_doc.get("core")
    if not isinstance(cases, list) or not cases:
        raise _AssetError("tests.json has no core cases")
    for idx, case in enumerate(cases):
        if not isinstance(case, dict) or "expected" not in case:
            raise _AssetError(f"tests.json core[{idx}] is malformed")
        if kind == "ops":
            if not isinstance(case.get("ops"), list) or not isinstance(case.get("args"), list):
                raise _AssetError(f"tests.json core[{idx}] is missing ops/args")
        elif not isinstance(case.get("args"), list):
            raise _AssetError(f"tests.json core[{idx}] is missing args")

    compare = meta.get("compare") or "exact"
    if compare not in COMPARE_MODES:
        raise _AssetError(f"unsupported compare mode: {compare!r}")

    if mode == "reference":
        solution_path = problem_dir / "solution.py"
        if not solution_path.is_file():
            raise _AssetError("missing asset: solution.py")
        try:
            run_code = solution_path.read_text(encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001
            raise _AssetError(f"cannot read solution.py: {type(exc).__name__}: {exc}") from exc
        if not run_code.strip():
            raise _AssetError("solution.py is empty")
    else:
        if code is None:
            raise _AssetError("candidate mode requires code")
        if not isinstance(code, str):
            raise _AssetError("candidate code must be a string")
        run_code = code.lstrip("\ufeff")
        if not run_code.strip():
            raise _AssetError("candidate code is empty")

    # 138 (copy list with random pointer): verify returned nodes are fresh objects.
    deep_copy_check = False
    try:
        number = int(meta.get("number"))
    except (TypeError, ValueError):
        number = -1
    params = core.get("params") or []
    first_type = params[0].get("type") if params and isinstance(params[0], dict) else None
    if number == 138 or (first_type == "randomList" and core.get("returns") == "randomList"):
        deep_copy_check = True

    return {
        "meta": meta,
        "core": core,
        "tests": cases,
        "compare": compare,
        "code": run_code,
        "deep_copy_check": deep_copy_check,
    }


# ---------------------------------------------------------------------------
# public runner
# ---------------------------------------------------------------------------
def run_hot100(
    problem_id: str,
    code: str | None = None,
    mode: str = "reference",
    timeout_sec: float = 10.0,
    *,
    keep: bool = False,
) -> dict:
    """Run one Hot 100 problem in an isolated child process.

    ``mode="reference"`` loads ``solution.py`` from the problem directory;
    ``mode="candidate"`` runs the supplied ``code`` string.  The returned dict
    follows the structure documented in ``docs/LIBRARY_CONTRACT.md`` §2.1.
    """
    started = time.perf_counter()
    norm_mode = _normalize_mode(mode)
    pid = _normalize_id(problem_id)
    try:
        timeout_value = float(timeout_sec)
    except (TypeError, ValueError):
        timeout_value = 10.0
    if not math.isfinite(timeout_value) or timeout_value <= 0:
        timeout_value = 10.0
    hard_timeout = timeout_value + HARD_TIMEOUT_MARGIN_SEC

    dirs = _scan_problem_dirs()
    problem_dir = dirs.get(pid)
    if problem_dir is None:
        result = _blank_result(pid or str(problem_id), norm_mode)
        result["verdict"] = "NOT_FOUND"
        result["error_summary"] = f"unknown problem_id: {problem_id!r}"
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        return result

    try:
        assets = _load_assets(problem_dir, pid, norm_mode, code)
    except _AssetError as exc:
        result = _blank_result(pid, norm_mode)
        result["verdict"] = "ASSET_ERROR"
        result["total"] = exc.total
        result["error_summary"] = exc.message[:500]
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        return result

    core = assets["core"]
    tests = assets["tests"]
    total = len(tests)

    keep_run = bool(keep) or os.environ.get("HOT100_KEEP_TMP", "").strip().lower() in ("1", "true", "yes", "on")
    run_id = uuid.uuid4().hex
    tmpdir = TMP_ROOT / run_id
    workdir = tmpdir / "work"
    payload_path = tmpdir / "payload.json"
    result_path = tmpdir / "result.json"
    stderr_path = tmpdir / "stderr.txt"

    payload = {
        "problem_id": pid,
        "mode": norm_mode,
        "code": assets["code"],
        "core": core,
        "compare": assets["compare"],
        "tests": tests,
        "deep_copy_check": assets["deep_copy_check"],
        "result_path": str(result_path),
        "workdir": str(workdir),
        "timeout_sec": timeout_value,
    }

    result = _blank_result(pid, norm_mode)
    result["total"] = total
    try:
        tmpdir.mkdir(parents=True, exist_ok=False)
        workdir.mkdir(parents=True, exist_ok=True)
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [sys.executable, "-m", WORKER_MODULE, str(payload_path)]

        timed_out = False
        returncode: int | None = None
        # The worker writes its structured result to result.json; the child's
        # stdout is irrelevant (and must never pollute the result), so discard it
        # and only keep a bounded stderr tail for crash diagnostics.
        with stderr_path.open("wb") as err_fh:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err_fh,
                    timeout=hard_timeout,
                    check=False,
                )
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True

        stderr_tail = ""
        try:
            stderr_tail = stderr_path.read_bytes()[-_STDERR_TAIL:].decode("utf-8", errors="replace").strip()
        except OSError:
            pass

        # ---- timeout -----------------------------------------------------
        if timed_out:
            message = (
                f"timeout after {timeout_value:g}s (hard limit {hard_timeout:g}s): "
                "child process killed by parent"
            )
            result["verdict"] = "TIMEOUT"
            result["passed"] = False
            result["passed_count"] = 0
            result["error_summary"] = message
            result["cases"] = _placeholder_cases(core, tests, message)
            return result

        # ---- worker result file -----------------------------------------
        worker_doc: dict | None = None
        read_error: str | None = None
        if result_path.is_file():
            try:
                raw = json.loads(result_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    worker_doc = raw
                else:
                    read_error = "worker result is not a JSON object"
            except Exception as exc:  # noqa: BLE001
                read_error = f"invalid worker result JSON: {type(exc).__name__}: {exc}"

        if worker_doc is None:
            detail = read_error or f"worker exited with code {returncode} without writing a result"
            if stderr_tail:
                detail = f"{detail}; stderr: {stderr_tail.splitlines()[-1][:300]}"
            result["verdict"] = "RUNTIME_ERROR"
            result["error_summary"] = detail[:500]
            result["cases"] = _placeholder_cases(core, tests, detail[:500])
            return result

        raw_cases = worker_doc.get("cases")
        if not isinstance(raw_cases, list):
            raw_cases = []
        if len(raw_cases) != total:
            # Worker crashed mid-way (or was killed): treat as a runtime/asset failure.
            kind = worker_doc.get("fatal_error_kind") or ("asset" if norm_mode == "reference" else "runtime")
            detail = worker_doc.get("fatal_error") or "worker returned an incomplete result"
            result["verdict"] = "ASSET_ERROR" if kind == "asset" else "RUNTIME_ERROR"
            result["error_summary"] = str(detail)[:500]
            result["cases"] = _placeholder_cases(core, tests, str(detail)[:500])
            return result

        # ---- verdict -----------------------------------------------------
        fatal_error = worker_doc.get("fatal_error")
        fatal_kind = worker_doc.get("fatal_error_kind")
        error_kinds = [c.get("error_kind") for c in raw_cases if isinstance(c, dict)]
        asset_errors = [c for c in raw_cases if isinstance(c, dict) and c.get("error_kind") in _ASSET_KINDS]
        runtime_errors = [c for c in raw_cases if isinstance(c, dict) and c.get("error_kind") in _RUNTIME_KINDS]
        failing = [c for c in raw_cases if isinstance(c, dict) and not c.get("passed")]

        public_cases = [_public_case(c if isinstance(c, dict) else {}) for c in raw_cases]
        passed_count = sum(1 for c in public_cases if c["passed"])

        if fatal_kind == "asset" or asset_errors:
            verdict = "ASSET_ERROR"
            summary_source = fatal_error if fatal_kind == "asset" and fatal_error else (
                asset_errors[0].get("error") if asset_errors else fatal_error
            )
            error_summary = _first_line(str(summary_source) if summary_source else "asset error")
        elif fatal_kind == "runtime" or runtime_errors:
            verdict = "RUNTIME_ERROR"
            summary_source = runtime_errors[0].get("error") if runtime_errors else fatal_error
            error_summary = _first_line(str(summary_source) if summary_source else "runtime error")
        elif passed_count == total and total > 0:
            verdict = "PASSED"
            error_summary = None
        else:
            verdict = "WRONG_ANSWER"
            first = failing[0] if failing else None
            if first is not None:
                if first.get("error"):
                    error_summary = _first_line(f"case {first.get('index', 0)}: {first.get('error')}")
                else:
                    error_summary = _first_line(
                        f"case {first.get('index', 0)} wrong answer: "
                        f"expected {first.get('expected')}, got {first.get('actual')}"
                    )
            else:
                error_summary = f"{total - passed_count}/{total} cases failed"

        result["verdict"] = verdict
        result["passed"] = verdict == "PASSED"
        result["passed_count"] = passed_count
        result["error_summary"] = error_summary
        result["cases"] = public_cases
        return result
    except OSError as exc:
        result["verdict"] = "ASSET_ERROR"
        result["error_summary"] = f"runner I/O error: {type(exc).__name__}: {exc}"[:500]
        result["cases"] = _placeholder_cases(core, tests, result["error_summary"])
        return result
    finally:
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        if not keep_run:
            shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# convenience helpers (used by CLI / tests / docs)
# ---------------------------------------------------------------------------
def run_reference(problem_id: str, timeout_sec: float = 10.0) -> dict:
    """Shortcut for ``run_hot100(problem_id, mode="reference")``."""
    return run_hot100(problem_id, mode="reference", timeout_sec=timeout_sec)


def run_candidate(problem_id: str, code: str, timeout_sec: float = 10.0) -> dict:
    """Shortcut for ``run_hot100(problem_id, code=code, mode="candidate")``."""
    return run_hot100(problem_id, code=code, mode="candidate", timeout_sec=timeout_sec)


__all__ = [
    "REPO_ROOT",
    "LIBRARY_DIR",
    "TMP_ROOT",
    "COMPARE_MODES",
    "VERDICTS",
    "hot100_ids",
    "load_hot100_meta",
    "run_hot100",
    "run_reference",
    "run_candidate",
]
