"""Sandboxed judge child process.

The parent (:mod:`engine.judge_runner`) writes a JSON payload to disk and runs::

    python -m engine.worker <payload.json>

This module imports the submitted candidate, the reference implementation and
the problem test suite, runs Gate 1..4 and writes a structured JSON result next
to the payload. It is the *only* place where user code is ever imported.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from engine.results import blank_result


def _blank_result(payload: dict[str, Any]) -> dict[str, Any]:
    return blank_result(payload)


def _write(path: str | Path, result: dict[str, Any]) -> None:
    target = Path(path)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)


def _finish(result: dict[str, Any], payload: dict[str, Any], verdict: str, detail: str | None = None) -> None:
    result["verdict"] = verdict
    if detail is not None:
        result["error_summary"] = detail[:1200]
    _write(payload["result_path"], result)


def _skipped_gates(result: dict[str, Any], reason: str) -> None:
    """Mark gates that never executed as SKIPPED (never overwrite a real status)."""
    for key in ("gate2", "gate3", "gate4"):
        gate = result["gates"][key]
        if gate["status"] == "PENDING":
            gate["status"] = "SKIPPED"
            gate["detail"] = reason


def _run(payload: dict[str, Any], result: dict[str, Any]) -> None:
    import torch  # imported late so import failures become structured verdicts

    try:
        torch.set_num_threads(int(payload.get("torch_threads", 1)))
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001 - already initialised or unsupported
        pass

    from engine import harness
    from engine import ast_guard

    result["environment"] = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    problem_dir = Path(payload["problem_dir"])
    code = Path(payload["candidate_path"]).read_text(encoding="utf-8")
    banned_calls = list(payload.get("banned_calls") or [])
    requires_cuda = bool(payload.get("requires_cuda", False))
    timeout_sec = float(payload.get("timeout_sec", 15))
    problem_id = payload["problem_id"]

    # ----------------------------------------------------------- Gate 1 ----
    gate1 = result["gates"]["gate1"]
    report = ast_guard.scan_code(code, banned_calls, problem_id=problem_id)
    gate1["scanned_lines"] = report.scanned_lines
    gate1["banned_calls"] = report.banned_calls
    if report.syntax_error:
        gate1["status"] = "FAIL"
        gate1["detail"] = ast_guard.format_violations(report)
        gate1["syntax_error"] = report.syntax_error
        return _finish(result, payload, "RUNTIME_ERROR", gate1["detail"])
    if not report.ok:
        gate1["status"] = "FAIL"
        gate1["violations"] = [v.to_dict() for v in report.violations]
        gate1["detail"] = ast_guard.format_violations(report)
        return _finish(result, payload, "FORBIDDEN_API", gate1["detail"])
    gate1["status"] = "PASS"
    gate1["detail"] = f"AST 扫描通过（{report.scanned_lines} 行，禁用清单 {len(banned_calls)} 项）"

    # ------------------------------------------------ CUDA graceful skip --
    if requires_cuda and not torch.cuda.is_available():
        _skipped_gates(result, "需要 NVIDIA CUDA 环境，已按规范优雅跳过该 Track 的执行")
        result["gates"]["gate4"]["detail"] = "需 CUDA 环境（Triton）"
        return _finish(result, payload, "SKIPPED_CUDA", "无 CUDA 环境，Track 4 Triton 题跳过执行")

    # ------------------------------------------------------ load assets ----
    candidate_path = payload["candidate_path"]
    try:
        candidate = harness.load_module_from_path(candidate_path, f"hclk_candidate_{payload['run_id']}")
    except BaseException as exc:  # noqa: BLE001
        detail = f"候选代码 import 失败: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"
        result["gates"]["gate2"]["status"] = "FAIL"
        result["gates"]["gate2"]["detail"] = detail[-1000:]
        _skipped_gates(result, "前置门禁失败")
        result["gates"]["gate2"]["status"] = "FAIL"
        return _finish(result, payload, "RUNTIME_ERROR", detail)

    try:
        suite = harness.load_module_from_path(problem_dir / "test_suite.py", f"hclk_suite_{payload['run_id']}")
        issues = harness.validate_suite(suite, problem_id, bool(payload.get("requires_grad", True)))
        if issues:
            raise ValueError("; ".join(issues))
    except BaseException as exc:  # noqa: BLE001
        detail = f"test_suite.py 合约校验失败: {type(exc).__name__}: {exc}"
        return _finish(result, payload, "ASSET_ERROR", detail)

    try:
        reference = harness.load_module_from_path(
            problem_dir / "reference.py", f"hclk_reference_{payload['run_id']}"
        )
    except BaseException as exc:  # noqa: BLE001
        detail = f"reference.py import 失败: {type(exc).__name__}: {exc}"
        return _finish(result, payload, "ASSET_ERROR", detail)

    cases = harness.ordered_cases(suite)
    result["case_specs"] = [
        {"name": c.name, "kind": c.kind, "seed": c.seed, "requires_grad": c.requires_grad, "note": c.note}
        for c in cases
    ]

    # --------------------------------------------- Gate 2 / Gate 3 run -----
    case_results: list[dict[str, Any]] = []
    started = time.perf_counter()
    for case in cases:
        outcome = harness.run_case(candidate, reference, suite, case)
        case_results.append(outcome)
        if outcome["stage"] == "asset":
            break
    compute_elapsed = time.perf_counter() - started
    result["compute_elapsed_sec"] = round(compute_elapsed, 3)
    result["case_results"] = case_results

    def _first(stages: tuple[str, ...]) -> dict[str, Any] | None:
        for outcome in case_results:
            if outcome["stage"] in stages:
                return outcome
        return None

    gate2 = result["gates"]["gate2"]
    gate2["cases"] = [
        {
            "case": c["case"],
            "kind": c["kind"],
            "stage": c["stage"],
            "ok": c["ok"],
            "max_abs_diff": c["max_abs_diff"],
            "note": c.get("note", ""),
            "detail": c.get("detail", "")[:400],
        }
        for c in case_results
    ]
    asset_failure = _first(("asset",))
    if asset_failure is not None:
        gate2["status"] = "FAIL"
        gate2["detail"] = asset_failure["detail"]
        _skipped_gates(result, "题库资产异常，后续门禁未执行")
        return _finish(result, payload, "ASSET_ERROR", asset_failure["detail"])

    boundary_failure = _first(("shape", "runtime"))
    if boundary_failure is not None:
        gate2["status"] = "FAIL"
        gate2["detail"] = boundary_failure["detail"]
        _skipped_gates(result, "Gate 2 失败，后续门禁未执行")
        verdict = "SHAPE_ERROR" if boundary_failure["stage"] == "shape" else "RUNTIME_ERROR"
        result["max_abs_diff"] = _max_of(result["case_results"], "max_abs_diff")
        return _finish(result, payload, verdict, boundary_failure["detail"])
    gate2["status"] = "PASS"
    kinds = sorted({c["kind"] for c in case_results})
    gate2["detail"] = f"{len(case_results)} 组确定性用例全部通过形状/边界契约（覆盖 {', '.join(kinds)}）"

    # ----------------------------------------------------------- Gate 3 ----
    gate3 = result["gates"]["gate3"]
    numerical_failure = _first(("numerical",))
    grad_failure = _first(("grad",))
    result["max_abs_diff"] = _max_of(result["case_results"], "max_abs_diff")
    result["grad_max_abs_diff"] = _max_of(result["case_results"], "grad_max_abs_diff")
    gate3["forward_max_abs_diff"] = result["max_abs_diff"]
    gate3["grad_max_abs_diff"] = result["grad_max_abs_diff"]
    if numerical_failure is not None:
        gate3["status"] = "FAIL"
        gate3["detail"] = numerical_failure["detail"]
        _skipped_gates(result, "Gate 3 失败")
        return _finish(result, payload, "NUMERICAL_FAIL", numerical_failure["detail"])
    if grad_failure is not None:
        gate3["status"] = "FAIL"
        gate3["detail"] = grad_failure["detail"]
        _skipped_gates(result, "Gate 3 失败")
        return _finish(result, payload, "GRAD_FAIL", grad_failure["detail"])
    gate3["status"] = "PASS"
    grad_note = (
        f"反向梯度已比对（grad_max_abs_diff={result['grad_max_abs_diff']:.3g}）"
        if result["grad_max_abs_diff"] is not None
        else "本题为无梯度算子，仅校验前向精度"
    )
    gate3["detail"] = (
        f"FP32/低精度前向全部对齐（forward_max_abs_diff={result['max_abs_diff']:.3g}）；{grad_note}"
    )

    if compute_elapsed > timeout_sec:
        result["gates"]["gate4"]["status"] = "SKIPPED"
        result["gates"]["gate4"]["detail"] = "超出计算预算，未执行 Benchmark"
        return _finish(
            result,
            payload,
            "TIMEOUT",
            f"用户代码计算耗时 {compute_elapsed:.2f}s 超出 {timeout_sec:g}s 预算",
        )

    # ----------------------------------------------------------- Gate 4 ----
    gate4 = result["gates"]["gate4"]
    repeats = int(payload.get("benchmark_repeats", 5))
    normal_case = next((c for c in cases if c.kind == "normal"), cases[0])
    bench = harness.benchmark(candidate, reference, suite, normal_case, repeats=repeats, warmup=1)
    result["benchmark"] = bench
    gate4.update(
        {
            "device": bench.get("device"),
            "impl_ms": bench.get("impl_ms"),
            "ref_ms": bench.get("ref_ms"),
            "speedup": bench.get("speedup"),
            "impl_peak_mb": bench.get("impl_peak_mb"),
            "ref_peak_mb": bench.get("ref_peak_mb"),
        }
    )
    if bench.get("impl_ms") is None:
        gate4["status"] = "FAIL"
        gate4["detail"] = bench.get("detail", "Benchmark 失败")
    else:
        gate4["status"] = "PASS"
        speed = f" · {bench['speedup']:.2f}x vs ref" if bench.get("speedup") else ""
        gate4["detail"] = (
            f"{bench['device']} 中位耗时 impl={bench['impl_ms']:.3f} ms / ref={bench['ref_ms']:.3f} ms{speed}"
        )

    _finish(result, payload, "PASSED", None)


def _max_of(cases: list[dict[str, Any]], key: str) -> float | None:
    values = [float(c[key]) for c in cases if c.get(key) is not None]
    if not values:
        return None
    return max(values)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python -m engine.worker <payload.json>", file=sys.stderr)
        return 2
    payload_path = Path(argv[1])
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    result = _blank_result(payload)
    try:
        repo_root = str(payload.get("repo_root") or "")
        if repo_root and repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        _run(payload, result)
        return 0
    except BaseException as exc:  # noqa: BLE001 - the parent must always get a verdict
        result = _blank_result(payload) if not result.get("gates") else result
        detail = f"judge worker crashed: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=10)}"
        for gate in result["gates"].values():
            if gate["status"] in ("PENDING",):
                gate["status"] = "SKIPPED"
        try:
            _finish(result, payload, "RUNTIME_ERROR", detail)
        except BaseException:  # noqa: BLE001
            print(detail, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
