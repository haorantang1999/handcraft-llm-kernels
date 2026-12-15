#!/usr/bin/env python
"""Full-curriculum self-check with the real four-gate judge.

Stage-2 acceptance criteria (SPEC.md):
  * every ``reference.py`` must be PASSED           (T0-T3: 20/20 on CPU)
  * every ``buggy_1.py`` / ``buggy_2.py`` must be *behaviourally* captured
    (SHAPE_ERROR / NUMERICAL_FAIL / GRAD_FAIL) — 48/48
  * every ``test_suite.py`` must be contract-valid and its independent pytest
    suite must pass

Usage:
    python tools/selfcheck.py                 # full run (parallel)
    python tools/selfcheck.py --jobs 4 --no-bench
    python tools/selfcheck.py --only T0,T1    # track filter
    python tools/selfcheck.py --skip-pytest --json-report data/selfcheck.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import SILENT_BUG_VERDICTS, VERDICT_LABELS  # noqa: E402
from engine.curriculum import (  # noqa: E402
    DATA_DIR,
    load_problems,
    load_tracks,
    validate_assets,
)
from engine.envprobe import probe_environment  # noqa: E402
from engine.console import ensure_console, mark  # noqa: E402
from engine.judge_runner import JudgeOptions, judge_buggy, judge_reference  # noqa: E402

QWEN_COLORS = {  # kept simple: ANSI only when stdout is a tty
    "PASS": "\033[32m",
    "FAIL": "\033[31m",
    "SKIP": "\033[33m",
    "DIM": "\033[2m",
    "RESET": "\033[0m",
}


def _c(text: str, color: str) -> str:
    if not sys.stdout.isatty():
        return text
    return f"{QWEN_COLORS.get(color, '')}{text}{QWEN_COLORS['RESET']}"


def _short(text: str | None, limit: int = 220) -> str:
    if not text:
        return ""
    return " ".join(str(text).split())[:limit]


def run_pytest(problem_id: str) -> dict:
    problem = next(p for p in load_problems() if p.id == problem_id)
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(problem.test_suite_path), "-q", "--no-header", "-x"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    return {
        "ok": completed.returncode == 0,
        "seconds": round(time.perf_counter() - started, 2),
        "tail": "\n".join(output.strip().splitlines()[-6:]),
        "returncode": completed.returncode,
    }


def check_one(problem_id: str, *, benchmark: bool, run_tests: bool) -> dict:
    problem = next(p for p in load_problems() if p.id == problem_id)
    static_only = problem.requires_cuda and not probe_environment().cuda_available
    entry: dict = {
        "problem_id": problem_id,
        "static_only": static_only,
        "reference": None,
        "buggy": {},
        "pytest": None,
        "ok": False,
        "seconds": 0.0,
    }
    started = time.perf_counter()
    options = JudgeOptions(benchmark=benchmark)
    try:
        ref = judge_reference(problem_id, options)
        entry["reference"] = {
            "verdict": ref["verdict"],
            "error": _short(ref.get("error_summary")),
            "max_abs_diff": ref.get("max_abs_diff"),
            "grad_max_abs_diff": ref.get("grad_max_abs_diff"),
            "impl_ms": ref.get("gates", {}).get("gate4", {}).get("impl_ms"),
            "device": ref.get("environment", {}).get("device_name") or "cpu",
        }
        for variant in (1, 2):
            bug = judge_buggy(problem_id, variant, options)
            skipped_static = static_only and bug["verdict"] == "SKIPPED_CUDA"
            entry["buggy"][f"buggy_{variant}"] = {
                "verdict": bug["verdict"],
                "error": _short(bug.get("error_summary")),
                "caught": bug["verdict"] in SILENT_BUG_VERDICTS
                or skipped_static,
                "static_skipped": skipped_static,
            }
    except BaseException as exc:  # noqa: BLE001
        entry["fatal"] = f"{type(exc).__name__}: {exc}"
    if run_tests:
        try:
            entry["pytest"] = run_pytest(problem_id)
        except BaseException as exc:  # noqa: BLE001
            entry["pytest"] = {"ok": False, "tail": f"{type(exc).__name__}: {exc}"}
    ref_verdict = (entry.get("reference") or {}).get("verdict")
    ref_ok = ref_verdict == "PASSED" or (static_only and ref_verdict == "SKIPPED_CUDA")
    buggies_ok = all(item.get("caught") for item in entry["buggy"].values()) and len(entry["buggy"]) == 2
    pytest_ok = entry["pytest"] is None or entry["pytest"].get("ok", False)
    entry["ok"] = bool(ref_ok and buggies_ok and pytest_ok and "fatal" not in entry)
    entry["seconds"] = round(time.perf_counter() - started, 1)
    return entry


def main(argv: list[str] | None = None) -> int:
    ensure_console()
    parser = argparse.ArgumentParser(description="handcraft-llm-kernels full self-check")
    parser.add_argument("--jobs", type=int, default=4, help="parallel judge workers")
    parser.add_argument("--no-bench", action="store_true", help="skip Gate 4 benchmark")
    parser.add_argument("--skip-pytest", action="store_true", help="skip per-problem pytest")
    parser.add_argument("--only", default="", help="comma separated track ids, e.g. T0,T1")
    parser.add_argument("--ids", default="", help="comma separated problem ids, e.g. T1-01,T1-03")
    parser.add_argument("--json-report", default=str(DATA_DIR / "selfcheck_report.json"))
    parser.add_argument("--no-clean", action="store_true", help="keep .tmp/judge artifacts")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    env = probe_environment()
    problems = load_problems()
    if args.only:
        wanted = {token.strip().upper() for token in args.only.split(",") if token.strip()}
        problems = [p for p in problems if p.track in wanted]
    if args.ids:
        wanted_ids = {token.strip().upper() for token in args.ids.split(",") if token.strip()}
        problems = [p for p in problems if p.id in wanted_ids]
    tracks = {track.id: track.name for track in load_tracks()}

    print("=" * 78)
    print(" handcraft-llm-kernels · 阶段 2 全量题库自检（四重门禁真实判题）")
    print("=" * 78)
    print(f" 解释器 : {env.python_executable}")
    print(f" PyTorch: {env.torch_version or '缺失'}  |  CUDA: {'可用' if env.cuda_available else '不可用 → CPU 回退'}")
    print(f" 题目数 : {len(problems)}  并行度: {args.jobs}  Benchmark: {'on' if not args.no_bench else 'off'}")
    print("-" * 78)

    structural = validate_assets()
    selected_ids = {problem.id for problem in problems}
    hard_structural = [
        issue for issue in structural if ": missing " in issue and issue.split(":", 1)[0] in selected_ids
    ]
    if hard_structural:
        print(_c("[FAIL] 题库结构不完整：", "FAIL"))
        for issue in hard_structural:
            print("   -", issue)
        return 2

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {
            pool.submit(check_one, problem.id, benchmark=not args.no_bench, run_tests=not args.skip_pytest): problem
            for problem in problems
        }
        for future in as_completed(futures):
            problem = futures[future]
            try:
                entry = future.result()
            except BaseException as exc:  # noqa: BLE001
                entry = {
                    "problem_id": problem.id,
                    "ok": False,
                    "fatal": f"{type(exc).__name__}: {exc}",
                    "reference": None,
                    "buggy": {},
                    "pytest": None,
                }
            results.append(entry)
            ref = (entry.get("reference") or {}).get("verdict", "FATAL")
            bugs = " ".join(v.get("verdict", "?")[:14] for v in entry["buggy"].values()) or "-"
            flag = _c("PASS", "PASS") if entry["ok"] else _c("FAIL", "FAIL")
            print(
                f" [{flag}] {problem.id}  ref={ref:<11} buggy=[{bugs:<32}] "
                f"pytest={('pass' if (entry.get('pytest') or {}).get('ok') else ('skip' if not entry.get('pytest') else 'FAIL'))}"
            )

    results.sort(key=lambda item: item["problem_id"])
    total = len(results)
    ref_pass = sum(1 for r in results if (r.get("reference") or {}).get("verdict") == "PASSED")
    ref_skip = sum(1 for r in results if (r.get("reference") or {}).get("verdict") == "SKIPPED_CUDA")
    buggy_total = sum(len(r["buggy"]) for r in results)
    buggy_caught = sum(1 for r in results for item in r["buggy"].values() if item.get("caught"))
    buggy_static_skipped = sum(
        1 for r in results for item in r["buggy"].values() if item.get("static_skipped")
    )
    behavioral_total = buggy_total - buggy_static_skipped
    behavioral_caught = buggy_caught - buggy_static_skipped
    pytest_ran = [r for r in results if r.get("pytest") is not None]
    pytest_pass = sum(1 for r in pytest_ran if r["pytest"].get("ok"))
    all_ok = all(r["ok"] for r in results)

    elapsed = time.perf_counter() - started
    print("-" * 78)
    print(f" 参考实现 PASSED           : {ref_pass}/{total}" + (f"  (SKIPPED_CUDA: {ref_skip})" if ref_skip else ""))
    print(f" 静默 Bug 被精准拦截       : {behavioral_caught}/{behavioral_total}")
    if buggy_static_skipped:
        print(f" Track 4 无 CUDA 静态校验  : {buggy_static_skipped}/{buggy_static_skipped}（Gate1 AST + 合约，待 GPU 复跑）")
    print(f" test_suite pytest         : {pytest_pass}/{len(pytest_ran) if pytest_ran else 0}")
    print(f" 总耗时                    : {elapsed:.1f}s")
    print(
        " 最终结论                  : "
        + (_c(mark("ALL GREEN ✅", "ALL GREEN [OK]"), "PASS") if all_ok else _c(mark("FAILED ❌", "FAILED XX"), "FAIL"))
    )
    print("=" * 78)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": env.to_dict(),
        "totals": {
            "problems": total,
            "reference_passed": ref_pass,
            "reference_skipped_cuda": ref_skip,
            "buggy_total": buggy_total,
            "buggy_caught": buggy_caught,
            "buggy_static_skipped": buggy_static_skipped,
            "pytest_passed": pytest_pass,
            "pytest_total": len(pytest_ran),
            "elapsed_sec": round(elapsed, 1),
            "all_green": all_ok,
        },
        "tracks": tracks,
        "problems": results,
    }
    report_path = Path(args.json_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f" 报告已写入: {report_path}")

    if not args.no_clean:
        shutil.rmtree(REPO_ROOT / ".tmp" / "judge", ignore_errors=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
