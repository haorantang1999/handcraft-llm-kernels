#!/usr/bin/env python
"""Verify one problem's asset quartet with the real four-gate judge.

Checks, in order:
  1. structural presence of the 6 asset files + meta.yaml schema
  2. test_suite.py contract (4 case kinds, >=4 cases, autograd case present)
  3. reference.py must be PASSED (or SKIPPED_CUDA on a machine without CUDA)
  4. buggy_1.py / buggy_2.py must be *behaviourally captured* — one of
     SHAPE_ERROR / NUMERICAL_FAIL / GRAD_FAIL, never a crash or a forbidden API

Usage:
    python tools/verify_problem.py T1-01
    python tools/verify_problem.py T1-01 --no-bench --quiet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import SILENT_BUG_VERDICTS, VERDICT_LABELS  # noqa: E402
from engine.curriculum import get_problem, validate_assets  # noqa: E402
from engine.judge_runner import JudgeOptions, judge_buggy, judge_reference, read_source  # noqa: E402
from engine.envprobe import probe_environment  # noqa: E402

#: test_suite.py is NOT scanned by Gate 1 on purpose: its independent pytest
#: oracle is allowed to reference the banned high-level API (e.g. F.silu as the
#: ground truth the hand-written version is compared against).
ASSET_KEYS = ("starter", "reference", "buggy_1", "buggy_2")


def _brief(result: dict) -> str:
    return (result.get("error_summary") or result.get("gates", {}).get("gate1", {}).get("detail") or "")[:500]


def verify(problem_id: str, *, benchmark: bool = True, verbose: bool = True) -> dict:
    problem = get_problem(problem_id)
    env = probe_environment()
    report: dict = {"problem_id": problem_id, "ok": True, "checks": [], "details": {}}

    def check(name: str, ok: bool, detail: str) -> None:
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            report["ok"] = False

    issues = [issue for issue in validate_assets() if issue.startswith(problem_id + ":")]
    check("资产文件完整性", not issues, "; ".join(issues) or "6 个文件齐全")

    # ---- Gate 1 static: starter/reference/buggy must all be AST clean ----
    from engine import ast_guard

    static_problems: list[str] = []
    static_report: dict[str, dict] = {}
    for key in ASSET_KEYS:
        try:
            code = read_source(problem, key)
        except Exception as exc:  # noqa: BLE001
            static_problems.append(f"{key}: 无法读取 ({exc})")
            continue
        scan = ast_guard.scan_code(code, problem.banned_calls, problem_id=problem_id)
        static_report[key] = scan.to_dict()
        if not scan.ok:
            kind = "语法错误" if scan.syntax_error else "命中禁用 API"
            static_problems.append(f"{key}: {kind} -> {ast_guard.format_violations(scan)[:200]}")
    check("Gate1 静态扫描（含 buggy 变体）", not static_problems, "; ".join(static_problems) or "全部 AST 干净")
    report["details"]["static"] = static_report

    # ---- test_suite contract -------------------------------------------
    try:
        from engine import harness

        suite = harness.load_module_from_path(problem.test_suite_path, f"hclk_contract_{problem_id}")
        suite_issues = harness.validate_suite(suite, problem_id, problem.requires_grad)
        check("test_suite 合约", not suite_issues, "; ".join(suite_issues) or "CASE_SPECS 覆盖 4 类边界")
        report["details"]["cases"] = [
            {"name": c.name, "kind": c.kind, "seed": c.seed, "requires_grad": c.requires_grad}
            for c in getattr(suite, "CASE_SPECS", [])
        ]
    except BaseException as exc:  # noqa: BLE001
        check("test_suite 合约", False, f"{type(exc).__name__}: {exc}")
        if verbose:
            print(f"[FAIL] {problem_id} test_suite 无法加载: {exc}")
        return report

    options = JudgeOptions(benchmark=benchmark)

    # No CUDA on this machine: Track 4 can only be validated statically. The
    # judge returns SKIPPED_CUDA for reference *and* buggy variants, which is
    # the SPEC-mandated graceful degradation.
    static_only = problem.requires_cuda and not env.cuda_available

    # ---- reference ------------------------------------------------------
    ref = judge_reference(problem_id, options)
    ok_ref = ref["verdict"] == "PASSED" or (static_only and ref["verdict"] == "SKIPPED_CUDA")
    check("reference 全门禁通过", ok_ref, f"{ref['verdict']} · {_brief(ref)}")
    report["details"]["reference"] = {"verdict": ref["verdict"], "error": _brief(ref)}
    if static_only:
        report["details"]["mode"] = "static_only"
        if verbose:
            print(f"[SKIP] {problem_id} 需要 CUDA，本机无 GPU → 仅做 Gate1 静态扫描 + 合约校验（SKIPPED_CUDA）")

    # ---- buggy variants -------------------------------------------------
    for variant in (1, 2):
        bug = judge_buggy(problem_id, variant, options)
        caught = bug["verdict"] in SILENT_BUG_VERDICTS or (static_only and bug["verdict"] == "SKIPPED_CUDA")
        gate = bug.get("gates", {}).get("gate3", {}).get("status")
        detail = f"{bug['verdict']} " + (f"(gate3={gate}) " if gate else "") + _brief(bug)
        check(f"buggy_{variant} 被行为性拦截", caught, detail)
        report["details"][f"buggy_{variant}"] = {
            "verdict": bug["verdict"],
            "error": _brief(bug),
            "case_failures": [
                {"case": c["case"], "kind": c["kind"], "stage": c["stage"], "detail": c.get("detail", "")[:300]}
                for c in bug.get("case_results", [])
                if not c.get("ok")
            ],
        }
        if verbose and not caught:
            print(f"[FAIL] {problem_id} buggy_{variant} 未被拦截: {bug['verdict']} · {_brief(bug)}")
        elif verbose:
            failures = report["details"][f"buggy_{variant}"]["case_failures"]
            first = failures[0] if failures else {}
            print(
                f"[ OK ] {problem_id} buggy_{variant} -> {VERDICT_LABELS.get(bug['verdict'], bug['verdict'])} "
                f"@ case={first.get('case')} ({first.get('stage')})"
            )

    if verbose:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"[{status}] {problem_id} 自检 {'通过' if report['ok'] else '失败'}（reference={ref['verdict']}）")
    return report


def main(argv: list[str] | None = None) -> int:
    from engine.console import ensure_console

    ensure_console()
    parser = argparse.ArgumentParser(description="verify a single curriculum problem")
    parser.add_argument("problem_id", help="e.g. T1-03")
    parser.add_argument("--no-bench", action="store_true", help="skip Gate 4 benchmark for speed")
    parser.add_argument("--json", action="store_true", help="print JSON report only")
    parser.add_argument("--quiet", action="store_true", help="only print the final verdict line")
    args = parser.parse_args(argv)
    report = verify(args.problem_id, benchmark=not args.no_bench, verbose=not args.quiet and not args.json)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
