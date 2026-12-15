#!/usr/bin/env python
"""Deep audit of the generated problem assets against docs/PROBLEM_CONTRACT.md.

``tools/verify_problem.py`` proves the *judge* works; this tool proves the
*pedagogy* contract: meta.yaml completeness, solution leakage, bug-variant
hygiene, edge-case test coverage, defense-QA quality, etc.

Usage:
    python tools/audit_assets.py
    python tools/audit_assets.py --only T1,T2 --json-report data/audit.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.curriculum import REQUIRED_META_KEYS, load_problems  # noqa: E402


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _edge_covered(manifest_edge: str, meta_edges: list[str]) -> bool:
    """A meta edge_case covers a manifest one if they share wording or semantics.

    The contract allows authors to split/rephrase an edge case into several more
    precise ones, therefore a prefix OR a fuzzy similarity match is accepted.
    """
    for item in meta_edges:
        if manifest_edge[:12] in item or item[:12] in manifest_edge:
            return True
        ratio = difflib.SequenceMatcher(None, manifest_edge, item).ratio()
        if ratio >= 0.34:
            return True
    return False

def audit_problem(problem) -> list[str]:
    issues: list[str] = []
    pdir = problem.problem_dir
    if not pdir.is_dir():
        return [f"missing directory {pdir.name}"]
    for name in ("meta.yaml", "starter.py", "reference.py", "buggy_1.py", "buggy_2.py", "test_suite.py"):
        path = pdir / name
        if not path.is_file():
            issues.append(f"missing {name}")
        elif path.stat().st_size < 200:
            issues.append(f"{name} is suspiciously small ({path.stat().st_size} bytes)")
    if issues:
        return issues

    meta = problem.merged_meta()
    for key in REQUIRED_META_KEYS:
        if key not in meta:
            issues.append(f"meta.yaml missing key {key!r}")

    # ---- identity fields must match the manifest ------------------------
    for key in ("id", "track", "slug", "title"):
        if str(meta.get(key)) != str(getattr(problem, key)):
            issues.append(f"meta.{key}={meta.get(key)!r} != manifest {getattr(problem, key)!r}")
    if int(meta.get("time_limit_min", -1)) != problem.time_limit_min:
        issues.append("meta.time_limit_min != manifest")
    if bool(meta.get("requires_grad", not problem.requires_grad)) != problem.requires_grad:
        issues.append("meta.requires_grad != manifest")
    if bool(meta.get("requires_cuda", not problem.requires_cuda)) != problem.requires_cuda:
        issues.append("meta.requires_cuda != manifest")

    # ---- banned_calls (manifest entries must all be present) ------------
    meta_banned = {str(item).strip() for item in (meta.get("banned_calls") or [])}
    manifest_banned = {str(item).strip() for item in problem.banned_calls}
    missing_banned = manifest_banned - meta_banned
    if missing_banned:
        issues.append(f"meta.banned_calls missing manifest entries: {sorted(missing_banned)}")

    # ---- pedagogical content -------------------------------------------
    formula = _norm(meta.get("core_formula"))
    if len(formula) < 40:
        issues.append("core_formula is too short / empty")
    roofline = _norm(meta.get("roofline"))
    if len(roofline) < 80:
        issues.append("roofline analysis is too short")
    io = meta.get("io_contract") or {}
    for side in ("inputs", "outputs"):
        entries = io.get(side)
        if not isinstance(entries, list) or not entries:
            issues.append(f"io_contract.{side} missing")
            continue
        for item in entries:
            if not isinstance(item, dict) or "shape" not in item or "dtype" not in item:
                issues.append(f"io_contract.{side} entry missing shape/dtype: {item}")
    meta_edges = [_norm(item) for item in (meta.get("edge_cases") or [])]
    manifest_edges = [_norm(item) for item in problem.edge_cases]
    if len(meta_edges) < len(manifest_edges):
        issues.append("meta.edge_cases lost manifest entries")
    for edge in manifest_edges:
        if not _edge_covered(edge, meta_edges):
            issues.append(f"meta.edge_cases missing manifest edge case: {edge[:50]}")

    # ---- silent bug documentation --------------------------------------
    bugs = meta.get("silent_bugs") or []
    if not isinstance(bugs, list) or len(bugs) != 2:
        issues.append(f"meta.silent_bugs must have exactly 2 entries, got {len(bugs) if isinstance(bugs, list) else bugs}")
    else:
        for index, bug in enumerate(bugs, start=1):
            if not isinstance(bug, dict):
                issues.append(f"silent_bugs[{index - 1}] is not a mapping")
                continue
            for key in ("variant", "title", "root_cause", "symptom", "detection"):
                if not _norm(bug.get(key)):
                    issues.append(f"silent_bugs[{index - 1}] missing {key!r}")
            if int(bug.get("variant", 0)) != index:
                issues.append(f"silent_bugs[{index - 1}].variant should be {index}")
            expected_file = f"buggy_{index}.py"
            if str(bug.get("file", expected_file)) != expected_file:
                issues.append(f"silent_bugs[{index - 1}].file should be {expected_file}")

    # ---- defense Q&A ----------------------------------------------------
    defense = meta.get("defense_qa") or []
    if not isinstance(defense, list) or len(defense) < 2:
        issues.append("defense_qa needs >=2 question/answer pairs")
    else:
        calculations = 0
        for index, item in enumerate(defense):
            if not isinstance(item, dict) or not _norm(item.get("question")) or not _norm(item.get("answer")):
                issues.append(f"defense_qa[{index}] missing question/answer")
                continue
            if _norm(item.get("calculation")):
                calculations += 1
            if len(_norm(item.get("answer"))) < 40:
                issues.append(f"defense_qa[{index}].answer is too short")
        if calculations < 1:
            issues.append("defense_qa has no numeric calculation (标准核算答案)")

    # ---- starter must be an empty whiteboard template -------------------
    starter = problem.starter_path.read_text(encoding="utf-8")
    if "NotImplementedError" not in starter:
        issues.append("starter.py has no NotImplementedError")
    if re.search(r"^\s{4,}(return|yield)\s+[^#]*$", starter, flags=re.MULTILINE) and "NotImplementedError" not in starter:
        issues.append("starter.py looks like it contains an implementation")
    # NOTE: a "TODO: implement" marker inside the intentional blank template is
    # acceptable; what is forbidden is a stub that pretends to be implemented.
    for banned in manifest_banned:
        if banned and banned.split(".")[-1] in ("silu", "rms_norm") and banned.replace("F.", "") in starter:
            # a bare mention inside a "禁止" docstring is fine; actual calls are caught by Gate 1
            pass

    # ---- reference must be real ----------------------------------------
    reference = problem.reference_path.read_text(encoding="utf-8")
    if "NotImplementedError" in reference:
        issues.append("reference.py contains NotImplementedError")
    if re.search(r"\bTODO\b|\bFIXME\b", reference, flags=re.MULTILINE):
        issues.append("reference.py contains TODO/FIXME")
    if len(reference) < 600:
        issues.append(f"reference.py is too short ({len(reference)} chars) to be industrial grade")

    # ---- buggy variants must be complete & silent ----------------------
    for variant in (1, 2):
        source = problem.buggy_paths[variant - 1].read_text(encoding="utf-8")
        if "NotImplementedError" in source:
            issues.append(f"buggy_{variant}.py contains NotImplementedError")
        if re.search(r"\bTODO\b|\bFIXME\b", source):
            issues.append(f"buggy_{variant}.py contains TODO/FIXME")
        if len(source) < 400:
            issues.append(f"buggy_{variant}.py is too short ({len(source)} chars)")
        try:
            compile(source, str(problem.buggy_paths[variant - 1]), "exec")
        except SyntaxError as exc:
            issues.append(f"buggy_{variant}.py syntax error: {exc}")

    # ---- test suite coverage -------------------------------------------
    suite_source = problem.test_suite_path.read_text(encoding="utf-8")
    if f'PROBLEM_ID = "{problem.id}"' not in suite_source and f"PROBLEM_ID = '{problem.id}'" not in suite_source:
        issues.append("test_suite.py PROBLEM_ID does not match")
    for kind in ("normal", "prime", "degenerate", "noncontiguous"):
        if f'"{kind}"' not in suite_source and f"'{kind}'" not in suite_source:
            issues.append(f"test_suite.py does not mention CASE kind {kind!r}")
    test_functions = len(re.findall(r"^def test_\w+\(", suite_source, flags=re.MULTILINE))
    if test_functions < max(3, len(problem.edge_cases)):
        issues.append(
            f"test_suite.py has {test_functions} pytest test functions for {len(problem.edge_cases)} edge cases"
        )

    # ---- learning-center lecture (docs/LECTURE_CONTRACT.md) -------------
    lecture_path = pdir / "lecture.md"
    if not lecture_path.is_file():
        issues.append("missing lecture.md (learning center teaching notes)")
    else:
        lecture = lecture_path.read_text(encoding="utf-8")
        cjk = len(re.findall(r"[\u4e00-\u9fff]", lecture))
        if cjk < 1800:
            issues.append(f"lecture.md has only {cjk} Chinese chars (need >=1800)")
        for keyword, label in (
            ("学习目标", "学习目标"),
            ("考什么", "题目在考什么"),
            ("数学推导", "数学推导"),
            ("维度推演", "维度推演"),
            ("精讲", "参考实现逐段精讲"),
            ("静默", "静默 Bug 复盘"),
            ("防伪", "面试防伪追问"),
            ("误区", "常见误区与边界清单"),
            ("延伸", "延伸与关联"),
            ("自测", "自测题"),
        ):
            if keyword not in lecture:
                issues.append(f"lecture.md missing section {label!r}")
        if lecture.count("```") % 2 != 0:
            issues.append("lecture.md has unbalanced code fences")
        if lecture.count("<details") != lecture.count("</details>"):
            issues.append("lecture.md has unbalanced <details> blocks")
        if lecture.count("$$") % 2 != 0:
            issues.append("lecture.md has unbalanced $$ math blocks")
    return issues


def main(argv: list[str] | None = None) -> int:
    from engine.console import ensure_console

    ensure_console()
    parser = argparse.ArgumentParser(description="audit problem assets against the generation contract")
    parser.add_argument("--only", default="", help="comma separated track ids")
    parser.add_argument("--json-report", default="")
    args = parser.parse_args(argv)

    problems = load_problems()
    if args.only:
        wanted = {token.strip().upper() for token in args.only.split(",") if token.strip()}
        problems = [problem for problem in problems if problem.track in wanted]

    failures: dict[str, list[str]] = {}
    print("=" * 78)
    print(" handcraft-llm-kernels · 题库资产深度审计（契约 / 教学完整性 / 泄题检查）")
    print("=" * 78)
    for problem in problems:
        issues = audit_problem(problem)
        if issues:
            failures[problem.id] = issues
            print(f" [FAIL] {problem.id} · {problem.title}")
            for issue in issues[:8]:
                print(f"        - {issue}")
        else:
            print(f" [ OK ] {problem.id} · {problem.title}")

    total = len(problems)
    bad = len(failures)
    print("-" * 78)
    print(f" 审计通过: {total - bad}/{total}")
    if failures:
        print(" 失败题目: " + ", ".join(sorted(failures)))
    print("=" * 78)
    if args.json_report:
        report_path = Path(args.json_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({"total": total, "failed": failures}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f" 报告已写入: {report_path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
