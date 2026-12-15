#!/usr/bin/env python
"""Validate the generated ``library/leetcode_hot100`` bank and its reference solutions.

Checks performed:

1. directory layout (100 `<NNN>_<slug>/` dirs, `_raw/` snapshot, README, sources/LICENSE);
2. required files per problem + non-empty content;
3. ``meta.yaml`` schema (ids, slug, difficulty, topics, pattern, source, freq, core, compare, summary);
4. verbatim preservation of upstream ``solution*.py`` / ``solution.cpp`` / ``starter*.py`` and
   exact equality of ``tests.json`` with ``_raw/tests.json`` (no ``expected`` was edited);
5. ``statement.md`` sections + ``explanation.md`` structure / length / FAQ / pitfalls;
6. reference validation through the real local runner: ``run_hot100(id, mode="reference")``
   must be ``PASSED`` for all 100 problems.

The final line is always ``hot100 reference: <passed>/100 PASSED``; exit code is 0 only when all
asset checks and all 100 reference runs pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.leet_runner import COMPARE_MODES, LIBRARY_DIR  # noqa: E402

# Keep the contract constants local so validate remains usable even if the
# runner is refactored; they match docs/LIBRARY_CONTRACT.md.
EXPECTED_COUNT = 100
EXPECTED_REPO = "Hubert-hwk/hot100-judge"
EXPECTED_COMMIT = "038c0b5dd5c8198017ad2c1f1450f94317542d13"
EXPECTED_LICENSE = "MIT"
SOURCES_DIR = REPO_ROOT / "library" / "sources" / "hot100"

REQUIRED_FILES = (
    "meta.yaml",
    "statement.md",
    "explanation.md",
    "solution.py",
    "solution_acm.py",
    "solution.cpp",
    "starter.py",
    "starter_acm.py",
    "tests.json",
)

PATTERNS = {
    "哈希", "双指针", "滑动窗口", "子串", "普通数组", "矩阵", "链表", "二叉树",
    "图论", "回溯", "二分查找", "栈", "堆", "贪心", "动态规划", "多维动态规划", "技巧",
}
DIFFICULTIES = {"Easy", "Medium", "Hard"}

#: expected compare mode for the non-exact problems; all other problems must be ``exact``.
EXPECTED_COMPARE = {
    15: "unordered_deep",
    17: "unordered",
    22: "unordered",
    39: "unordered",
    46: "unordered",
    49: "unordered_deep",
    51: "unordered",
    78: "unordered",
    131: "unordered",
    347: "unordered",
}

EXPLANATION_HEADINGS = (
    "一句话思路",
    "从暴力到最优",
    "关键步骤（对照参考代码）",
    "边界与易错点",
    "复杂度分析",
    "面试追问",
    "关联题目与模板",
)
STATEMENT_HEADINGS = ("题目描述", "示例", "输入输出契约", "数据范围")
MIN_CJK_CHARS = 600

_FAQ_BLOCK_RE = re.compile(r"^[-*]\s*\*\*问\*\*[：:]\s*(.+?)\s*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def cjk_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_trailing_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").rstrip("\n")


def _section_body(markdown: str, heading: str) -> str:
    match = re.search(rf"^##\s*{re.escape(heading)}\s*$", markdown, flags=re.MULTILINE)
    if not match:
        return ""
    tail = markdown[match.end():]
    nxt = re.search(r"^##\s+", tail, flags=re.MULTILINE)
    return tail[: nxt.start()] if nxt else tail


def parse_faqs(markdown: str) -> list[dict[str, str]]:
    """Mirror ``engine.learn._extract_hot100_faq`` so validate catches FAQ format drift."""
    marker = re.search(r"^##\s*面试追问\s*$", markdown, flags=re.MULTILINE)
    if not marker:
        return []
    tail = markdown[marker.end():]
    next_heading = re.search(r"^##\s+", tail, flags=re.MULTILINE)
    body = tail[: next_heading.start()] if next_heading else tail
    blocks = _FAQ_BLOCK_RE.split(body)
    pairs: list[dict[str, str]] = []
    for index in range(1, len(blocks), 2):
        question = " ".join(blocks[index].split())
        rest = blocks[index + 1] if index + 1 < len(blocks) else ""
        answer_match = re.search(r"\*\*答\*\*[：:]\s*(.+)$", rest, flags=re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else rest.strip()
        if question and answer:
            pairs.append({"question": question, "answer": answer})
    return pairs


# ---------------------------------------------------------------------------
# asset validation
# ---------------------------------------------------------------------------
def validate_assets(problems_raw: list[dict], solutions_raw: dict, tests_raw: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    stats: dict = {
        "dirs": 0,
        "cjk_min": 0,
        "cjk_max": 0,
        "faq_min": 0,
        "cases_core": 0,
        "cases_acm": 0,
        "patterns": {},
        "compare": {},
    }
    if not LIBRARY_DIR.is_dir():
        errors.append(f"library directory not found: {LIBRARY_DIR}")
        return errors, stats

    # ---- raw snapshot + docs ------------------------------------------------
    raw_dir = LIBRARY_DIR / "_raw"
    for name in ("problems.json", "solutions.json", "tests.json", "LICENSE"):
        if not (raw_dir / name).is_file():
            errors.append(f"missing raw snapshot file: _raw/{name}")
    if not (LIBRARY_DIR / "README.md").is_file():
        errors.append("missing library/leetcode_hot100/README.md")
    for name in ("SOURCE.md", "LICENSE-MIT.txt"):
        if not (SOURCES_DIR / name).is_file():
            errors.append(f"missing library/sources/hot100/{name}")
    source_md = _read_text(SOURCES_DIR / "SOURCE.md") if (SOURCES_DIR / "SOURCE.md").is_file() else ""
    if EXPECTED_REPO not in source_md:
        errors.append("SOURCE.md does not mention the upstream repository")
    if EXPECTED_COMMIT not in source_md:
        errors.append("SOURCE.md does not mention the pinned commit")
    license_text = _read_text(SOURCES_DIR / "LICENSE-MIT.txt") if (SOURCES_DIR / "LICENSE-MIT.txt").is_file() else ""
    if "MIT License" not in license_text or "Copyright" not in license_text:
        errors.append("library/sources/hot100/LICENSE-MIT.txt does not look like the upstream MIT license")

    # ---- directory layout ---------------------------------------------------
    dirs = sorted(
        d for d in LIBRARY_DIR.iterdir() if d.is_dir() and not d.name.startswith(("_", "."))
    )
    stats["dirs"] = len(dirs)
    if len(dirs) != EXPECTED_COUNT:
        errors.append(f"expected {EXPECTED_COUNT} problem directories, found {len(dirs)}")

    raw_by_num = {int(p["id"]): p for p in problems_raw}
    expected_by_dir: dict[str, dict] = {}
    for num, problem in raw_by_num.items():
        slug = problem["url"].rstrip("/").split("/")[-1]
        expected_by_dir[f"{num:03d}_{slug}"] = problem

    actual_dirs = {d.name: d for d in dirs}
    for name in sorted(set(expected_by_dir) - set(actual_dirs)):
        errors.append(f"missing directory: {name}")
    for name in sorted(set(actual_dirs) - set(expected_by_dir)):
        errors.append(f"unexpected directory (not in _raw/problems.json): {name}")

    cjk_values: list[int] = []
    faq_values: list[int] = []
    seen_ids: set[str] = set()

    for name in sorted(actual_dirs):
        problem_dir = actual_dirs[name]
        expected_problem = expected_by_dir.get(name)
        match = re.fullmatch(r"(\d{3,4})_([a-z0-9-]+)", name)
        if not match:
            errors.append(f"{name}: directory name does not match <NNN>_<slug>")
            continue
        prefix, dir_slug = match.group(1), match.group(2)
        num = int(prefix)
        pid = f"LC{num:03d}"

        # ---- files --------------------------------------------------------
        missing = [f for f in REQUIRED_FILES if not (problem_dir / f).is_file()]
        if missing:
            errors.append(f"{pid}: missing files: {', '.join(missing)}")
            continue
        empty = [f for f in REQUIRED_FILES if not _read_text(problem_dir / f).strip()]
        if empty:
            errors.append(f"{pid}: empty files: {', '.join(empty)}")

        # ---- meta.yaml ----------------------------------------------------
        try:
            meta = yaml.safe_load(_read_text(problem_dir / "meta.yaml"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{pid}: meta.yaml parse error: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(meta, dict):
            errors.append(f"{pid}: meta.yaml is not a mapping")
            continue

        def need(cond: bool, message: str) -> None:
            if not cond:
                errors.append(f"{pid}: {message}")

        need(meta.get("id") == pid, f"meta.id should be {pid}, got {meta.get('id')!r}")
        need(meta.get("number") == num, f"meta.number should be {num}, got {meta.get('number')!r}")
        need(meta.get("slug") == dir_slug, f"meta.slug should be {dir_slug}, got {meta.get('slug')!r}")
        expected_title = expected_problem["title"] if expected_problem else None
        need(bool(str(meta.get("title", "")).strip()), "meta.title is empty")
        if expected_title is not None:
            need(meta.get("title") == expected_title, f"meta.title does not match source: {meta.get('title')!r}")
        need(meta.get("difficulty") in DIFFICULTIES, f"invalid difficulty: {meta.get('difficulty')!r}")
        topics = meta.get("topics")
        need(isinstance(topics, list) and len(topics) > 0 and all(isinstance(t, str) and t for t in topics),
             "meta.topics must be a non-empty list of strings")
        pattern = meta.get("pattern")
        need(pattern in PATTERNS, f"invalid pattern: {pattern!r}")
        if pattern in PATTERNS:
            stats["patterns"][pattern] = stats["patterns"].get(pattern, 0) + 1

        source = meta.get("source")
        need(isinstance(source, dict), "meta.source must be a mapping")
        if isinstance(source, dict):
            need(source.get("repo") == EXPECTED_REPO, f"source.repo should be {EXPECTED_REPO}")
            need(source.get("license") == EXPECTED_LICENSE, "source.license should be MIT")
            need(source.get("commit") == EXPECTED_COMMIT, "source.commit should match the pinned commit")
            need(isinstance(source.get("url"), str) and source["url"].startswith("https://leetcode.cn/problems/"),
                 "source.url should be the LeetCode CN problem url")
            if expected_problem is not None:
                need(source.get("url") == expected_problem["url"], "source.url does not match source data")
            need(source.get("data_path") == f"public/data/problems.json#{num}",
                 f"source.data_path should be public/data/problems.json#{num}")

        freq = meta.get("freq")
        need(isinstance(freq, dict), "meta.freq must be a mapping")
        if isinstance(freq, dict):
            need(isinstance(freq.get("rank"), int), "freq.rank should be an int")
            need(isinstance(freq.get("value"), int), "freq.value should be an int")
            companies = freq.get("companies")
            need(isinstance(companies, list) and 1 <= len(companies) <= 8,
                 "freq.companies should contain 1..8 company names")
            need(all(isinstance(c, str) and c for c in (companies or [])), "freq.companies must be strings")

        core = meta.get("core")
        need(isinstance(core, dict), "meta.core must be a mapping")
        if isinstance(core, dict):
            kind = core.get("kind")
            need(kind in ("function", "ops"), f"invalid core.kind: {kind!r}")
            if kind == "function":
                need(isinstance(core.get("method"), str) and bool(core.get("method")), "core.method is missing")
                params = core.get("params")
                need(isinstance(params, list) and all(
                    isinstance(p, dict) and p.get("name") and p.get("type") for p in params
                ), "core.params must be [{name, type}]")
                need(isinstance(core.get("returns"), str) and bool(core.get("returns")), "core.returns is missing")
                need(isinstance(core.get("mutates"), int) and core.get("mutates") >= -1, "core.mutates must be int >= -1")
            elif kind == "ops":
                need(isinstance(core.get("className"), str) and bool(core.get("className")), "core.className is missing")
                ops = core.get("ops")
                need(isinstance(ops, dict), "core.ops must be a mapping")
                if isinstance(ops, dict):
                    need(isinstance(ops.get("constructor"), list), "core.ops.constructor must be a list")
                    methods = ops.get("methods")
                    need(isinstance(methods, list) and len(methods) > 0, "core.ops.methods must be a non-empty list")
                    if isinstance(methods, list):
                        need(all(isinstance(m, dict) and m.get("name") and isinstance(m.get("args"), list) and m.get("ret")
                                 for m in methods), "core.ops.methods entries must be {name, args, ret}")
            # cross-check against the raw source core (key facts)
            if expected_problem is not None:
                raw_core = expected_problem["core"]
                need(kind == raw_core.get("kind"), "core.kind differs from source data")
                if kind == "function":
                    need(core.get("method") == raw_core.get("method"), "core.method differs from source data")
                    need(core.get("returns") == raw_core.get("returns"), "core.returns differs from source data")
                    raw_mut = int(raw_core.get("mutates", -1))
                    need(core.get("mutates") == raw_mut, "core.mutates differs from source data")
                    raw_params = [(p.get("name"), p.get("type")) for p in raw_core.get("params") or []]
                    meta_params = [(p.get("name"), p.get("type")) for p in core.get("params") or []]
                    need(meta_params == raw_params, "core.params differ from source data")
                else:
                    need(core.get("className") == raw_core.get("className"), "core.className differs from source data")
                    raw_methods = [
                        (m.get("name"), list(m.get("args") or []), m.get("ret"))
                        for m in (raw_core.get("ops") or {}).get("methods") or []
                    ]
                    meta_methods = [
                        (m.get("name"), list(m.get("args") or []), m.get("ret"))
                        for m in (core.get("ops") or {}).get("methods") or []
                    ]
                    need(meta_methods == raw_methods, "core.ops.methods differ from source data")

        compare = meta.get("compare")
        need(compare in COMPARE_MODES, f"invalid compare mode: {compare!r}")
        expected_compare = EXPECTED_COMPARE.get(num, "exact")
        need(compare == expected_compare, f"compare should be {expected_compare!r} for {pid}, got {compare!r}")
        if compare in COMPARE_MODES:
            stats["compare"][compare] = stats["compare"].get(compare, 0) + 1
        need(bool(str(meta.get("summary", "")).strip()), "meta.summary is empty")
        need(isinstance(meta.get("summary"), str) and len(meta["summary"]) <= 220, "meta.summary is too long")

        # ---- tests.json: verbatim preservation ----------------------------
        try:
            tests = _load_json(problem_dir / "tests.json")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{pid}: tests.json parse error: {type(exc).__name__}: {exc}")
            tests = None
        raw_tests = tests_raw.get(str(num))
        if tests is not None and raw_tests is not None:
            if tests != raw_tests:
                errors.append(f"{pid}: tests.json differs from upstream _raw/tests.json")
            if not isinstance(tests, dict) or not isinstance(tests.get("core"), list) or not tests.get("core"):
                errors.append(f"{pid}: tests.json has no core cases")
            else:
                stats["cases_core"] += len(tests["core"])
                if len(tests["core"]) < 3:
                    errors.append(f"{pid}: expected at least 3 core cases, got {len(tests['core'])}")
                raw_core = expected_problem["core"] if expected_problem else {}
                for ci, case in enumerate(tests["core"]):
                    if not isinstance(case, dict) or "expected" not in case:
                        errors.append(f"{pid}: core[{ci}] is malformed (missing expected)")
                        continue
                    if raw_core.get("kind") == "ops":
                        if not isinstance(case.get("ops"), list) or not isinstance(case.get("args"), list):
                            errors.append(f"{pid}: core[{ci}] is missing ops/args")
                        elif len(case["ops"]) != len(case["args"]) or len(case["ops"]) != len(case["expected"]):
                            errors.append(f"{pid}: core[{ci}] ops/args/expected length mismatch")
                    elif not isinstance(case.get("args"), list):
                        errors.append(f"{pid}: core[{ci}] is missing args")
            if not isinstance(tests, dict) or not isinstance(tests.get("acm"), list) or not tests.get("acm"):
                errors.append(f"{pid}: tests.json has no acm cases")
            else:
                stats["cases_acm"] += len(tests["acm"])
                if len(tests["acm"]) < 3:
                    errors.append(f"{pid}: expected at least 3 acm cases, got {len(tests['acm'])}")
                for ci, case in enumerate(tests["acm"]):
                    if not isinstance(case, dict) or not isinstance(case.get("input"), str) or not isinstance(case.get("output"), str):
                        errors.append(f"{pid}: acm[{ci}] is malformed (need input/output strings)")

        # ---- verbatim source code ------------------------------------------
        sol = solutions_raw.get(str(num))
        if isinstance(sol, dict) and expected_problem is not None:
            comparisons = (
                ("solution.py", (sol.get("python3") or {}).get("core")),
                ("solution_acm.py", (sol.get("python3") or {}).get("acm")),
                ("solution.cpp", (sol.get("cpp") or {}).get("core")),
                ("starter.py", ((expected_problem.get("core") or {}).get("templates") or {}).get("python3")),
                ("starter_acm.py", ((expected_problem.get("acm") or {}).get("template") or {}).get("python3")),
            )
            for filename, expected_text in comparisons:
                if not isinstance(expected_text, str):
                    errors.append(f"{pid}: upstream data has no text for {filename}")
                    continue
                actual_text = _read_text(problem_dir / filename)
                if _strip_trailing_newlines(actual_text) != _strip_trailing_newlines(expected_text):
                    errors.append(f"{pid}: {filename} was modified relative to upstream source")

        # ---- statement.md --------------------------------------------------
        statement = _read_text(problem_dir / "statement.md")
        if f"# {num}. {meta.get('title', '')}" not in statement:
            errors.append(f"{pid}: statement.md heading does not match '# <number>. <title>'")
        for heading in STATEMENT_HEADINGS:
            if f"## {heading}" not in statement:
                errors.append(f"{pid}: statement.md missing section '## {heading}'")
        if expected_problem is not None:
            if expected_problem["url"] not in statement:
                errors.append(f"{pid}: statement.md missing LeetCode source link")
            if str(expected_problem.get("desc", "")).strip()[:40] not in statement:
                errors.append(f"{pid}: statement.md does not include the source description")
        if len(statement) < 200:
            errors.append(f"{pid}: statement.md is suspiciously short ({len(statement)} chars)")

        # ---- explanation.md ------------------------------------------------
        explanation = _read_text(problem_dir / "explanation.md")
        for heading in EXPLANATION_HEADINGS:
            if f"## {heading}" not in explanation:
                errors.append(f"{pid}: explanation.md missing section '## {heading}'")
        cjk = cjk_count(explanation)
        cjk_values.append(cjk)
        if cjk < MIN_CJK_CHARS:
            errors.append(f"{pid}: explanation.md has only {cjk} CJK chars (need >= {MIN_CJK_CHARS})")
        faqs = parse_faqs(explanation)
        faq_values.append(len(faqs))
        if len(faqs) < 2:
            errors.append(f"{pid}: explanation.md needs >= 2 parseable 面试追问 Q&A blocks (found {len(faqs)})")
        for qa in faqs:
            if not qa["question"] or not qa["answer"]:
                errors.append(f"{pid}: empty FAQ question/answer")
        pitfalls_body = _section_body(explanation, "边界与易错点")
        pitfall_bullets = [ln for ln in pitfalls_body.splitlines() if ln.strip().startswith(("- ", "* "))]
        if len(pitfall_bullets) < 2:
            errors.append(f"{pid}: explanation.md 边界与易错点 needs >= 2 bullets (found {len(pitfall_bullets)})")
        complexity_body = _section_body(explanation, "复杂度分析")
        if "时间" not in complexity_body or "空间" not in complexity_body or "O(" not in complexity_body:
            errors.append(f"{pid}: explanation.md 复杂度分析 must state both 时间/空间 and an O(...) bound")
        if not (problem_dir / "explanation.md").read_text(encoding="utf-8").strip():
            errors.append(f"{pid}: explanation.md is empty")

        # ---- id uniqueness --------------------------------------------------
        if pid in seen_ids:
            errors.append(f"{pid}: duplicate problem id")
        seen_ids.add(pid)

    if cjk_values:
        stats["cjk_min"] = min(cjk_values)
        stats["cjk_max"] = max(cjk_values)
    if faq_values:
        stats["faq_min"] = min(faq_values)
    return errors, stats


# ---------------------------------------------------------------------------
# reference validation
# ---------------------------------------------------------------------------
def validate_references(ids: list[str], timeout: float, jobs: int) -> tuple[list[dict], list[str], float]:
    from engine.leet_runner import run_hot100

    started = time.perf_counter()
    failures: list[dict] = []
    missing: list[str] = []

    def run_one(pid: str) -> dict:
        return run_hot100(pid, mode="reference", timeout_sec=timeout)

    if jobs <= 1:
        results = [run_one(pid) for pid in ids]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(run_one, ids))

    for pid, result in zip(ids, results):
        if result.get("verdict") != "PASSED":
            failures.append(result)
        if result.get("verdict") == "NOT_FOUND":
            missing.append(pid)
    return failures, missing, time.perf_counter() - started


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate library/leetcode_hot100 assets and reference solutions")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="parallel reference runs (default: min(4, cpus))")
    parser.add_argument("--timeout", type=float, default=10.0, help="per-problem timeout_sec passed to run_hot100")
    parser.add_argument("--no-reference", action="store_true", help="only run asset checks (skip reference execution)")
    args = parser.parse_args(argv)

    print("== Hot 100 asset validation ==")
    asset_errors: list[str] = []
    stats: dict = {}

    raw_dir = LIBRARY_DIR / "_raw"
    raw_problems = raw_solutions = raw_tests = None
    try:
        raw_problems = _load_json(raw_dir / "problems.json")
        raw_solutions = _load_json(raw_dir / "solutions.json")
        raw_tests = _load_json(raw_dir / "tests.json")
        if not isinstance(raw_problems, list) or len(raw_problems) != EXPECTED_COUNT:
            asset_errors.append(f"_raw/problems.json should contain {EXPECTED_COUNT} problems")
        if not isinstance(raw_solutions, dict) or not isinstance(raw_tests, dict):
            asset_errors.append("_raw/solutions.json and _raw/tests.json should be JSON objects")
    except Exception as exc:  # noqa: BLE001
        asset_errors.append(f"cannot load _raw snapshot: {type(exc).__name__}: {exc}")

    if raw_problems and raw_solutions and raw_tests:
        errors, stats = validate_assets(raw_problems, raw_solutions, raw_tests)
        asset_errors.extend(errors)
    else:
        stats = {"dirs": 0, "patterns": {}, "compare": {}}

    if asset_errors:
        print(f"assets: FAIL ({len(asset_errors)} issue(s))")
        for issue in asset_errors[:80]:
            print(f"  - {issue}")
        if len(asset_errors) > 80:
            print(f"  ... and {len(asset_errors) - 80} more")
    else:
        print(
            "assets: OK "
            f"(dirs={stats.get('dirs')}, core_cases={stats.get('cases_core')}, acm_cases={stats.get('cases_acm')}, "
            f"cjk_min={stats.get('cjk_min')}, faq_min={stats.get('faq_min')})"
        )
        compare_summary = ", ".join(f"{k}={v}" for k, v in sorted((stats.get("compare") or {}).items()))
        pattern_summary = ", ".join(f"{k}={v}" for k, v in sorted((stats.get("patterns") or {}).items()))
        if compare_summary:
            print(f"compare: {compare_summary}")
        if pattern_summary:
            print(f"patterns: {pattern_summary}")

    # ---- reference runs ------------------------------------------------------
    from engine.leet_runner import hot100_ids

    ids = hot100_ids()
    reference_passed = 0
    reference_total = EXPECTED_COUNT
    if args.no_reference:
        print("reference: skipped (--no-reference)")
        reference_passed = len(ids)
    else:
        failures, missing, elapsed = validate_references(ids, args.timeout, max(1, args.jobs))
        reference_passed = len(ids) - len(failures)
        if failures:
            print(f"reference: FAIL ({len(failures)} problem(s) not PASSED, {elapsed:.1f}s)")
            for result in failures:
                pid = result.get("problem_id", "?")
                print(f"  - {pid}: verdict={result.get('verdict')} error_summary={result.get('error_summary')!r}")
                for case in result.get("cases") or []:
                    if case.get("passed"):
                        continue
                    print(
                        f"      case {case.get('index')}: passed={case.get('passed')} "
                        f"input={case.get('input')!r} expected={case.get('expected')!r} "
                        f"actual={case.get('actual')!r} error={case.get('error')!r}"
                    )
                if result.get("verdict") == "NOT_FOUND":
                    print("      (problem directory/id missing; see asset errors above)")
        else:
            print(f"reference: {reference_passed}/{reference_total} PASSED ({elapsed:.1f}s)")

    passed_total = reference_passed if not args.no_reference else len(ids)
    ok = not asset_errors and (args.no_reference or (passed_total == reference_total == EXPECTED_COUNT))
    if args.no_reference:
        print("hot100 reference: skipped (asset-only run)")
    else:
        print(f"hot100 reference: {reference_passed}/{reference_total} PASSED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
