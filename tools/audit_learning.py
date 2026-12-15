#!/usr/bin/env python
"""Deep audit of the learning center assets (library/ + kernel lectures).

Checks:
  * 24 kernel teaching lectures exist and are structurally valid
  * 100 Hot 100 items: required files, meta fields, explanation depth, tests
  * 83 VLM Q&A items: meta fields, answer depth, key points, follow-ups, source
  * tutorials: meta + content
  * general QA: >= 12 curated items
  * license/source attribution files
  * optional: run every Hot 100 reference solution via engine.leet_runner

Usage:
    python tools/audit_learning.py
    python tools/audit_learning.py --with-run --json-report data/learning_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.console import ensure_console  # noqa: E402
from engine.learn import (  # noqa: E402
    CATEGORY_KEYS,
    HOT100_DIR,
    LIBRARY_DIR,
    QA_DIR,
    SOURCES_DIR,
    TUTORIALS_DIR,
    VLM_DIR,
    get_library,
    reload_library,
)
from engine.curriculum import load_problems  # noqa: E402

REQUIRED_HOT_FILES = (
    "meta.yaml",
    "statement.md",
    "explanation.md",
    "solution.py",
    "starter.py",
    "tests.json",
)
REQUIRED_VLM_FILES = ("meta.yaml", "answer.md")
REQUIRED_TUTORIAL_FILES = ("meta.yaml", "content.md")


def _cjk(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text or ""))


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def audit_kernel(issues: list[str]) -> dict:
    problems = load_problems()
    missing: list[str] = []
    short: list[str] = []
    for problem in problems:
        path = problem.problem_dir / "lecture.md"
        if not path.is_file():
            missing.append(problem.id)
            continue
        text = _read(path)
        if _cjk(text) < 1800:
            short.append(f"{problem.id}({_cjk(text)})")
    if missing:
        issues.append(f"kernel: missing lecture.md for {len(missing)} problems: {', '.join(missing)}")
    if short:
        issues.append(f"kernel: lecture.md too short: {', '.join(short)}")
    return {"total": len(problems), "missing": missing, "short": short}


def audit_hot100(issues: list[str]) -> dict:
    if not HOT100_DIR.is_dir():
        issues.append("hot100: directory missing")
        return {"total": 0}
    dirs = [p for p in sorted(HOT100_DIR.iterdir()) if p.is_dir() and not p.name.startswith("_")]
    bad_files: list[str] = []
    bad_meta: list[str] = []
    short_explain: list[str] = []
    missing_faq: list[str] = []
    total_tests = 0
    numbers: list[int] = []
    for path in dirs:
        for name in REQUIRED_HOT_FILES:
            if not (path / name).is_file():
                bad_files.append(f"{path.name}/{name}")
        meta_text = _read(path / "meta.yaml")
        if not meta_text:
            bad_meta.append(f"{path.name}(empty meta)")
            continue
        try:
            import yaml

            meta = yaml.safe_load(meta_text)
        except Exception as exc:  # noqa: BLE001
            bad_meta.append(f"{path.name}({exc})")
            continue
        if not isinstance(meta, dict):
            bad_meta.append(f"{path.name}(meta not mapping)")
            continue
        for key in ("id", "number", "title", "difficulty", "pattern", "topics", "source", "core", "compare"):
            if key not in meta:
                bad_meta.append(f"{path.name}(missing {key})")
        if not str(meta.get("id", "")).startswith("LC"):
            bad_meta.append(f"{path.name}(bad id {meta.get('id')!r})")
        try:
            numbers.append(int(meta.get("number", 0)))
        except (TypeError, ValueError):
            bad_meta.append(f"{path.name}(bad number)")
        source = meta.get("source") or {}
        if not isinstance(source, dict) or not source.get("license") or not source.get("commit"):
            bad_meta.append(f"{path.name}(incomplete source)")
        explanation = _read(path / "explanation.md")
        if _cjk(explanation) < 600:
            short_explain.append(f"{path.name}({_cjk(explanation)})")
        if "面试追问" not in explanation:
            missing_faq.append(path.name)
        try:
            tests = json.loads(_read(path / "tests.json") or "{}")
            core = tests.get("core") or []
            total_tests += len(core)
            if len(core) < 3:
                bad_files.append(f"{path.name}/tests.json(core<3)")
        except json.JSONDecodeError:
            bad_files.append(f"{path.name}/tests.json(invalid json)")
    if len(dirs) != 100:
        issues.append(f"hot100: expected 100 dirs, found {len(dirs)}")
    if bad_files:
        issues.append(f"hot100: bad/missing files ({len(bad_files)}): {', '.join(bad_files[:8])}")
    if bad_meta:
        issues.append(f"hot100: meta issues ({len(bad_meta)}): {', '.join(bad_meta[:8])}")
    if short_explain:
        issues.append(f"hot100: explanation <600 Chinese chars ({len(short_explain)}): {', '.join(short_explain[:8])}")
    if missing_faq:
        issues.append(f"hot100: explanation missing 面试追问 ({len(missing_faq)}): {', '.join(missing_faq[:8])}")
    if len(set(numbers)) != len(numbers):
        issues.append("hot100: duplicate LeetCode numbers")
    return {
        "total": len(dirs),
        "tests": total_tests,
        "short_explain": short_explain,
        "missing_faq": missing_faq,
    }


def audit_vlm(issues: list[str]) -> dict:
    if not VLM_DIR.is_dir():
        issues.append("vlm: directory missing")
        return {"total": 0}
    dirs = [p for p in sorted(VLM_DIR.iterdir()) if p.is_dir() and not p.name.startswith("_")]
    bad_files: list[str] = []
    bad_meta: list[str] = []
    short_answer: list[str] = []
    bad_points: list[str] = []
    bad_follow: list[str] = []
    repo_counts: dict[str, int] = {}
    categories: dict[str, int] = {}
    ids: list[str] = []
    for path in dirs:
        for name in REQUIRED_VLM_FILES:
            if not (path / name).is_file():
                bad_files.append(f"{path.name}/{name}")
        try:
            import yaml

            meta = yaml.safe_load(_read(path / "meta.yaml"))
        except Exception as exc:  # noqa: BLE001
            bad_meta.append(f"{path.name}({exc})")
            continue
        if not isinstance(meta, dict):
            bad_meta.append(f"{path.name}(not mapping)")
            continue
        item_id = str(meta.get("id", ""))
        ids.append(item_id)
        if not item_id.startswith("VLM"):
            bad_meta.append(f"{path.name}(bad id {item_id!r})")
        for key in ("title", "category", "difficulty", "tags", "source", "key_points", "follow_ups"):
            if key not in meta:
                bad_meta.append(f"{path.name}(missing {key})")
        source = meta.get("source") or {}
        if not isinstance(source, dict) or not source.get("license") or not source.get("commit"):
            bad_meta.append(f"{path.name}(incomplete source)")
        repo = str(source.get("repo", "")) if isinstance(source, dict) else ""
        repo_counts[repo] = repo_counts.get(repo, 0) + 1
        category = str(meta.get("category", ""))
        categories[category] = categories.get(category, 0) + 1
        answer = _read(path / "answer.md")
        if len(answer.strip()) < 120:
            short_answer.append(path.name)
        points = meta.get("key_points") or []
        if not isinstance(points, list) or len(points) < 3:
            bad_points.append(f"{path.name}({len(points) if isinstance(points, list) else points})")
        follows = meta.get("follow_ups") or []
        if not isinstance(follows, list) or not (1 <= len(follows) <= 3):
            bad_follow.append(f"{path.name}({len(follows) if isinstance(follows, list) else follows})")
        else:
            for follow in follows:
                if not isinstance(follow, dict) or not follow.get("question") or len(str(follow.get("answer", "")).strip()) < 30:
                    bad_follow.append(f"{path.name}(incomplete follow_up)")
                    break
    if len(dirs) != 83:
        issues.append(f"vlm: expected 83 dirs, found {len(dirs)}")
    if len(set(ids)) != len(ids):
        issues.append("vlm: duplicate ids")
    if bad_files:
        issues.append(f"vlm: missing files ({len(bad_files)}): {', '.join(bad_files[:8])}")
    if bad_meta:
        issues.append(f"vlm: meta issues ({len(bad_meta)}): {', '.join(bad_meta[:8])}")
    if short_answer:
        issues.append(f"vlm: answer <120 chars ({len(short_answer)}): {', '.join(short_answer[:8])}")
    if bad_points:
        issues.append(f"vlm: key_points <3 ({len(bad_points)}): {', '.join(bad_points[:8])}")
    if bad_follow:
        issues.append(f"vlm: follow_ups invalid ({len(bad_follow)}): {', '.join(bad_follow[:8])}")
    return {"total": len(dirs), "repos": repo_counts, "categories": categories}


def audit_tutorials(issues: list[str]) -> dict:
    if not TUTORIALS_DIR.is_dir():
        issues.append("tutorials: directory missing")
        return {"total": 0}
    dirs = [p for p in sorted(TUTORIALS_DIR.iterdir()) if p.is_dir() and not p.name.startswith("_")]
    bad: list[str] = []
    titles: list[str] = []
    for path in dirs:
        for name in REQUIRED_TUTORIAL_FILES:
            if not (path / name).is_file():
                bad.append(f"{path.name}/{name}")
        content = _read(path / "content.md")
        if len(content.strip()) < 1000:
            bad.append(f"{path.name}/content<1000")
        titles.append(path.name)
    if len(dirs) < 4:
        issues.append(f"tutorials: expected >=4, found {len(dirs)}")
    if bad:
        issues.append(f"tutorials: issues: {', '.join(bad[:8])}")
    return {"total": len(dirs), "items": titles}


def audit_qa(issues: list[str]) -> dict:
    path = QA_DIR / "general.yaml"
    if not path.is_file():
        issues.append("qa: library/qa/general.yaml missing")
        return {"total": 0}
    try:
        import yaml

        items = yaml.safe_load(_read(path)) or []
    except Exception as exc:  # noqa: BLE001
        issues.append(f"qa: general.yaml parse error: {exc}")
        return {"total": 0}
    if not isinstance(items, list) or len(items) < 12:
        issues.append(f"qa: expected >=12 general Q&A, found {len(items) if isinstance(items, list) else items}")
        return {"total": len(items) if isinstance(items, list) else 0}
    bad = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not item.get("question") or len(str(item.get("answer", "")).strip()) < 60:
            bad.append(str(index))
    if bad:
        issues.append(f"qa: invalid entries at indexes {', '.join(bad[:10])}")
    return {"total": len(items)}


def audit_sources(issues: list[str]) -> dict:
    expected = [
        SOURCES_DIR / "hot100" / "SOURCE.md",
        SOURCES_DIR / "hot100" / "LICENSE-MIT.txt",
        SOURCES_DIR / "vlm" / "SOURCE.md",
        SOURCES_DIR / "vlm" / "LICENSE-km1994-AIGC-Interview-Book-GPL-3.0.txt",
        SOURCES_DIR / "vlm" / "LICENSE-QiZishi-Autumn-Recruitment-Tutorials-for-LLM-MIT.txt",
        SOURCES_DIR / "vlm" / "LICENSE-Haotian14-Algorithm-Review-Handbook-MIT.txt",
    ]
    missing = [str(path.relative_to(REPO_ROOT)).replace("\\", "/") for path in expected if not path.is_file()]
    if missing:
        issues.append(f"sources: missing {', '.join(missing)}")
    return {"missing": missing}


def audit_run(issues: list[str]) -> dict:
    try:
        from engine.leet_runner import run_hot100
    except Exception as exc:  # noqa: BLE001
        issues.append(f"run: cannot import leet_runner: {exc}")
        return {"passed": 0, "total": 0}
    metas = [p for p in sorted(HOT100_DIR.iterdir()) if p.is_dir() and not p.name.startswith("_")]
    passed = 0
    failed: list[str] = []
    for path in metas:
        meta_text = _read(path / "meta.yaml")
        match = re.search(r"^id:\s*(\S+)", meta_text, flags=re.MULTILINE)
        if not match:
            failed.append(path.name)
            continue
        problem_id = match.group(1)
        try:
            result = run_hot100(problem_id, mode="reference", timeout_sec=10.0)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{problem_id}({type(exc).__name__})")
            continue
        if result.get("verdict") == "PASSED":
            passed += 1
        else:
            failed.append(f"{problem_id}({result.get('verdict')})")
    if failed:
        issues.append(f"run: {len(failed)} reference solutions failed: {', '.join(failed[:10])}")
    return {"passed": passed, "total": len(metas), "failed": failed}


def main(argv: list[str] | None = None) -> int:
    ensure_console()
    parser = argparse.ArgumentParser(description="audit learning-center assets")
    parser.add_argument("--with-run", action="store_true", help="also run all Hot 100 reference solutions")
    parser.add_argument("--json-report", default="")
    args = parser.parse_args(argv)

    issues: list[str] = []
    report: dict = {"ok": False, "issues": issues, "sections": {}}

    if not LIBRARY_DIR.is_dir():
        issues.append("library/ directory missing")
    report["sections"]["kernel"] = audit_kernel(issues)
    report["sections"]["hot100"] = audit_hot100(issues)
    report["sections"]["vlm"] = audit_vlm(issues)
    report["sections"]["tutorials"] = audit_tutorials(issues)
    report["sections"]["qa"] = audit_qa(issues)
    report["sections"]["sources"] = audit_sources(issues)
    if args.with_run:
        report["sections"]["run"] = audit_run(issues)

    # library-level load (uses the same loader as the server)
    try:
        library = reload_library()
        catalog = library.catalog_payload()
        report["sections"]["catalog"] = catalog.get("totals", {})
        totals = catalog.get("totals", {})
        if totals.get("kernel", 0) != 24:
            issues.append(f"catalog: kernel count {totals.get('kernel')} != 24")
        if totals.get("hot100", 0) != 100:
            issues.append(f"catalog: hot100 count {totals.get('hot100')} != 100")
        if totals.get("vlm", 0) != 83:
            issues.append(f"catalog: vlm count {totals.get('vlm')} != 83")
        if totals.get("tutorials", 0) < 4:
            issues.append(f"catalog: tutorials count {totals.get('tutorials')} < 4")
        if totals.get("qa", 0) < 150:
            issues.append(f"catalog: QA count {totals.get('qa')} < 150 (expected ~170)")
        if library.load_errors:
            issues.append(f"library load errors: {library.load_errors[:6]}")
    except Exception as exc:  # noqa: BLE001
        issues.append(f"catalog build failed: {type(exc).__name__}: {exc}")

    report["ok"] = not issues

    print("=" * 78)
    print(" handcraft-llm-kernels · 学习中心资产深度审计")
    print("=" * 78)
    for key in ("kernel", "hot100", "vlm", "tutorials", "qa", "sources", "run", "catalog"):
        if key in report["sections"]:
            data = dict(report["sections"][key])
            if key == "vlm":
                data.pop("categories", None)
            if key == "hot100":
                data.pop("short_explain", None)
                data.pop("missing_faq", None)
            print(f" {key:<10}: {json.dumps(data, ensure_ascii=False)[:260]}")
    print("-" * 78)
    if issues:
        print(f" 发现 {len(issues)} 个问题：")
        for issue in issues[:30]:
            print("   -", issue)
        print(" 结论: FAILED")
    else:
        print(" 结论: ALL GREEN ✅")
    print("=" * 78)

    if args.json_report:
        path = Path(args.json_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f" 报告已写入: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
