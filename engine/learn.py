"""Learning-center library loader, Q&A bank and local knowledge search.

The learning center is a *read-only* layer on top of three asset families:

* the 24 hand-written kernel problems (``problems/<id>_<slug>/`` + ``lecture.md``),
* the imported LeetCode Hot 100 bank (``library/leetcode_hot100/``),
* the imported VLM interview Q&A bank (``library/vlm/``) and tutorials.

Nothing in this module executes user code or accesses the network; it only
reads local files, builds an in-memory catalog / QA index and answers search
queries with a small BM25 implementation that tokenises Chinese as character
bigrams plus ASCII words (no external search dependency).
"""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Any, Iterable

import yaml

from .curriculum import PROBLEMS_DIR, REPO_ROOT, Problem, load_problems

LIBRARY_DIR = REPO_ROOT / "library"
HOT100_DIR = LIBRARY_DIR / "leetcode_hot100"
VLM_DIR = LIBRARY_DIR / "vlm"
TUTORIALS_DIR = LIBRARY_DIR / "tutorials"
QA_DIR = LIBRARY_DIR / "qa"
SOURCES_DIR = LIBRARY_DIR / "sources"

CATEGORY_KEYS = ("kernel", "hot100", "vlm", "tutorials")
CATEGORY_TITLES = {
    "all": "全部学习内容",
    "kernel": "手撕算子 · 四重门禁",
    "hot100": "LeetCode Hot 100",
    "vlm": "VLM 多模态面试题",
    "tutorials": "专题讲义",
}
CATEGORY_SHORT = {
    "all": "全部",
    "kernel": "手撕算子",
    "hot100": "Hot 100",
    "vlm": "VLM 面试题",
    "tutorials": "专题讲义",
}
CATEGORY_ICONS = {
    "all": "◈",
    "kernel": "⌨",
    "hot100": "🧩",
    "vlm": "👁",
    "tutorials": "📖",
}
CATEGORY_ORDER = {"kernel": 0, "hot100": 1, "vlm": 2, "tutorials": 3}

QA_CATEGORY_TITLES = {
    "all": "全部答疑",
    "vlm": "VLM 面试题",
    "kernel": "手撕题防伪追问",
    "hot100": "Hot 100 题解追问",
    "general": "通用答疑 · 系统与学习路线",
}
QA_CATEGORY_ORDER = {"vlm": 0, "kernel": 1, "hot100": 2, "general": 3}

_ASCII_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
_FAQ_BLOCK_RE = re.compile(
    r"^[-*]\s*\*\*问\*\*[：:]\s*(.+?)\s*$",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------
def _read_text(path: Path, limit: int | None = None) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return text[:limit] if limit else text


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except (OSError, yaml.YAMLError):
        return None


def _first_paragraph(text: str, limit: int = 180) -> str:
    for block in re.split(r"\n\s*\n", text.strip()):
        cleaned = " ".join(line.strip() for line in block.splitlines() if line.strip())
        cleaned = re.sub(r"^[#>\-*\d.\s]+", "", cleaned).strip()
        if len(cleaned) >= 12:
            return cleaned[:limit]
    return " ".join(text.split())[:limit]


def _estimate_reading_min(text: str) -> int:
    # 中文阅读速度约 350~450 字/分钟；取 400 字/分钟并向上取整。
    chars = len(re.sub(r"\s+", "", text))
    return max(2, math.ceil(chars / 400))


def tokenize(text: str) -> list[str]:
    """Tokenise mixed Chinese/English text into ASCII words + CJK bigrams."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []
    for match in _ASCII_RE.finditer(lowered):
        word = match.group()
        if len(word) >= 2:
            tokens.append(word)
    for match in _CJK_RE.finditer(lowered):
        segment = match.group()
        if len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return tokens


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) sections on ``##`` headings."""
    if not markdown.strip():
        return []
    matches = list(_HEADING_RE.finditer(markdown))
    if not matches:
        return [("", markdown.strip())]
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = markdown[start:end].strip()
        if level >= 4:
            # Keep level-4 headings inside the parent section (append to heading).
            if sections:
                prev_heading, prev_body = sections[-1]
                sections[-1] = (prev_heading, f"{prev_body}\n\n#### {heading}\n\n{body}".strip())
            else:
                sections.append((heading, body))
        else:
            sections.append((heading, body))
    return sections


def _strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[#>*_~\-]+", " ", text)
    return " ".join(text.split())


def _extract_hot100_faq(explanation_md: str) -> list[dict[str, str]]:
    """Parse the ``## 面试追问`` section of a Hot 100 explanation.

    Expected shape (documented in docs/LIBRARY_CONTRACT.md §1.3)::

        ## 面试追问

        - **问**：问题一？
          **答**：回答一。
        - **问**：问题二？
          **答**：回答二。
    """
    marker = re.search(r"^##\s*面试追问\s*$", explanation_md, flags=re.MULTILINE)
    if not marker:
        return []
    tail = explanation_md[marker.end() :]
    next_heading = re.search(r"^##\s+", tail, flags=re.MULTILINE)
    body = tail[: next_heading.start()] if next_heading else tail
    blocks = _FAQ_BLOCK_RE.split(body)
    # split() with one capture group returns [pre, q1, between1, q2, between2, ...]
    pairs: list[dict[str, str]] = []
    for index in range(1, len(blocks), 2):
        question = " ".join(blocks[index].split())
        rest = blocks[index + 1] if index + 1 < len(blocks) else ""
        answer_match = re.search(r"\*\*答\*\*[：:]\s*(.+)$", rest, flags=re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else rest.strip()
        answer = re.sub(r"\n\s*\n", "\n\n", answer).strip()
        if question and answer:
            pairs.append({"question": question, "answer": answer})
    return pairs


def _source_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {str(key): raw[key] for key in ("repo", "path", "url", "license", "commit", "data_path") if key in raw}


# ---------------------------------------------------------------------------
# search index (BM25 over markdown sections)
# ---------------------------------------------------------------------------
class _SearchIndex:
    K1 = 1.5
    B = 0.75

    def __init__(self) -> None:
        self.sections: list[dict[str, Any]] = []
        self._tfs: list[dict[str, int]] = []
        self._lengths: list[int] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0

    def add(self, *, item_id: str, item_category: str, item_title: str, heading: str, text: str) -> None:
        cleaned = _strip_markdown(text)
        tokens = tokenize(f"{item_title} {heading} {cleaned}")
        if not tokens:
            return
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        self.sections.append(
            {
                "item_id": item_id,
                "item_category": item_category,
                "item_title": item_title,
                "heading": heading,
                "text": text.strip(),
                "plain": cleaned,
            }
        )
        self._tfs.append(tf)
        self._lengths.append(len(tokens))
        for token in tf:
            self._df[token] = self._df.get(token, 0) + 1

    def finalize(self) -> None:
        if self._lengths:
            self._avgdl = sum(self._lengths) / len(self._lengths)

    def search(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens or not self.sections:
            return []
        total_docs = len(self.sections)
        scored: list[tuple[float, int]] = []
        for index, tf in enumerate(self._tfs):
            length = self._lengths[index] or 1
            score = 0.0
            for token in query_tokens:
                freq = tf.get(token, 0)
                if not freq:
                    continue
                df = self._df.get(token, 0) or 1
                idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.K1 * (1.0 - self.B + self.B * length / self._avgdl)
                score += idf * (freq * (self.K1 + 1.0)) / denom
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        results: list[dict[str, Any]] = []
        for score, index in scored[: max(1, limit)]:
            section = self.sections[index]
            results.append(
                {
                    "item_id": section["item_id"],
                    "item_category": section["item_category"],
                    "item_title": section["item_title"],
                    "heading": section["heading"],
                    "snippet": _make_snippet(section["plain"], query_tokens),
                    "score": round(score, 3),
                }
            )
        return results


def _make_snippet(plain: str, query_tokens: Iterable[str], width: int = 220) -> str:
    text = plain or ""
    if len(text) <= width:
        return text
    lowered = text.lower()
    position = -1
    for token in sorted(query_tokens, key=len, reverse=True):
        found = lowered.find(token)
        if found >= 0:
            position = found
            break
    if position < 0:
        return text[:width].rstrip() + "…"
    start = max(0, position - width // 3)
    end = min(len(text), start + width)
    snippet = text[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


# ---------------------------------------------------------------------------
# library loader
# ---------------------------------------------------------------------------
class LearnLibrary:
    """In-memory view of the learning assets (items + QA + search index)."""

    def __init__(self, problems: list[Problem] | None = None) -> None:
        self.problems: list[Problem] = list(problems if problems is not None else load_problems())
        self.items: dict[str, dict[str, Any]] = {}
        self.item_order: list[str] = []
        self.catalog: list[dict[str, Any]] = []
        self.qa: list[dict[str, Any]] = []
        self.qa_categories: list[dict[str, Any]] = []
        self._index = _SearchIndex()
        self._kernel_details: dict[str, dict[str, Any]] = {}
        self._hot_details: dict[str, dict[str, Any]] = {}
        self._vlm_details: dict[str, dict[str, Any]] = {}
        self._doc_details: dict[str, dict[str, Any]] = {}
        self.load_errors: list[str] = []
        self._build()

    # ---- build -----------------------------------------------------------
    def _build(self) -> None:
        self._build_kernel()
        self._build_hot100()
        self._build_vlm()
        self._build_tutorials()
        self._build_qa()
        self._build_index()
        self._index.finalize()
        self.catalog = [self.items[item_id] for item_id in self.item_order if item_id in self.items]

    def _add_item(self, summary: dict[str, Any], detail: dict[str, Any], bucket: dict[str, dict[str, Any]]) -> None:
        item_id = summary["id"]
        self.items[item_id] = summary
        self.item_order.append(item_id)
        bucket[item_id] = detail

    # ---- kernel ----------------------------------------------------------
    def _build_kernel(self) -> None:
        for problem in self.problems:
            try:
                meta = problem.merged_meta()
            except Exception as exc:  # noqa: BLE001
                self.load_errors.append(f"kernel {problem.id}: meta 解析失败: {exc}")
                continue
            lecture = _read_text(problem.problem_dir / "lecture.md")
            reference = _read_text(problem.reference_path)
            starter = _read_text(problem.starter_path)
            buggies = []
            for index, path in enumerate(problem.buggy_paths, start=1):
                code = _read_text(path)
                if not code:
                    continue
                bug_meta = {}
                for entry in meta.get("silent_bugs") or []:
                    if isinstance(entry, dict) and int(entry.get("variant", 0)) == index:
                        bug_meta = entry
                        break
                buggies.append(
                    {
                        "variant": index,
                        "title": bug_meta.get("title", f"Bug 变体 {index}"),
                        "root_cause": bug_meta.get("root_cause", ""),
                        "symptom": bug_meta.get("symptom", ""),
                        "detection": bug_meta.get("detection", ""),
                        "code": code,
                        "mode": f"bug_hunt_{index}",
                    }
                )
            defense = []
            for entry in meta.get("defense_qa") or []:
                if isinstance(entry, dict):
                    defense.append(
                        {
                            "question": str(entry.get("question", "")),
                            "answer": str(entry.get("answer", "")),
                            "calculation": str(entry.get("calculation", "")),
                        }
                    )
            tags = list(meta.get("tags") or [])
            for tag in (problem.track, problem.difficulty):
                if tag and tag not in tags:
                    tags.append(tag)
            summary_text = _first_paragraph(str(meta.get("core_formula", "")), 160) or problem.title
            summary = {
                "id": problem.id,
                "category": "kernel",
                "title": problem.title,
                "subtitle": f"{problem.track} · {problem.difficulty}",
                "difficulty": problem.difficulty,
                "track": problem.track,
                "tags": tags[:8],
                "summary": summary_text,
                "number": None,
                "pattern": None,
                "has_code": bool(reference),
                "has_practice": True,
                "has_lecture": bool(lecture),
                "has_tests": problem.test_suite_path.is_file(),
                "requires_cuda": problem.requires_cuda,
                "requires_grad": problem.requires_grad,
                "time_limit_min": problem.time_limit_min,
                "reading_min": _estimate_reading_min(lecture) if lecture else max(4, problem.time_limit_min // 3),
                "source": {"repo": "handcraft-llm-kernels", "license": "MIT", "url": ""},
            }
            detail = {
                **summary,
                "lecture_md": lecture,
                "reference_code": reference,
                "starter_code": starter,
                "buggies": buggies,
                "defense_qa": defense,
                "meta": {
                    "signature": meta.get("signature", problem.signature),
                    "core_formula": meta.get("core_formula", ""),
                    "io_contract": meta.get("io_contract", {}),
                    "roofline": meta.get("roofline", ""),
                    "edge_cases": meta.get("edge_cases", problem.edge_cases),
                    "banned_calls": meta.get("banned_calls", problem.banned_calls),
                    "tags": meta.get("tags", []),
                },
                "links": {
                    "whiteboard": f"/?problem={problem.id}",
                    "bughunt": f"/?problem={problem.id}&mode=bughunt&variant=1",
                },
            }
            self._add_item(summary, detail, self._kernel_details)

    # ---- hot100 ----------------------------------------------------------
    def _build_hot100(self) -> None:
        if not HOT100_DIR.is_dir():
            self.load_errors.append(f"未找到 Hot 100 题库目录: {HOT100_DIR}")
            return
        entries: list[tuple[int, Path, dict[str, Any]]] = []
        for path in sorted(HOT100_DIR.iterdir()):
            if not path.is_dir() or path.name.startswith("_"):
                continue
            meta = _read_yaml(path / "meta.yaml")
            if not isinstance(meta, dict) or not meta.get("id"):
                continue
            try:
                number = int(meta.get("number", 0))
            except (TypeError, ValueError):
                number = 0
            entries.append((number, path, meta))
        entries.sort(key=lambda item: (item[0], str(item[1])))
        for number, path, meta in entries:
            item_id = str(meta["id"])
            try:
                statement = _read_text(path / "statement.md")
                explanation = _read_text(path / "explanation.md")
                solution_py = _read_text(path / "solution.py")
                solution_acm = _read_text(path / "solution_acm.py")
                solution_cpp = _read_text(path / "solution.cpp")
                starter_py = _read_text(path / "starter.py")
                starter_acm = _read_text(path / "starter_acm.py")
                tests_raw = _read_yaml(path / "tests.json") or {}
                if not isinstance(tests_raw, dict):
                    tests_raw = {}
                core_tests = tests_raw.get("core") or []
                acm_tests = tests_raw.get("acm") or []
            except Exception as exc:  # noqa: BLE001
                self.load_errors.append(f"hot100 {item_id}: 读取失败: {exc}")
                continue
            difficulty = str(meta.get("difficulty", "Medium"))
            topics = [str(t) for t in (meta.get("topics") or [])]
            pattern = str(meta.get("pattern", "") or (topics[0] if topics else "综合"))
            tags = topics + ([pattern] if pattern and pattern not in topics else [])
            freq = meta.get("freq") or {}
            summary_text = str(meta.get("summary", "")).strip() or _first_paragraph(explanation, 170)
            summary = {
                "id": item_id,
                "category": "hot100",
                "title": str(meta.get("title", item_id)),
                "subtitle": f"{number}. {meta.get('title', '')}".strip(),
                "difficulty": difficulty,
                "track": None,
                "tags": tags[:8],
                "summary": summary_text[:200],
                "number": number,
                "pattern": pattern,
                "topics": topics,
                "has_code": bool(solution_py),
                "has_practice": bool(solution_py and core_tests),
                "has_lecture": bool(explanation),
                "has_tests": bool(core_tests),
                "reading_min": _estimate_reading_min(explanation) if explanation else 5,
                "freq": {"rank": freq.get("rank"), "value": freq.get("value")},
                "source": _source_dict(meta.get("source")),
            }
            detail = {
                **summary,
                "statement_md": statement,
                "explanation_md": explanation,
                "solution_py": solution_py,
                "solution_acm_py": solution_acm,
                "solution_cpp": solution_cpp,
                "starter_py": starter_py,
                "starter_acm_py": starter_acm,
                "tests": {"core": core_tests, "acm": acm_tests},
                "core": meta.get("core") or {},
                "compare": meta.get("compare", "exact"),
                "slug": meta.get("slug", ""),
                "source_url": (meta.get("source") or {}).get("url", ""),
                "links": {"practice": f"/learn?item={item_id}&tab=practice"},
            }
            self._add_item(summary, detail, self._hot_details)

    # ---- vlm -------------------------------------------------------------
    def _build_vlm(self) -> None:
        if not VLM_DIR.is_dir():
            self.load_errors.append(f"未找到 VLM 题库目录: {VLM_DIR}")
            return
        entries: list[tuple[str, Path, dict[str, Any]]] = []
        for path in sorted(VLM_DIR.iterdir()):
            if not path.is_dir() or path.name.startswith("_"):
                continue
            meta = _read_yaml(path / "meta.yaml")
            if not isinstance(meta, dict) or not meta.get("id"):
                continue
            entries.append((str(meta["id"]), path, meta))
        entries.sort(key=lambda item: item[0])
        for item_id, path, meta in entries:
            answer = _read_text(path / "answer.md")
            key_points = [str(point) for point in (meta.get("key_points") or [])]
            follow_ups = []
            for entry in meta.get("follow_ups") or []:
                if isinstance(entry, dict) and entry.get("question"):
                    follow_ups.append(
                        {"question": str(entry.get("question", "")), "answer": str(entry.get("answer", ""))}
                    )
            category = str(meta.get("category", "综合面试"))
            difficulty = str(meta.get("difficulty", "Medium"))
            tags = [str(t) for t in (meta.get("tags") or [])]
            if category and category not in tags:
                tags.append(category)
            summary_text = key_points[0] if key_points else _first_paragraph(answer, 160)
            summary = {
                "id": item_id,
                "category": "vlm",
                "title": str(meta.get("title", item_id)),
                "subtitle": category,
                "difficulty": difficulty,
                "track": None,
                "tags": tags[:8],
                "summary": summary_text[:200],
                "vlm_category": category,
                "section": meta.get("section", ""),
                "has_code": False,
                "has_practice": False,
                "has_lecture": True,
                "has_tests": False,
                "reading_min": _estimate_reading_min(answer) if answer else 3,
                "source": _source_dict(meta.get("source")),
                "related_items": list(meta.get("related_items") or []),
            }
            detail = {
                **summary,
                "answer_md": answer,
                "key_points": key_points,
                "follow_ups": follow_ups,
                "source_url": (meta.get("source") or {}).get("url", ""),
            }
            self._add_item(summary, detail, self._vlm_details)

    # ---- tutorials -------------------------------------------------------
    def _build_tutorials(self) -> None:
        if not TUTORIALS_DIR.is_dir():
            self.load_errors.append(f"未找到专题讲义目录: {TUTORIALS_DIR}")
            return
        entries: list[tuple[int, Path, dict[str, Any]]] = []
        for path in sorted(TUTORIALS_DIR.iterdir()):
            if not path.is_dir() or path.name.startswith("_"):
                continue
            meta = _read_yaml(path / "meta.yaml")
            if not isinstance(meta, dict) or not meta.get("id"):
                continue
            try:
                order = int(meta.get("order", 99))
            except (TypeError, ValueError):
                order = 99
            entries.append((order, path, meta))
        entries.sort(key=lambda item: (item[0], str(item[1])))
        for order, path, meta in entries:
            item_id = str(meta["id"])
            content = _read_text(path / "content.md")
            category = str(meta.get("category", "专题讲义"))
            summary = {
                "id": item_id,
                "category": "tutorials",
                "title": str(meta.get("title", item_id)),
                "subtitle": category,
                "difficulty": "",
                "track": None,
                "tags": [category],
                "summary": str(meta.get("description", "")).strip()[:200],
                "has_code": False,
                "has_practice": False,
                "has_lecture": True,
                "has_tests": False,
                "reading_min": int(meta.get("reading_min") or _estimate_reading_min(content)),
                "source": _source_dict(meta.get("source")),
                "order": order,
                "tutorial_category": category,
            }
            detail = {
                **summary,
                "content_md": content,
                "source_url": (meta.get("source") or {}).get("url", ""),
            }
            self._add_item(summary, detail, self._doc_details)

    # ---- QA bank ---------------------------------------------------------
    def _build_qa(self) -> None:
        qa: list[dict[str, Any]] = []

        # 1) VLM Q&A items are themselves Q&A pairs.
        for item_id, detail in self._vlm_details.items():
            answer_parts: list[str] = []
            key_points = detail.get("key_points") or []
            if key_points:
                answer_parts.append("**答题要点**\n" + "\n".join(f"- {point}" for point in key_points))
            if detail.get("answer_md"):
                answer_parts.append(detail["answer_md"].strip())
            answer = "\n\n".join(answer_parts)
            qa.append(
                {
                    "id": f"QA-{item_id}",
                    "category": "vlm",
                    "category_label": QA_CATEGORY_TITLES["vlm"],
                    "question": detail["title"],
                    "answer": answer,
                    "tags": detail.get("tags", []),
                    "difficulty": detail.get("difficulty", ""),
                    "follow_ups": detail.get("follow_ups", []),
                    "source": {
                        "item_id": item_id,
                        "item_category": "vlm",
                        "item_title": detail["title"],
                        "label": detail.get("source", {}).get("repo", ""),
                        "url": detail.get("source_url", ""),
                    },
                }
            )

        # 2) Kernel defense Q&A.
        for problem in self.problems:
            try:
                meta = problem.merged_meta()
            except Exception:  # noqa: BLE001
                continue
            for index, entry in enumerate(meta.get("defense_qa") or [], start=1):
                if not isinstance(entry, dict):
                    continue
                question = str(entry.get("question", "")).strip()
                answer = str(entry.get("answer", "")).strip()
                calculation = str(entry.get("calculation", "")).strip()
                if not question or not answer:
                    continue
                if calculation:
                    answer = f"{answer}\n\n**核算过程**\n{calculation}"
                qa.append(
                    {
                        "id": f"QA-{problem.id}-{index}",
                        "category": "kernel",
                        "category_label": QA_CATEGORY_TITLES["kernel"],
                        "question": question,
                        "answer": answer,
                        "tags": [problem.track, problem.difficulty, "防伪追问"],
                        "difficulty": problem.difficulty,
                        "follow_ups": [],
                        "source": {
                            "item_id": problem.id,
                            "item_category": "kernel",
                            "item_title": problem.title,
                            "label": "24 题防伪追问",
                            "url": f"/learn?item={problem.id}",
                        },
                    }
                )

        # 3) Hot 100 explanation follow-ups (parsed from ## 面试追问).
        for item_id, detail in self._hot_details.items():
            pairs = _extract_hot100_faq(detail.get("explanation_md", ""))
            for index, pair in enumerate(pairs, start=1):
                qa.append(
                    {
                        "id": f"QA-{item_id}-{index}",
                        "category": "hot100",
                        "category_label": QA_CATEGORY_TITLES["hot100"],
                        "question": pair["question"],
                        "answer": pair["answer"],
                        "tags": detail.get("tags", []),
                        "difficulty": detail.get("difficulty", ""),
                        "follow_ups": [],
                        "source": {
                            "item_id": item_id,
                            "item_category": "hot100",
                            "item_title": detail["title"],
                            "label": "Hot 100 题解追问",
                            "url": f"/learn?item={item_id}",
                        },
                    }
                )

        # 4) General curated Q&A.
        general_raw = _read_yaml(QA_DIR / "general.yaml")
        if isinstance(general_raw, list):
            for index, entry in enumerate(general_raw, start=1):
                if not isinstance(entry, dict):
                    continue
                question = str(entry.get("question", "")).strip()
                answer = str(entry.get("answer", "")).strip()
                if not question or not answer:
                    continue
                qa.append(
                    {
                        "id": str(entry.get("id") or f"QA-GEN-{index:03d}"),
                        "category": "general",
                        "category_label": QA_CATEGORY_TITLES["general"],
                        "question": question,
                        "answer": answer,
                        "tags": [str(t) for t in (entry.get("tags") or [])],
                        "difficulty": "",
                        "follow_ups": [],
                        "source": {
                            "item_id": entry.get("related")[0] if entry.get("related") else "",
                            "item_category": "general",
                            "item_title": "学习中心通用答疑",
                            "label": str(entry.get("category", "通用答疑")),
                            "url": "",
                        },
                    }
                )

        qa.sort(
            key=lambda item: (
                QA_CATEGORY_ORDER.get(item["category"], 9),
                item["id"],
            )
        )
        self.qa = qa
        counts: dict[str, int] = {}
        for item in qa:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
        self.qa_categories = [
            {"key": "all", "title": QA_CATEGORY_TITLES["all"], "count": len(qa)}
        ] + [
            {"key": key, "title": title, "count": counts.get(key, 0)}
            for key, title in QA_CATEGORY_TITLES.items()
            if key != "all" and counts.get(key, 0)
        ]

    # ---- search index ----------------------------------------------------
    def _build_index(self) -> None:
        index = self._index
        for item_id, detail in self._kernel_details.items():
            for heading, body in _split_sections(detail.get("lecture_md", "")):
                index.add(
                    item_id=item_id,
                    item_category="kernel",
                    item_title=detail["title"],
                    heading=heading,
                    text=body,
                )
            for entry in detail.get("defense_qa", []):
                index.add(
                    item_id=item_id,
                    item_category="kernel",
                    item_title=detail["title"],
                    heading=f"防伪追问：{entry.get('question', '')}",
                    text=f"{entry.get('answer', '')}\n{entry.get('calculation', '')}",
                )
            for bug in detail.get("buggies", []):
                index.add(
                    item_id=item_id,
                    item_category="kernel",
                    item_title=detail["title"],
                    heading=f"静默 Bug {bug.get('variant')}：{bug.get('title', '')}",
                    text=f"{bug.get('root_cause', '')}\n{bug.get('symptom', '')}\n{bug.get('detection', '')}",
                )
        for item_id, detail in self._hot_details.items():
            for heading, body in _split_sections(detail.get("explanation_md", "")):
                index.add(
                    item_id=item_id,
                    item_category="hot100",
                    item_title=detail["title"],
                    heading=heading,
                    text=body,
                )
            statement_heading, statement_body = "题目描述", detail.get("statement_md", "")
            if statement_body:
                index.add(
                    item_id=item_id,
                    item_category="hot100",
                    item_title=detail["title"],
                    heading=statement_heading,
                    text=statement_body,
                )
        for item_id, detail in self._vlm_details.items():
            index.add(
                item_id=item_id,
                item_category="vlm",
                item_title=detail["title"],
                heading="面试题答案",
                text=detail.get("answer_md", ""),
            )
            for follow in detail.get("follow_ups", []):
                index.add(
                    item_id=item_id,
                    item_category="vlm",
                    item_title=detail["title"],
                    heading=f"追问：{follow.get('question', '')}",
                    text=follow.get("answer", ""),
                )
        for item_id, detail in self._doc_details.items():
            for heading, body in _split_sections(detail.get("content_md", "")):
                index.add(
                    item_id=item_id,
                    item_category="tutorials",
                    item_title=detail["title"],
                    heading=heading,
                    text=body,
                )
        for entry in self.qa:
            # VLM / kernel / hot100 Q&A are already indexed from their source
            # documents above; only the general curated FAQ needs its own section.
            if entry["category"] != "general":
                continue
            index.add(
                item_id=entry["source"].get("item_id", ""),
                item_category=entry["category"],
                item_title=entry["question"],
                heading="答疑",
                text=f"{entry['question']}\n{entry['answer']}",
            )

    # ---- public API ------------------------------------------------------
    def catalog_payload(self) -> dict[str, Any]:
        counts = {key: 0 for key in CATEGORY_KEYS}
        for item in self.catalog:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
        categories = [{"key": "all", "title": CATEGORY_TITLES["all"], "short": CATEGORY_SHORT["all"], "icon": CATEGORY_ICONS["all"], "count": len(self.catalog)}]
        categories += [
            {
                "key": key,
                "title": CATEGORY_TITLES[key],
                "short": CATEGORY_SHORT[key],
                "icon": CATEGORY_ICONS[key],
                "count": counts.get(key, 0),
            }
            for key in CATEGORY_KEYS
        ]
        patterns: dict[str, int] = {}
        for item in self.catalog:
            if item["category"] == "hot100":
                pattern = item.get("pattern") or "综合"
                patterns[pattern] = patterns.get(pattern, 0) + 1
        vlm_categories: dict[str, int] = {}
        for item in self.catalog:
            if item["category"] == "vlm":
                name = item.get("vlm_category") or "综合面试"
                vlm_categories[name] = vlm_categories.get(name, 0) + 1
        return {
            "categories": categories,
            "items": self.catalog,
            "patterns": [{"name": name, "count": count} for name, count in sorted(patterns.items(), key=lambda pair: (-pair[1], pair[0]))],
            "vlm_categories": [{"name": name, "count": count} for name, count in sorted(vlm_categories.items(), key=lambda pair: (-pair[1], pair[0]))],
            "qa_categories": self.qa_categories,
            "totals": {
                "items": len(self.catalog),
                "kernel": counts.get("kernel", 0),
                "hot100": counts.get("hot100", 0),
                "vlm": counts.get("vlm", 0),
                "tutorials": counts.get("tutorials", 0),
                "qa": len(self.qa),
                "search_sections": len(self._index.sections),
            },
            "load_errors": list(self.load_errors[:20]),
            "sources": _sources_payload(),
        }

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        for bucket in (self._kernel_details, self._hot_details, self._vlm_details, self._doc_details):
            if item_id in bucket:
                detail = dict(bucket[item_id])
                if detail.get("category") in ("kernel", "vlm"):
                    detail["related"] = [
                        self.items[related_id]
                        for related_id in (detail.get("related_items") or [])
                        if related_id in self.items
                    ]
                return detail
        return None

    def qa_payload(self, query: str = "", category: str = "", limit: int = 200) -> dict[str, Any]:
        items = self.qa
        if category and category != "all":
            items = [item for item in items if item["category"] == category]
        query = (query or "").strip()
        if query:
            tokens = list(dict.fromkeys(tokenize(query)))
            scored: list[tuple[float, dict[str, Any]]] = []
            for item in items:
                haystack = f"{item['question']} {item['answer']} {' '.join(item.get('tags') or [])}".lower()
                score = 0.0
                if query.lower() in haystack:
                    score += 5.0
                for token in tokens:
                    if token in haystack:
                        score += 1.0
                if score > 0:
                    scored.append((score, item))
            scored.sort(key=lambda pair: (-pair[0], QA_CATEGORY_ORDER.get(pair[1]["category"], 9), pair[1]["id"]))
            filtered = [item for _score, item in scored]
        else:
            filtered = items
        limited = filtered[: max(1, min(limit, 1000))]
        return {
            "query": query,
            "category": category or "all",
            "total": len(filtered),
            "categories": self.qa_categories,
            "items": limited,
        }

    def search_items(self, query: str = "", category: str = "", limit: int = 50) -> dict[str, Any]:
        query = (query or "").strip().lower()
        items = self.catalog
        if category and category != "all":
            items = [item for item in items if item["category"] == category]
        if query:
            tokens = list(dict.fromkeys(tokenize(query)))
            scored: list[tuple[float, dict[str, Any]]] = []
            for item in items:
                haystack = f"{item['title']} {' '.join(item.get('tags') or [])} {item.get('summary', '')}".lower()
                score = 0.0
                if query in haystack:
                    score += 5.0
                for token in tokens:
                    if token in haystack:
                        score += 1.0
                if score > 0:
                    scored.append((score, item))
            scored.sort(key=lambda pair: (-pair[0], CATEGORY_ORDER.get(pair[1]["category"], 9), pair[1]["id"]))
            items = [item for _score, item in scored]
        return {"query": query, "category": category or "all", "total": len(items), "items": items[: max(1, min(limit, 500))]}

    def ask(self, query: str, limit: int = 6) -> dict[str, Any]:
        query = (query or "").strip()
        if not query:
            return {"query": "", "results": [], "tips": "输入自然语言问题，例如：GQA 的 KV Cache 怎么算？"}
        results = self._index.search(query, limit=max(1, min(limit, 20)))
        for result in results:
            item = self.items.get(result["item_id"])
            result["item_url"] = f"/learn?item={result['item_id']}" if item else ""
            result["item_category_label"] = CATEGORY_SHORT.get(result["item_category"], result["item_category"])
        return {
            "query": query,
            "results": results,
            "tips": "本地知识库检索：来自 24 题教学讲义、Hot 100 题解、VLM 面试题与专题讲义；点击结果可跳转原文。",
        }

    def stats(self) -> dict[str, Any]:
        catalog = self.catalog_payload()
        return catalog["totals"]


def _sources_payload() -> list[dict[str, str]]:
    """Read source attribution markdown files if present."""
    sources: list[dict[str, str]] = []
    for key, path in (
        ("hot100", SOURCES_DIR / "hot100" / "SOURCE.md"),
        ("vlm", SOURCES_DIR / "vlm" / "SOURCE.md"),
    ):
        text = _read_text(path)
        if text:
            sources.append({"key": key, "markdown": text, "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/")})
    return sources


# ---------------------------------------------------------------------------
# module-level singleton
# ---------------------------------------------------------------------------
_LIBRARY: LearnLibrary | None = None
_LIBRARY_LOCK = threading.Lock()


def get_library() -> LearnLibrary:
    global _LIBRARY
    with _LIBRARY_LOCK:
        if _LIBRARY is None:
            _LIBRARY = LearnLibrary()
        return _LIBRARY


def reload_library() -> LearnLibrary:
    global _LIBRARY
    with _LIBRARY_LOCK:
        _LIBRARY = LearnLibrary()
        return _LIBRARY
