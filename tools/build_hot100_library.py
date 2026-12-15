#!/usr/bin/env python
"""Generate ``library/leetcode_hot100`` from the Hubert-hwk/hot100-judge data.

The script is deterministic and repeatable:

    python tools/build_hot100_library.py
    python tools/build_hot100_library.py --raw-dir .tmp/repos/Hubert-hwk__hot100-judge

It reads the raw JSON snapshot (``problems.json`` / ``solutions.json`` /
``tests.json``) from the cloned MIT repository, then writes:

* ``library/leetcode_hot100/_raw/``        raw snapshot + upstream LICENSE,
* ``library/leetcode_hot100/<NNN>_<slug>/`` 100 problem directories,
* ``library/leetcode_hot100/README.md``    dataset documentation,
* ``library/sources/hot100/``              SOURCE.md + LICENSE-MIT.txt.

``tests.json`` is preserved verbatim (no expected value is ever edited);
``solution*.py`` / ``solution.cpp`` / ``starter*.py`` preserve the upstream
source text.  ``explanation.md`` is an **initial** structured draft generated
from the upstream ``explain`` field and the reference solution comments; a
rewritten/enriched explanation is preserved on later rebuilds unless
``--force-explanations`` is passed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SOURCE_REPO = "Hubert-hwk/hot100-judge"
SOURCE_URL = "https://github.com/Hubert-hwk/hot100-judge"
SOURCE_COMMIT = "038c0b5dd5c8198017ad2c1f1450f94317542d13"
SOURCE_LICENSE = "MIT"
DEFAULT_RAW_DIR = REPO_ROOT / ".tmp" / "repos" / "Hubert-hwk__hot100-judge"
DEFAULT_LIB_DIR = REPO_ROOT / "library" / "leetcode_hot100"
DEFAULT_SOURCES_DIR = REPO_ROOT / "library" / "sources" / "hot100"
CLONE_HINT = (
    "git clone https://github.com/Hubert-hwk/hot100-judge.git .tmp/repos/Hubert-hwk__hot100-judge\n"
    f"git -C .tmp/repos/Hubert-hwk__hot100-judge checkout {SOURCE_COMMIT}"
)
EXPLANATION_MARKER = "<!-- hot100-etl:initial:v1 -->"

#: 17 learning patterns (docs/LIBRARY_CONTRACT.md §1.4) -> (template text, short hint)
PATTERN_INFO = {
    "哈希": ("哈希表（字典计数 / 前缀和 + 哈希）", "用哈希表把查找从 O(n) 降到 O(1)，注意键的设计与重复元素处理。"),
    "双指针": ("双指针（左右夹逼 / 快慢指针）", "让两个指针按单调性收缩或同速前进，把 O(n²) 枚举降为 O(n)。"),
    "滑动窗口": ("滑动窗口（定长 / 变长）", "维护一个可伸缩的区间，右指针扩张、左指针按条件收缩。"),
    "子串": ("子串与前缀和（前缀和 + 哈希 / 单调队列）", "连续子数组/子串问题优先考虑前缀和、单调队列或动态规划。"),
    "普通数组": ("数组原地操作（排序 / 前后缀 / 原地哈希）", "尽量用下标映射与原地交换，避免额外数组。"),
    "矩阵": ("矩阵遍历与原地变换（转置 / 四边界 / 标记）", "用方向数组或四边界模拟，注意行列为空与越界。"),
    "链表": ("链表（哑结点 / 快慢指针 / 反转归并）", "链表题先想哑结点与指针改写顺序，必要时用快慢指针或栈。"),
    "二叉树": ("二叉树（DFS 递归 / BFS 层序 / 分治）", "先确定遍历顺序（前/中/后/层序），再决定递归返回值或全局状态。"),
    "图论": ("图论（DFS/BFS 遍历 / 拓扑排序 / 字典树）", "把网格或依赖关系建模成图，注意 visited 标记与入度维护。"),
    "回溯": ("回溯（选 / 不选、start 去重、剪枝）", "先画决策树，再确定路径、选择列表、结束条件与去重方式。"),
    "二分查找": ("二分查找（左闭右闭 / 左闭右开 / 旋转数组）", "先明确区间定义与循环不变量，再处理边界收缩与返回位置。"),
    "栈": ("栈与单调栈（括号匹配 / 表达式 / 下一个更大元素）", "后进先出结构适合处理嵌套与「最近未匹配」问题，单调栈可消去无效元素。"),
    "堆": ("堆 / 优先队列（top-k / 双堆 / 数据流）", "需要反复取最值时用堆；第 k 大维护大小为 k 的堆，中位数用双堆。"),
    "贪心": ("贪心（局部最优推全局最优）", "每一步选当前最优并证明不会错过更优解，常见于跳跃、区间与股票问题。"),
    "动态规划": ("动态规划（一维状态 / 背包）", "定义 dp 状态、写出转移方程并确定初始化与遍历顺序。"),
    "多维动态规划": ("多维动态规划（二维网格 / 双序列）", "用二维（或滚动一维）dp 表示前缀/网格状态，注意边界初始化。"),
    "技巧": ("原地技巧（下一个排列 / 快慢指针 / 位运算 / 投票）", "抓住题目特殊性质，用常数空间完成一般需要额外结构的任务。"),
}

#: pattern for every problem number in the bank (17 categories, each problem once)
PATTERN_BY_NUMBER = {
    1: "哈希", 49: "哈希", 128: "哈希",
    11: "双指针", 15: "双指针", 42: "双指针", 75: "双指针", 283: "双指针",
    3: "滑动窗口", 76: "滑动窗口", 239: "滑动窗口", 438: "滑动窗口",
    32: "子串", 560: "子串",
    41: "普通数组", 56: "普通数组", 189: "普通数组", 238: "普通数组",
    48: "矩阵", 54: "矩阵", 73: "矩阵", 240: "矩阵",
    2: "链表", 19: "链表", 21: "链表", 23: "链表", 24: "链表", 25: "链表", 138: "链表",
    141: "链表", 142: "链表", 146: "链表", 148: "链表", 160: "链表", 206: "链表", 234: "链表",
    94: "二叉树", 98: "二叉树", 101: "二叉树", 102: "二叉树", 104: "二叉树", 105: "二叉树",
    108: "二叉树", 114: "二叉树", 124: "二叉树", 199: "二叉树", 226: "二叉树", 230: "二叉树",
    236: "二叉树", 437: "二叉树", 543: "二叉树",
    200: "图论", 207: "图论", 208: "图论", 994: "图论",
    17: "回溯", 22: "回溯", 39: "回溯", 46: "回溯", 51: "回溯", 78: "回溯", 79: "回溯", 131: "回溯",
    4: "二分查找", 33: "二分查找", 34: "二分查找", 35: "二分查找", 74: "二分查找", 153: "二分查找",
    20: "栈", 84: "栈", 155: "栈", 394: "栈", 739: "栈",
    215: "堆", 295: "堆", 347: "堆",
    45: "贪心", 55: "贪心", 121: "贪心", 763: "贪心",
    53: "动态规划", 70: "动态规划", 118: "动态规划", 139: "动态规划", 152: "动态规划",
    198: "动态规划", 279: "动态规划", 300: "动态规划", 322: "动态规划", 416: "动态规划",
    5: "多维动态规划", 62: "多维动态规划", 64: "多维动态规划", 72: "多维动态规划", 1143: "多维动态规划",
    31: "技巧", 136: "技巧", 169: "技巧", 287: "技巧",
}

#: compare mode overrides; everything else is ``exact``.
COMPARE_OVERRIDES = {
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

DIFFICULTY_MAP = {"简单": "Easy", "中等": "Medium", "困难": "Hard"}

PY_ANNOTATION = {
    "int": "int",
    "long": "int",
    "double": "float",
    "bool": "bool",
    "string": "str",
    "char": "str",
    "int[]": "List[int]",
    "long[]": "List[int]",
    "int[][]": "List[List[int]]",
    "string[]": "List[str]",
    "string[][]": "List[List[str]]",
    "grid": "List[List[str]]",
    "list": "ListNode",
    "tree": "TreeNode",
    "randomList": "Node",
    "void": "None",
}

BOILERPLATE_MARKERS = ("由评测环境提供", "请勿重复定义", "TODO")


# ---------------------------------------------------------------------------
# small text helpers
# ---------------------------------------------------------------------------
def ensure_newline(text: str) -> str:
    return text.rstrip("\n") + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ensure_newline(text), encoding="utf-8")


def slug_from_url(url: str) -> str:
    slug = url.rstrip("/").split("/")[-1].strip()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug):
        raise ValueError(f"unexpected LeetCode slug in url: {url!r}")
    return slug


def difficulty_en(raw: str) -> str:
    value = DIFFICULTY_MAP.get(str(raw).strip())
    if value is None:
        raise ValueError(f"unknown difficulty: {raw!r}")
    return value


def topics_from(raw: str) -> list[str]:
    parts = [p.strip() for p in str(raw or "").split("/") if p.strip()]
    return parts or ["综合"]


def problem_id(num: int) -> str:
    return f"LC{int(num):03d}"


def dir_name(num: int, slug: str) -> str:
    return f"{int(num):03d}_{slug}"


def cjk_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def join_cn(items: list[str]) -> str:
    return "；".join(x.rstrip("。；; ") for x in items if x and x.strip())


def human_list(items: list[str]) -> str:
    return "、".join(items)


# ---------------------------------------------------------------------------
# test-case display helpers (mirrors engine.leet_worker for readable docs)
# ---------------------------------------------------------------------------
def safe_json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return repr(value)


def format_arg(raw, declared_type=None) -> str:
    try:
        if isinstance(raw, str):
            if raw.startswith("list:"):
                return safe_json(json.loads(raw[5:]))
            if raw.startswith("cycleList:"):
                arr, pos = json.loads(raw[len("cycleList:"):])
                return f"{safe_json(arr)}（环入口下标 pos={pos}）"
            if raw.startswith("tree:"):
                return safe_json(json.loads(raw[5:]))
            if raw.startswith("randomList:"):
                return safe_json(json.loads(raw[len("randomList:"):]))
            if raw.startswith("intersectList:"):
                la, lb, sa, sb = json.loads(raw[len("intersectList:"):])
                return f"headA={safe_json(la)}, headB={safe_json(lb)}, skipA={sa}, skipB={sb}"
            if raw.startswith("grid:"):
                rows = json.loads(raw[5:])
                return safe_json([list(r) if isinstance(r, str) else r for r in rows])
            if raw.startswith("listArray:"):
                return safe_json(json.loads(raw[len("listArray:"):]))
            return safe_json(raw)
        if isinstance(raw, list) and raw and all(isinstance(x, str) and x.startswith("list:") for x in raw):
            return safe_json([json.loads(x[5:]) for x in raw])
        if declared_type == "grid" and isinstance(raw, list):
            return safe_json([list(r) if isinstance(r, str) else r for r in raw])
        return safe_json(raw)
    except Exception:  # noqa: BLE001
        return safe_json(raw)


def format_input(core: dict, case: dict) -> str:
    if core.get("kind") == "ops":
        return "ops=" + safe_json(case.get("ops")) + ", args=" + safe_json(case.get("args"))
    params = core.get("params") or []
    names = [str(p.get("name", f"arg{i}")) for i, p in enumerate(params)]
    types = [p.get("type") for p in params]
    parts: list[str] = []
    for i, raw in enumerate(case.get("args") or []):
        if isinstance(raw, str) and raw.startswith("intersectB:"):
            continue
        if isinstance(raw, str) and raw.startswith("intersectList:"):
            parts.append(format_arg(raw, None))
            continue
        name = names[i] if i < len(names) else f"arg{i}"
        decl = types[i] if i < len(types) else None
        parts.append(f"{name}={format_arg(raw, decl)}")
    return ", ".join(parts)


def canon_expected(raw):
    if isinstance(raw, str):
        if raw.startswith("list:"):
            return json.loads(raw[5:])
        if raw.startswith("cycleList:"):
            return json.loads(raw[len("cycleList:"):])[0]
        if raw.startswith("randomList:"):
            return json.loads(raw[len("randomList:"):])
        if raw.startswith("tree:"):
            arr = json.loads(raw[5:])
            while arr and arr[-1] is None:
                arr.pop()
            return arr
        if raw.startswith("grid:"):
            rows = json.loads(raw[5:])
            return [list(r) if isinstance(r, str) else r for r in rows]
        if raw.startswith("listArray:"):
            return json.loads(raw[len("listArray:"):])
        if raw.startswith("intersectB:"):
            return None
        if raw.startswith("intersectList:"):
            return json.loads(raw[len("intersectList:"):])[0]
        return raw
    if isinstance(raw, list):
        return [canon_expected(x) for x in raw]
    return raw


def display_expected(case: dict) -> str:
    try:
        return safe_json(canon_expected(case.get("expected")))
    except Exception:  # noqa: BLE001
        return safe_json(case.get("expected"))


# ---------------------------------------------------------------------------
# comment / explanation extraction
# ---------------------------------------------------------------------------
def extract_comments(code: str) -> list[str]:
    """All full-line ``#`` comments, in order, with boilerplate removed."""
    out: list[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        text = stripped.lstrip("#").strip()
        if not text:
            continue
        if any(marker in text for marker in BOILERPLATE_MARKERS):
            continue
        if text not in out:
            out.append(text)
    return out


def _is_complexity(text: str) -> bool:
    return ("复杂度" in text) or bool(re.search(r"(?:时间|空间)[^。；;]{0,6}O\(", text))


def _is_pitfall(text: str) -> bool:
    return text.startswith(("易错", "注意", "陷阱")) or "易错点" in text


def _is_key(text: str) -> bool:
    return ("关键" in text) or ("步骤" in text)


def _is_idea(text: str) -> bool:
    return any(k in text for k in ("思路", "核心思想", "算法核心"))


def split_sentences(line: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?])", line)
    return [p.strip() for p in parts if p.strip()]


def parse_explain(explain: str) -> dict:
    """Split the source ``explain`` into idea / pitfall / complexity sentences."""
    idea: list[str] = []
    pitfalls: list[str] = []
    complexity: list[str] = []
    for raw_line in str(explain or "").splitlines():
        for sentence in split_sentences(raw_line.strip()):
            if _is_complexity(sentence):
                complexity.append(sentence)
            elif _is_pitfall(sentence):
                pitfalls.append(sentence)
            else:
                idea.append(sentence)
    return {"idea": idea, "pitfalls": pitfalls, "complexity": complexity}


def classify_comments(comments: list[str]) -> dict:
    idea: list[str] = []
    key: list[str] = []
    pitfalls: list[str] = []
    complexity: list[str] = []
    other: list[str] = []
    for text in comments:
        if _is_complexity(text):
            complexity.append(text)
            continue
        if _is_pitfall(text):
            pitfalls.append(text)
        if _is_key(text):
            key.append(text)
        if _is_idea(text):
            idea.append(text)
        if not (_is_pitfall(text) or _is_key(text) or _is_idea(text)):
            other.append(text)
    return {
        "idea": idea,
        "key": key,
        "pitfalls": pitfalls,
        "complexity": complexity,
        "other": other,
    }


def _extract_time(text: str) -> str | None:
    for match in re.finditer(r"时间(?:复杂度)?\s*[:：]?\s*", text):
        segment = text[match.end():]
        segment = re.split(r"[；;。\n]", segment, 1)[0]
        segment = re.split(r"[，,]\s*空间", segment, 1)[0].strip(" ，,")
        if "O(" in segment:
            return segment
    if any(token in text for token in ("均摊", "操作", "addNum", "findMedian")):
        segment = re.split(r"[；;。\n]", text, 1)[0]
        segment = re.split(r"[，,]\s*空间", segment, 1)[0].strip(" ，,")
        segment = re.sub(r"^.*?复杂度\s*[:：]\s*", "", segment).strip(" ，,")
        if "O(" in segment:
            return segment
    return None


def _extract_space(text: str) -> str | None:
    match = re.search(r"空间(?:复杂度)?\s*[:：]?\s*(O\([^\n。；;]*)", text)
    if match:
        segment = match.group(1).strip(" ，,").split("。")[0].strip(" ，,")
        if segment:
            return segment
    match = re.search(r"空间(?:复杂度)?\s*[:：]?\s*([^\n。；;]+)", text)
    if match and "O(" in match.group(1):
        return match.group(1).strip(" ，,。")
    return None


def parse_complexity(complexity_lines: list[str], explain_complexity: list[str]) -> tuple[str, str]:
    pool = list(complexity_lines) + list(explain_complexity)
    time_text = None
    space_text = None
    for line in pool:
        if time_text is None:
            time_text = _extract_time(line)
        if space_text is None:
            space_text = _extract_space(line)
    # prefer the same source when both components exist in one line? components above
    # are already taken from the first line that yields each piece.
    if time_text is None:
        time_text = "以源题解说明为准"
    if space_text is None:
        space_text = "以源题解说明为准"
    return time_text, space_text


def short_complexity(text: str) -> str:
    match = re.search(r"O\([^)]*\)(?:[^，,；;。]{0,18})?", text)
    if match:
        return match.group(0).strip()
    return text.split("，")[0].strip()


def clean_idea_sentence(text: str) -> str:
    text = re.sub(r"^(?:核心|算法|解题)?思路\s*[:：]\s*", "", text.strip())
    text = text.strip()
    if not text:
        return ""
    if not text.endswith(("。", "！", "？", ".", "!", "?")):
        text += "。"
    return text


def first_sentence(text: str) -> str:
    sentences = split_sentences(text)
    return sentences[0] if sentences else text.strip()


# ---------------------------------------------------------------------------
# statement.md
# ---------------------------------------------------------------------------
def _signature(core: dict) -> str:
    if core.get("kind") == "ops":
        cls = core.get("className", "Solution")
        ctor = (core.get("ops") or {}).get("constructor") or []
        ctor_sig = ", ".join(f"{p.get('name', 'arg')}: {PY_ANNOTATION.get(p.get('type'), 'Any')}" for p in ctor)
        lines = [f"class {cls}:", f"    def __init__({ctor_sig}): ..."]
        for method in (core.get("ops") or {}).get("methods") or []:
            args = ", ".join(
                f"arg{i}: {PY_ANNOTATION.get(t, 'Any')}" for i, t in enumerate(method.get("args") or [])
            )
            sig = f"self, {args}" if args else "self"
            ret = PY_ANNOTATION.get(method.get("ret"), "Any")
            lines.append(f"    def {method.get('name')}({sig}) -> {ret}: ...")
        return "\n".join(lines)
    method = core.get("method", "solve")
    params = core.get("params") or []
    args = ", ".join(
        f"{p.get('name', f'arg{i}')}: {PY_ANNOTATION.get(p.get('type'), 'Any')}" for i, p in enumerate(params)
    )
    returns = core.get("returns")
    ret_ann = PY_ANNOTATION.get(returns, "Any")
    return f"def {method}({args}) -> {ret_ann}"


def _type_label(param_type: str | None, number: int) -> str:
    if number == 23 and param_type == "string[]":
        return "string[]（元素为链表；评测时构造为 ListNode）"
    return str(param_type)


def extract_constraints(desc: str, acm_input: str) -> list[str]:
    found: list[str] = []
    constraint_pat = re.compile(r"(?:≤|<=|≥|>=|10\^|10\^|×10\^|在\s*\[[^\]]+\]\s*内|范围)")
    for sentence in re.split(r"(?<=[。；;])", str(desc or "")):
        sentence = sentence.strip().rstrip("。；; ")
        if sentence and constraint_pat.search(sentence) and "复杂度" not in sentence and sentence not in found:
            found.append(sentence)
    for line in str(acm_input or "").splitlines():
        line = line.strip()
        if not line or not constraint_pat.search(line):
            continue
        inner = re.search(r"（([^（）]*?)）", line)
        candidate = inner.group(1).strip() if inner else line.rstrip("。")
        candidate = candidate.lstrip("，, ")
        if candidate and "复杂度" not in candidate and candidate not in found:
            found.append(candidate)
    return found


def build_statement(problem: dict, meta: dict, tests: dict) -> str:
    number = int(problem["id"])
    title = problem["title"]
    core = problem["core"]
    acm = problem["acm"]
    lines: list[str] = []
    lines.append(f"# {number}. {title}")
    lines.append("")
    freq = meta.get("freq") or {}
    lines.append(
        f"> 难度：{meta['difficulty']} · 专题：{meta['pattern']} · "
        f"Hot 100 出现频率：#{freq.get('rank')} · [LeetCode 原题]({problem['url']})"
    )
    lines.append("")
    lines.append("## 题目描述")
    lines.append("")
    lines.append(str(problem["desc"]).strip())
    if number == 141:
        lines.append("")
        lines.append(
            "> 本地题库说明：输入通过 `cycleList:[[节点值...], pos]` 构造，`pos` 为环入口下标（`-1` 表示无环）；"
            "参考实现与模板中的 `head` 是 `ListNode`。"
        )
    if number == 142:
        lines.append("")
        lines.append(
            "> 本地题库说明：输入通过 `cycleList:[[节点值...], pos]` 构造；本题评测返回**环入口节点的值**"
            "（无环时返回 `-1`），而不是返回节点对象。"
        )
    if number == 160:
        lines.append("")
        lines.append(
            "> 本地题库说明：输入通过 `intersectList:[[listA], [listB], skipA, skipB]` 构造，"
            "两条链表在指定下标起共享同一段节点；返回相交起始节点（`ListNode`），评测按该节点起的值序列比较。"
        )
    if number == 236:
        lines.append("")
        lines.append("> 本地题库说明：`p`、`q` 以节点值（`int`）传入，返回最近公共祖先的节点值。")
    if number == 114:
        lines.append("")
        lines.append("> 本地题库说明：要求原地修改；函数返回 `None`，评测比较修改后的 `root` 按层序展开的列表。")
    if number == 138:
        lines.append("")
        lines.append(
            "> 本地题库说明：输入通过 `randomList:[[val, random_idx], ...]` 构造；评测除比较值序列外，"
            "还会检查返回节点是否与输入节点共享对象引用（必须真正深拷贝）。"
        )
    if number == 23:
        lines.append("")
        lines.append(
            "> 本地题库说明：`lists` 在评测时会被构造为 `List[ListNode]`（源数据以 `\"list:[...]\"` 字符串记录，"
            "参考实现同时兼容链表节点与字符串两种形式）。"
        )
    lines.append("")
    lines.append("## 示例")
    lines.append("")
    core_tests = tests.get("core") or []
    max_examples = 2 if core.get("kind") == "ops" else 3
    for idx, case in enumerate(core_tests[:max_examples], start=1):
        lines.append(f"### 示例 {idx}")
        lines.append("")
        lines.append("```text")
        if core.get("kind") == "ops":
            lines.append("输入：")
            lines.append(safe_json(case.get("ops")))
            lines.append(safe_json(case.get("args")))
            lines.append("输出：")
            lines.append(display_expected(case))
        else:
            lines.append(f"输入：{format_input(core, case)}")
            lines.append(f"输出：{display_expected(case)}")
        lines.append("```")
        lines.append("")

    lines.append("## 输入输出契约")
    lines.append("")
    if core.get("kind") == "ops":
        lines.append(f"- 核心代码模式：实现设计类 `{core.get('className')}`（ops 题型，按操作序列驱动）。")
        lines.append("- 参数与返回：")
        lines.append("")
        lines.append("  | 操作 | 参数 | 返回值 |")
        lines.append("  |---|---|---|")
        ctor = (core.get("ops") or {}).get("constructor") or []
        ctor_args = "、".join(f"`{p.get('name')}`（{_type_label(p.get('type'), number)}）" for p in ctor) or "无"
        lines.append(f"  | `{core.get('className')}(...)`（构造） | {ctor_args} | `null`（构造记为空） |")
        for method in (core.get("ops") or {}).get("methods") or []:
            m_args = "、".join(
                f"`arg{i}`（{_type_label(t, number)}）" for i, t in enumerate(method.get("args") or [])
            ) or "无"
            lines.append(f"  | `{method.get('name')}(...)` | {m_args} | `{method.get('ret')}` |")
        lines.append("")
        lines.append("- 返回值/驱动方式：每个用例依次执行构造与各方法调用，`void` 方法在结果数组中记为 `null`；浮点返回值按 `1e-5` 相对容差比较。")
    else:
        params = core.get("params") or []
        lines.append(f"- 核心代码模式：`{_signature(core)}`")
        lines.append("")
        lines.append("- 参数含义：")
        lines.append("")
        lines.append("  | 参数 | 类型 | 说明 |")
        lines.append("  |---|---|---|")
        for param in params:
            name = param.get("name", "")
            ptype = _type_label(param.get("type"), number)
            pdesc = str(param.get("desc", "")).replace("|", "\\|").strip() or "—"
            lines.append(f"  | `{name}` | `{ptype}` | {pdesc} |")
        lines.append("")
        mutates = int(core.get("mutates", -1))
        returns = core.get("returns")
        returns_desc = str(core.get("returnsDesc") or "").strip()
        if mutates >= 0:
            mut_param = params[mutates] if mutates < len(params) else {"name": f"arg{mutates}", "type": "?"}
            ret_text = (
                f"- 返回值/原地修改：无返回值（`void`）；原地修改第 {mutates + 1} 个参数 "
                f"`{mut_param.get('name')}`（`{_type_label(mut_param.get('type'), number)}`），"
                f"评测比较修改后的 `{mut_param.get('name')}`。"
            )
        else:
            ret_text = f"- 返回值/原地修改：返回 `{_type_label(returns, number)}`"
            ret_text += f"：{returns_desc}" if returns_desc else "。"
            if returns_desc and not ret_text.endswith("。"):
                ret_text += "。"
        lines.append(ret_text)
        if number == 23:
            lines.append(
                "- 评测输入：`lists` 中每个元素是一个 `ListNode` 链表（由 `list:[...]` 描述构造）；"
                "`starter.py` 的注释同时提示了字符串形式，参考实现二者都兼容。"
            )
        if number in (141, 142):
            lines.append("- 评测输入：`head` 由 `cycleList:[[...], pos]` 构造，允许带环；`pos = -1` 表示无环。")
        if number == 160:
            lines.append("- 评测输入：`headA` 由 `intersectList` 构造，`headB` 取共享尾部对应的 B 链头（`intersectB:`）。")
        if number == 138:
            lines.append("- 评测输入/输出：`head` 与返回值都用 `randomList:[[val, random_idx], ...]` 表示，`-1` 表示 `random=None`。")
        if number == 236:
            lines.append("- 评测输入：`p`、`q` 为节点值（`int`），不是节点对象。")
    lines.append("")
    lines.append("### ACM 模式")
    lines.append("")
    lines.append("```text")
    lines.append("输入：")
    lines.append(str(acm.get("input", "")).strip())
    lines.append("输出：")
    lines.append(str(acm.get("output", "")).strip())
    lines.append("```")
    lines.append("")
    lines.append("- 对应文件：`solution_acm.py`（参考实现）、`starter_acm.py`（空白模板）；ACM 用例见 `tests.json` 的 `acm` 字段。")
    lines.append("")
    lines.append("## 数据范围")
    lines.append("")
    constraints = extract_constraints(problem.get("desc", ""), acm.get("input", ""))
    if constraints:
        for item in constraints:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("> 以上约束摘自源题目的 `desc` / ACM 输入说明；未列出的维度以 LeetCode 原题为准。")
    else:
        lines.append("- 以原题为准（源数据未给出具体数据范围，不在此编造上界）。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# explanation.md (initial structured draft)
# ---------------------------------------------------------------------------
def _code_guards(code: str) -> list[str]:
    """Extract short early-return guard statements from the reference code."""
    guards: list[str] = []
    lines = code.splitlines()
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        if not re.match(r"if\s+", stripped):
            continue
        if not re.search(r"\bnot\s+\w+|==\s*0\b|is None\b|<=?\s*0\b|len\([^)]*\)\s*==\s*0", stripped):
            continue
        if stripped.startswith("if not") and len(stripped) > 60:
            continue
        next_line = ""
        if i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if nxt.startswith("return"):
                next_line = " " + nxt
        snippet = stripped.rstrip(":") + ("" if next_line else "")
        combined = (stripped + next_line).strip()
        if len(combined) > 90:
            combined = stripped
        if combined not in guards:
            guards.append(combined)
        if len(guards) >= 2:
            break
    return guards


def _empty_edge(tests: list[dict], core: dict) -> str | None:
    """Find one empty/edge test input to cite as covered boundary."""
    params = core.get("params") or []
    for case in tests:
        args = case.get("args") or []
        if core.get("kind") == "ops":
            continue
        for i, raw in enumerate(args):
            name = params[i].get("name", f"arg{i}") if i < len(params) else f"arg{i}"
            decl = params[i].get("type") if i < len(params) else None
            if raw == [] or raw == "":
                return f"{name} = {safe_json(raw)}"
            if isinstance(raw, str) and raw in ("list:[]", "tree:[]", "randomList:[]", "cycleList:[[],-1]"):
                return f"{name} = {format_arg(raw, decl)}"
            if isinstance(raw, list) and raw and all(x == [] for x in raw):
                return f"{name} = {safe_json(raw)}"
    return None


def _compare_note(compare: str) -> str | None:
    if compare == "unordered":
        return (
            "本题输出顺序不唯一，本地评测使用 `unordered`：外层列表按无序多重集比较，"
            "内层元素顺序必须与期望一致。"
        )
    if compare == "unordered_deep":
        return (
            "本题输出顺序不唯一，本地评测使用 `unordered_deep`：每一层列表都按无序多重集比较，"
            "因此不同分组顺序 / 三元组顺序均视为正确。"
        )
    if compare == "topo_order":
        return (
            "本题输出顺序不唯一，本地评测使用 `topo_order`：校验输出是 `0..n-1` 的排列且满足全部先修约束，"
            "任何合法拓扑序均通过。"
        )
    return None


def _special_pitfalls(number: int, meta: dict, core: dict) -> list[str]:
    pits: list[str] = []
    mutates = int(core.get("mutates", -1))
    compare = meta.get("compare", "exact")
    if mutates >= 0:
        params = core.get("params") or []
        name = params[mutates].get("name", f"arg{mutates}") if mutates < len(params) else f"arg{mutates}"
        pits.append(
            f"本题是原地修改题：函数返回 `None`，评测时比较参数 `{name}` 被修改后的内容，"
            "不要另建新数组返回而忘记写回原参数。"
        )
    note = _compare_note(compare)
    if note:
        pits.append(note)
    if core.get("kind") == "ops":
        pits.append(
            "本题为设计类（ops）题型：每个用例都会新建一个对象并依次执行构造与方法调用，"
            "`void` 方法在结果数组中记为 `null`。"
        )
    if number == 138:
        pits.append(
            "评测额外检查深拷贝：返回的节点不得与输入节点共享同一对象引用（直接返回原链表会被判错），"
            "同时 `random` 指针必须指向复制链表中的节点。"
        )
    if number == 23:
        pits.append(
            "`lists` 的元素在评测时会被构造成 `ListNode`（源数据以 `\"list:[...]\"` 字符串记录，"
            "参考实现同时兼容节点与字符串两种形式）。"
        )
    if number in (141, 142):
        pits.append("输入通过 `cycleList:[[...], pos]` 构造，`pos = -1` 表示无环；遍历时不能假设链表有终点。")
    if number == 142:
        pits.append("本题返回环入口节点的值（int），无环返回 `-1`；不要返回节点对象。")
    if number == 160:
        pits.append("两条链表真正共享尾部节点；返回相交起始节点，评测按该节点起的值序列比较，不要复制节点值。")
    if number == 236:
        pits.append("`p`、`q` 以节点值传入，返回最近公共祖先的节点值；注意 `p` 或 `q` 本身可能是另一个的祖先。")
    if number == 5:
        pits.append(
            "题目允许多个等长的最长回文子串（如 `\"babad\"` 的 `\"bab\"` 与 `\"aba\"`），"
            "源 `expected` 只取了其中一种；本地 `compare=exact` 按源 expected 严格比较。"
        )
    if number == 108:
        pits.append(
            "平衡二叉搜索树不唯一；源 `expected` 采用每次取 `mid = (l + r) // 2` 的建树结果，"
            "本地 `compare=exact` 按该结构比较。"
        )
    if number == 51:
        pits.append("N 皇后各方案之间的顺序不唯一，本地评测按 `unordered` 比较外层方案列表，棋盘的每一行顺序必须一致。")
    if number == 21:
        pits.append("合并时较小值相等可取任意一侧；源 expected 只关心合并后的值序列。")
    return pits


def build_explanation(problem: dict, meta: dict, code: str, tests: dict, related: list[str] | None = None) -> str:
    number = int(problem["id"])
    core = problem["core"]
    title = problem["title"]
    comments = extract_comments(code)
    cls = classify_comments(comments)
    ex = parse_explain(problem.get("explain", ""))
    time_text, space_text = parse_complexity(cls["complexity"], ex["complexity"])

    idea_comments = [clean_idea_sentence(x) for x in cls["idea"]]
    idea_sentences = [clean_idea_sentence(x) for x in ex["idea"]]
    # 一句话思路: prefer the upstream explain sentence (authoritative), fallback to comment.
    one_liner = idea_sentences[0] if idea_sentences else (idea_comments[0] if idea_comments else "")
    if not one_liner:
        one_liner = f"按题意实现 `{core.get('method') or core.get('className')}`，参考实现见 `solution.py`。"

    # ---- 从暴力到最优 ------------------------------------------------------
    challenge_lines: list[str] = []
    challenge_lines.append(
        "直接按定义实现往往需要额外的中间结构或重复遍历，数据规模变大后容易超时或占用过多空间。"
        "参考实现把问题收敛到下面的状态/策略上："
    )
    challenge_lines.append("")
    full_idea = "".join(idea_sentences).strip()
    if full_idea:
        challenge_lines.append(f"> 源题解思路：{full_idea}")
        challenge_lines.append("")
    approach_text = " ".join(idea_comments).strip() if idea_comments else ""
    if approach_text:
        challenge_lines.append(f"参考实现（`solution.py`）的核心做法：{approach_text}")
        challenge_lines.append("")
    extra_comments = [x for x in cls["other"] if x not in cls["idea"] and x not in cls["pitfalls"]]
    if extra_comments:
        challenge_lines.append("源注释补充的关键观察：" + join_cn(extra_comments) + "。")
        challenge_lines.append("")

    # ---- 关键步骤 ----------------------------------------------------------
    steps: list[str] = []
    for line in cls["idea"]:
        steps.append(clean_idea_sentence(line))
    for line in cls["key"]:
        if line not in cls["idea"]:
            steps.append(line.rstrip("。") + "。")
    for line in cls["other"]:
        if line not in cls["idea"] and line not in cls["key"]:
            steps.append(line.rstrip("。") + "。")
    if not steps:
        steps.append(f"在 `{core.get('method') or core.get('className')}` 中按源题解思路实现核心循环/递归。")
    steps = [s for s in steps if s]
    # add a concrete code-facing step
    entry = core.get("method") if core.get("kind") != "ops" else core.get("className")
    steps.append(f"对照 `solution.py`：入口为 `{entry}`，实现时保持与参考解相同的状态更新顺序与返回时机。")

    # ---- 边界与易错点 ------------------------------------------------------
    pitfalls: list[str] = []
    pitfalls.extend(x.rstrip("。") + "。" for x in cls["pitfalls"])
    pitfalls.extend(x.rstrip("。") + "。" for x in ex["pitfalls"])
    for guard in _code_guards(code):
        pitfalls.append(f"参考实现对边界做了显式判断：`{guard}`。")
    edge = _empty_edge(tests.get("core") or [], core)
    if edge:
        pitfalls.append(f"本地用例覆盖了空输入边界（如 `{edge}`），实现需要与参考解一样优雅处理。")
    pitfalls.extend(_special_pitfalls(number, meta, core))
    pitfalls = [p for p in pitfalls if p and p.strip()]
    # dedupe while keeping order
    seen: set[str] = set()
    uniq_pitfalls: list[str] = []
    for p in pitfalls:
        key = re.sub(r"\s+", "", p)
        if key not in seen:
            seen.add(key)
            uniq_pitfalls.append(p)
    pitfalls = uniq_pitfalls
    if len(pitfalls) < 2:
        pitfalls.append("注意题干中的空输入、单元素等边界约定，并在提交前用本地运行器验证。")
    if len(pitfalls) < 2:
        pitfalls.append("实现前先对照参考代码确认返回值形态（列表 / 链表 / 树 / 原地修改）与评测约定一致。")

    # ---- 面试追问 ----------------------------------------------------------
    faqs: list[tuple[str, str]] = []
    faq1_q = "这道题的核心思路是什么？它为什么比直接按定义实现更优？"
    faq1_a = (one_liner or "") + (approach_text if approach_text else "")
    faq1_a += f"源题解给出的复杂度为时间 {time_text}、空间 {space_text}。"
    faqs.append((faq1_q, faq1_a.strip()))
    pit_answer = join_cn(pitfalls[:3]) + "。" if pitfalls else "注意边界与返回值形态。"
    faqs.append(("实现时最容易出错的边界或细节有哪些？", pit_answer))
    if len(pitfalls) > 3:
        faqs.append(("还有哪些需要留意的评测约定？", join_cn(pitfalls[3:6]) + "。"))
    faq_complexity_q = "参考实现的时间复杂度和空间复杂度分别是多少？主要开销来自哪里？"
    faq_complexity_a = (
        f"时间 {time_text}，空间 {space_text}。"
        "上述复杂度与 `solution.py` 的实现一致，开销主要来自参考解中状态/结构的遍历与存储。"
    )
    faqs.append((faq_complexity_q, faq_complexity_a))
    extra_faq_material = [s for s in ex["idea"] if any(k in s for k in ("也可", "等价", "Python 可用", "要求"))]
    if extra_faq_material and len(faqs) < 5:
        faqs.append(
            (
                "源题解还提到了哪些可替代的做法或等价转换？",
                join_cn(extra_faq_material) + "。",
            )
        )

    # ---- 关联题目与模板 ----------------------------------------------------
    pattern = meta.get("pattern", "")
    template_text, hint_text = PATTERN_INFO.get(pattern, ("", ""))
    related = list(related or [])

    # ---- assemble ----------------------------------------------------------
    lines: list[str] = []
    lines.append(f"# {title} · 题解精讲")
    lines.append("")
    lines.append(EXPLANATION_MARKER)
    lines.append("")
    lines.append(
        f"> 初版说明：本文件由 `tools/build_hot100_library.py` 基于上游 `explain` 与 `solution.py` 注释自动整理，"
        "结构已按契约 §1.3 对齐，供学习中心展示与后续精讲 enrichment 重写。"
    )
    lines.append("")
    lines.append("## 一句话思路")
    lines.append("")
    lines.append(one_liner)
    lines.append("")
    lines.append("## 从暴力到最优")
    lines.append("")
    lines.extend(challenge_lines)
    if not challenge_lines[-1].strip():
        lines.pop()
    if not idea_comments and not full_idea:
        lines.append("参考实现见 `solution.py`。")
    lines.append("")
    lines.append("## 关键步骤（对照参考代码）")
    lines.append("")
    for i, step in enumerate(steps, start=1):
        lines.append(f"{i}. {step}")
    lines.append("")
    lines.append("## 边界与易错点")
    lines.append("")
    for p in pitfalls:
        lines.append(f"- {p}")
    lines.append("")
    lines.append("## 复杂度分析")
    lines.append("")
    lines.append(
        f"- 时间：{time_text}。理由：参考实现 `solution.py` 采用上述策略，源题解与代码注释标注为「{time_text}」。"
    )
    lines.append(
        f"- 空间：{space_text}。理由：参考实现 `solution.py` 的额外空间开销，源题解与代码注释标注为「{space_text}」。"
    )
    lines.append("")
    lines.append("## 面试追问")
    lines.append("")
    for question, answer in faqs[:4]:
        lines.append(f"- **问**：{question}")
        lines.append(f"  **答**：{answer}")
    lines.append("")
    lines.append("## 关联题目与模板")
    lines.append("")
    if related:
        lines.append("- 关联题目：" + human_list(related))
    else:
        lines.append("- 关联题目：暂无同专题关联题")
    if template_text:
        lines.append(f"- 模板：{template_text}。{hint_text}")
    lines.append(f"- 本地自测：补全 `starter.py` 后可用 `engine.leet_runner.run_hot100(\"{meta.get('id')}\", code=..., mode=\"candidate\")` 提交；"
                 f"参考实现 `solution.py` 已通过本目录 `tests.json` 中的 {len(tests.get('core') or [])} 组核心用例。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# meta.yaml
# ---------------------------------------------------------------------------
def build_core_meta(core: dict) -> dict:
    if core.get("kind") == "ops":
        ops = core.get("ops") or {}
        return {
            "kind": "ops",
            "className": core.get("className"),
            "ops": {
                "constructor": [
                    {"name": p.get("name"), "type": p.get("type")} for p in (ops.get("constructor") or [])
                ],
                "methods": [
                    {"name": m.get("name"), "args": list(m.get("args") or []), "ret": m.get("ret")}
                    for m in (ops.get("methods") or [])
                ],
            },
        }
    return {
        "kind": "function",
        "className": core.get("className") or "Solution",
        "method": core.get("method"),
        "params": [{"name": p.get("name"), "type": p.get("type")} for p in (core.get("params") or [])],
        "returns": core.get("returns"),
        "mutates": int(core.get("mutates", -1)),
    }


def make_meta(problem: dict, commit: str) -> dict:
    number = int(problem["id"])
    core = problem["core"]
    slug = slug_from_url(problem["url"])
    freq = problem.get("freq") or {}
    companies = []
    for item in freq.get("companies") or []:
        if isinstance(item, dict) and item.get("name"):
            companies.append(str(item["name"]))
        elif isinstance(item, str):
            companies.append(item)
    meta = {
        "id": problem_id(number),
        "number": number,
        "slug": slug,
        "title": problem["title"],
        "difficulty": difficulty_en(problem["difficulty"]),
        "topics": topics_from(problem.get("topic", "")),
        "pattern": PATTERN_BY_NUMBER[number],
        "source": {
            "repo": SOURCE_REPO,
            "url": problem["url"],
            "license": SOURCE_LICENSE,
            "commit": commit,
            "data_path": f"public/data/problems.json#{number}",
        },
        "freq": {
            "rank": freq.get("rank"),
            "value": freq.get("value"),
            "companies": companies[:8],
        },
        "core": build_core_meta(core),
        "compare": COMPARE_OVERRIDES.get(number, "exact"),
        "summary": "",
    }
    return meta


# ---------------------------------------------------------------------------
# README / SOURCE.md
# ---------------------------------------------------------------------------
README_TEMPLATE = r"""# LeetCode Hot 100 学习题库

由 `tools/build_hot100_library.py` 从开源仓库 **[Hubert-hwk/hot100-judge](https://github.com/Hubert-hwk/hot100-judge)**
（MIT，commit `{commit}`）转换生成，共 **100 题**。原始 JSON 快照保存在 `_raw/` 中以便复现。

> 许可证与归属：数据、题解、测试用例均来自上述 MIT 仓库，版权归原作者所有；详见
> [`../sources/hot100/SOURCE.md`](../sources/hot100/SOURCE.md) 与 [`../sources/hot100/LICENSE-MIT.txt`](../sources/hot100/LICENSE-MIT.txt)。
> 本目录仅做格式转换与本地学习用途，不声称内容为原创。

## 目录结构

```text
leetcode_hot100/
├── README.md                     # 本文件
├── _raw/                         # 上游原始 JSON 快照 + LICENSE（用于复现 / 校验）
│   ├── problems.json
│   ├── solutions.json
│   ├── tests.json
│   └── LICENSE
└── <NNN>_<slug>/                 # 100 个题目目录，如 001_two-sum/
    ├── meta.yaml                 # 元数据（id/number/slug/title/difficulty/topics/pattern/source/freq/core/compare/summary）
    ├── statement.md              # 题面（描述、示例、输入输出契约、ACM 规格、数据范围）
    ├── explanation.md            # 题解精讲（初版自动生成；enrichment 可重写）
    ├── solution.py               # Python 参考实现（核心代码模式，逐字保留上游（仅规范末尾换行））
    ├── solution_acm.py           # Python 参考实现（ACM 输入输出模式）
    ├── solution.cpp              # C++ 参考实现（核心代码模式，可选展示）
    ├── starter.py                # Python 空白模板（核心代码模式，含 TODO）
    ├── starter_acm.py            # Python 空白模板（ACM 模式）
    └── tests.json                # {{ "core": [...], "acm": [...] }}（内容与上游完全一致）
```

## 题目 id 与目录名

- item id：`LC` + LeetCode 题号 3 位补零（`LC001` … `LC1143`）。
- 目录名：`<NNN>_<slug>`，`NNN` 为题号 3 位补零，`slug` 取源 `url` 最后一段。
- 专题 `pattern`：17 类（`哈希 / 双指针 / 滑动窗口 / 子串 / 普通数组 / 矩阵 / 链表 / 二叉树 / 图论 / 回溯 / 二分查找 / 栈 / 堆 / 贪心 / 动态规划 / 多维动态规划 / 技巧`），用于学习中心筛选。
- 难度：`简单 → Easy`、`中等 → Medium`、`困难 → Hard`。
- `freq`：源数据的 Hot 100 出现频率（`rank` / `value`）与前 8 家公司。

## 核心代码模式契约

参考实现均为顶层函数（146/155/208/295 为设计类），评测环境在候选代码之前注入：

- `ListNode` / `TreeNode` / `Node`（`Node` 用于 138 随机链表）与常用 `stdlib` / `typing` 导入；
- 参数解码：`list:`（链表）、`cycleList:[[...], pos]`（带环链表）、`tree:[...]`（层序二叉树）、
  `randomList:[[val, random_idx], ...]`、`intersectList:[[...], [...], skipA, skipB]` + 第二参数 `intersectB:`、
  `grid:["11110", ...]`（也兼容二维数组）；其余 JSON 直接使用；
- 返回值序列化：`list` → 数组；`tree` → 层序数组（去尾 `null`）；`randomList` → `[[val, idx], ...]`；
  `void` + `mutates>=0` 取被修改参数序列化结果；`ops` 题按 `{{ops, args, expected}}` 驱动类实例；
- 浮点比较：任一值为 float 时使用相对容差 `1e-5`；整数严格相等；`bool` 与 `int` 不混用。
- 138 额外检查：返回节点不得复用输入节点（深拷贝检查）。
- `topo_order`：校验输出是 `0..n-1` 的排列且满足先修约束（本批 100 题中暂无题目使用；210 未收录在源数据中）。

`tests.json` 中的 `core` 用例为 `{{args, expected}}`（ops 题为 `{{ops, args, expected}}`），
`acm` 用例为 `{{input, output}}`。**`expected` 逐字保留上游数据，未做任何修改**；若候选实现与 `expected`
不一致但题意允许多解，由 `meta.yaml` 的 `compare` 处理。

## compare 模式

| compare | 语义 | 题目 |
|---|---|---|
| `exact`（默认） | 深度严格相等（浮点按容差） | 其余 90 题 |
| `unordered` | 外层列表无序、内层有序 | LC017, LC022, LC039, LC046, LC051, LC078, LC131, LC347 |
| `unordered_deep` | 所有层级列表均无序 | LC015, LC049 |
| `topo_order` | 校验任意合法拓扑序 | 本批无（210 不在源数据中） |

## 本地运行器

```python
from engine.leet_runner import hot100_ids, load_hot100_meta, run_hot100

ids = hot100_ids()                      # ["LC001", ..., "LC1143"]
meta = load_hot100_meta("LC001")        # meta.yaml 的 dict
result = run_hot100("LC001", mode="reference")          # 参考实现，期望 PASSED
result = run_hot100("LC001", code=my_code, mode="candidate")  # 候选代码
```

- 参考实现与候选代码都在一次性子进程 `python -m engine.leet_worker <payload.json>` 中执行；
  父进程不 import 用户代码，硬超时 `timeout_sec + 10s`，默认 `timeout_sec=10.0`。
- 临时文件位于 `.tmp/leet/<uuid>/`，运行结束即清理；调试时可传 `keep=True` 或设置环境变量 `HOT100_KEEP_TMP=1`。
- 返回结构见 `docs/LIBRARY_CONTRACT.md` §2.1：`problem_id / mode / verdict / passed / total / passed_count /
  elapsed_ms / error_summary / cases`；`verdict ∈ {{PASSED, WRONG_ANSWER, RUNTIME_ERROR, TIMEOUT, NOT_FOUND, ASSET_ERROR}}`。
- 候选代码的 stdout/stderr 被捕获，不会污染结果。

## 生成与校验

```powershell
# 从默认 clone 重新生成（.tmp/repos/Hubert-hwk__hot100-judge；不存在时会提示 clone 命令）
.venv\Scripts\python.exe tools\build_hot100_library.py

# 指定上游目录（仓库根目录或 public/data 目录均可）
.venv\Scripts\python.exe tools\build_hot100_library.py --raw-dir .tmp/repos/Hubert-hwk__hot100-judge

# 校验 100 个目录 + 元数据 + reference 100/100 PASSED
.venv\Scripts\python.exe tools\validate_hot100.py
```

- 重建时默认**保留内容与初始草稿不同的 `explanation.md`**（即已被 enrichment 重写或人工修改的版本），
  仅当文件缺失或内容仍等于初始草稿时才写入；如需强制覆盖，加 `--force-explanations`。
- `explanation.md` 初版由上游 `explain` 与参考解注释自动整理，**不编造事实**；精讲重写由 enrichment 负责。

## 已知数据问题与约定（重要）

1. **LC023 合并 K 个升序链表**：源 `core.params[0].type` 为 `string[]`，测试参数是
   `["list:[1,4,5]", ...]`。为兼容上游 Python 驱动的语义，运行器会对列表元素递归解码 `list:` 字符串，
   因此候选函数实际收到 `List[ListNode]`；参考实现同时兼容节点与字符串。
2. **LC141 / LC142 环形链表**：`params[0].type` 为 `list`，但测试值使用 `cycleList:[[...], pos]`；
   运行器按值前缀解码，构造可能带环的链表。LC142 按源数据约定返回环入口**节点值**（无环返回 `-1`）。
3. **LC160 相交链表**：类型为 `list`，值使用 `intersectList:`（A 链）与 `intersectB:`（B 链），
   两条链真正共享尾部节点；参考实现返回相交节点。
4. **LC236 最近公共祖先**：`p`、`q` 以节点值（`int`）传入，返回祖先节点值（源数据约定）。
5. **LC138 随机链表的复制**：运行器额外做深拷贝检查，返回节点与输入节点共享引用即判该用例失败。
6. **LC005 最长回文子串 / LC108 有序数组转 BST**：题意允许多个合法输出，但源 `expected` 只取一种
   （`"bab"` / 取 `mid=(l+r)//2` 的建树结果），契约提供的 4 种 `compare` 无法表达等价性，故保持 `exact`。
   这是源数据/评测模式的已知限制，后续若扩展 `compare` 可改为等价判定。
7. **LC051 N 皇后**：各方案之间顺序不唯一 → `unordered`（棋盘内行顺序必须一致）。
8. **未收录题目**：契约举例中的 210（课程表 II）、47（全排列 II）、90（子集 II）、212（单词搜索 II）、
   301（删除无效括号）不在源仓库的 100 题中；运行器仍实现了 `topo_order` 模式以备后续补充。
9. **LC023 / LC141 / LC142 / LC160 等特殊编码**已在 `statement.md` 与 `explanation.md` 中向学习者说明。
10. `solution.cpp` 仅作展示；本地运行器只执行 Python 核心代码模式（`solution.py` / 候选代码）。
"""

SOURCE_MD_TEMPLATE = r"""# Hot 100 题库来源与转换说明

## 来源

| 项目 | 内容 |
|---|---|
| 上游仓库 | `{repo}`（{url}） |
| 许可证 | **MIT**（Copyright (c) 2025 Hubert-hwk），全文见 `LICENSE-MIT.txt` |
| commit | `{commit}` |
| 抓取日期 | {date} |
| 上游文件 | `public/data/problems.json`、`public/data/solutions.json`、`public/data/tests.json` |
| 本地原始快照 | `library/leetcode_hot100/_raw/{{problems,solutions,tests}}.json` 与 `_raw/LICENSE` |
| 转换脚本 | `tools/build_hot100_library.py` |
| 校验脚本 | `tools/validate_hot100.py` |

上游仓库是一个 LeetCode Hot 100 本地刷题台（MIT），包含 100 道中文题面、`acm` / `core` 两套参考解、
Python3 / C++ 模板与测试用例。本目录把其中的数据转换为学习中心资产：

- 每题一个目录 `library/leetcode_hot100/<NNN>_<slug>/`；
- 元数据写入 `meta.yaml`（id / number / slug / title / difficulty / topics / pattern / source / freq / core / compare / summary）；
- 题面写入 `statement.md`，初版精讲写入 `explanation.md`（后续由 enrichment 重写）；
- 参考解、模板、测试分别写入 `solution.py`、`solution_acm.py`、`solution.cpp`、`starter.py`、`starter_acm.py`、`tests.json`。

## 转换说明

1. **id**：`LC` + LeetCode 题号 3 位补零；目录名 `<NNN>_<slug>`，`slug` 取源 `url` 最后一段。
2. **difficulty**：`简单 → Easy`、`中等 → Medium`、`困难 → Hard`。
3. **topics**：源 `topic` 按 `/` 拆分。
4. **pattern**：按学习中心 17 类专题人工映射（`tools/build_hot100_library.py` 中的 `PATTERN_BY_NUMBER`）。
5. **freq**：保留 `rank`、`value` 与前 8 家公司名（源 `freq.companies` 为对象数组，取 `name`）。
6. **core**：保留源 `core` 的 `kind/className/method/params/returns/mutates`（ops 题保留 `ops.constructor` 与
   `ops.methods`，去掉展示用模板/描述）。
7. **solution.py / solution_acm.py / solution.cpp / starter.py / starter_acm.py**：**逐字保留上游代码**（仅规范末尾换行），
   未修改算法。上游所有涉及链表/树/随机链表的参考解都已带有「ListNode/TreeNode/Node 由评测环境提供」的注释。
8. **tests.json**：`{{ "core": [...], "acm": [...] }}` 与上游内容完全一致，**未修改任何 expected**。
9. **statement.md / explanation.md**：自动生成；`explain` 与参考解注释原文均保留在 `explanation.md` 中，
   不编造数据范围与复杂度；源数据无约束时写「以原题为准」。
10. **compare**：默认 `exact`；多解题目按契约 §2.2 设置为 `unordered` / `unordered_deep`（见下表）。

## compare 模式分配

| compare | 题号 | 说明 |
|---|---|---|
| `unordered` | LC017, LC022, LC039, LC046, LC051, LC078, LC131, LC347 | 外层顺序不唯一，内层顺序固定 |
| `unordered_deep` | LC015, LC049 | 外层与内层顺序均不唯一 |
| `topo_order` | （本批无） | 运行器已实现；210 未收录在源数据中 |
| `exact` | 其余 90 题 | 深度严格相等（浮点 1e-5 相对容差） |

其中 LC051（N 皇后）不在契约举例清单里，但各方案顺序确实不唯一，且 `unordered` 语义恰好匹配，故一并设置。

## 已知数据问题（未擅自修改源数据）

- **LC023**：`core.params[0].type` 为 `string[]`，但元素值是 `"list:[...]"` 描述字符串；上游 Python 驱动会递归把
  列表元素解码为 `ListNode`，本运行器保持同一语义；参考实现同时兼容字符串与节点。
- **LC141 / LC142**：参数类型 `list`，测试值使用 `cycleList:`；LC142 返回环入口节点值（无环 `-1`）。
- **LC160**：使用 `intersectList:` + `intersectB:`；两条链共享尾部节点。
- **LC236**：`p`/`q` 为 `int`（节点值），与 LeetCode 原题签名的节点对象不同；源题解按值实现。
- **LC138**：上游未做深拷贝检查；按 `docs/LIBRARY_CONTRACT.md` §2.2 第 6 条，本地运行器额外检查返回节点不得与输入共享对象引用。
- **LC005 / LC108**：存在多种合法输出，但源 `expected` 只取一种；契约的 4 种 `compare` 无法表达等价性，保持 `exact`。
  这是已知限制（LC005 题目本身声明「返回任意一个」）；后续若扩展 compare 模式可进一步放宽。
- **LC062 / LC064 / LC072 等复杂度标注差异**：`explanation.md` 的复杂度优先采用参考解注释（与 Python `solution.py` 实现一致），
  例如 LC062/LC064/LC072 的 Python 参考解使用完整二维 DP，空间为 O(m·n)，而非上游 `explain` 里针对 C++ 滚动数组的 O(n)/O(1)。
- **未收录**：契约提到的 210、47、90、212、301 不在源仓库 100 题中。

## 许可与归属

- 本目录及 `library/leetcode_hot100/` 下的题面、题解、模板、测试数据均来自 `Hubert-hwk/hot100-judge`（MIT）。
- MIT 许可证要求保留版权声明与许可声明：`LICENSE-MIT.txt` 为上游 `LICENSE` 全文，`library/leetcode_hot100/_raw/LICENSE` 为同一份副本。
- 内容仅用于本地个人学习；转换脚本与运行器为本项目新增代码，不改变上游内容的版权归属。
"""


# ---------------------------------------------------------------------------
# main build routine
# ---------------------------------------------------------------------------
def resolve_raw_dir(raw_dir: Path) -> tuple[Path, Path]:
    """Return ``(data_dir, repo_root)`` for a clone root or a data directory."""
    if (raw_dir / "public" / "data" / "problems.json").is_file():
        return raw_dir / "public" / "data", raw_dir
    if (raw_dir / "problems.json").is_file():
        return raw_dir, raw_dir.parent.parent if raw_dir.name == "data" else raw_dir
    raise SystemExit(
        f"error: raw data not found under {raw_dir}\n"
        "expected <repo>/public/data/{problems,solutions,tests}.json\n"
        "clone the upstream repository first:\n" + CLONE_HINT
    )


def detect_commit(repo_root: Path) -> str:
    git_dir = repo_root / ".git"
    if git_dir.exists():
        try:
            out = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            commit = out.stdout.strip()
            if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", commit):
                if commit != SOURCE_COMMIT:
                    print(
                        f"warning: upstream HEAD is {commit}, contract pins {SOURCE_COMMIT}; "
                        "meta.yaml will record the actual HEAD",
                        file=sys.stderr,
                    )
                return commit
        except Exception:  # noqa: BLE001 - git optional
            pass
    return SOURCE_COMMIT


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _related_for(number: int, pattern: str, numbers: list[int], titles: dict[int, str]) -> list[str]:
    same = [n for n in numbers if n != number and PATTERN_BY_NUMBER.get(n) == pattern]
    same.sort(key=lambda n: (abs(n - number), n))
    chosen = sorted(same[:3])
    return [f"{problem_id(n)} {titles.get(n, '')}".strip() for n in chosen]


def build(raw_dir: Path, lib_dir: Path, sources_dir: Path, *, force_explanations: bool = False, gen_date: str | None = None) -> dict:
    data_dir, repo_root = resolve_raw_dir(raw_dir)
    problems = load_json(data_dir / "problems.json")
    solutions = load_json(data_dir / "solutions.json")
    tests_all = load_json(data_dir / "tests.json")
    if not isinstance(problems, list):
        raise SystemExit("error: problems.json is not a list")
    problems = sorted(problems, key=lambda p: int(p["id"]))
    numbers = [int(p["id"]) for p in problems]
    if len(problems) != 100 or len(set(numbers)) != 100:
        raise SystemExit(f"error: expected 100 unique problems, got {len(problems)} ({len(set(numbers))} unique)")
    for number in numbers:
        if str(number) not in solutions:
            raise SystemExit(f"error: missing solutions entry for {number}")
        if str(number) not in tests_all:
            raise SystemExit(f"error: missing tests entry for {number}")
    missing_pattern = [n for n in numbers if n not in PATTERN_BY_NUMBER]
    if missing_pattern:
        raise SystemExit(f"error: missing pattern mapping for {missing_pattern}")
    extra_pattern = [n for n in PATTERN_BY_NUMBER if n not in set(numbers)]
    if extra_pattern:
        raise SystemExit(f"error: pattern mapping has unknown numbers {extra_pattern}")

    commit = detect_commit(repo_root)
    date_text = gen_date or date.today().isoformat()

    titles = {int(p["id"]): p["title"] for p in problems}

    lib_dir.mkdir(parents=True, exist_ok=True)
    raw_out = lib_dir / "_raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    for name in ("problems.json", "solutions.json", "tests.json"):
        src = data_dir / name
        dst = raw_out / name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
    license_candidates = [
        repo_root / "LICENSE",
        raw_dir / "LICENSE",
        data_dir.parent.parent / "LICENSE" if data_dir.name == "data" else data_dir / "LICENSE",
    ]
    license_src = next((p for p in license_candidates if p.is_file()), None)
    if license_src is None:
        print("warning: upstream LICENSE not found; _raw/LICENSE and sources LICENSE-MIT.txt not written", file=sys.stderr)
    else:
        shutil.copyfile(license_src, raw_out / "LICENSE")

    sources_dir.mkdir(parents=True, exist_ok=True)
    if license_src is not None:
        shutil.copyfile(license_src, sources_dir / "LICENSE-MIT.txt")

    stats = {"problems": 0, "preserved_explanations": 0, "warnings": []}
    existing_dirs = {d.name for d in lib_dir.iterdir() if d.is_dir() and not d.name.startswith(("_", "."))}
    expected_dirs: set[str] = set()

    for problem in problems:
        number = int(problem["id"])
        pid = problem_id(number)
        slug = slug_from_url(problem["url"])
        folder = dir_name(number, slug)
        expected_dirs.add(folder)
        problem_dir = lib_dir / folder
        problem_dir.mkdir(parents=True, exist_ok=True)

        sol = solutions[str(number)]
        py3 = sol.get("python3") or {}
        cpp = sol.get("cpp") or {}
        core = problem["core"]
        tests = tests_all[str(number)]
        if not isinstance(tests, dict) or not tests.get("core") or not tests.get("acm"):
            raise SystemExit(f"error: {pid} tests.json is missing core/acm")
        py_core = py3.get("core")
        py_acm = py3.get("acm")
        cpp_core = cpp.get("core")
        core_tpl = ((core.get("templates") or {}).get("python3"))
        acm_tpl = ((problem.get("acm") or {}).get("template") or {}).get("python3")
        for label, value in (
            ("solutions.python3.core", py_core),
            ("solutions.python3.acm", py_acm),
            ("solutions.cpp.core", cpp_core),
            ("core.templates.python3", core_tpl),
            ("acm.template.python3", acm_tpl),
        ):
            if not isinstance(value, str) or not value.strip():
                raise SystemExit(f"error: {pid} missing {label}")
        acm_spec = problem.get("acm") or {}
        if not acm_spec.get("input") or not acm_spec.get("output"):
            raise SystemExit(f"error: {pid} missing acm input/output spec")

        related = _related_for(number, PATTERN_BY_NUMBER[number], numbers, titles)
        meta = make_meta(problem, commit)

        # Compute the explanation first so meta.summary can reuse the idea/complexity.
        comments = extract_comments(py_core)
        cls = classify_comments(comments)
        ex = parse_explain(problem.get("explain", ""))
        time_text, space_text = parse_complexity(cls["complexity"], ex["complexity"])
        idea_sentences = [clean_idea_sentence(x) for x in ex["idea"]]
        idea_comments = [clean_idea_sentence(x) for x in cls["idea"]]
        one_liner = idea_sentences[0] if idea_sentences else (idea_comments[0] if idea_comments else "")
        if not one_liner:
            one_liner = f"按题意实现 {core.get('method') or core.get('className')}。"
        summary = f"{one_liner.rstrip('。')}。时间 {short_complexity(time_text)} / 空间 {short_complexity(space_text)}。"
        if len(summary) > 180:
            summary = summary[:178] + "…"
        meta["summary"] = summary

        # ---- write code / test assets (verbatim upstream) -----------------
        write_text(problem_dir / "solution.py", py_core)
        write_text(problem_dir / "solution_acm.py", py_acm)
        write_text(problem_dir / "solution.cpp", cpp_core)
        write_text(problem_dir / "starter.py", core_tpl)
        write_text(problem_dir / "starter_acm.py", acm_tpl)
        write_text(
            problem_dir / "tests.json",
            json.dumps({"core": tests["core"], "acm": tests["acm"]}, ensure_ascii=False, indent=2),
        )

        # ---- explanation (preserve enriched / hand-edited versions) --------
        explanation_text = build_explanation(problem, meta, py_core, tests, related=related)
        if cjk_count(explanation_text) < 600:
            stats["warnings"].append(f"{pid}: explanation initial draft has only {cjk_count(explanation_text)} CJK chars")
        exp_path = problem_dir / "explanation.md"
        preserve = False
        if exp_path.is_file() and not force_explanations:
            try:
                existing = exp_path.read_text(encoding="utf-8")
                # Anything that differs from the freshly generated draft is treated
                # as an enrichment / manual rewrite and kept untouched.
                if existing.strip() and existing.strip() != explanation_text.strip():
                    preserve = True
            except OSError:
                preserve = False
        if preserve:
            stats["preserved_explanations"] += 1
        else:
            write_text(exp_path, explanation_text)

        # ---- statement / meta ---------------------------------------------
        write_text(problem_dir / "statement.md", build_statement(problem, meta, tests))
        write_text(problem_dir / "meta.yaml", dump_meta_yaml(meta))
        stats["problems"] += 1

    stale = sorted(existing_dirs - expected_dirs)
    if stale:
        stats["warnings"].append(f"stale directories not in source data (left untouched): {', '.join(stale)}")

    # ---- README / SOURCE.md ------------------------------------------------
    readme = README_TEMPLATE.format(commit=commit)
    write_text(lib_dir / "README.md", readme)
    source_md = SOURCE_MD_TEMPLATE.format(repo=SOURCE_REPO, url=SOURCE_URL, commit=commit, date=date_text)
    write_text(sources_dir / "SOURCE.md", source_md)

    stats["commit"] = commit
    stats["date"] = date_text
    stats["lib_dir"] = str(lib_dir)
    return stats


def dump_meta_yaml(meta: dict) -> str:
    """Dump meta.yaml with a readable, stable key order (PyYAML safe_dump)."""
    import yaml

    text = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, default_flow_style=False, width=1000)
    return ensure_newline(text)


def main(argv: list[str] | None = None) -> int:
    # Prefer the local clone; fall back to the snapshot in library/.../_raw so
    # the bank can be rebuilt offline after .tmp/ has been cleaned.
    default_raw = DEFAULT_RAW_DIR
    if not default_raw.exists() and (DEFAULT_LIB_DIR / "_raw" / "problems.json").is_file():
        default_raw = DEFAULT_LIB_DIR / "_raw"
    parser = argparse.ArgumentParser(description="Build library/leetcode_hot100 from Hubert-hwk/hot100-judge")
    parser.add_argument(
        "--raw-dir",
        default=str(default_raw),
        help="upstream clone root, its public/data directory, or library/leetcode_hot100/_raw "
        "(default: .tmp/repos/Hubert-hwk__hot100-judge, falling back to _raw)",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_LIB_DIR), help="output problem bank directory")
    parser.add_argument("--sources-dir", default=str(DEFAULT_SOURCES_DIR), help="output sources/license directory")
    parser.add_argument(
        "--force-explanations",
        action="store_true",
        help="overwrite explanation.md even when it was rewritten by enrichment",
    )
    parser.add_argument("--date", default=None, help="override the generation date recorded in SOURCE.md")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir).expanduser().resolve()
    if not raw_dir.exists():
        print(
            f"error: upstream repository not found at {raw_dir}\n"
            "clone it first (MIT licensed):\n" + CLONE_HINT,
            file=sys.stderr,
        )
        return 1

    stats = build(
        raw_dir,
        Path(args.out_dir).expanduser().resolve(),
        Path(args.sources_dir).expanduser().resolve(),
        force_explanations=args.force_explanations,
        gen_date=args.date,
    )
    print(f"built {stats['problems']} problems -> {stats['lib_dir']}")
    print(f"source commit: {stats['commit']}  date: {stats['date']}")
    if stats["preserved_explanations"]:
        print(f"preserved {stats['preserved_explanations']} enriched explanation.md file(s)")
    for warning in stats["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
