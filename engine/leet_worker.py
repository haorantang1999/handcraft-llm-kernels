"""One-shot sandboxed worker for the LeetCode Hot 100 core-code runner.

The parent (:mod:`engine.leet_runner`) writes a JSON payload to disk and runs::

    python -m engine.leet_worker <payload.json>

This is the *only* place where Hot 100 candidate / reference code is executed.
The worker:

* builds the required prelude (``ListNode`` / ``TreeNode`` / ``Node`` + common
  stdlib / typing imports) **before** the candidate code,
* decodes the special test encodings (``list:`` / ``cycleList:`` / ``tree:`` /
  ``randomList:`` / ``intersectList:`` + ``intersectB:`` / ``grid:``),
* invokes the reference function / class according to ``core``,
* serializes the return value (or the mutated argument for ``void`` problems),
* compares against the expected value using the problem's ``compare`` mode,
* performs the 138 deep-copy check, and
* writes a structured JSON result file (stdout/stderr of user code never reaches
  this file, and the parent ignores the child's stdout anyway).

The module is deliberately lightweight (stdlib only) and must never be imported
by web / server processes to run user code; it is a child-process entry point.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

#: Display strings (``cases[i].input/expected/actual``) are truncated to this.
MAX_DISPLAY = 1000
#: Hard caps that keep a runaway candidate from exhausting worker memory.
MAX_NODES = 200_000
MAX_ITEMS = 200_000
#: Floating point relative tolerance (contract §2.2 item 9).
FLOAT_RTOL = 1e-5
#: Bytes of candidate stdout/stderr we keep in memory while it runs.
MAX_CAPTURE = 64 * 1024


# ---------------------------------------------------------------------------
# prelude executed in front of the candidate code
# ---------------------------------------------------------------------------
# NOTE: the prelude is part of the same ``exec`` namespace as the candidate
# code, so helper names carry a ``_leet_`` prefix to avoid collisions.  The
# node classes are defined here (contract §2.2 item 1) and are *not* meant to
# be redefined by candidate code.
_PRELUDE = r'''from __future__ import annotations
import sys, json, math, heapq, bisect, itertools, functools, string, random, re, collections
from typing import *
from collections import *
from functools import *
from heapq import *
from bisect import *
from itertools import *
from math import *

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

class Node:  # 138 随机链表
    def __init__(self, val=0, next=None, random=None):
        self.val = val
        self.next = next
        self.random = random

_leet_state = {"shared_b": None}

def _leet_reset_state():
    _leet_state["shared_b"] = None

def _leet_build_chain(arr):
    head = None
    prev = None
    for x in arr:
        node = ListNode(x)
        if prev is None:
            head = node
        else:
            prev.next = node
        prev = node
    return head

def _leet_build_cycle(arr, pos):
    nodes = [ListNode(x) for x in arr]
    for i in range(len(nodes) - 1):
        nodes[i].next = nodes[i + 1]
    if nodes and isinstance(pos, int) and 0 <= pos < len(nodes):
        nodes[-1].next = nodes[pos]
    return nodes[0] if nodes else None

def _leet_build_random(data):
    nodes = [Node(int(pair[0])) for pair in data]
    for i, pair in enumerate(data):
        if i + 1 < len(nodes):
            nodes[i].next = nodes[i + 1]
        idx = pair[1] if len(pair) > 1 else -1
        if isinstance(idx, int) and 0 <= idx < len(nodes):
            nodes[i].random = nodes[idx]
    return nodes[0] if nodes else None

def _leet_build_intersect(la, lb, sa, sb):
    nodes_a = [ListNode(x) for x in la]
    for i in range(len(nodes_a) - 1):
        nodes_a[i].next = nodes_a[i + 1]
    if not nodes_a:
        return None, None
    prefix = [ListNode(x) for x in lb[:sb]]
    for i in range(len(prefix) - 1):
        prefix[i].next = prefix[i + 1]
    shared = nodes_a[sa] if 0 <= sa < len(nodes_a) else None
    if prefix:
        prefix[-1].next = shared
        head_b = prefix[0]
    else:
        # skipB == 0: B starts directly at the shared node (upstream driver semantics)
        head_b = shared
    return nodes_a[0], head_b

def _leet_build_tree(arr):
    if not arr or arr[0] is None:
        return None
    root = TreeNode(arr[0])
    q = collections.deque([root])
    i = 1
    while q and i < len(arr):
        cur = q.popleft()
        if i < len(arr) and arr[i] is not None:
            cur.left = TreeNode(arr[i])
            q.append(cur.left)
        i += 1
        if i < len(arr) and arr[i] is not None:
            cur.right = TreeNode(arr[i])
            q.append(cur.right)
        i += 1
    return root

def _leet_decode(value, declared_type=None):
    if isinstance(value, str):
        if value.startswith("list:"):
            return _leet_build_chain(json.loads(value[5:]))
        if value.startswith("cycleList:"):
            arr, pos = json.loads(value[len("cycleList:"):])
            return _leet_build_cycle(arr, pos)
        if value.startswith("randomList:"):
            return _leet_build_random(json.loads(value[len("randomList:"):]))
        if value.startswith("intersectList:"):
            la, lb, sa, sb = json.loads(value[len("intersectList:"):])
            head_a, head_b = _leet_build_intersect(la, lb, sa, sb)
            _leet_state["shared_b"] = head_b
            return head_a
        if value.startswith("intersectB:"):
            return _leet_state.get("shared_b")
        if value.startswith("listArray:"):
            return [_leet_build_chain(sub) for sub in json.loads(value[len("listArray:"):])]
        if value.startswith("tree:"):
            return _leet_build_tree(json.loads(value[5:]))
        if value.startswith("grid:"):
            data = json.loads(value[5:])
            return [list(row) if isinstance(row, str) else list(row) for row in data]
    if declared_type == "grid" and isinstance(value, list):
        rows = []
        for row in value:
            if isinstance(row, str):
                rows.append(list(row))
            elif isinstance(row, (list, tuple)):
                rows.append([_leet_decode(c, None) for c in row])
            else:
                rows.append(row)
        return rows
    if declared_type == "listArray" and isinstance(value, list):
        return [_leet_build_chain(x) if isinstance(x, list) else _leet_decode(x, None) for x in value]
    if declared_type == "tree" and isinstance(value, list):
        return _leet_build_tree(value)
    if declared_type == "list" and isinstance(value, list):
        return _leet_build_chain(value)
    if declared_type == "randomList" and isinstance(value, list):
        return _leet_build_random(value)
    if isinstance(value, list):
        return [_leet_decode(x, None) for x in value]
    return value

def _leet_is_list_node(v):
    return (hasattr(v, "val") and hasattr(v, "next")
            and not hasattr(v, "random") and not hasattr(v, "left") and not hasattr(v, "right"))

def _leet_is_tree_node(v):
    return hasattr(v, "val") and (hasattr(v, "left") or hasattr(v, "right"))

def _leet_is_random_node(v):
    return hasattr(v, "val") and hasattr(v, "next") and hasattr(v, "random")

def _leet_jsonable(v, _depth=0):
    if _depth > 400:
        raise ValueError("return value is nested too deeply")
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, (list, tuple)):
        if len(v) > 200000:
            raise ValueError("return value is too large")
        return [_leet_jsonable(x, _depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): _leet_jsonable(val, _depth + 1) for k, val in v.items()}
    if _leet_is_random_node(v):
        return _leet_ser_random(v)
    if _leet_is_list_node(v):
        return _leet_ser_list(v)
    if _leet_is_tree_node(v):
        return _leet_ser_tree(v)
    if hasattr(v, "val"):
        return _leet_jsonable(v.val, _depth + 1)
    raise TypeError("return value of type %s is not JSON-serializable" % type(v).__name__)

def _leet_ser_list(head):
    out = []
    seen = set()
    node = head
    while node is not None and id(node) not in seen:
        if len(out) >= 200000:
            raise ValueError("returned linked list is too long")
        seen.add(id(node))
        out.append(_leet_jsonable(getattr(node, "val", None)))
        node = getattr(node, "next", None)
    return out

def _leet_ser_tree(root):
    out = []
    q = collections.deque([root])
    seen = set()
    while q:
        cur = q.popleft()
        if cur is None:
            out.append(None)
            continue
        if id(cur) in seen:
            raise ValueError("returned tree contains a cycle or shared node")
        seen.add(id(cur))
        if len(out) >= 200000:
            raise ValueError("returned tree is too large")
        out.append(_leet_jsonable(getattr(cur, "val", None)))
        q.append(getattr(cur, "left", None))
        q.append(getattr(cur, "right", None))
    while out and out[-1] is None:
        out.pop()
    return out

def _leet_ser_random(head):
    nodes = []
    idx = {}
    p = head
    while p is not None and id(p) not in idx:
        if len(nodes) >= 200000:
            raise ValueError("returned random list is too long")
        idx[id(p)] = len(nodes)
        nodes.append(p)
        p = getattr(p, "next", None)
    out = []
    for nd in nodes:
        r = getattr(nd, "random", None)
        r_idx = idx.get(id(r), -1) if r is not None else -1
        out.append([_leet_jsonable(getattr(nd, "val", None)), r_idx])
    return out

def _leet_serialize(value, declared_type=None):
    if declared_type in ("list", "listArray"):
        if value is None:
            return []
        if _leet_is_list_node(value):
            return _leet_ser_list(value)
        return _leet_jsonable(value)
    if declared_type == "tree":
        if value is None:
            return []
        if _leet_is_tree_node(value):
            return _leet_ser_tree(value)
        return _leet_jsonable(value)
    if declared_type == "randomList":
        if value is None:
            return []
        if _leet_is_random_node(value):
            return _leet_ser_random(value)
        return _leet_jsonable(value)
    return _leet_jsonable(value)
'''


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
class _CappedWriter:
    """Text sink that keeps at most ``limit`` characters (candidate stdout)."""

    def __init__(self, limit: int = MAX_CAPTURE) -> None:
        self._limit = limit
        self._chunks: list[str] = []
        self._size = 0

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        remaining = self._limit - self._size
        if remaining > 0:
            piece = text[:remaining]
            self._chunks.append(piece)
            self._size += len(piece)
        return len(text)

    def flush(self) -> None:  # pragma: no cover - stream protocol
        pass

    def getvalue(self) -> str:
        return "".join(self._chunks)


def _truncate(text: str, limit: int = MAX_DISPLAY) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _safe_json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return repr(value)


def _exc_line(exc: BaseException) -> str:
    """First line of an exception, e.g. ``ZeroDivisionError: division by zero``."""
    if isinstance(exc, SyntaxError):
        where = f" (<candidate>, line {exc.lineno})" if getattr(exc, "lineno", None) else ""
        msg = exc.msg or "invalid syntax"
        name = type(exc).__name__
        if name == "SyntaxError" and getattr(exc, "lineno", None):
            return f"SyntaxError: {msg}{where}"
        return f"{name}: {msg}{where}"
    text = f"{type(exc).__name__}: {exc}".strip()
    return text.splitlines()[0][:600] if text else type(exc).__name__


# ---------------------------------------------------------------------------
# expected-value canonicalisation + display helpers
# ---------------------------------------------------------------------------
def _canon_expected(raw):
    """Turn a source ``expected`` encoding into the same JSON shape we serialize."""
    if isinstance(raw, str):
        if raw.startswith("list:"):
            return json.loads(raw[5:])
        if raw.startswith("cycleList:"):
            arr, _pos = json.loads(raw[len("cycleList:"):])
            return arr
        if raw.startswith("randomList:"):
            return json.loads(raw[len("randomList:"):])
        if raw.startswith("tree:"):
            arr = json.loads(raw[5:])
            while arr and arr[-1] is None:
                arr.pop()
            return arr
        if raw.startswith("grid:"):
            rows = json.loads(raw[5:])
            return [list(row) if isinstance(row, str) else row for row in rows]
        if raw.startswith("listArray:"):
            return json.loads(raw[len("listArray:"):])
        if raw.startswith("intersectB:"):
            return None
        if raw.startswith("intersectList:"):
            return json.loads(raw[len("intersectList:"):])[0]
        return raw
    if isinstance(raw, list):
        return [_canon_expected(x) for x in raw]
    return raw


def _format_arg(raw, declared_type=None) -> str:
    """Pretty-print one raw test argument for the ``input`` display string."""
    try:
        if isinstance(raw, str):
            if raw.startswith("list:"):
                return _safe_json(json.loads(raw[5:]))
            if raw.startswith("cycleList:"):
                arr, pos = json.loads(raw[len("cycleList:"):])
                return f"{_safe_json(arr)}（环入口下标 pos={pos}）"
            if raw.startswith("tree:"):
                return _safe_json(json.loads(raw[5:]))
            if raw.startswith("randomList:"):
                return _safe_json(json.loads(raw[len("randomList:"):]))
            if raw.startswith("intersectList:"):
                la, lb, sa, sb = json.loads(raw[len("intersectList:"):])
                return f"headA={_safe_json(la)}, headB={_safe_json(lb)}, skipA={sa}, skipB={sb}"
            if raw.startswith("grid:"):
                rows = json.loads(raw[5:])
                return _safe_json([list(r) if isinstance(r, str) else r for r in rows])
            if raw.startswith("listArray:"):
                return _safe_json(json.loads(raw[len("listArray:"):]))
            return _safe_json(raw)
        if isinstance(raw, list) and raw and all(isinstance(x, str) and x.startswith("list:") for x in raw):
            return _safe_json([json.loads(x[5:]) for x in raw])
        if declared_type == "grid" and isinstance(raw, list):
            return _safe_json([list(r) if isinstance(r, str) else r for r in raw])
        return _safe_json(raw)
    except Exception:
        return _safe_json(raw)


def _format_input(core: dict, case: dict) -> str:
    if core.get("kind") == "ops":
        return _truncate("ops=" + _safe_json(case.get("ops")) + ", args=" + _safe_json(case.get("args")))
    params = core.get("params") or []
    names = [str(p.get("name", f"arg{i}")) for i, p in enumerate(params)]
    types = [p.get("type") for p in params]
    args = case.get("args") or []
    parts: list[str] = []
    for i, raw in enumerate(args):
        if isinstance(raw, str) and raw.startswith("intersectB:"):
            continue  # represented by the first intersectList argument
        if isinstance(raw, str) and raw.startswith("intersectList:"):
            parts.append(_format_arg(raw, None))
            continue
        name = names[i] if i < len(names) else f"arg{i}"
        decl = types[i] if i < len(types) else None
        parts.append(f"{name}={_format_arg(raw, decl)}")
    return _truncate(", ".join(parts))


def _display_expected(core: dict, case: dict) -> str:
    raw = case.get("expected")
    try:
        return _truncate(_safe_json(_canon_expected(raw)))
    except Exception:
        return _truncate(_safe_json(raw))


def _case_input_text(core: dict, case: dict) -> str:
    return _format_input(core, case)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def _scalar_equal(actual, expected) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if isinstance(actual, float) or isinstance(expected, float):
            a = float(actual)
            b = float(expected)
            if math.isnan(a) or math.isnan(b):
                return False
            if math.isinf(a) or math.isinf(b):
                return a == b
            return abs(a - b) <= FLOAT_RTOL * max(1.0, abs(b))
        return actual == expected
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, str) and isinstance(expected, str):
        return actual == expected
    return actual == expected


def _exact_equal(actual, expected) -> bool:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_exact_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_exact_equal(actual[k], expected[k]) for k in expected)
    return _scalar_equal(actual, expected)


def _deep_unordered_equal(actual, expected) -> bool:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        used = [False] * len(actual)
        for e in expected:
            found = False
            for i, a in enumerate(actual):
                if not used[i] and _deep_unordered_equal(a, e):
                    used[i] = True
                    found = True
                    break
            if not found:
                return False
        return True
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_deep_unordered_equal(actual[k], expected[k]) for k in expected)
    return _scalar_equal(actual, expected)


def _unordered_equal(actual, expected, deep: bool = False) -> bool:
    elem_eq = _deep_unordered_equal if deep else _exact_equal
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        used = [False] * len(actual)
        for e in expected:
            found = False
            for i, a in enumerate(actual):
                if not used[i] and elem_eq(a, e):
                    used[i] = True
                    found = True
                    break
            if not found:
                return False
        return True
    return elem_eq(actual, expected)


def _has_topological_order(n: int, edges: list[tuple[int, int]]) -> bool:
    indeg = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    for prereq, course in edges:
        if not (0 <= prereq < n and 0 <= course < n):
            return False
        adj[prereq].append(course)
        indeg[course] += 1
    stack = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    while stack:
        cur = stack.pop()
        seen += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                stack.append(nxt)
    return seen == n


def _topo_order_equal(actual, expected, args: list) -> bool:
    """Validate that ``actual`` is *any* legal topological order (210 semantics)."""
    if not (isinstance(args, list) and len(args) >= 2 and isinstance(args[0], int) and isinstance(args[1], list)):
        return _exact_equal(actual, expected)
    n = args[0]
    edges: list[tuple[int, int]] = []
    for pair in args[1]:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return _exact_equal(actual, expected)
        a, b = pair[0], pair[1]
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
            return _exact_equal(actual, expected)
        edges.append((b, a))  # prerequisite b -> course a
    order_exists = _has_topological_order(n, edges)
    if actual is None or actual == []:
        if expected == []:
            return not order_exists
        return False
    if not isinstance(actual, list) or len(actual) != n:
        return False
    ints: list[int] = []
    for x in actual:
        if isinstance(x, bool) or not isinstance(x, int):
            return False
        ints.append(x)
    if sorted(ints) != list(range(n)):
        return False
    pos = {c: i for i, c in enumerate(ints)}
    for prereq, course in edges:
        if pos[prereq] >= pos[course]:
            return False
    return True


def _compare(actual, expected, mode: str, args: list) -> bool:
    if mode == "unordered":
        return _unordered_equal(actual, expected, deep=False)
    if mode == "unordered_deep":
        return _unordered_equal(actual, expected, deep=True)
    if mode == "topo_order":
        return _topo_order_equal(actual, expected, args)
    return _exact_equal(actual, expected)


# ---------------------------------------------------------------------------
# deep-copy check (138)
# ---------------------------------------------------------------------------
def _reachable_node_ids(head) -> set[int]:
    ids: set[int] = set()
    stack = [head]
    while stack:
        node = stack.pop()
        if node is None or not hasattr(node, "val"):
            continue
        key = id(node)
        if key in ids:
            continue
        ids.add(key)
        for attr in ("next", "random"):
            nxt = getattr(node, attr, None)
            if nxt is not None:
                stack.append(nxt)
    return ids


def _deep_copy_ok(input_head, returned_head) -> bool:
    """True iff the returned list shares no Python object with the input list."""
    if input_head is None or returned_head is None:
        return True
    input_ids = _reachable_node_ids(input_head)
    if not input_ids:
        return True
    seen: set[int] = set()
    stack = [returned_head]
    while stack:
        node = stack.pop()
        if node is None or not hasattr(node, "val"):
            continue
        key = id(node)
        if key in seen:
            continue
        if key in input_ids:
            return False
        seen.add(key)
        for attr in ("next", "random"):
            nxt = getattr(node, attr, None)
            if nxt is not None:
                stack.append(nxt)
    return True


# ---------------------------------------------------------------------------
# case execution
# ---------------------------------------------------------------------------
def _base_cases(core: dict, tests: list) -> list[dict]:
    out = []
    for idx, case in enumerate(tests):
        out.append(
            {
                "index": idx,
                "passed": False,
                "input": _case_input_text(core, case),
                "expected": _display_expected(core, case),
                "actual": None,
                "error": None,
                "error_kind": None,
            }
        )
    return out


def _mark_all(cases: list[dict], message: str, kind: str) -> None:
    for entry in cases:
        entry["passed"] = False
        entry["error"] = message
        entry["error_kind"] = kind


def _run_function_case(ns, core: dict, case: dict, entry_target, compare: str, deep_copy: bool) -> dict:
    """Execute one ``kind=function`` case; returns partial case fields."""
    params = core.get("params") or []
    param_types = [p.get("type") for p in params]
    mutates = core.get("mutates")
    try:
        mutates = int(mutates)
    except (TypeError, ValueError):
        mutates = -1
    returns = core.get("returns")
    args_raw = case.get("args") or []
    decode = ns["_leet_decode"]
    reset = ns["_leet_reset_state"]
    serialize = ns["_leet_serialize"]

    # ---- decode inputs -----------------------------------------------------
    reset()
    try:
        args = [decode(a, param_types[i] if i < len(param_types) else None) for i, a in enumerate(args_raw)]
    except Exception as exc:  # malformed test encoding -> asset problem
        return {"passed": False, "actual": None, "error": _exc_line(exc).splitlines()[0], "error_kind": "asset"}

    # ---- 138: snapshot input node ids before invoking the candidate --------
    copy_input = None
    if deep_copy:
        copy_input = args[0] if args else None

    # ---- call --------------------------------------------------------------
    try:
        if entry_target[0] == "fn":
            fn = entry_target[1]
            if mutates >= 0:
                fn(*args)
                raw_actual = args[mutates] if 0 <= mutates < len(args) else None
            else:
                raw_actual = fn(*args)
        else:
            _tag, cls, method = entry_target
            inst = cls()
            bound = getattr(inst, method)
            if mutates >= 0:
                bound(*args)
                raw_actual = args[mutates] if 0 <= mutates < len(args) else None
            else:
                raw_actual = bound(*args)
    except BaseException as exc:  # noqa: BLE001 - user code may raise anything
        return {"passed": False, "actual": None, "error": _exc_line(exc), "error_kind": "runtime"}

    # ---- serialize ---------------------------------------------------------
    try:
        target_type = param_types[mutates] if mutates >= 0 and mutates < len(param_types) else returns
        actual = serialize(raw_actual, target_type)
    except Exception as exc:  # noqa: BLE001 - bad return value from candidate
        return {"passed": False, "actual": None, "error": _exc_line(exc), "error_kind": "wrong_answer"}
    actual_display = _safe_json(actual)

    # ---- expected ----------------------------------------------------------
    try:
        expected = _canon_expected(case.get("expected"))
    except Exception as exc:  # noqa: BLE001 - malformed expected -> asset problem
        return {"passed": False, "actual": actual_display, "error": _exc_line(exc), "error_kind": "asset"}

    # ---- 138 deep-copy check ----------------------------------------------
    if deep_copy and not _deep_copy_ok(copy_input, raw_actual):
        return {
            "passed": False,
            "actual": actual_display,
            "error": "deep-copy check failed: returned nodes reuse input nodes",
            "error_kind": "deep_copy",
        }

    # ---- compare -----------------------------------------------------------
    try:
        ok = bool(_compare(actual, expected, compare, args))
    except Exception as exc:  # noqa: BLE001 - defensive
        return {"passed": False, "actual": actual_display, "error": _exc_line(exc), "error_kind": "asset"}
    return {"passed": ok, "actual": actual_display, "error": None, "error_kind": None}


def _run_ops_case(ns, core: dict, case: dict, compare: str) -> dict:
    """Execute one ``kind=ops`` case; returns partial case fields."""
    ops = case.get("ops") or []
    args_rows = case.get("args") or []
    cls_name = core.get("className")
    cls = ns.get(cls_name) if isinstance(cls_name, str) else None
    if not isinstance(cls, type):
        return {"passed": False, "actual": None, "error": f"NameError: name '{cls_name}' is not defined", "error_kind": "runtime"}

    methods_meta = {}
    for m in (core.get("ops") or {}).get("methods") or []:
        if isinstance(m, dict) and m.get("name"):
            methods_meta[m["name"]] = m
    decode = ns["_leet_decode"]
    serialize = ns["_leet_serialize"]

    obj = None
    raw_out: list = []
    ret_types: list = []
    # ---- invoke ------------------------------------------------------------
    try:
        for i, op in enumerate(ops):
            a_raw = args_rows[i] if i < len(args_rows) else []
            if not isinstance(a_raw, list):
                a_raw = [a_raw]
            a = [decode(x, None) for x in a_raw]
            if op == cls_name:
                obj = cls(*a)
                raw_out.append(None)
                ret_types.append("void")
                continue
            if obj is None:
                raise ValueError(f"operation '{op}' invoked before constructor '{cls_name}'")
            fn = getattr(obj, op)
            r = fn(*a)
            meta = methods_meta.get(op) or {}
            ret = meta.get("ret", "auto")
            if ret == "void":
                raw_out.append(None)
                ret_types.append("void")
            else:
                raw_out.append(r)
                ret_types.append(ret if ret != "auto" else None)
    except BaseException as exc:  # noqa: BLE001
        return {"passed": False, "actual": None, "error": _exc_line(exc), "error_kind": "runtime"}

    # ---- serialize ---------------------------------------------------------
    try:
        actual = []
        for value, rtype in zip(raw_out, ret_types):
            if rtype == "void":
                actual.append(None)
            else:
                actual.append(serialize(value, rtype))
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "actual": None, "error": _exc_line(exc), "error_kind": "wrong_answer"}
    actual_display = _safe_json(actual)

    try:
        expected = _canon_expected(case.get("expected"))
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "actual": actual_display, "error": _exc_line(exc), "error_kind": "asset"}
    try:
        ok = bool(_compare(actual, expected, compare, []))
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "actual": actual_display, "error": _exc_line(exc), "error_kind": "asset"}
    return {"passed": ok, "actual": actual_display, "error": None, "error_kind": None}


def _execute(payload: dict) -> dict:
    core = payload.get("core") or {}
    tests = payload.get("tests") or []
    mode = payload.get("mode") or "reference"
    compare = payload.get("compare") or "exact"
    deep_copy = bool(payload.get("deep_copy_check"))
    code = payload.get("code") or ""
    fatal_kind = "asset" if mode == "reference" else "runtime"

    cases = _base_cases(core, tests)
    result: dict = {
        "problem_id": payload.get("problem_id"),
        "mode": mode,
        "cases": cases,
        "fatal_error": None,
        "fatal_error_kind": None,
    }

    # ---- build prelude, then candidate code (prelude first, same namespace) --
    ns: dict = {
        "__name__": "leet_candidate",
        "__doc__": None,
        "__package__": None,
        "__builtins__": __builtins__,
    }
    out_buf = _CappedWriter(MAX_CAPTURE)
    err_buf = _CappedWriter(MAX_CAPTURE)
    try:
        prelude_obj = compile(_PRELUDE, "<prelude>", "exec")
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(prelude_obj, ns)  # noqa: S102 - isolated child process by design
    except BaseException as exc:  # noqa: BLE001 - runner bug, never the candidate's fault
        message = f"internal prelude error: {_exc_line(exc)}"
        result["fatal_error"] = message
        result["fatal_error_kind"] = "asset"
        _mark_all(cases, message, "asset")
        return result
    try:
        # Compile the candidate on its own so SyntaxError line numbers refer to the
        # candidate source (not to the prepended prelude), and a candidate may use
        # its own ``from __future__`` imports.
        code_obj = compile(code, "<candidate>", "exec")
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(code_obj, ns)  # noqa: S102 - isolated child process by design
    except BaseException as exc:  # noqa: BLE001
        message = _exc_line(exc)
        result["fatal_error"] = message
        result["fatal_error_kind"] = fatal_kind
        _mark_all(cases, message, fatal_kind)
        return result

    # ---- resolve entry point ----------------------------------------------
    kind = core.get("kind") or "function"
    entry_target = None
    entry_error = None
    if kind == "ops":
        cls_name = core.get("className")
        cls = ns.get(cls_name) if isinstance(cls_name, str) else None
        if not isinstance(cls, type):
            entry_error = f"NameError: name '{cls_name}' is not defined"
    else:
        method = core.get("method")
        fn = ns.get(method) if isinstance(method, str) else None
        if callable(fn) and not isinstance(fn, type):
            entry_target = ("fn", fn)
        else:
            cls = ns.get(core.get("className") or "Solution")
            if isinstance(cls, type) and isinstance(method, str) and callable(getattr(cls, method, None)):
                entry_target = ("method", cls, method)
            elif isinstance(method, str) and method in ns:
                entry_error = f"TypeError: '{method}' is not callable"
            else:
                entry_error = f"NameError: name '{method}' is not defined"

    if entry_error is not None:
        result["fatal_error"] = entry_error
        result["fatal_error_kind"] = fatal_kind
        _mark_all(cases, entry_error, fatal_kind)
        return result

    # ---- run every case; each case is independent --------------------------
    for idx, case in enumerate(tests):
        entry = cases[idx]
        if kind == "ops":
            outcome = _run_ops_case(ns, core, case, compare)
        else:
            outcome = _run_function_case(ns, core, case, entry_target, compare, deep_copy)
        entry.update(outcome)
    return result


def _write_result(path: str | os.PathLike, result: dict) -> None:
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if len(argv) < 2:
        sys.stderr.write("usage: python -m engine.leet_worker <payload.json>\n")
        return 2
    payload_path = Path(argv[1])
    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"leet_worker: cannot read payload: {type(exc).__name__}: {exc}\n")
        return 2

    result_path = payload.get("result_path")
    workdir = payload.get("workdir")
    if workdir:
        try:
            os.makedirs(workdir, exist_ok=True)
            os.chdir(workdir)
        except OSError:
            pass

    started = time.perf_counter()
    try:
        result = _execute(payload)
    except BaseException as exc:  # noqa: BLE001 - never let the child die silently
        result = {
            "problem_id": payload.get("problem_id"),
            "mode": payload.get("mode"),
            "cases": [],
            "fatal_error": f"internal worker error: {_exc_line(exc)}",
            "fatal_error_kind": "asset",
            "traceback": traceback.format_exc()[-2000:],
        }
    result["worker_elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)

    if result_path:
        try:
            _write_result(result_path, result)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"leet_worker: cannot write result: {type(exc).__name__}: {exc}\n")
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
