"""Gate 1 — AST static anti-cheat scanner.

Parses the submitted source with the standard :mod:`ast` module and rejects any
call / import of the APIs declared in the problem's ``banned_calls`` list
(e.g. ``F.scaled_dot_product_attention`` while hand-writing GQA). Aliases are
resolved, so ``from torch.nn.functional import scaled_dot_product_attention as
sdpa; sdpa(...)`` is caught just like ``F.scaled_dot_product_attention(...)``.

The scanner is purely static: it never imports or executes user code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Iterable

#: Always rejected, independently of the problem definition: they either make
#: the "handcraft" contract meaningless or break the subprocess sandbox.
SANDBOX_BANNED: tuple[str, ...] = (
    "eval",
    "exec",
    "__import__",
    "importlib.import_module",
    "os.system",
    "subprocess",
    "ctypes",
    "torch.compile",
)

_SANDBOX_REASONS = {
    "eval": "禁止动态执行字符串代码 (eval)",
    "exec": "禁止动态执行字符串代码 (exec)",
    "__import__": "禁止动态导入绕过禁用 API 检查",
    "importlib.import_module": "禁止动态导入绕过禁用 API 检查",
    "os.system": "禁止在判题沙盒内执行系统命令",
    "subprocess": "禁止在判题沙盒内启动子进程",
    "ctypes": "禁止在判题沙盒内调用原生内存接口",
    "torch.compile": "手撕模式禁止使用 torch.compile 图编译绕过手写算子",
}

#: Well-known spelling prefixes used by the curriculum's ``banned_calls`` list.
#: Maps the prefix written in the manifest to the canonical module path so the
#: scanner also catches the fully qualified spelling (``torch.nn.functional.silu``).
_KNOWN_PREFIXES = {
    "F": "torch.nn.functional",
    "nn": "torch.nn",
    "torch": "torch",
    "torch.nn": "torch.nn",
    "torch.nn.functional": "torch.nn.functional",
    "torch.nn.utils.rnn": "torch.nn.utils.rnn",
    "functools": "functools",
    "np": "numpy",
    "numpy": "numpy",
    "collections": "collections",
    "heapq": "heapq",
}

_MAX_VIOLATIONS = 20

#: Torch tensor / module methods that are exact equivalents of a banned API.
#: ``scores.topk(5)`` must be rejected exactly like ``torch.topk(scores, 5)``;
#: ``self.rms_norm(...)`` (a user helper) must NOT be rejected, therefore the
#: receiver of the method call is checked as well.
_TENSOR_METHOD_BANS = {
    "topk",
    "sort",
    "argsort",
    "argpartition",
    "softmax",
    "log_softmax",
    "rms_norm",
    "layer_norm",
    "silu",
    "gelu",
    "quantize_per_tensor",
    "quantize_per_channel",
    "pixel_unshuffle",
}


@dataclass
class Violation:
    name: str
    line: int
    col: int
    reason: str
    snippet: str = ""
    banned_by: str = "problem"  # "problem" | "sandbox"
    resolved: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "line": int(self.line),
            "col": int(self.col),
            "reason": self.reason,
            "snippet": self.snippet,
            "banned_by": self.banned_by,
            "resolved": self.resolved,
        }


@dataclass
class ScanReport:
    ok: bool
    violations: list[Violation] = field(default_factory=list)
    syntax_error: dict[str, Any] | None = None
    banned_calls: list[str] = field(default_factory=list)
    scanned_lines: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": [v.to_dict() for v in self.violations],
            "syntax_error": self.syntax_error,
            "banned_calls": list(self.banned_calls),
            "scanned_lines": self.scanned_lines,
        }


class _ImportResolver:
    """Maps local names to canonical dotted import paths."""

    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    self.aliases[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    self.aliases[root] = root
                    # ``import torch.nn as nn`` binds ``nn`` when written that way.
                    if alias.name.count(".") == 0:
                        self.aliases[alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                self.aliases[local] = f"{module}.{alias.name}" if module else alias.name

    def resolve(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = self.resolve(node.value)
            if base is None:
                return node.attr
            return f"{base}.{node.attr}"
        if isinstance(node, ast.Call):
            # ``getattr(torch, "topk")`` style dynamic attribute access.
            target = node.func
            if isinstance(target, ast.Name) and target.id == "getattr" and len(node.args) >= 2:
                arg = node.args[1]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    base = self.resolve(node.args[0]) if node.args else None
                    return f"{base}.{arg.value}" if base else arg.value
        return None


def _tail(path: str | None) -> str:
    if not path:
        return ""
    return path.rsplit(".", 1)[-1]


def _module_banned(
    banned: str,
    raw: str | None,
    canonical: str | None,
    aliases: dict[str, str] | None = None,
    user_objects: set[str] | None = None,
) -> bool:
    """Match an expression path (raw source or alias-resolved) against ``banned``.

    Dotted bans (``F.scaled_dot_product_attention``) are resolved through the
    file's import aliases and the well-known prefix table, then compared against
    the canonical dotted path — so ``self.rms_norm`` is *not* mistaken for the
    banned ``F.rms_norm`` while ``torch.nn.functional.rms_norm`` still is.
    """
    banned = banned.strip()
    if not banned:
        return False
    aliases = aliases or {}
    if "." in banned:
        prefix, _, _attribute = banned.rpartition(".")
        expanded_prefix = aliases.get(prefix) or _KNOWN_PREFIXES.get(prefix)
        expanded = f"{expanded_prefix}.{_attribute}" if expanded_prefix else None
        candidates = [path for path in (raw, canonical) if path]
        for path in candidates:
            if path == banned or path.endswith("." + banned):
                return True
            if expanded and (path == expanded or path.endswith("." + expanded)):
                return True
        # ``scores.topk(5)`` == ``torch.topk(scores, 5)``; but ``self.rms_norm()``
        # is a legitimate user helper method and must never be flagged.
        if _attribute in _TENSOR_METHOD_BANS and raw and "." in raw and _tail(raw) == _attribute:
            receiver = raw.rsplit(".", 1)[0]
            root = receiver.split(".")[0].split("[")[0]
            known_user_object = (user_objects or set()) and root in (user_objects or set())
            if receiver not in ("self", "cls", "super") and "self." not in receiver and not known_user_object:
                return True
        return False
    for path in (raw, canonical):
        if not path:
            continue
        if path == banned:
            return True
        tail = _tail(path)
        if tail == banned or tail.startswith(banned):
            return True
        if path.startswith(banned + "."):
            return True
    return False


def _import_banned(banned: str, module: str, imported_name: str | None = None) -> bool:
    banned = banned.strip()
    if not banned:
        return False
    targets = [module]
    if imported_name:
        targets.append(f"{module}.{imported_name}" if module else imported_name)
    for target in targets:
        if target == banned or target.startswith(banned + "."):
            return True
        if "." not in banned:
            tail = _tail(target)
            if tail == banned or tail.startswith(banned):
                return True
    return False


def _snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()[:160]
    return ""


def scan_code(
    code: str,
    banned_calls: Iterable[str] | None = None,
    *,
    problem_id: str = "",
    include_sandbox_rules: bool = True,
) -> ScanReport:
    """Statically scan ``code`` and return a :class:`ScanReport`."""
    banned_list = [str(b).strip() for b in (banned_calls or []) if str(b).strip()]
    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:  # own verdict, surfaced before the gates
        return ScanReport(
            ok=False,
            banned_calls=banned_list,
            scanned_lines=len(lines),
            syntax_error={
                "message": f"SyntaxError: {exc.msg}",
                "line": int(exc.lineno or 0),
                "offset": int(exc.offset or 0),
                "text": (exc.text or "").strip()[:160],
            },
        )

    resolver = _ImportResolver()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            resolver.visit(node)

    # Local classes and instances of local classes are user code, so their
    # methods (``block.rms_norm(x)``) are legitimate hand-written helpers.
    user_classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    user_objects: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(getattr(node, "value", None), ast.Call):
            func = node.value.func
            call_name = getattr(func, "id", None) or getattr(func, "attr", None)
            if call_name in user_classes:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        user_objects.add(target.id)

    violations: list[Violation] = []
    seen: set[tuple[str, int, str]] = set()

    def add(name: str, node: ast.AST, reason: str, banned_by: str, resolved: str = "") -> None:
        lineno = int(getattr(node, "lineno", 0) or 0)
        col = int(getattr(node, "col_offset", 0) or 0)
        key = (name, lineno, banned_by)
        if key in seen or len(violations) >= _MAX_VIOLATIONS:
            return
        seen.add(key)
        violations.append(
            Violation(
                name=name,
                line=lineno,
                col=col,
                reason=reason,
                snippet=_snippet(lines, lineno),
                banned_by=banned_by,
                resolved=resolved,
            )
        )

    # ---- imports ---------------------------------------------------------
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for banned in banned_list:
                    if _import_banned(banned, alias.name):
                        add(alias.name, node, f"题目禁用模块 {banned!r}（import {alias.name}）", "problem")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "__future__":
                continue
            for alias in node.names:
                for banned in banned_list:
                    if _import_banned(banned, module, alias.name):
                        add(f"{module}.{alias.name}", node, f"题目禁用 API {banned!r}", "problem")

    # ---- calls & attribute chains ---------------------------------------
    for node in ast.walk(tree):
        raw = None
        if isinstance(node, ast.Call):
            target = node.func
            try:
                raw = ast.unparse(target)
            except Exception:  # noqa: BLE001 - unparse is best effort
                raw = None
            canonical = resolver.resolve(target)
            for banned in banned_list:
                if _module_banned(banned, raw, canonical, resolver.aliases, user_objects):
                    add(raw or banned, node, f"题目禁用调用 {banned!r}", "problem", resolved=canonical or "")
            if include_sandbox_rules:
                for sandbox in SANDBOX_BANNED:
                    if _module_banned(sandbox, raw, canonical, resolver.aliases, user_objects):
                        add(raw or sandbox, node, _SANDBOX_REASONS.get(sandbox, "沙盒禁用 API"), "sandbox", resolved=canonical or "")
        elif isinstance(node, ast.Attribute):
            try:
                raw = ast.unparse(node)
            except Exception:  # noqa: BLE001
                raw = None
            canonical = resolver.resolve(node)
            for banned in banned_list:
                if "." in banned and _module_banned(banned, raw, canonical, resolver.aliases, user_objects):
                    add(raw or banned, node, f"题目禁用 API {banned!r}", "problem", resolved=canonical or "")

    ok = not violations
    return ScanReport(
        ok=ok,
        violations=violations,
        banned_calls=banned_list,
        scanned_lines=len(lines),
    )


def format_violations(report: ScanReport) -> str:
    if report.syntax_error:
        return f"SyntaxError at line {report.syntax_error['line']}: {report.syntax_error['message']}"
    if not report.violations:
        return "AST 静态扫描通过"
    parts = []
    for violation in report.violations[:6]:
        parts.append(f"L{violation.line}: {violation.name} -> {violation.reason}")
    return "命中 " + str(len(report.violations)) + " 处禁用 API: " + "; ".join(parts)
