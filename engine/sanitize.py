"""Source sanitisation for the "静默 Bug 排错" (bug-hunt) mode.

``problems/**/buggy_*.py`` intentionally carry a rich header docstring that
documents the injected root cause (for after-surrender review and for the asset
contract). The learner must **not** see that while debugging, otherwise the
exercise is trivial — therefore the CLI/Web serve a sanitised copy:

* every module / class / function docstring is stripped (they describe the bug),
* comments that obviously reveal the defect ("BUG", "根因", "注入", ...) are
  dropped,
* a neutral header states the rules of the mode.

The behavioural code itself is untouched, so the judge (which imports the raw
asset) still sees exactly the same silent bug.
"""

from __future__ import annotations

import ast
import re

_LEAK_COMMENT = re.compile(
    r"#.*(BUG|Bug|bug|根因|静默|缺陷|注入|injected|root[ _-]?cause|FAULT|fault)",
)

_HEADER = """# {problem_id} · 静默排错模式（Silent-Bug Hunt）
# 这份代码可以正常 import 并跑完前向，但存在一处深层静默语义缺陷：
# 不抛异常、常规输入下看似正确，只在特定边界 / 精度 / 掩码 / 梯度条件下出错。
# 任务：定位并修复该缺陷，然后提交四重门禁核验（限时 15 分钟）。

"""


def _docstring_line_indexes(tree: ast.AST) -> set[int]:
    """0-based line indexes occupied by docstrings (module/class/function)."""
    delete: set[int] = set()

    def drop(node: ast.AST) -> None:
        body = getattr(node, "body", None)
        if not body:
            return
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            start = int(first.lineno or 1)
            end = int(getattr(first, "end_lineno", start) or start)
            delete.update(range(start - 1, end))

    drop(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            drop(node)
    return delete


def sanitize_buggy_source(source: str, problem_id: str = "SILENT-BUG") -> str:
    """Return a learner-facing copy of a silent-bug variant."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    delete = _docstring_line_indexes(tree)
    lines = source.splitlines(keepends=True)
    kept = [
        line
        for index, line in enumerate(lines)
        if index not in delete and not _LEAK_COMMENT.search(line)
    ]
    body = "".join(kept).strip("\n")
    if not body.endswith("\n"):
        body += "\n"
    sanitized = _HEADER.format(problem_id=problem_id) + body
    try:
        ast.parse(sanitized)
    except SyntaxError:
        fallback = f"# {problem_id} · 静默排错模式：阅读实现逻辑并定位静默缺陷。\n\n" + body
        try:
            ast.parse(fallback)
            return fallback
        except SyntaxError:
            return source
    return sanitized
