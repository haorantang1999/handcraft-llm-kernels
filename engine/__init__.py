"""handcraft-llm-kernels judging engine.

The engine deliberately never imports user submitted code in-process: every
submission is executed in a short-lived child process (see ``engine.worker``)
by :mod:`engine.judge_runner`.
"""

from __future__ import annotations

from . import wincompat

# Must run before anything imports torch: torch calls platform.machine() while
# loading its DLLs, and CPython's platform module uses WMI (can hang on a
# wedged winmgmt service, turning every judge into a spurious TIMEOUT).
wincompat.install()

__version__ = "0.1.0"

#: Verdicts that mean "the candidate failed for a *behavioural* reason".
FAILED_VERDICTS = (
    "FORBIDDEN_API",
    "SHAPE_ERROR",
    "NUMERICAL_FAIL",
    "GRAD_FAIL",
    "RUNTIME_ERROR",
    "TIMEOUT",
)

#: Verdicts a silent-bug variant is allowed to produce (it must fail at a
#: semantic gate, never because of a crash / syntax problem / forbidden API).
SILENT_BUG_VERDICTS = ("SHAPE_ERROR", "NUMERICAL_FAIL", "GRAD_FAIL")

VERDICT_LABELS = {
    "PASSED": "通过全部门禁",
    "FORBIDDEN_API": "Gate 1 · 命中禁用 API",
    "SHAPE_ERROR": "Gate 2 · 形状/边界契约不匹配",
    "NUMERICAL_FAIL": "Gate 3 · 数值精度不匹配",
    "GRAD_FAIL": "Gate 3 · 反向梯度不匹配",
    "RUNTIME_ERROR": "Gate 2 · 运行期异常",
    "TIMEOUT": "硬超时终止",
    "SKIPPED_CUDA": "需要 CUDA 环境，已优雅跳过",
    "ASSET_ERROR": "题库资产异常（test_suite/reference 不合约）",
}
