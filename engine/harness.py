"""Shared four-gate judging harness.

Every ``problems/<id>_<slug>/test_suite.py`` implements a tiny declarative
protocol; this module owns all of the messy work (deterministic seeds, shape
contract comparison, forward precision, autograd gradient comparison, timing).

--------------------------------------------------------------------------
test_suite.py REQUIRED API
--------------------------------------------------------------------------
    PROBLEM_ID: str
        Must equal the curriculum problem id (e.g. ``"T1-03"``).

    CASE_SPECS: Sequence[CaseSpec]
        At least 4 cases, and the four ``kind`` values
        ``"normal"``, ``"prime"``, ``"degenerate"``, ``"noncontiguous"`` must
        all be present (this is what Gate 2 enforces structurally).

    def make_inputs(case: CaseSpec) -> dict[str, Any]
        Pure function of ``case.seed``. MUST be deterministic across calls
        (use ``rng(case.seed)`` for every random draw). Float tensors that must
        receive gradients must be created fresh with ``requires_grad_(True)``
        inside this function. Keep the returned dict small.

    def make_entry(impl, inputs: dict[str, Any]) -> Any
        Build the callable under test from the candidate module ``impl``.
        Typical body::

            module = impl.CausalGQA(**inputs["ctor"])
            return init_module(module, seed=inputs["seed"])

        ``init_module`` gives both the candidate and the reference identical
        deterministic parameters (respecting intentional all-zero inits such as
        LoRA ``lora_B``). For pure functional problems just return a namespace,
        e.g. ``return SimpleNamespace(fn=impl.apply_2d_rope)`` or return
        ``impl`` itself when the entry is a module level function.

    def forward(entry, inputs: dict[str, Any]) -> Any
        Execute the operator. May return a tensor, a tuple/list/dict of tensors
        and scalars, or plain Python data (list[int], dict, ...). The returned
        structure/dtype/shape is part of the contract and compared exactly
        against the reference.

--------------------------------------------------------------------------
test_suite.py OPTIONAL API
--------------------------------------------------------------------------
    def compare(impl_out, ref_out, case) -> dict | None
        Custom forward comparison. Return ``None`` to fall back to the default
        structural/numerical comparison, or a dict produced by
        ``compare_outputs(...)`` helpers.

    def post_check(candidate, reference, case, ctx) -> dict | None
        Extra behavioural assertions that cannot be expressed as a single
        forward comparison (e.g. "packed uint8 weight is exactly half the
        bytes"). ``ctx`` = ``{"inputs", "entry", "out",
        "ref_inputs", "ref_entry", "ref_out"}``. Return
        ``{"ok": bool, "detail": str, "stage": "shape"|"numerical"}``.

    def benchmark_inputs(case) -> dict[str, Any]
        Optional inputs for Gate 4 (defaults to ``make_inputs`` of the
        ``normal`` case).

--------------------------------------------------------------------------
Result contract of :func:`run_case`
--------------------------------------------------------------------------
``stage`` is one of ``ok / shape / numerical / grad / runtime / asset``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Mapping, Sequence

import torch

CASE_KINDS = ("normal", "prime", "degenerate", "noncontiguous")

STAGE_OK = "ok"
STAGE_SHAPE = "shape"
STAGE_NUMERICAL = "numerical"
STAGE_GRAD = "grad"
STAGE_RUNTIME = "runtime"
STAGE_ASSET = "asset"

_MAX_DETAIL = 900


# ---------------------------------------------------------------------------
# declarative case description
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CaseSpec:
    """One deterministic probe case."""

    name: str
    kind: str
    seed: int
    rtol: float = 1e-4
    atol: float = 1e-5
    requires_grad: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in CASE_KINDS:
            raise ValueError(f"case {self.name!r}: kind must be one of {CASE_KINDS}, got {self.kind!r}")
        if not self.name:
            raise ValueError("case name must not be empty")
        if self.rtol < 0 or self.atol < 0:
            raise ValueError(f"case {self.name!r}: tolerances must be non-negative")


# ---------------------------------------------------------------------------
# deterministic helpers (for problem authors)
# ---------------------------------------------------------------------------
def rng(seed: int) -> torch.Generator:
    """Deterministic CPU generator: every random draw must go through this."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) % (2**31 - 1))
    return generator


def randn(shape: Sequence[int], seed: int, *, scale: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (torch.randn(tuple(shape), generator=rng(seed), dtype=torch.float32) * scale).to(dtype)


def rand(shape: Sequence[int], seed: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.rand(tuple(shape), generator=rng(seed), dtype=torch.float32).to(dtype)


def init_module(module: torch.nn.Module, seed: int, *, preserve_zeros: bool = True) -> torch.nn.Module:
    """Deterministically initialise every parameter of ``module``.

    The same seed gives bit-identical parameters for the candidate and for the
    reference implementation, which is required for gradient comparison. When
    ``preserve_zeros`` is True parameters that are dominated by zeros (LoRA's
    intentionally zero-initialised ``lora_B``) are left untouched so their
    semantic (identity at step 0) is not destroyed.
    """
    generator = rng(int(seed) + 7919)
    with torch.no_grad():
        for _name, param in sorted(module.named_parameters(), key=lambda item: item[0]):
            if param.numel() == 0:
                continue
            if preserve_zeros and torch.count_nonzero(param) == 0:
                continue
            values = torch.randn(tuple(param.shape), generator=generator, dtype=torch.float32)
            if param.dim() >= 2:
                values = values * 0.15
            else:
                values = 1.0 + 0.15 * values
            param.copy_(values.to(dtype=param.dtype))
        for _name, buffer in sorted(module.named_buffers(), key=lambda item: item[0]):
            if buffer.is_floating_point() and buffer.numel() and torch.isnan(buffer).any():
                buffer.zero_()
    return module


def load_module_from_path(path: str | Path, module_name: str | None = None) -> ModuleType:
    """Import a ``.py`` file under a unique module name (no sys.path pollution)."""
    file_path = Path(path).resolve()
    name = module_name or f"hclk_asset_{file_path.stem}_{abs(hash(str(file_path))) % 100000}"
    spec = importlib.util.spec_from_file_location(name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {file_path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def load_sibling(module_file: str | Path, sibling: str) -> ModuleType:
    """Load ``reference.py`` (or helper module) sitting next to ``test_suite.py``."""
    base = Path(module_file).resolve().parent
    target = base if sibling.endswith(".py") else base / f"{sibling}.py"
    return load_module_from_path(target)


# ---------------------------------------------------------------------------
# structural / numerical comparison
# ---------------------------------------------------------------------------
def _structure(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(int(d) for d in value.shape), str(value.dtype))
    if isinstance(value, Mapping):
        return ("dict", tuple(sorted((str(k), _structure(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_structure(v) for v in value))
    if isinstance(value, (bool, int, float, str)) or value is None:
        return ("scalar", type(value).__name__)
    return ("other", type(value).__name__)


def _shape_hint(value: Any, depth: int = 0) -> Any:
    """Human readable shape/dtype view used by the "dimension comparison" UI."""
    if depth > 4:
        return "..."
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        return {str(k): _shape_hint(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "len": len(value), "items": [_shape_hint(v, depth + 1) for v in value[:6]]}
    return {"type": type(value).__name__, "value": repr(value)[:80]}


def _flatten(value: Any, path: str = "out") -> list[tuple[str, Any]]:
    if isinstance(value, Mapping):
        leaves: list[tuple[str, Any]] = []
        for key in value:
            leaves.extend(_flatten(value[key], f"{path}.{key}"))
        return leaves
    if isinstance(value, (list, tuple)):
        leaves = []
        for index, item in enumerate(value):
            leaves.extend(_flatten(item, f"{path}[{index}]"))
        return leaves
    return [(path, value)]


def _first_mismatch_index(mask: torch.Tensor) -> tuple[int, ...] | None:
    if not bool(mask.any()):
        return None
    flat = int(mask.flatten().nonzero()[0].item())
    return tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), mask.shape))


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (bool, int, float)) and not isinstance(value, torch.Tensor)


def _compare_leaf(path: str, impl_value: Any, ref_value: Any, rtol: float, atol: float) -> dict | None:
    """Return ``None`` when equal, otherwise a mismatch record."""
    if isinstance(ref_value, torch.Tensor):
        if not isinstance(impl_value, torch.Tensor):
            return {
                "path": path,
                "kind": "shape",
                "detail": f"{path}: expected torch.Tensor, got {type(impl_value).__name__}",
            }
        if tuple(impl_value.shape) != tuple(ref_value.shape):
            return {
                "path": path,
                "kind": "shape",
                "detail": (
                    f"{path}: shape mismatch — expected {list(ref_value.shape)} "
                    f"({ref_value.dtype}), got {list(impl_value.shape)} ({impl_value.dtype})"
                ),
                "expected": {"shape": list(ref_value.shape), "dtype": str(ref_value.dtype)},
                "actual": {"shape": list(impl_value.shape), "dtype": str(impl_value.dtype)},
            }
        if impl_value.dtype != ref_value.dtype:
            return {
                "path": path,
                "kind": "shape",
                "detail": f"{path}: dtype mismatch — expected {ref_value.dtype}, got {impl_value.dtype}",
                "expected": {"shape": list(ref_value.shape), "dtype": str(ref_value.dtype)},
                "actual": {"shape": list(impl_value.shape), "dtype": str(impl_value.dtype)},
            }
        impl64 = impl_value.detach().to(torch.float64)
        ref64 = ref_value.detach().to(torch.float64)
        both_finite = torch.isfinite(impl64) & torch.isfinite(ref64)
        # NaN vs NaN is considered aligned (both implementations diverged the same way)
        both_nan = torch.isnan(impl64) & torch.isnan(ref64)
        both_same_inf = torch.isinf(impl64) & torch.isinf(ref64) & (impl64 == ref64)
        diff_all = (impl64 - ref64).abs()
        finite_diff = torch.where(both_finite, diff_all, torch.zeros_like(diff_all))
        tolerance = atol + rtol * ref64.abs()
        # A candidate that emits NaN/Inf where the reference is finite (or vice versa)
        # MUST fail: those positions have finite_diff == 0 after masking, so they have
        # to be detected explicitly.
        bad_finite = both_finite & (finite_diff > tolerance)
        bad_nonfinite = (~both_finite) & ~both_nan & ~both_same_inf
        bad = bad_finite | bad_nonfinite
        if bool(bad.any()):
            index = _first_mismatch_index(bad)
            absdiff = torch.where(torch.isfinite(diff_all), diff_all, torch.full_like(diff_all, float("inf")))
            max_abs = float(absdiff[bad].max().item())
            nonfinite = int((~torch.isfinite(impl64)).sum().item())
            origin = "non-finite values (NaN/Inf)" if nonfinite else "values outside tolerance"
            return {
                "path": path,
                "kind": "numerical",
                "detail": (
                    f"{path}: {origin} — max_abs_diff={max_abs:.6g} "
                    f"(rtol={rtol:g}, atol={atol:g}) first_bad_index={index}"
                ),
                "max_abs_diff": max_abs,
                "first_bad_index": list(index) if index else None,
            }
        return None

    if isinstance(ref_value, (bool, str)) or ref_value is None:
        if impl_value != ref_value or type(impl_value) is not type(ref_value):
            return {
                "path": path,
                "kind": "numerical",
                "detail": f"{path}: expected {ref_value!r}, got {impl_value!r}",
                "max_abs_diff": float("inf") if ref_value != impl_value else 0.0,
            }
        return None

    if _is_scalar(ref_value):
        if not _is_scalar(impl_value):
            return {"path": path, "kind": "shape", "detail": f"{path}: expected a number, got {type(impl_value).__name__}"}
        try:
            ref_num = float(ref_value)
            impl_num = float(impl_value)
        except (TypeError, ValueError):
            return {"path": path, "kind": "numerical", "detail": f"{path}: non numeric values"}
        if math.isnan(impl_num) and math.isnan(ref_num):
            return None
        diff = abs(impl_num - ref_num)
        if not (diff <= atol + rtol * abs(ref_num)):
            return {
                "path": path,
                "kind": "numerical",
                "detail": f"{path}: expected {ref_num:.6g}, got {impl_num:.6g} (diff={diff:.6g})",
                "max_abs_diff": diff,
            }
        return None

    if impl_value != ref_value:
        return {
            "path": path,
            "kind": "numerical",
            "detail": f"{path}: expected {ref_value!r}, got {impl_value!r}",
            "max_abs_diff": float("inf"),
        }
    return None


def compare_outputs(impl_out: Any, ref_out: Any, rtol: float = 1e-4, atol: float = 1e-5) -> dict:
    """Default structural + numerical comparison.

    Returns ``{"ok", "stage", "detail", "max_abs_diff", "max_rel_diff",
    "shape_expected", "shape_actual", "mismatches"}``.
    """
    structure_impl = _structure(impl_out)
    structure_ref = _structure(ref_out)
    if structure_impl != structure_ref:
        return {
            "ok": False,
            "stage": STAGE_SHAPE,
            "detail": f"output structure mismatch — expected {structure_ref!r}, got {structure_impl!r}",
            "max_abs_diff": None,
            "max_rel_diff": None,
            "shape_expected": _shape_hint(ref_out),
            "shape_actual": _shape_hint(impl_out),
            "mismatches": [],
        }

    leaves_impl = dict(_flatten(impl_out))
    leaves_ref = dict(_flatten(ref_out))
    mismatches: list[dict] = []
    for path, ref_value in leaves_ref.items():
        mismatch = _compare_leaf(path, leaves_impl.get(path), ref_value, rtol, atol)
        if mismatch:
            mismatches.append(mismatch)

    max_abs = 0.0
    max_rel = 0.0
    for _path, ref_value in leaves_ref.items():
        impl_value = leaves_impl.get(_path)
        if isinstance(ref_value, torch.Tensor) and isinstance(impl_value, torch.Tensor):
            if tuple(impl_value.shape) == tuple(ref_value.shape) and impl_value.dtype == ref_value.dtype:
                diff = (impl_value.detach().to(torch.float64) - ref_value.detach().to(torch.float64)).abs()
                diff = torch.where(torch.isfinite(diff), diff, torch.full_like(diff, float("inf")))
                if diff.numel():
                    max_abs = max(max_abs, float(diff.max().item()))
                    rel = (diff / (ref_value.detach().to(torch.float64).abs() + 1e-12)).max()
                    if torch.isfinite(rel):
                        max_rel = max(max_rel, float(rel.item()))
        elif _is_scalar(ref_value) and _is_scalar(impl_value):
            try:
                diff = abs(float(impl_value) - float(ref_value))
                if math.isfinite(diff):
                    max_abs = max(max_abs, diff)
            except (TypeError, ValueError):
                pass

    if mismatches:
        shape_problem = any(m["kind"] == "shape" for m in mismatches)
        stage = STAGE_SHAPE if shape_problem else STAGE_NUMERICAL
        heading = "shape/dtype contract violated" if shape_problem else "numerical mismatch"
        detail = f"{heading}: " + " | ".join(m["detail"] for m in mismatches[:4])
        return {
            "ok": False,
            "stage": stage,
            "detail": detail[:_MAX_DETAIL],
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "shape_expected": _shape_hint(ref_out),
            "shape_actual": _shape_hint(impl_out),
            "mismatches": mismatches[:12],
        }

    return {
        "ok": True,
        "stage": STAGE_OK,
        "detail": f"aligned: max_abs_diff={max_abs:.3g}, max_rel_diff={max_rel:.3g}",
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "shape_expected": _shape_hint(ref_out),
        "shape_actual": _shape_hint(impl_out),
        "mismatches": [],
    }


# ---------------------------------------------------------------------------
# autograd comparison
# ---------------------------------------------------------------------------
def _collect_grad_leaves(entry: Any, inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    leaves: dict[str, torch.Tensor] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor) and value.requires_grad:
            leaves[f"input:{key}"] = value
    if isinstance(entry, torch.nn.Module):
        for name, param in entry.named_parameters():
            if param.requires_grad:
                leaves[f"param:{name}"] = param
    return leaves


def _run_backward(entry: Any, inputs: Mapping[str, Any], out: Any, seed: int) -> tuple[dict[str, torch.Tensor | None], str | None]:
    leaves = _collect_grad_leaves(entry, inputs)
    candidates = [
        leaf
        for _path, value in _flatten(out)
        if isinstance(value, torch.Tensor) and value.is_floating_point() and value.requires_grad
        for leaf in (value,)
    ]
    if not candidates:
        return {}, None
    generator = rng(seed + 0x5EED)
    loss: torch.Tensor | None = None
    try:
        for tensor in candidates:
            grad_out = torch.randn(tuple(tensor.shape), generator=generator, dtype=torch.float32).to(tensor.dtype)
            term = (tensor * grad_out).sum()
            loss = term if loss is None else loss + term
        assert loss is not None
        loss.backward()
    except BaseException as exc:  # noqa: BLE001 - the message is the diagnostic
        return {}, f"{type(exc).__name__}: {exc}"
    grads: dict[str, torch.Tensor | None] = {}
    for name, tensor in leaves.items():
        grads[name] = None if tensor.grad is None else tensor.grad.detach().clone()
    return grads, None


def _compare_grad_map(
    impl_grads: Mapping[str, torch.Tensor | None],
    ref_grads: Mapping[str, torch.Tensor | None],
    rtol: float,
    atol: float,
) -> dict:
    mismatches: list[str] = []
    max_abs = 0.0
    missing = sorted(set(ref_grads) - set(impl_grads))
    extra = sorted(set(impl_grads) - set(ref_grads))
    if missing or extra:
        return {
            "ok": False,
            "stage": STAGE_SHAPE,
            "detail": f"gradient leaf set mismatch — missing={missing[:6]} extra={extra[:6]}",
            "grad_max_abs_diff": None,
        }
    for name in sorted(ref_grads):
        ref_grad = ref_grads[name]
        impl_grad = impl_grads[name]
        if ref_grad is None and impl_grad is None:
            continue
        if ref_grad is None or impl_grad is None:
            which = "candidate" if impl_grad is None else "reference"
            mismatches.append(f"{name}: {which} gradient is None (计算图断裂 / detach)")
            continue
        if tuple(impl_grad.shape) != tuple(ref_grad.shape):
            return {
                "ok": False,
                "stage": STAGE_SHAPE,
                "detail": f"{name}: grad shape mismatch — expected {list(ref_grad.shape)}, got {list(impl_grad.shape)}",
                "grad_max_abs_diff": None,
            }
        impl64 = impl_grad.to(torch.float64)
        ref64 = ref_grad.to(torch.float64)
        bad_nonfinite = ~torch.isfinite(impl64)
        if bool(bad_nonfinite.any()):
            index = _first_mismatch_index(bad_nonfinite)
            mismatches.append(f"{name}: candidate grad contains NaN/Inf at {index}")
        both_finite = torch.isfinite(impl64) & torch.isfinite(ref64)
        nonfinite_mismatch = torch.isfinite(impl64) != torch.isfinite(ref64)
        diff = torch.where(both_finite, (impl64 - ref64).abs(), torch.zeros_like(impl64))
        if diff.numel():
            max_abs = max(max_abs, float(diff.max().item()))
        bad = (both_finite & (diff > atol + rtol * ref64.abs())) | nonfinite_mismatch
        if bool(bad.any()):
            index = _first_mismatch_index(bad)
            mismatches.append(
                f"{name}: grad outside tolerance (max_abs_diff={float(diff.max().item()):.6g}, first={index})"
            )
    if mismatches:
        return {
            "ok": False,
            "stage": STAGE_GRAD,
            "detail": "gradient mismatch: " + " | ".join(mismatches[:4]),
            "grad_max_abs_diff": max_abs,
        }
    return {"ok": True, "stage": STAGE_OK, "detail": f"gradients aligned (max_abs_diff={max_abs:.3g})", "grad_max_abs_diff": max_abs}


# ---------------------------------------------------------------------------
# one case execution
# ---------------------------------------------------------------------------
def _new_result(case: CaseSpec) -> dict:
    return {
        "case": case.name,
        "kind": case.kind,
        "seed": case.seed,
        "note": case.note,
        "stage": STAGE_OK,
        "ok": False,
        "detail": "",
        "max_abs_diff": None,
        "max_rel_diff": None,
        "grad_max_abs_diff": None,
        "shape_expected": None,
        "shape_actual": None,
        "impl_ms": None,
        "ref_ms": None,
        "mismatches": [],
    }


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_inputs(suite: ModuleType, case: CaseSpec, side: str) -> dict[str, Any]:
    try:
        torch.manual_seed(case.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(case.seed)
        return suite.make_inputs(case)
    except BaseException as exc:  # noqa: BLE001
        tb = traceback.format_exc(limit=8)[-_MAX_DETAIL:]
        raise RuntimeError(f"[test_suite/make_inputs:{side}] {type(exc).__name__}: {exc}\n{tb}") from exc


def _run_side(
    module: ModuleType,
    suite: ModuleType,
    case: CaseSpec,
    inputs: dict[str, Any],
    *,
    side: str,
) -> tuple[Any, Any, float]:
    try:
        entry = suite.make_entry(module, inputs)
        _sync()
        start = time.perf_counter()
        out = suite.forward(entry, inputs)
        _sync()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return entry, out, elapsed_ms
    except BaseException as exc:  # noqa: BLE001
        tb = traceback.format_exc(limit=8)[-_MAX_DETAIL:]
        raise RuntimeError(f"[{side}] {type(exc).__name__}: {exc}\n{tb}") from exc


def run_case(
    candidate: ModuleType,
    reference: ModuleType,
    suite: ModuleType,
    case: CaseSpec,
    *,
    check_grad: bool | None = None,
) -> dict:
    """Execute one probe case and return a structured outcome dict."""
    result = _new_result(case)
    try:
        torch.manual_seed(case.seed)
        inputs = suite.make_inputs(case)
        ref_inputs = suite.make_inputs(case)
    except BaseException as exc:  # noqa: BLE001
        result.update(
            stage=STAGE_ASSET,
            detail=("test_suite.make_inputs raised:\n" + traceback.format_exc(limit=8))[-_MAX_DETAIL:],
        )
        return result

    # ---- candidate side ---------------------------------------------------
    try:
        torch.manual_seed(case.seed)
        entry, out, impl_ms = _run_side(candidate, suite, case, inputs, side="candidate")
    except BaseException as exc:  # noqa: BLE001
        message = str(exc)
        stage = STAGE_RUNTIME
        if "[reference]" in message or "[test_suite" in message:
            stage = STAGE_ASSET
        result.update(
            stage=stage,
            detail=message[:_MAX_DETAIL],
            error_type="RuntimeError",
        )
        return result
    result["impl_ms"] = impl_ms

    # ---- reference side ---------------------------------------------------
    try:
        torch.manual_seed(case.seed)
        ref_entry, ref_out, ref_ms = _run_side(reference, suite, case, ref_inputs, side="reference")
    except BaseException as exc:  # noqa: BLE001
        result.update(
            stage=STAGE_ASSET,
            detail=("reference/test_suite raised:\n" + str(exc))[:_MAX_DETAIL],
            error_type="AssetRuntimeError",
        )
        return result
    result["ref_ms"] = ref_ms

    # ---- determinism of make_inputs --------------------------------------
    if _structure(inputs) != _structure(ref_inputs):
        result.update(
            stage=STAGE_ASSET,
            detail=(
                "test_suite.make_inputs is not deterministic: candidate and reference inputs "
                f"differ in structure ({_structure(inputs)!r} vs {_structure(ref_inputs)!r})"
            ),
        )
        return result
    for key, value in inputs.items():
        ref_value = ref_inputs[key]
        if isinstance(value, torch.Tensor) and isinstance(ref_value, torch.Tensor):
            if not torch.equal(value.detach(), ref_value.detach()):
                result.update(
                    stage=STAGE_ASSET,
                    detail=f"test_suite.make_inputs is not deterministic: tensor {key!r} differs between calls",
                )
                return result

    # ---- Gate 2/3: forward contract --------------------------------------
    override = None
    custom_compare = getattr(suite, "compare", None)
    if callable(custom_compare):
        try:
            override = custom_compare(out, ref_out, case)
        except BaseException as exc:  # noqa: BLE001
            result.update(stage=STAGE_ASSET, detail=f"test_suite.compare raised {type(exc).__name__}: {exc}")
            return result
    comparison = override or compare_outputs(out, ref_out, rtol=case.rtol, atol=case.atol)
    result.update(
        {
            "max_abs_diff": comparison.get("max_abs_diff"),
            "max_rel_diff": comparison.get("max_rel_diff"),
            "shape_expected": comparison.get("shape_expected"),
            "shape_actual": comparison.get("shape_actual"),
            "mismatches": comparison.get("mismatches", []),
        }
    )
    if not comparison.get("ok", False):
        result.update(stage=comparison.get("stage", STAGE_NUMERICAL), ok=False, detail=str(comparison.get("detail", "")))
        return result

    # ---- optional behavioural assertions ---------------------------------
    post_check = getattr(suite, "post_check", None)
    if callable(post_check):
        ctx = {
            "inputs": inputs,
            "entry": entry,
            "out": out,
            "ref_inputs": ref_inputs,
            "ref_entry": ref_entry,
            "ref_out": ref_out,
        }
        try:
            extra = post_check(candidate, reference, case, ctx)
        except BaseException as exc:  # noqa: BLE001
            result.update(stage=STAGE_ASSET, detail=f"test_suite.post_check raised {type(exc).__name__}: {exc}")
            return result
        if extra and not extra.get("ok", True):
            stage = extra.get("stage", STAGE_NUMERICAL)
            result.update(stage=stage, ok=False, detail=str(extra.get("detail", "post_check failed")))
            if extra.get("max_abs_diff") is not None:
                result["max_abs_diff"] = extra["max_abs_diff"]
            if extra.get("shape_expected") is not None:
                result["shape_expected"] = extra["shape_expected"]
                result["shape_actual"] = extra.get("shape_actual")
            return result

    # ---- Gate 3: autograd ------------------------------------------------
    want_grad = case.requires_grad if check_grad is None else bool(check_grad)
    if want_grad:
        impl_grads, impl_error = _run_backward(entry, inputs, out, case.seed)
        if impl_error is not None:
            result.update(stage=STAGE_GRAD, ok=False, detail=f"候选实现反向传播失败: {impl_error}")
            return result
        ref_grads, ref_error = _run_backward(ref_entry, ref_inputs, ref_out, case.seed)
        if ref_error is not None:
            result.update(stage=STAGE_ASSET, ok=False, detail=f"reference 反向传播失败: {ref_error}")
            return result
        grad_cmp = _compare_grad_map(impl_grads, ref_grads, max(case.rtol, 2e-4), max(case.atol, 2e-5))
        result["grad_max_abs_diff"] = grad_cmp.get("grad_max_abs_diff")
        if not grad_cmp["ok"]:
            result.update(stage=grad_cmp["stage"], ok=False, detail=grad_cmp["detail"])
            return result

    result.update(stage=STAGE_OK, ok=True, detail=comparison.get("detail", "aligned"))
    return result


# ---------------------------------------------------------------------------
# Gate 4: benchmark
# ---------------------------------------------------------------------------
def benchmark(
    candidate: ModuleType,
    reference: ModuleType,
    suite: ModuleType,
    case: CaseSpec | None = None,
    *,
    repeats: int = 5,
    warmup: int = 2,
) -> dict:
    """Compare candidate vs reference latency / peak device memory."""
    case = case or _pick_case(suite, "normal")
    out: dict[str, Any] = {
        "case": case.name,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "impl_ms": None,
        "ref_ms": None,
        "speedup": None,
        "impl_peak_mb": None,
        "ref_peak_mb": None,
        "repeats": repeats,
    }

    def measure(module: ModuleType) -> tuple[float, float | None]:
        inputs = suite.make_inputs(case)
        entry = suite.make_entry(module, inputs)
        with torch.no_grad():
            for _ in range(max(1, warmup)):
                suite.forward(entry, inputs)
        _sync()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        timings: list[float] = []
        if not torch.cuda.is_available():
            import tracemalloc

            tracemalloc.start()
        try:
            for _ in range(max(1, repeats)):
                _sync()
                start = time.perf_counter()
                with torch.no_grad():
                    suite.forward(entry, inputs)
                _sync()
                timings.append((time.perf_counter() - start) * 1000.0)
        finally:
            peak_mb = None
            if torch.cuda.is_available():
                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                torch.cuda.reset_peak_memory_stats()
            else:
                import tracemalloc

                _current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mb = peak / (1024 * 1024)
        timings.sort()
        return timings[len(timings) // 2], peak_mb

    try:
        impl_ms, impl_peak = measure(candidate)
        ref_ms, ref_peak = measure(reference)
    except BaseException as exc:  # noqa: BLE001
        out["detail"] = f"benchmark failed: {type(exc).__name__}: {exc}"
        return out
    out["impl_ms"] = impl_ms
    out["ref_ms"] = ref_ms
    out["impl_peak_mb"] = impl_peak
    out["ref_peak_mb"] = ref_peak
    if impl_ms > 0:
        out["speedup"] = ref_ms / impl_ms
    return out


# ---------------------------------------------------------------------------
# suite validation / helpers
# ---------------------------------------------------------------------------
def _pick_case(suite: ModuleType, kind: str) -> CaseSpec:
    specs = list(getattr(suite, "CASE_SPECS", []))
    for spec in specs:
        if spec.kind == kind:
            return spec
    if specs:
        return specs[0]
    raise ValueError("test_suite has no CASE_SPECS")


def ordered_cases(suite: ModuleType) -> list[CaseSpec]:
    """Stable execution order: normal -> prime -> degenerate -> noncontiguous."""
    specs = list(getattr(suite, "CASE_SPECS", []))
    order = {kind: index for index, kind in enumerate(CASE_KINDS)}
    return sorted(specs, key=lambda spec: (order.get(spec.kind, 99), spec.name))


def validate_suite(
    suite: ModuleType,
    expected_problem_id: str | None = None,
    requires_grad: bool = True,
) -> list[str]:
    """Structural validation of a test_suite module. Empty list == valid."""
    issues: list[str] = []
    problem_id = getattr(suite, "PROBLEM_ID", None)
    if not isinstance(problem_id, str) or not problem_id:
        issues.append("missing PROBLEM_ID")
    elif expected_problem_id and problem_id != expected_problem_id:
        issues.append(f"PROBLEM_ID mismatch: suite says {problem_id!r}, expected {expected_problem_id!r}")
    specs = getattr(suite, "CASE_SPECS", None)
    if not isinstance(specs, (list, tuple)) or not specs:
        issues.append("missing CASE_SPECS")
    else:
        names = [getattr(spec, "name", None) for spec in specs]
        if len(set(names)) != len(names):
            issues.append("CASE_SPECS contains duplicate case names")
        kinds = {getattr(spec, "kind", None) for spec in specs}
        for required in CASE_KINDS:
            if required not in kinds:
                issues.append(f"CASE_SPECS missing required kind {required!r} (Gate 2 needs 4 kinds)")
        if len(specs) < 4:
            issues.append(f"CASE_SPECS needs >=4 cases, found {len(specs)}")
        if requires_grad and not any(getattr(spec, "requires_grad", False) for spec in specs):
            issues.append("no CASE_SPECS has requires_grad=True (Gate 3 autograd check would be skipped)")
    for name in ("make_inputs", "make_entry", "forward"):
        if not callable(getattr(suite, name, None)):
            issues.append(f"missing callable {name}()")
    return issues
