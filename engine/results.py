"""Shared result scaffolding for the four-gate judge (parent and child)."""

from __future__ import annotations

from typing import Any

GATE_TITLES = {
    "gate1": "Gate 1 · AST 静态反作弊",
    "gate2": "Gate 2 · 形状与极端边界契约",
    "gate3": "Gate 3 · 数值精度与反向梯度",
    "gate4": "Gate 4 · 性能与显存账本",
}


def blank_gates() -> dict[str, dict[str, Any]]:
    return {
        "gate1": {
            "key": "gate1",
            "title": GATE_TITLES["gate1"],
            "status": "PENDING",
            "detail": "",
            "violations": [],
        },
        "gate2": {
            "key": "gate2",
            "title": GATE_TITLES["gate2"],
            "status": "PENDING",
            "detail": "",
            "cases": [],
        },
        "gate3": {
            "key": "gate3",
            "title": GATE_TITLES["gate3"],
            "status": "PENDING",
            "detail": "",
            "forward_max_abs_diff": None,
            "grad_max_abs_diff": None,
        },
        "gate4": {
            "key": "gate4",
            "title": GATE_TITLES["gate4"],
            "status": "PENDING",
            "detail": "",
            "impl_ms": None,
            "ref_ms": None,
            "speedup": None,
            "impl_peak_mb": None,
            "ref_peak_mb": None,
            "device": None,
        },
    }


def blank_result(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = payload or {}
    return {
        "problem_id": payload.get("problem_id", "UNKNOWN"),
        "mode": payload.get("mode", "handcraft"),
        "variant": payload.get("variant"),
        "verdict": None,
        "gates": blank_gates(),
        "case_results": [],
        "max_abs_diff": None,
        "grad_max_abs_diff": None,
        "error_summary": None,
        "environment": {},
        "compute_elapsed_sec": 0.0,
    }
