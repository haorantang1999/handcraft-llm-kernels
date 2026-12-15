"""T3-01 · 自动化测试套件：分块 Online Softmax 与 FlashAttention 在线重缩放原型。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 不物化完整 [S, S] 分数矩阵（pytest 用 torch.profiler 统计单次分配峰值验证）
  2. S 不能被 block_size 整除（S=37, block_size=16）
  3. S=1 单 Token Decode：softmax 退化为 1，输出必须等于 V
  4. block_size >= S 的单块路径（α = exp(-inf - m) = 0 的初始化）
  5. block_size = 7 这类非 2 次幂的多块循环
  6. 非连续 q/k/v 输入
  7. 输出 dtype 与输入一致
  8. 不同 block_size 数值一致（分块只影响访存，不改变数学语义）

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）；pytest 函数是给人看的独立性质测试。
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T3-01"

_CASE_CFG = {
    "normal_aligned": dict(batch=2, heads=3, seq=16, dim=8, block_size=16, noncontig=False),
    "prime_shape": dict(batch=1, heads=2, seq=37, dim=12, block_size=16, noncontig=False),
    "degenerate_single_token": dict(batch=2, heads=2, seq=1, dim=16, block_size=16, noncontig=False),
    "degenerate_block_seven": dict(batch=1, heads=2, seq=13, dim=8, block_size=7, noncontig=False),
    "degenerate_single_block": dict(batch=1, heads=1, seq=5, dim=8, block_size=64, noncontig=False),
    "noncontiguous_view": dict(batch=2, heads=2, seq=23, dim=8, block_size=8, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=30101,
        rtol=1e-4,
        atol=1e-5,
        note="B=2,H=3,S=16,D=8,block=16 单块常规路径",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=30102,
        rtol=1e-4,
        atol=1e-5,
        note="B=1,H=2,S=37,D=12,block=16：3 块且最后一块只有 5 个 key",
    ),
    CaseSpec(
        name="degenerate_single_token",
        kind="degenerate",
        seed=30103,
        rtol=1e-4,
        atol=1e-5,
        note="S=1 单 Token Decode：softmax 只有 1 个元素，输出必须逐位等于 V",
    ),
    CaseSpec(
        name="degenerate_block_seven",
        kind="degenerate",
        seed=30104,
        rtol=1e-4,
        atol=1e-5,
        note="block_size=7 非 2 次幂，S=13 拆成 7+6 两块",
    ),
    CaseSpec(
        name="degenerate_single_block",
        kind="degenerate",
        seed=30105,
        rtol=1e-4,
        atol=1e-5,
        note="block_size=64 >= S=5 单块路径：α 初值 exp(-inf-m)=0 必须正确",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=30106,
        rtol=1e-4,
        atol=1e-5,
        note="transpose(1,2) 得到的非连续 q/k/v，S=23, block=8（3 块）",
    ),
]


def _build_tensors(cfg: dict, seed: int):
    batch = int(cfg["batch"])
    heads = int(cfg["heads"])
    seq = int(cfg["seq"])
    dim = int(cfg["dim"])
    if cfg["noncontig"]:
        # 先造 [B, S, H, D] 再 transpose(1, 2)，得到非连续 view
        q = randn((batch, seq, heads, dim), seed).transpose(1, 2)
        k = randn((batch, seq, heads, dim), seed + 1).transpose(1, 2)
        v = randn((batch, seq, heads, dim), seed + 2).transpose(1, 2)
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        return q, k, v
    q = randn((batch, heads, seq, dim), seed)
    k = randn((batch, heads, seq, dim), seed + 1)
    v = randn((batch, heads, seq, dim), seed + 2)
    return q, k, v


def make_inputs(case: CaseSpec) -> dict:
    """必须是 ``case.seed`` 的纯函数：同一 case 两次调用得到逐位相同的张量。"""
    cfg = _CASE_CFG[case.name]
    q, k, v = _build_tensors(cfg, case.seed)
    return {
        "q": q,
        "k": k,
        "v": v,
        "block_size": int(cfg["block_size"]),
        "dim": int(cfg["dim"]),
        "seq": int(cfg["seq"]),
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.tiled_flash_attention_proto)


def forward(entry, inputs: dict):
    return entry.fn(inputs["q"], inputs["k"], inputs["v"], inputs["block_size"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    q = ctx["inputs"]["q"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"输出必须是 Tensor，实际 {type(out).__name__}"}
    if tuple(out.shape) != tuple(q.shape):
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 shape 必须为 {list(q.shape)}，实际 {list(out.shape)}",
        }
    if out.dtype != q.dtype:
        return {"ok": False, "stage": "shape", "detail": f"输出 dtype={out.dtype} 与输入 dtype={q.dtype} 不一致"}
    if not bool(torch.isfinite(out.float()).all()):
        return {"ok": False, "stage": "numerical", "detail": f"输出包含 NaN/Inf（case={case.name}）"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests (not candidate-vs-reference)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """独立的稠密注意力 oracle（手写 exp/sum，不使用任何 softmax 高层 API）。"""
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2)) * scale
    scores = scores - scores.max(dim=-1, keepdim=True).values
    weights = torch.exp(scores)
    return torch.matmul(weights, v.to(torch.float32)) / weights.sum(dim=-1, keepdim=True)


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_matches_dense_attention():
    """分块在线实现必须与稠密 exp/sum 注意力在 1e-5 内一致（含 S=37 尾块）。"""
    reference = _reference()
    for shape, block in (((2, 3, 16, 8), 16), ((1, 2, 37, 12), 16), ((1, 2, 13, 8), 7)):
        batch, heads, seq, dim = shape
        q = randn((batch, heads, seq, dim), 40001)
        k = randn((batch, heads, seq, dim), 40002)
        v = randn((batch, heads, seq, dim), 40003)
        out = reference.tiled_flash_attention_proto(q, k, v, block)
        expected = _dense_attention(q, k, v)
        torch.testing.assert_close(out, expected.to(out.dtype), rtol=1e-5, atol=1e-6)


def test_block_size_invariance():
    """block_size 只改变分块方式，不改变数学结果：1/5/16/64 必须一致。"""
    reference = _reference()
    q = randn((1, 2, 37, 12), 41001)
    k = randn((1, 2, 37, 12), 41002)
    v = randn((1, 2, 37, 12), 41003)
    baseline = reference.tiled_flash_attention_proto(q, k, v, 37)
    for block in (1, 5, 16, 64):
        out = reference.tiled_flash_attention_proto(q, k, v, block)
        torch.testing.assert_close(out, baseline, rtol=1e-5, atol=1e-6)


def test_single_token_decode_equals_v():
    """S=1 时 softmax 退化为 1：输出必须逐位等于 V。"""
    reference = _reference()
    q = randn((2, 2, 1, 16), 42001)
    k = randn((2, 2, 1, 16), 42002)
    v = randn((2, 2, 1, 16), 42003)
    out = reference.tiled_flash_attention_proto(q, k, v, 16)
    torch.testing.assert_close(out, v, rtol=0.0, atol=0.0)


def test_noncontiguous_matches_contiguous():
    reference = _reference()
    batch, heads, seq, dim = 2, 2, 23, 8
    q = randn((batch, seq, heads, dim), 43001).transpose(1, 2)
    k = randn((batch, seq, heads, dim), 43002).transpose(1, 2)
    v = randn((batch, seq, heads, dim), 43003).transpose(1, 2)
    assert not q.is_contiguous()
    out_nc = reference.tiled_flash_attention_proto(q, k, v, 8)
    out_c = reference.tiled_flash_attention_proto(q.contiguous(), k.contiguous(), v.contiguous(), 8)
    torch.testing.assert_close(out_nc, out_c, rtol=1e-6, atol=1e-7)


def test_output_dtype_preserved():
    reference = _reference()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        q = randn((1, 1, 8, 4), 44001, dtype=dtype)
        k = randn((1, 1, 8, 4), 44002, dtype=dtype)
        v = randn((1, 1, 8, 4), 44003, dtype=dtype)
        out = reference.tiled_flash_attention_proto(q, k, v, 4)
        assert out.dtype == dtype, f"dtype contract violated for {dtype}: got {out.dtype}"
        assert out.shape == q.shape
        assert bool(torch.isfinite(out.float()).all())


def test_does_not_materialize_full_score_matrix():
    """用 torch.profiler 统计单次分配峰值：完整 [S, S] 矩阵会超过阈值。"""
    reference = _reference()
    seq = 128
    q = randn((1, 1, seq, 8), 45001)
    k = randn((1, 1, seq, 8), 45002)
    v = randn((1, 1, seq, 8), 45003)
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        reference.tiled_flash_attention_proto(q, k, v, 16)
    peak_bytes = max(
        (int(getattr(event, "cpu_memory_usage", 0) or 0) for event in prof.events()),
        default=0,
    )
    full_matrix_bytes = seq * seq * 4
    assert peak_bytes < full_matrix_bytes // 2, (
        f"单次分配峰值 {peak_bytes} 字节，超过完整 [S,S] 矩阵 {full_matrix_bytes} 字节的一半："
        "实现疑似物化了完整注意力分数矩阵"
    )


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
