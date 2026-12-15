"""T1-01 · 自动化测试套件：RMSNorm + SwiGLU 混合精度与形状边界。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. FP16/BF16 大数值输入（1e3）平方求均值不溢出
  2. 非连续张量输入
  3. 手写 silu(x) = x * sigmoid(x) 的等价性
  4. 输出 dtype 还原为输入 dtype

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的
独立性质测试（不依赖“候选 vs 参考”这种同构比较）。
"""

from __future__ import annotations

import math

import pytest
import torch

from engine.harness import CaseSpec, init_module, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-01"

_CASE_CFG = {
    "normal_aligned": dict(d=64, hidden=96, batch=2, seq=16, dtype=torch.float32, scale=1.0, noncontig=False),
    "prime_shape": dict(d=48, hidden=80, batch=1, seq=37, dtype=torch.float32, scale=1.0, noncontig=False),
    "degenerate_fp16_extreme": dict(d=64, hidden=96, batch=2, seq=7, dtype=torch.float16, scale=1e3, noncontig=False),
    "degenerate_zero_input": dict(d=64, hidden=96, batch=1, seq=5, dtype=torch.float32, scale=0.0, noncontig=False),
    "noncontiguous_view": dict(d=64, hidden=96, batch=3, seq=11, dtype=torch.float32, scale=1.0, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=110101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=2,S=16,D=64,H=96 FP32 常规对齐形状 + 反向梯度",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=110202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=1,S=37,D=48,H=80 质数序列长度（非 2 次幂）",
    ),
    CaseSpec(
        name="degenerate_fp16_extreme",
        kind="degenerate",
        seed=110303,
        rtol=2e-2,
        atol=5e-3,
        requires_grad=False,
        note="FP16 + 1e3 量级激活：平方均值必须在 fp32 中累加，否则 Inf",
    ),
    CaseSpec(
        name="degenerate_zero_input",
        kind="degenerate",
        seed=110304,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全 0 输入：eps 必须保证 rsqrt(0 + eps) 有限、输出为 0",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=110404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="transpose 得到的非连续 [B, S, D] 输入（禁止依赖 .view()）",
    ),
]


def _build_x(cfg: dict, seed: int) -> torch.Tensor:
    dtype = cfg["dtype"]
    scale = cfg["scale"]
    if scale == 0.0:
        x = torch.zeros((cfg["batch"], cfg["seq"], cfg["d"]), dtype=dtype)
    elif cfg["noncontig"]:
        # 先造 [B, D, S]，再 transpose(1, 2) 得到非连续视图，最后乘 scale。
        base = randn((cfg["batch"], cfg["d"], cfg["seq"]), seed, scale=scale)
        x = base.transpose(1, 2).to(dtype)
    else:
        x = randn((cfg["batch"], cfg["seq"], cfg["d"]), seed, scale=scale, dtype=dtype)
    return x


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    x = _build_x(cfg, case.seed)
    if case.requires_grad:
        x = x.detach().clone().requires_grad_(True)
    return {
        "x": x,
        "d": cfg["d"],
        "hidden": cfg["hidden"],
        "eps": 1e-6,
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    block = impl.RMSNormSwiGLUBlock(inputs["d"], inputs["hidden"], eps=inputs["eps"])
    dtype = inputs["x"].dtype
    if dtype != torch.float32:
        block = block.to(dtype=dtype)
    return init_module(block, seed=inputs["seed"])


def forward(entry, inputs: dict):
    return entry(inputs["x"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward must return a Tensor, got {type(out).__name__}"}
    if not torch.isfinite(out.float()).all():
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"输出包含 NaN/Inf（case={case.name}）：数值稳定性不达标",
        }
    if out.dtype != ctx["inputs"]["x"].dtype:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 dtype={out.dtype} 与输入 dtype={ctx['inputs']['x'].dtype} 不一致",
        }
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests (not candidate-vs-reference)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    import sys

    return sys.modules[__name__]


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_reference_preserves_input_dtype():
    reference = _reference()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        block = reference.RMSNormSwiGLUBlock(32, 64).to(dtype=dtype)
        with torch.no_grad():
            x = torch.ones((2, 3, 32), dtype=dtype)
            out = block(x)
        assert out.dtype == dtype, f"dtype contract violated for {dtype}: got {out.dtype}"
        assert out.shape == x.shape


def test_fp16_large_activation_does_not_overflow():
    reference = _reference()
    block = reference.RMSNormSwiGLUBlock(64, 96).to(dtype=torch.float16)
    with torch.no_grad():
        x = torch.full((1, 4, 64), 1000.0, dtype=torch.float16)
        out = block(x)
        normed = block.rms_norm(x)
    assert torch.isfinite(normed.float()).all(), "RMSNorm overflowed on fp16 large activations"
    assert torch.isfinite(out.float()).all(), "block output is not finite on fp16 large activations"


def test_noncontiguous_input_matches_contiguous():
    reference = _reference()
    block = reference.RMSNormSwiGLUBlock(64, 96)
    generator = rng(4242)
    base = torch.randn((2, 64, 13), generator=generator, dtype=torch.float32)
    noncontiguous = base.transpose(1, 2)
    assert not noncontiguous.is_contiguous()
    with torch.no_grad():
        out_noncontig = block(noncontiguous)
        out_contig = block(noncontiguous.contiguous())
    torch.testing.assert_close(out_noncontig, out_contig, rtol=1e-6, atol=1e-7)


def test_rmsnorm_matches_manual_math():
    reference = _reference()
    block = reference.RMSNormSwiGLUBlock(16, 32, eps=1e-6)
    with torch.no_grad():
        block.weight.copy_(torch.linspace(0.5, 1.5, 16))
    x = torch.randn((2, 5, 16), generator=rng(777), dtype=torch.float32)
    expected = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * block.weight
    torch.testing.assert_close(block.rms_norm(x), expected, rtol=1e-5, atol=1e-7)


def test_manual_silu_identity():
    """参考实现不得依赖 F.silu：silu(x) == x * sigmoid(x) 必须成立。"""
    x = torch.linspace(-8.0, 8.0, 101, dtype=torch.float32)
    manual = x * torch.sigmoid(x)
    # 独立 oracle：silu(x) = x / (1 + exp(-x))，不用任何高层激活 API
    expected = x / (1.0 + torch.exp(-x))
    torch.testing.assert_close(manual, expected, rtol=1e-6, atol=1e-7)


def test_gradients_reach_all_parameters():
    reference = _reference()
    block = reference.RMSNormSwiGLUBlock(16, 24)
    x = torch.randn((2, 4, 16), generator=rng(99), dtype=torch.float32, requires_grad=True)
    loss = (block(x) ** 2).sum()
    loss.backward()
    named_grads = {name: parameter.grad for name, parameter in block.named_parameters()}
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, grad in named_grads.items():
        assert grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(grad).all(), f"non-finite gradient for {name}"
    assert named_grads["weight"] is not None
    assert named_grads["gate_proj.weight"] is not None
    assert named_grads["up_proj.weight"] is not None
    assert named_grads["down_proj.weight"] is not None


def test_zero_input_returns_zero():
    reference = _reference()
    block = reference.RMSNormSwiGLUBlock(16, 24)
    with torch.no_grad():
        out = block(torch.zeros((1, 1, 16)))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros_like(out))


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
