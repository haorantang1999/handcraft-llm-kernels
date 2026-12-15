"""T4-03 · 自动化测试套件：RMSNorm + 残差相加融合前向。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 一次 kernel 同时产出 out 与 h（vLLM fused_add_rmsnorm 语义）
  2. D=3584 非 2 次幂：越界 lane 置 0 且均值除以真实 D
  3. D 为 2 次幂（512）时同样正确
  4. FP16 大数值（600 量级）平方均值不得在 fp16 中溢出
  5. 全 0 输入：rsqrt(0+eps) 有限、输出全 0
  6. 非连续输入
  7. 返回值 (out, h) 的 shape / dtype 契约

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）。本机无 CUDA 时 Track 4 整体
优雅跳过（SKIPPED_CUDA），额外的 pytest 用例用纯 PyTorch 在 CPU 上复刻
kernel 的「next_power_of_2 填充 + 除以真实 D + float32 统计量」语义。
"""

import sys

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T4-03"

_CASE_CFG = {
    "normal_pow2": dict(shape=(2, 16, 512), d=512, dtype=torch.float32, scale=1.0, layout="dense"),
    "prime_cols": dict(shape=(37, 3584), d=3584, dtype=torch.float32, scale=1.0, layout="dense"),
    "degenerate_fp16_large": dict(shape=(4, 512), d=512, dtype=torch.float16, scale=600.0, layout="dense"),
    "degenerate_zero": dict(shape=(3, 1000), d=1000, dtype=torch.float32, scale=0.0, layout="dense"),
    "noncontiguous_view": dict(shape=(2, 16, 3584), d=3584, dtype=torch.float32, scale=1.0, layout="transposed"),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_pow2",
        kind="normal",
        seed=430101,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="D=512 是 2 的幂：BLOCK_SIZE==D，常规对齐形状",
    ),
    CaseSpec(
        name="prime_cols",
        kind="prime",
        seed=430202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="D=3584 非 2 次幂（BLOCK_SIZE=4096）：击穿除以 BLOCK_SIZE / 越界未置 0",
    ),
    CaseSpec(
        name="degenerate_fp16_large",
        kind="degenerate",
        seed=430303,
        rtol=2e-2,
        atol=5e-3,
        requires_grad=False,
        note="FP16 + 600 量级激活：平方和必须在 float32 中累加，否则 h^2 溢出成 Inf",
    ),
    CaseSpec(
        name="degenerate_zero",
        kind="degenerate",
        seed=430304,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全 0 输入：rsqrt(0 + eps) 必须有限，out 与 h 全 0",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=430404,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="transpose 得到的非连续 [B, S, D] 输入（禁止依赖 .view()）",
    ),
]


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def make_inputs(case: CaseSpec) -> dict:
    """确定性的用例构造器（候选侧与参考侧各调用一次，必须逐位一致）。"""
    cfg = _CASE_CFG[case.name]
    dtype = cfg["dtype"]
    scale = cfg["scale"]
    d = cfg["d"]
    device = _device()
    if cfg["layout"] == "transposed":
        # 先在设备上构造连续的 [B, D, S]，再 transpose 成非连续 [B, S, D]
        batch, seq, dim = cfg["shape"]
        base_x = randn((batch, dim, seq), case.seed, scale=scale).to(device).to(dtype)
        base_r = randn((batch, dim, seq), case.seed + 1, scale=scale).to(device).to(dtype)
        x = base_x.transpose(1, 2)
        residual = base_r.transpose(1, 2)
        assert not x.is_contiguous(), "noncontiguous 用例必须构造出非连续张量"
    elif scale == 0.0:
        x = torch.zeros(cfg["shape"], dtype=dtype, device=device)
        residual = torch.zeros(cfg["shape"], dtype=dtype, device=device)
    else:
        x = randn(cfg["shape"], case.seed, scale=scale).to(device).to(dtype)
        residual = randn(cfg["shape"], case.seed + 1, scale=scale).to(device).to(dtype)
    # gamma 用 1.0 附近的小扰动，避免参数全 1 掩盖归一化缩放错误
    weight = (1.0 + 0.15 * randn((d,), case.seed + 2)).to(device).to(dtype)
    return {"x": x, "residual": residual, "weight": weight, "eps": 1e-6}


def make_entry(impl, inputs: dict):
    return impl.triton_fused_add_rmsnorm


def forward(entry, inputs: dict):
    return entry(inputs["x"], inputs["residual"], inputs["weight"], inputs["eps"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict):
    """(out, h) 结构 / dtype / 有限性 / 残差相加契约。"""
    out = ctx["out"]
    x = ctx["inputs"]["x"]
    residual = ctx["inputs"]["residual"]
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"forward 必须返回 (out, h) 二元组，实际 {type(out).__name__}",
        }
    normed, new_residual = out[0], out[1]
    if not isinstance(normed, torch.Tensor) or not isinstance(new_residual, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": "返回值两项都必须是 torch.Tensor"}
    for label, tensor in (("out", normed), ("h", new_residual)):
        if tuple(tensor.shape) != tuple(x.shape):
            return {
                "ok": False,
                "stage": "shape",
                "detail": f"{label} shape {tuple(tensor.shape)} 与输入 shape {tuple(x.shape)} 不一致",
            }
        if tensor.dtype != x.dtype:
            return {"ok": False, "stage": "shape", "detail": f"{label} dtype={tensor.dtype} 与输入 dtype={x.dtype} 不一致"}
        if not bool(torch.isfinite(tensor.detach().to(torch.float32)).all()):
            return {"ok": False, "stage": "numerical", "detail": f"{label} 包含 NaN/Inf（数值稳定性不达标）"}
    # h 必须严格是 x + residual（fp16 下允许 1 ulp 级舍入）
    expected_h = (x.detach().to(torch.float32) + residual.detach().to(torch.float32)).to(torch.float32)
    actual_h = new_residual.detach().to(torch.float32)
    if not bool(torch.allclose(actual_h, expected_h, rtol=5e-2, atol=5e-2)):
        return {"ok": False, "stage": "numerical", "detail": "第二个返回值必须严格等于 x + residual"}
    return None


# ---------------------------------------------------------------------------
# pytest: 纯 PyTorch oracle（CPU 可跑的独立性质测试，不 import reference）
# ---------------------------------------------------------------------------
def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 2 ** (n - 1).bit_length()


def _padded_add_norm_oracle(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用纯 PyTorch 复刻 kernel 的「BLOCK 填充置 0 + 除以真实 D + fp32 统计量」语义。"""
    d = int(x.shape[-1])
    x2 = x.detach().reshape(-1, d).to(torch.float32)
    r2 = residual.detach().reshape(-1, d).to(torch.float32)
    w = weight.detach().to(torch.float32)
    h = x2 + r2
    block = _next_power_of_2(d)
    padded = torch.zeros((h.shape[0], block), dtype=torch.float32)
    padded[:, :d] = h
    sum_square = (padded * padded).sum(dim=1, keepdim=True)
    mean_square = sum_square / d  # 真实 D，而不是 block
    normed = h * torch.rsqrt(mean_square + eps) * w
    return normed, h


def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def test_problem_id_and_case_kinds():
    assert PROBLEM_ID == "T4-03"
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}
    assert not any(case.requires_grad for case in CASE_SPECS), "本题 requires_grad=False"


def test_public_api_surface():
    reference = _reference()
    assert callable(reference.triton_fused_add_rmsnorm)


def test_reference_degrades_gracefully_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("本机有 CUDA，无卡降级路径不适用")
    reference = _reference()
    with pytest.raises(RuntimeError, match="requires CUDA"):
        reference.triton_fused_add_rmsnorm(torch.zeros(4, 8), torch.zeros(4, 8), torch.ones(8))


def test_add_and_normalize_formula_matches_manual():
    d = 3584
    x = torch.randn((3, d), generator=rng(1401))
    residual = torch.randn((3, d), generator=rng(1402))
    weight = 1.0 + 0.15 * torch.randn((d,), generator=rng(1403))
    eps = 1e-6
    normed, h = _padded_add_norm_oracle(x, residual, weight, eps)
    torch.testing.assert_close(h, x + residual, rtol=1e-6, atol=1e-7)
    shifted = h * torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + eps) * weight
    torch.testing.assert_close(normed, shifted, rtol=1e-6, atol=1e-7)


def test_padded_block_division_is_observably_wrong():
    """D=3584 时若把均值除以 BLOCK_SIZE=4096，输出会系统性偏大约 6.9%。"""
    d = 3584
    block = _next_power_of_2(d)
    assert block == 4096
    x = torch.randn((2, d), generator=rng(1404))
    residual = torch.randn((2, d), generator=rng(1405))
    weight = 1.0 + 0.15 * torch.randn((d,), generator=rng(1406))
    eps = 1e-6
    h = x + residual
    padded = torch.zeros((2, block))
    padded[:, :d] = h
    sum_square = (padded * padded).sum(dim=1, keepdim=True)
    correct = h * torch.rsqrt(sum_square / d + eps) * weight
    wrong = h * torch.rsqrt(sum_square / block + eps) * weight
    ratio = (wrong / correct).mean().item()
    assert abs(ratio - (block / d) ** 0.5) < 1e-3, f"偏大比例应为 sqrt(4096/3584)≈1.069，实际 {ratio}"
    assert not torch.allclose(correct, wrong, rtol=1e-3, atol=1e-5)


def test_fp16_square_overflow_requires_float32():
    """演示 fp16 统计量的危害：|h|>256 时 h*h 溢出为 Inf。"""
    h = torch.tensor([600.0, 600.0], dtype=torch.float16) + torch.tensor([600.0, 600.0], dtype=torch.float16)
    assert bool(torch.isinf(h * h).all()), "fp16 平方必须溢出，才能证明 fp32 累加的必要性"
    h32 = h.to(torch.float32)
    assert bool(torch.isfinite(h32 * h32).all())
    # fp32 统计量下归一化结果有限且量级合理
    normed = h32 * torch.rsqrt((h32 * h32).mean() + 1e-6)
    assert bool(torch.isfinite(normed).all())
    torch.testing.assert_close(normed.abs().mean(), torch.tensor(1.0), rtol=1e-5, atol=1e-5)


def test_zero_input_produces_zero_with_finite_eps():
    d = 1000
    x = torch.zeros((3, d))
    residual = torch.zeros((3, d))
    weight = torch.ones(d)
    normed, h = _padded_add_norm_oracle(x, residual, weight, 1e-6)
    assert bool(torch.isfinite(normed).all())
    torch.testing.assert_close(normed, torch.zeros_like(normed))
    torch.testing.assert_close(h, torch.zeros_like(h))


def test_noncontiguous_input_matches_contiguous():
    batch, seq, d = 2, 16, 3584
    base_x = torch.randn((batch, d, seq), generator=rng(1407))
    base_r = torch.randn((batch, d, seq), generator=rng(1408))
    x = base_x.transpose(1, 2)
    residual = base_r.transpose(1, 2)
    weight = 1.0 + 0.15 * torch.randn((d,), generator=rng(1409))
    assert not x.is_contiguous()
    got = _padded_add_norm_oracle(x, residual, weight, 1e-6)
    expected = _padded_add_norm_oracle(x.contiguous(), residual.contiguous(), weight, 1e-6)
    torch.testing.assert_close(got[0], expected[0], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(got[1], expected[1], rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# pytest: GPU 环境下的全量自洽检查（无卡自动 skip，算 pass）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference 在 case={case.name} 失败: {outcome['detail']}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_buggy_variants_are_caught_by_suite():
    reference = _reference()
    for variant in (1, 2):
        buggy = load_sibling(__file__, f"buggy_{variant}")
        outcomes = [run_case(buggy, reference, _suite(), case) for case in CASE_SPECS]
        assert any(not item["ok"] for item in outcomes), f"buggy_{variant} 未被任何用例抓住"


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
