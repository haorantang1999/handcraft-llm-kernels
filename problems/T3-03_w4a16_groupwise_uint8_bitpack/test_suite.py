"""T3-03 · 自动化测试套件：W4A16 group-wise 非对称 Int4 量化与 uint8 位打包。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 非对称量化到无符号 [0, 15]（min -> 0、max -> 15，误差 ≤ 1 个量化步长）
  2. 相邻两个 Int4 通过 ``<< 4`` / ``|`` 打包进一个 uint8，显存体积严格减半
  3. 解包用 ``& 0x0F`` / ``>> 4`` 还原，并与 FP16 原始权重核验误差上限
  4. K 不能被 32 整除但能被 2 与 group_size 整除（K=48, group_size=16）
  5. 全 0 权重：scale 用 eps 兜底，不得出现 NaN/Inf
  6. 值域极值 ±8：clamp 后 q 仍落在 [0, 15]，反量化误差 ≤ 1 个量化步长
  7. 非连续（transpose 得到）权重必须支持
  8. 量化不构建 autograd 图（requires_grad=False 语义）

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数是给人看的
独立性质测试（断言精确期望值，而不是简单的"候选 vs 参考"）。
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, rand, randn, rng, run_case

PROBLEM_ID = "T3-03"

#: 每个用例的确定性输入配方（shape/dtype 由 case.name 唯一决定）。
_CASE_CFG = {
    "normal_aligned": dict(n=8, k=64, group_size=32, dtype=torch.float32, kind="randn", scale=1.0),
    "prime_fp16_nonaligned": dict(n=3, k=48, group_size=16, dtype=torch.float16, kind="randn", scale=1.0),
    "degenerate_zero_weight": dict(n=2, k=64, group_size=32, dtype=torch.float32, kind="zero", scale=0.0),
    "degenerate_extreme_range": dict(n=2, k=64, group_size=32, dtype=torch.float32, kind="extreme", scale=8.0),
    "noncontiguous_weight": dict(n=4, k=64, group_size=32, dtype=torch.float32, kind="noncontig", scale=1.0),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=330101,
        rtol=1e-5,
        atol=1e-5,
        requires_grad=False,
        note="N=8,K=64,group_size=32 FP32 常规对齐形状：非对称量化 + 双 Int4 打包/解包全链路",
    ),
    CaseSpec(
        name="prime_fp16_nonaligned",
        kind="prime",
        seed=330202,
        rtol=1e-5,
        atol=1e-5,
        requires_grad=False,
        note="N=3,K=48,group_size=16：K 不是 32 的倍数、N 为奇数，FP16 输入下 group 索引不得错位",
    ),
    CaseSpec(
        name="degenerate_zero_weight",
        kind="degenerate",
        seed=330303,
        rtol=1e-6,
        atol=1e-8,
        requires_grad=False,
        note="全 0 权重：scale 必须用 eps 兜底，q=0/zero=0 且反量化为 0（不得 NaN/Inf）",
    ),
    CaseSpec(
        name="degenerate_extreme_range",
        kind="degenerate",
        seed=330304,
        rtol=1e-5,
        atol=1e-5,
        requires_grad=False,
        note="值域极值 ±8：round/clamp 后 q ∈ [0,15]，反量化误差 ≤ 1 个量化步长",
    ),
    CaseSpec(
        name="noncontiguous_weight",
        kind="noncontiguous",
        seed=330404,
        rtol=1e-5,
        atol=1e-5,
        requires_grad=False,
        note="transpose 得到的非连续 [N, K] 权重（禁止依赖 .view()）",
    ),
]


def _build_weight(cfg: dict, seed: int) -> torch.Tensor:
    """按配方构造确定性权重；非连续用例显式断言 stride 布局。"""
    n_rows, k_dim, group_size = cfg["n"], cfg["k"], cfg["group_size"]
    dtype = cfg["dtype"]
    kind = cfg["kind"]

    if kind == "zero":
        return torch.zeros((n_rows, k_dim), dtype=dtype)

    if kind == "extreme":
        # 主体落在 [-2, 2]，再给每个 group 注入 +8 极值与 -8/-5 极值：
        # 这样每个 group 的 min/max 都被撑满（zero-point 是整数且跨越 0 附近的边界），
        # 同时偶数行/奇数行的负端不同，覆盖非对称值域。
        weight = rand((n_rows, k_dim), seed) * 4.0 - 2.0
        for row in range(n_rows):
            for group_index in range(k_dim // group_size):
                base = group_index * group_size
                weight[row, base] = 8.0
                weight[row, base + 1] = -8.0 if row % 2 == 0 else -5.0
        return weight.to(dtype)

    if kind == "noncontig":
        # 先造连续 [K, N] 再 transpose(0,1) -> [N, K] 非连续视图。
        base = randn((k_dim, n_rows), seed, scale=cfg["scale"])
        weight = base.transpose(0, 1)
        assert not weight.is_contiguous(), "noncontiguous 用例必须传入非连续张量"
        return weight

    return randn((n_rows, k_dim), seed, scale=cfg["scale"], dtype=dtype)


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    weight = _build_weight(cfg, case.seed)
    return {
        "weight": weight,
        "group_size": cfg["group_size"],
        "n": cfg["n"],
        "k": cfg["k"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(
        pack=impl.pack_int4_weights,
        unpack=impl.unpack_and_dequant_int4,
    )


def forward(entry, inputs: dict):
    packed, scales, zeros = entry.pack(inputs["weight"], inputs["group_size"])
    dequant = entry.unpack(packed, scales, zeros, inputs["group_size"])
    return {"packed": packed, "scales": scales, "zeros": zeros, "dequant": dequant}


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    """行为性断言：显存严格减半、dtype/值域契约、往返误差上界。"""
    inputs = ctx["inputs"]
    out = ctx["out"]
    weight = inputs["weight"]
    group_size = int(inputs["group_size"])
    n_rows, k_dim = int(weight.shape[0]), int(weight.shape[1])
    num_groups = k_dim // group_size

    if not isinstance(out, dict):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 dict，收到 {type(out).__name__}"}
    for key in ("packed", "scales", "zeros", "dequant"):
        if key not in out:
            return {"ok": False, "stage": "shape", "detail": f"forward 返回值缺少键 {key!r}"}
    packed, scales, zeros, dequant = out["packed"], out["scales"], out["zeros"], out["dequant"]

    # (1) 显存账本：打包后元素个数必须恰好是权重元素个数的一半。
    expected_packed = weight.numel() // 2
    if packed.numel() != expected_packed:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"packed_qweight 元素数 {packed.numel()} != weight.numel()//2 = {expected_packed}（显存未严格减半）",
        }
    if packed.dtype != torch.uint8:
        return {"ok": False, "stage": "shape", "detail": f"packed_qweight dtype 必须是 torch.uint8，收到 {packed.dtype}"}
    if tuple(packed.shape) != (n_rows, k_dim // 2):
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"packed_qweight shape 应为 {(n_rows, k_dim // 2)}，收到 {tuple(packed.shape)}",
        }

    # (2) per-group 参数表契约。
    expected_group_shape = (n_rows, num_groups)
    if tuple(scales.shape) != expected_group_shape or tuple(zeros.shape) != expected_group_shape:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"scales/zeros shape 应为 {expected_group_shape}，收到 {tuple(scales.shape)} / {tuple(zeros.shape)}",
        }
    if scales.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"scales dtype 必须是 torch.float32，收到 {scales.dtype}"}
    if zeros.dtype != torch.int8:
        return {"ok": False, "stage": "shape", "detail": f"zeros dtype 必须是 torch.int8，收到 {zeros.dtype}"}

    # (3) scale 必须严格为正（eps 兜底），zero-point 必须落在无符号 Int4 合法域。
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        return {"ok": False, "stage": "numerical", "detail": "scales 必须有限且严格大于 0（全 0 group 用 eps 兜底）"}
    if int(zeros.min()) < 0 or int(zeros.max()) > 15:
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"zeros 必须落在 [0, 15]（无符号 Int4 表示域），收到 [{int(zeros.min())}, {int(zeros.max())}]",
        }

    # (4) 反量化结果契约。
    if tuple(dequant.shape) != (n_rows, k_dim):
        return {"ok": False, "stage": "shape", "detail": f"dequant shape 应为 {(n_rows, k_dim)}，收到 {tuple(dequant.shape)}"}
    if dequant.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"dequant dtype 必须是 torch.float32，收到 {dequant.dtype}"}
    if not bool(torch.isfinite(dequant).all()):
        return {"ok": False, "stage": "numerical", "detail": "dequant 包含 NaN/Inf"}

    # (5) 往返误差上界：每个元素误差不得超过 1.05 个本 group 量化步长。
    step = scales.detach().to(torch.float64).repeat_interleave(group_size, dim=1)
    error = (dequant.detach().to(torch.float64) - weight.detach().to(torch.float64)).abs()
    if bool((error > 1.05 * step + 1e-6).any()):
        return {
            "ok": False,
            "stage": "numerical",
            "detail": (
                f"反量化往返误差 {float(error.max().item()):.6g} 超过 1 个量化步长 {float(step.max().item()):.6g}"
                "（非对称量化的 min/max 映射或 zero-point 计算有误）"
            ),
            "max_abs_diff": float(error.max().item()),
        }
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_packed_layout_even_low_odd_high():
    """精确验证打包顺序：偶数下标 -> 低 4 位，奇数下标 -> 高 4 位。"""
    reference = _reference()
    even_ones = torch.tensor([[1.0, 0.0] * 32], dtype=torch.float32)  # [1, 64]
    packed, scales, zeros = reference.pack_int4_weights(even_ones, group_size=64)
    assert tuple(packed.shape) == (1, 32)
    assert int(zeros[0, 0]) == 0
    assert bool((packed == 0x0F).all()), f"偶数下标应为低 4 位 0x0F，实际 {packed.flatten()[:8].tolist()}"

    odd_ones = torch.tensor([[0.0, 1.0] * 32], dtype=torch.float32)
    packed_odd, _scales_odd, _zeros_odd = reference.pack_int4_weights(odd_ones, group_size=64)
    assert bool((packed_odd == 0xF0).all()), f"奇数下标应为高 4 位 0xF0，实际 {packed_odd.flatten()[:8].tolist()}"


def test_unpack_matches_manual_dequant():
    """给定 packed=0x0F、scale=1/15、zero=0，手动核对反量化结果。"""
    reference = _reference()
    packed = torch.full((1, 32), 0x0F, dtype=torch.uint8)
    scale_value = 1.0 / 15.0
    scales = torch.full((1, 1), scale_value, dtype=torch.float32)
    zeros = torch.zeros((1, 1), dtype=torch.int8)
    dequant = reference.unpack_and_dequant_int4(packed, scales, zeros, group_size=64)
    assert tuple(dequant.shape) == (1, 64)
    assert dequant.dtype == torch.float32
    expected = torch.zeros((1, 64), dtype=torch.float32)
    expected[:, 0::2] = 15.0 * scale_value
    expected[:, 1::2] = 0.0
    torch.testing.assert_close(dequant, expected, rtol=1e-6, atol=1e-8)


def test_zero_weight_is_all_zero_and_finite():
    """全 0 权重：scale 用 eps 兜底，q=0、zero=0、反量化为 0，且不得 NaN/Inf。"""
    reference = _reference()
    weight = torch.zeros((2, 64), dtype=torch.float32)
    packed, scales, zeros = reference.pack_int4_weights(weight, group_size=32)
    assert bool((packed == 0).all())
    assert bool(torch.isfinite(scales).all()) and bool((scales > 0).all())
    assert bool((zeros == 0).all())
    dequant = reference.unpack_and_dequant_int4(packed, scales, zeros, group_size=32)
    assert bool(torch.isfinite(dequant).all())
    torch.testing.assert_close(dequant, torch.zeros_like(dequant), rtol=0.0, atol=1e-12)


def test_extreme_range_roundtrip_error_within_one_step():
    """值域极值 ±8：码字仍落在 [0,15]，往返误差不超过 1 个量化步长。"""
    reference = _reference()
    generator = rng(2468)
    weight = torch.rand((2, 64), generator=generator, dtype=torch.float32) * 16.0 - 8.0
    packed, scales, zeros = reference.pack_int4_weights(weight, group_size=32)
    dequant = reference.unpack_and_dequant_int4(packed, scales, zeros, group_size=32)
    assert bool(torch.isfinite(dequant).all())
    assert int(zeros.min()) >= 0 and int(zeros.max()) <= 15

    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack((low, high), dim=-1).reshape(2, 64)
    assert int(codes.min()) >= 0 and int(codes.max()) <= 15

    step = float(scales.max().item())
    max_error = float((dequant - weight).abs().max().item())
    assert max_error <= 1.05 * step, f"往返误差 {max_error:.6g} 超过 1 个量化步长 {step:.6g}"


def test_float16_weight_dtype_contract():
    """FP16 输入 -> packed uint8 / scales fp32 / zeros int8 / dequant fp32，误差有界。"""
    reference = _reference()
    weight = (torch.rand((2, 48), generator=rng(1357), dtype=torch.float32) * 2.0 - 1.0).to(torch.float16)
    packed, scales, zeros = reference.pack_int4_weights(weight, group_size=16)
    assert packed.dtype == torch.uint8
    assert scales.dtype == torch.float32
    assert zeros.dtype == torch.int8
    assert tuple(packed.shape) == (2, 24)
    assert tuple(scales.shape) == (2, 3)
    dequant = reference.unpack_and_dequant_int4(packed, scales, zeros, group_size=16)
    assert dequant.dtype == torch.float32
    assert tuple(dequant.shape) == (2, 48)
    max_error = float((dequant - weight.float()).abs().max().item())
    assert max_error <= 1.05 * float(scales.max().item())


def test_noncontiguous_weight_matches_contiguous():
    """非连续输入必须与连续输入逐位一致。"""
    reference = _reference()
    base = torch.randn((64, 4), generator=rng(97531), dtype=torch.float32)
    weight = base.transpose(0, 1)
    assert not weight.is_contiguous()

    packed_nc, scales_nc, zeros_nc = reference.pack_int4_weights(weight, group_size=32)
    packed_c, scales_c, zeros_c = reference.pack_int4_weights(weight.contiguous(), group_size=32)
    assert torch.equal(packed_nc, packed_c)
    torch.testing.assert_close(scales_nc, scales_c, rtol=0.0, atol=0.0)
    assert torch.equal(zeros_nc, zeros_c)

    dequant_nc = reference.unpack_and_dequant_int4(packed_nc, scales_nc, zeros_nc, group_size=32)
    dequant_c = reference.unpack_and_dequant_int4(packed_c, scales_c, zeros_c, group_size=32)
    torch.testing.assert_close(dequant_nc, dequant_c, rtol=0.0, atol=0.0)


def test_codes_and_group_tables_are_consistent():
    """反量化必须严格等于 (q - zero) * scale，且 q ∈ [0,15]、scale > 0。"""
    reference = _reference()
    weight = torch.randn((4, 96), generator=rng(8642), dtype=torch.float32) * 3.0
    packed, scales, zeros = reference.pack_int4_weights(weight, group_size=32)
    assert tuple(scales.shape) == (4, 3)
    assert tuple(zeros.shape) == (4, 3)
    assert bool((scales > 0).all()) and bool(torch.isfinite(scales).all())
    assert int(zeros.min()) >= 0 and int(zeros.max()) <= 15

    low = (packed & 0x0F).to(torch.float32)
    high = ((packed >> 4) & 0x0F).to(torch.float32)
    codes = torch.stack((low, high), dim=-1).reshape(4, 96)
    zero_per_k = zeros.to(torch.float32).repeat_interleave(32, dim=1)
    scale_per_k = scales.repeat_interleave(32, dim=1)
    dequant = reference.unpack_and_dequant_int4(packed, scales, zeros, group_size=32)
    torch.testing.assert_close(dequant, (codes - zero_per_k) * scale_per_k, rtol=0.0, atol=0.0)


def test_quantization_builds_no_autograd_graph():
    """requires_grad=False 语义：量化算子不得构建 autograd 图。"""
    reference = _reference()
    weight = torch.randn((2, 32), generator=rng(4242), dtype=torch.float32).requires_grad_(True)
    packed, scales, zeros = reference.pack_int4_weights(weight, group_size=32)
    assert not packed.requires_grad
    assert not scales.requires_grad
    assert not zeros.requires_grad
    dequant = reference.unpack_and_dequant_int4(packed, scales, zeros, group_size=32)
    assert not dequant.requires_grad


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
