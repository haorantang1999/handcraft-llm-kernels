"""T4-04 · 自动化测试套件：Triton W4A16 在线解包反量化 GEMV。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. Decode batch=1：[1, K] x 与 [N, K // 2] uint8 packed 权重
  2. 寄存器内解包反量化语义（纯 PyTorch oracle 复刻 nibble / group 索引）
  3. group_size 不整除 K（K=250, group_size=32）
  4. int4 nibble 序：低 4 位 = 偶数 k、高 4 位 = 奇数 k
  5. group 索引必须用原始 K 元素数而非字节数
  6. 全 0 激活 -> 全 0 输出
  7. 非连续 x 输入

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）。本机无 CUDA 时 Track 4 整体
优雅跳过（SKIPPED_CUDA），额外的 pytest 用例用纯 PyTorch 在 CPU 上验证
位打包 / group 索引 / 反量化公式（不 import reference、不依赖 GPU）。
"""

import sys

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T4-04"

_CASE_CFG = {
    "normal_aligned": dict(n=256, k=32, group_size=32, dtype=torch.float16, x_scale=1.0, layout="dense"),
    "prime_shape": dict(n=37, k=250, group_size=32, dtype=torch.float16, x_scale=1.0, layout="dense"),
    "degenerate_zero_x": dict(n=16, k=64, group_size=32, dtype=torch.float16, x_scale=0.0, layout="dense"),
    "degenerate_extreme_x": dict(n=8, k=64, group_size=32, dtype=torch.float16, x_scale=100.0, layout="dense"),
    "noncontiguous_view": dict(n=32, k=64, group_size=32, dtype=torch.float16, x_scale=1.0, layout="strided"),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=440101,
        rtol=2e-2,
        atol=5e-3,
        requires_grad=False,
        note="N=256, K=32, group_size=32（单 group）：nibble 序正确即可通过",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=440202,
        rtol=2e-2,
        atol=5e-3,
        requires_grad=False,
        note="N=37, K=250（非 2 次幂、group_size 不整除 K）：击穿 nibble 颠倒 / group 索引错位",
    ),
    CaseSpec(
        name="degenerate_zero_x",
        kind="degenerate",
        seed=440303,
        rtol=1e-3,
        atol=1e-3,
        requires_grad=False,
        note="全 0 激活：内积必为 0，且不得出现 NaN/Inf",
    ),
    CaseSpec(
        name="degenerate_extreme_x",
        kind="degenerate",
        seed=440304,
        rtol=2e-2,
        atol=2.0,
        requires_grad=False,
        note="100 量级大幅值激活：fp32 累加 + 正确反量化后仍须对齐",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=440404,
        rtol=2e-2,
        atol=5e-3,
        requires_grad=False,
        note="x 来自步长切片的非连续 [1, K] 输入（禁止依赖 .view()）",
    ),
]


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _quantize_groupwise_pack(weight: torch.Tensor, group_size: int):
    """纯 PyTorch 量化 + 打包：weight [N, K] -> (packed [N, K//2] uint8, scales, zeros)。

    与 kernel 的约定严格一致：
        q = clamp(round(W / scale + zero), 0, 15)
        packed[n, m] = q[n, 2m] | (q[n, 2m+1] << 4)
    """
    n_rows, k = int(weight.shape[0]), int(weight.shape[1])
    num_groups = (k + group_size - 1) // group_size
    w = weight.detach().to(torch.float32).clone()
    scales = torch.ones((n_rows, num_groups), dtype=torch.float32)
    zeros = torch.zeros((n_rows, num_groups), dtype=torch.float32)
    codes = torch.zeros((n_rows, k), dtype=torch.int32)
    for g in range(num_groups):
        lo = g * group_size
        hi = min(lo + group_size, k)
        block = w[:, lo:hi]
        w_min = block.amin(dim=1)
        w_max = block.amax(dim=1)
        scale = (w_max - w_min) / 15.0
        degenerate = scale <= 1e-8  # 常数 group：退化为 scale=1 / zero=0，避免除零
        scale = torch.where(degenerate, torch.ones_like(scale), scale)
        zero = torch.round(-w_min / scale).clamp(0.0, 15.0)
        zero = torch.where(degenerate, torch.zeros_like(zero), zero)
        scales[:, g] = scale
        zeros[:, g] = zero
        codes[:, lo:hi] = torch.round(block / scale.unsqueeze(1) + zero.unsqueeze(1)).clamp(0.0, 15.0).to(torch.int32)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, scales, zeros


def make_inputs(case: CaseSpec) -> dict:
    """确定性的用例构造器（候选侧与参考侧各调用一次，必须逐位一致）。"""
    cfg = _CASE_CFG[case.name]
    n_rows = int(cfg["n"])
    k = int(cfg["k"])
    group_size = int(cfg["group_size"])
    dtype = cfg["dtype"]
    x_scale = float(cfg["x_scale"])
    device = _device()
    # 权重与量化过程都在 CPU 上确定性地完成，再搬到设备
    weight = randn((n_rows, k), case.seed, scale=1.0)
    packed, scales, zeros = _quantize_groupwise_pack(weight, group_size)
    packed = packed.to(device)
    scales = scales.to(device).to(dtype)
    zeros = zeros.to(device).to(dtype)
    if cfg["layout"] == "strided":
        # 在设备上构造 [1, 2K] 连续张量，再取步长 2 的切片，得到非连续 [1, K]
        base = randn((1, 2 * k), case.seed + 5, scale=x_scale).to(device).to(dtype)
        x = base[:, ::2]
        assert not x.is_contiguous(), "noncontiguous 用例必须构造出非连续张量"
    elif x_scale == 0.0:
        x = torch.zeros((1, k), dtype=dtype, device=device)
    else:
        x = randn((1, k), case.seed + 5, scale=x_scale).to(device).to(dtype)
    return {
        "x": x,
        "packed_qweight": packed,
        "scales": scales,
        "zeros": zeros,
        "group_size": group_size,
    }


def make_entry(impl, inputs: dict):
    return impl.triton_w4a16_gemv


def forward(entry, inputs: dict):
    return entry(
        inputs["x"],
        inputs["packed_qweight"],
        inputs["scales"],
        inputs["zeros"],
        inputs["group_size"],
    )


def post_check(candidate, reference, case: CaseSpec, ctx: dict):
    out = ctx["out"]
    x = ctx["inputs"]["x"]
    expected_rows = int(ctx["inputs"]["packed_qweight"].shape[0])
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 Tensor，实际 {type(out).__name__}"}
    if tuple(out.shape) != (1, expected_rows):
        return {"ok": False, "stage": "shape", "detail": f"输出 shape {tuple(out.shape)} 应为 (1, {expected_rows})"}
    if out.dtype != x.dtype:
        return {"ok": False, "stage": "shape", "detail": f"输出 dtype={out.dtype} 与输入 dtype={x.dtype} 不一致"}
    if not bool(torch.isfinite(out.detach().to(torch.float32)).all()):
        return {"ok": False, "stage": "numerical", "detail": "输出包含 NaN/Inf（解包/反量化数值异常）"}
    return None


def _unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """按约定解包：低 4 位 -> 偶数 k，高 4 位 -> 奇数 k，返回 [N, 2M] int32 codes。"""
    packed32 = packed.detach().to(torch.int64)
    low = (packed32 & 0x0F).to(torch.int32)
    high = ((packed32 >> 4) & 0x0F).to(torch.int32)
    n_rows, n_packed = int(packed.shape[0]), int(packed.shape[1])
    codes = torch.empty((n_rows, 2 * n_packed), dtype=torch.int32)
    codes[:, 0::2] = low
    codes[:, 1::2] = high
    return codes


def _dequantize(packed: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int) -> torch.Tensor:
    codes = _unpack_codes(packed).to(torch.float32)
    k = int(codes.shape[1])
    group_idx = torch.arange(k) // group_size
    scale_rep = scales.detach().to(torch.float32)[:, group_idx]
    zero_rep = zeros.detach().to(torch.float32)[:, group_idx]
    return (codes - zero_rep) * scale_rep


def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def test_problem_id_and_case_kinds():
    assert PROBLEM_ID == "T4-04"
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}
    assert not any(case.requires_grad for case in CASE_SPECS), "本题 requires_grad=False"


def test_public_api_surface():
    reference = _reference()
    assert callable(reference.triton_w4a16_gemv)


def test_reference_degrades_gracefully_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("本机有 CUDA，无卡降级路径不适用")
    reference = _reference()
    with pytest.raises(RuntimeError, match="requires CUDA"):
        reference.triton_w4a16_gemv(
            torch.zeros(1, 32, dtype=torch.float16),
            torch.zeros(4, 16, dtype=torch.uint8),
            torch.ones(4, 1, dtype=torch.float16),
            torch.zeros(4, 1, dtype=torch.float16),
        )


def test_int4_pack_unpack_roundtrip():
    generator = rng(2201)
    codes = torch.randint(0, 16, (64, 128), generator=generator, dtype=torch.int32)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    assert packed.shape == (64, 64), "两个 int4 必须打包进一个 uint8（体积严格减半）"
    restored = _unpack_codes(packed)
    assert torch.equal(restored, codes), "低 4 位必须还原到偶数 k、高 4 位还原到奇数 k"
    # 对比"高低颠倒"的错误解包，确认缺陷一定可观测
    swapped = torch.empty_like(restored)
    swapped[:, 0::2] = restored[:, 1::2]
    swapped[:, 1::2] = restored[:, 0::2]
    assert not torch.equal(swapped, codes)


def test_dequant_zero_point_maps_to_zero():
    # 单 group（group_size=K=64）：所有 code 都等于 zero-point，反量化后必须严格为 0
    zeros = torch.tensor([[7.0]], dtype=torch.float32)
    scales = torch.tensor([[0.25]], dtype=torch.float32)
    codes = torch.full((1, 64), 7, dtype=torch.int32)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    dequant = _dequantize(packed, scales, zeros, group_size=64)
    torch.testing.assert_close(dequant, torch.zeros_like(dequant))


def test_group_index_must_use_k_elements_not_bytes():
    """演示 buggy_2 的 group 索引错位：K=250 时可观测，K=32 单 group 时静默。"""
    k, group_size = 250, 32
    offs_k = torch.arange(k)
    correct_group = offs_k // group_size
    buggy_group = (offs_k // 2) // group_size
    assert int(correct_group.max()) == 7, "K=250 / group=32 应有 8 个 group"
    assert not torch.equal(correct_group, buggy_group), "K=250 时两种索引必须不同（能被抓住）"
    assert int(buggy_group.max()) == 3
    # 单 group 场景：两者都是 0 -> 完全静默（normal 用例通过）
    offs_small = torch.arange(32)
    assert torch.equal(offs_small // 32, (offs_small // 2) // 32)


def test_groupwise_quantization_error_is_bounded():
    generator = rng(2202)
    weight = torch.randn((16, 256), generator=generator)
    group_size = 32
    packed, scales, zeros = _quantize_groupwise_pack(weight, group_size)
    dequant = _dequantize(packed, scales, zeros, group_size)
    group_idx = torch.arange(256) // group_size
    bound = scales[:, group_idx] / 2.0 + 1e-5
    assert bool(((dequant - weight).abs() <= bound).all()), "per-group 非对称量化的误差应不超过 scale/2"


def test_gemv_formula_equals_dequantized_matmul():
    generator = rng(2203)
    weight = torch.randn((8, 64), generator=generator)
    packed, scales, zeros = _quantize_groupwise_pack(weight, group_size=32)
    dequant = _dequantize(packed, scales, zeros, group_size=32)
    x = torch.randn((1, 64), generator=rng(2204))
    expected = (x @ dequant.transpose(0, 1)).reshape(-1)
    # 逐元素手算第 0 个输出通道，验证 nibble 与 group 索引的组装方式
    codes_row0 = _unpack_codes(packed[0:1]).reshape(-1).to(torch.float32)
    gidx = torch.arange(64) // 32
    w_row0 = (codes_row0 - zeros[0][gidx]) * scales[0][gidx]
    manual = (x.reshape(-1) * w_row0).sum().reshape(1)
    torch.testing.assert_close(expected[:1], manual, rtol=1e-5, atol=1e-6)


def test_zero_activation_gives_zero_output():
    weight = torch.randn((8, 64), generator=rng(2205))
    packed, scales, zeros = _quantize_groupwise_pack(weight, group_size=32)
    dequant = _dequantize(packed, scales, zeros, 32)
    y = torch.zeros(1, 64) @ dequant.transpose(0, 1)
    torch.testing.assert_close(y, torch.zeros_like(y))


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
