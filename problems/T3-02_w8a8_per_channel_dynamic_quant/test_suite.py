"""T3-02 · 自动化测试套件：W8A8 对称 Per-Channel 权重 + Per-Token 激活量化线性层。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 权重按输出通道 per-channel / 激活按 per-token 对称量化到 int8
  2. 全 0 行 / 全 0 token 的 scale 加 eps 防除零
  3. int32 整数矩阵乘 + 外积 scale 反量化 + SQNR(dB)
  4. N/K 为质数（N=37, K=17）与非对齐维度
  5. 非连续 x / weight 输入
  6. int8 累加必须提升 int32（用满幅值数据验证不回绕）
  7. 输出 y 为 float32 且 sqnr_db 有限、确定性

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）；pytest 函数是给人看的独立性质测试。
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T3-02"

_EPS = 1e-8
_POWER_EPS = 1e-12

_CASE_CFG = {
    "normal_aligned": dict(batch=2, seq=8, k=32, n=64, x_scale=1.0, w_scale=0.15, noncontig=False),
    "prime_shape": dict(batch=1, seq=3, k=17, n=37, x_scale=1.0, w_scale=0.15, noncontig=False),
    "degenerate_zero_rows": dict(
        batch=2,
        seq=4,
        k=16,
        n=8,
        x_scale=1.0,
        w_scale=0.15,
        noncontig=False,
        zero_x_rows=(0,),
        zero_w_rows=(2,),
    ),
    "degenerate_extreme": dict(batch=1, seq=5, k=24, n=16, x_scale=1e3, w_scale=1e-3, noncontig=False),
    "noncontiguous_view": dict(batch=2, seq=5, k=24, n=32, x_scale=1.0, w_scale=0.15, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=30201,
        rtol=1e-4,
        atol=1e-5,
        note="B=2,S=8,K=32,N=64 常规对齐形状 + FP32 SQNR 比对",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=30202,
        rtol=1e-4,
        atol=1e-5,
        note="B=1,S=3,K=17,N=37 质数维度（非 2 次幂、非对齐）",
    ),
    CaseSpec(
        name="degenerate_zero_rows",
        kind="degenerate",
        seed=30203,
        rtol=1e-4,
        atol=1e-5,
        note="x 的第 0 个 token 全 0、weight 的第 2 个输出通道全 0：scale 必须 clamp eps 防 NaN",
    ),
    CaseSpec(
        name="degenerate_extreme",
        kind="degenerate",
        seed=30204,
        rtol=1e-4,
        atol=1e-5,
        note="激活 1e3 / 权重 1e-3 量级的极端数值：量化与 SQNR 仍须有限",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=30205,
        rtol=1e-4,
        atol=1e-5,
        note="x 由 [B,K,S].transpose(1,2)、weight 由 [K,N].transpose(0,1) 得到的非连续张量",
    ),
]


def make_inputs(case: CaseSpec) -> dict:
    """必须是 ``case.seed`` 的纯函数：同一 case 两次调用得到逐位相同的张量。"""
    cfg = _CASE_CFG[case.name]
    batch = int(cfg["batch"])
    seq = int(cfg["seq"])
    red_dim = int(cfg["k"])
    num_out = int(cfg["n"])
    if cfg["noncontig"]:
        # 先造归约轴在前的形状再 transpose，得到非连续 view
        x = randn((batch, red_dim, seq), case.seed, scale=cfg["x_scale"]).transpose(1, 2)
        weight = randn((red_dim, num_out), case.seed + 1, scale=cfg["w_scale"]).transpose(0, 1)
        assert not x.is_contiguous() and not weight.is_contiguous()
    else:
        x = randn((batch, seq, red_dim), case.seed, scale=cfg["x_scale"])
        weight = randn((num_out, red_dim), case.seed + 1, scale=cfg["w_scale"])
    for row in cfg.get("zero_x_rows", ()):
        x[row] = 0.0
    for row in cfg.get("zero_w_rows", ()):
        weight[row] = 0.0
    return {
        "x": x,
        "weight": weight,
        "batch": batch,
        "seq": seq,
        "k": red_dim,
        "n": num_out,
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.w8a8_quantized_matmul)


def forward(entry, inputs: dict):
    return entry.fn(inputs["x"], inputs["weight"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    x = ctx["inputs"]["x"]
    weight = ctx["inputs"]["weight"]
    if not isinstance(out, tuple) or len(out) != 2:
        return {"ok": False, "stage": "shape", "detail": f"必须返回 (y, sqnr_db) 二元组，实际 {type(out).__name__}"}
    y, sqnr = out
    expected_shape = (int(x.shape[0]), int(x.shape[1]), int(weight.shape[0]))
    if not isinstance(y, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"y 必须是 Tensor，实际 {type(y).__name__}"}
    if tuple(y.shape) != expected_shape:
        return {"ok": False, "stage": "shape", "detail": f"y shape 必须为 {list(expected_shape)}，实际 {list(y.shape)}"}
    if y.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"y dtype 必须为 torch.float32，实际 {y.dtype}"}
    if not bool(torch.isfinite(y).all()):
        return {"ok": False, "stage": "numerical", "detail": f"y 包含 NaN/Inf（case={case.name}）"}
    if not isinstance(sqnr, float) or not math.isfinite(sqnr):
        return {"ok": False, "stage": "numerical", "detail": f"sqnr_db 必须是有限 float，实际 {sqnr!r}"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests (not candidate-vs-reference)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _manual_w8a8(x: torch.Tensor, weight: torch.Tensor):
    """独立按规格重算一遍 W8A8（不 import 参考实现），用于交叉验证数值语义。"""
    x32 = x.to(torch.float32)
    w32 = weight.to(torch.float32)
    num_out = int(w32.shape[0])
    scale_w = (w32.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(_EPS)
    wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int32)
    scale_x = (x32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(_EPS)
    xq = torch.round(x32 / scale_x).clamp(-127.0, 127.0).to(torch.int32)
    acc = torch.matmul(xq, wq.transpose(0, 1))
    y = acc.to(torch.float32) * scale_x * scale_w.reshape(1, 1, num_out)
    reference = torch.matmul(x32, w32.transpose(0, 1))
    signal = reference.pow(2).mean()
    noise = (y - reference).pow(2).mean()
    sqnr = float(10.0 * torch.log10((signal + _POWER_EPS) / (noise + _POWER_EPS)))
    return y, sqnr


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_matches_manual_quantization():
    """参考实现必须与按规格独立重算的 W8A8 逐位一致（含质数形状）。"""
    reference = _reference()
    for shape, wshape, seed in (
        ((2, 8, 32), (64, 32), 60001),
        ((1, 3, 17), (37, 17), 60002),
    ):
        x = randn(shape, seed)
        w = randn(wshape, seed + 1, scale=0.15)
        y, sqnr = reference.w8a8_quantized_matmul(x, w)
        y_manual, sqnr_manual = _manual_w8a8(x, w)
        torch.testing.assert_close(y, y_manual, rtol=1e-6, atol=1e-7)
        assert abs(sqnr - sqnr_manual) < 1e-4


def test_sqnr_matches_definition():
    """sqnr_db 必须严格等于 10·log10(mean(ref²)/mean(err²))（带 eps 防 0/0）。"""
    reference = _reference()
    x = randn((2, 6, 24), 61001)
    w = randn((16, 24), 61002, scale=0.15)
    y, sqnr = reference.w8a8_quantized_matmul(x, w)
    reference_out = torch.matmul(x.float(), w.float().transpose(0, 1))
    signal = reference_out.pow(2).mean()
    noise = (y - reference_out).pow(2).mean()
    expected = float(10.0 * torch.log10((signal + _POWER_EPS) / (noise + _POWER_EPS)))
    assert abs(sqnr - expected) <= 1e-4 * max(1.0, abs(expected)), f"sqnr={sqnr}, expected={expected}"


def test_zero_rows_and_zero_channels_are_exact():
    """全 0 token / 全 0 输出通道必须精确为 0（eps 防除零），SQNR 仍有限。"""
    reference = _reference()
    x = randn((2, 4, 16), 62001)
    x[0] = 0.0
    w = randn((8, 16), 62002, scale=0.15)
    w[2] = 0.0
    y, sqnr = reference.w8a8_quantized_matmul(x, w)
    assert torch.equal(y[0], torch.zeros_like(y[0])), "全 0 token 的输出必须精确为 0"
    assert torch.equal(y[:, :, 2], torch.zeros_like(y[:, :, 2])), "全 0 权重通道的输出必须精确为 0"
    assert bool(torch.isfinite(y).all())
    assert math.isfinite(sqnr)


def test_quantization_axis_scale_equivariance():
    """per-token / per-output-channel 量化对 2 的幂缩放必须精确等变。"""
    reference = _reference()
    x = randn((2, 4, 16), 63001)
    w = randn((8, 16), 63002, scale=0.15)
    y0, _ = reference.w8a8_quantized_matmul(x, w)
    x2 = x.clone()
    x2[0, 1] = x2[0, 1] * 2.0
    y2, _ = reference.w8a8_quantized_matmul(x2, w)
    assert torch.equal(y2[0, 1], y0[0, 1] * 2.0), "per-token 激活 scale 必须吸收 token 级缩放"
    assert torch.equal(y2[0, 0], y0[0, 0]) and torch.equal(y2[1], y0[1])
    w2 = w.clone()
    w2[3] = w2[3] * 2.0
    y3, _ = reference.w8a8_quantized_matmul(x, w2)
    assert torch.equal(y3[:, :, 3], y0[:, :, 3] * 2.0), "per-channel 权重 scale 必须吸收通道级缩放"
    assert torch.equal(y3[:, :, :3], y0[:, :, :3])


def test_int32_accumulation_avoids_overflow():
    """满幅值数据下累加和 ≈ K·127·127 远超 int8/int16，int32 累加必须保持高 SQNR。"""
    reference = _reference()
    red_dim = 64
    x = torch.ones((1, 2, red_dim), dtype=torch.float32)
    w = torch.full((16, red_dim), 0.15, dtype=torch.float32)
    y, sqnr = reference.w8a8_quantized_matmul(x, w)
    expected = torch.full((1, 2, 16), red_dim * 0.15, dtype=torch.float32)
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-5)
    assert sqnr > 60.0, f"满幅值 int32 累加应保持极高 SQNR，实际 {sqnr:.2f} dB（int8 回绕会掉到 0 dB）"


def test_noncontiguous_matches_contiguous():
    reference = _reference()
    batch, seq, red_dim, num_out = 2, 5, 24, 32
    x = randn((batch, red_dim, seq), 64001).transpose(1, 2)
    w = randn((red_dim, num_out), 64002, scale=0.15).transpose(0, 1)
    assert not x.is_contiguous() and not w.is_contiguous()
    y_nc, sqnr_nc = reference.w8a8_quantized_matmul(x, w)
    y_c, sqnr_c = reference.w8a8_quantized_matmul(x.contiguous(), w.contiguous())
    assert torch.equal(y_nc, y_c), "非连续输入必须与连续输入给出逐位一致的结果"
    assert sqnr_nc == sqnr_c


def test_prime_shape_sqnr_is_high():
    """N=37, K=17 质数维度下 W8A8 仍应保持 30 dB 以上 SQNR。"""
    reference = _reference()
    x = randn((1, 3, 17), 65001)
    w = randn((37, 17), 65002, scale=0.15)
    y, sqnr = reference.w8a8_quantized_matmul(x, w)
    assert tuple(y.shape) == (1, 3, 37) and y.dtype == torch.float32
    assert math.isfinite(sqnr) and sqnr > 30.0, f"prime 形状 SQNR 过低: {sqnr}"


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
