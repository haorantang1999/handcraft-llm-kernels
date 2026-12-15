"""T1-02 · 自动化测试套件：2D 视觉 RoPE 的网格/头数/非连续/梯度边界。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 非正方形特征图 13x19（行主序 (h, w) 展平）
  2. GQA：H_q=8 与 H_kv=2 不等，两路独立旋转
  3. rotate_half 正负号与 H/W 通道切分对齐
  4. S=1（grid_hw=(1,1)）时输出逐位等于输入
  5. 纯文本 1D 序列 grid_hw=(1, S) 时前 D/2 通道保持恒等
  6. 非连续张量输入
  7. float16 / bfloat16 输出 dtype 还原

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数是给人看的
独立性质测试（不依赖"候选 vs 参考"这种同构比较）。
"""

from __future__ import annotations

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-02"

_CASE_CFG = {
    "normal_8x8_gqa": dict(batch=2, hq=8, hkv=2, grid=(8, 8), head_dim=32, noncontig=False),
    "prime_13x19": dict(batch=1, hq=8, hkv=2, grid=(13, 19), head_dim=32, noncontig=False),
    "degenerate_single_token": dict(batch=2, hq=4, hkv=1, grid=(1, 1), head_dim=16, noncontig=False),
    "degenerate_1d_text": dict(batch=1, hq=4, hkv=4, grid=(1, 24), head_dim=16, noncontig=False),
    "noncontiguous_view": dict(batch=2, hq=8, hkv=2, grid=(5, 7), head_dim=16, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_8x8_gqa",
        kind="normal",
        seed=120101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=2,Hq=8,Hkv=2,grid=8x8,D=32：常规 GQA 2D RoPE + 反向梯度",
    ),
    CaseSpec(
        name="prime_13x19",
        kind="prime",
        seed=120202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="grid=13x19（S=247 质数）非正方形：行主序位置必须用 W 取模",
    ),
    CaseSpec(
        name="degenerate_single_token",
        kind="degenerate",
        seed=120303,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="S=1, grid=(1,1)：角度全 0，输出必须逐位等于输入（cos=1, sin=0）",
    ),
    CaseSpec(
        name="degenerate_1d_text",
        kind="degenerate",
        seed=120304,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="纯文本 1D 序列 grid=(1,24)：H 坐标恒 0，前 D/2 通道必须保持恒等",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=120404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="transpose 得到的非连续 [B,H,S,D] 输入（禁止依赖 .view()）",
    ),
]


def _build_tensor(batch: int, heads: int, seq: int, head_dim: int, seed: int, noncontig: bool) -> torch.Tensor:
    if noncontig:
        # 先造连续的 [B, S, H, D]，再 transpose(1, 2) 得到非连续视图。
        return randn((batch, seq, heads, head_dim), seed).transpose(1, 2)
    return randn((batch, heads, seq, head_dim), seed)


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    grid_h, grid_w = cfg["grid"]
    seq = grid_h * grid_w
    q = _build_tensor(cfg["batch"], cfg["hq"], seq, cfg["head_dim"], case.seed, cfg["noncontig"])
    k = _build_tensor(cfg["batch"], cfg["hkv"], seq, cfg["head_dim"], case.seed + 1, cfg["noncontig"])
    if case.requires_grad:
        q = q.requires_grad_(True)
        k = k.requires_grad_(True)
    return {
        "q": q,
        "k": k,
        "grid_hw": (grid_h, grid_w),
        "base": 10000.0,
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    from types import SimpleNamespace

    return SimpleNamespace(fn=impl.apply_2d_rope)


def forward(entry, inputs: dict):
    return entry.fn(inputs["q"], inputs["k"], inputs["grid_hw"], base=inputs["base"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, tuple) or len(out) != 2:
        return {"ok": False, "stage": "shape", "detail": f"forward must return a 2-tuple, got {type(out).__name__}"}
    q_rot, k_rot = out
    for name, got, want, want_dtype in (
        ("q_rot", q_rot, ctx["inputs"]["q"], ctx["inputs"]["q"].dtype),
        ("k_rot", k_rot, ctx["inputs"]["k"], ctx["inputs"]["k"].dtype),
    ):
        if not isinstance(got, torch.Tensor):
            return {"ok": False, "stage": "shape", "detail": f"{name} is not a Tensor"}
        if tuple(got.shape) != tuple(want.shape):
            return {"ok": False, "stage": "shape", "detail": f"{name} shape {list(got.shape)} != {list(want.shape)}"}
        if got.dtype != want_dtype:
            return {"ok": False, "stage": "shape", "detail": f"{name} dtype {got.dtype} != {want_dtype}"}
        if not torch.isfinite(got.float()).all():
            return {"ok": False, "stage": "numerical", "detail": f"{name} contains NaN/Inf"}
    if case.name == "degenerate_single_token":
        # 位置角全 0：正确实现必须逐位等于输入。
        if not torch.equal(q_rot, ctx["inputs"]["q"]) or not torch.equal(k_rot, ctx["inputs"]["k"]):
            return {"ok": False, "stage": "numerical", "detail": "S=1 位置角全 0，输出必须逐位等于输入"}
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


def test_single_position_is_identity():
    reference = _reference()
    q = torch.randn((2, 4, 1, 16), generator=rng(21))
    k = torch.randn((2, 2, 1, 16), generator=rng(22), dtype=torch.float32)
    q_rot, k_rot = reference.apply_2d_rope(q, k, (1, 1))
    torch.testing.assert_close(q_rot, q, rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_rot, k, rtol=0.0, atol=0.0)


def test_text_grid_keeps_height_half_identity():
    """grid_hw=(1, S)：H 坐标恒为 0，前 D/2 通道必须保持恒等。"""
    reference = _reference()
    head_dim, seq = 16, 12
    q = torch.randn((1, 2, seq, head_dim), generator=rng(31))
    q_rot, _ = reference.apply_2d_rope(q, q, (1, seq))
    torch.testing.assert_close(q_rot[..., : head_dim // 2], q[..., : head_dim // 2], rtol=0.0, atol=0.0)
    assert not torch.allclose(q_rot[..., head_dim // 2 :], q[..., head_dim // 2 :])


def test_text_grid_matches_manual_1d_rope():
    """1D 文本特例：W 半区必须等价于频率表后半段的 1D RoPE。"""
    reference = _reference()
    head_dim, seq = 16, 9
    x = torch.randn((1, 1, seq, head_dim), generator=rng(41))
    x_rot, _ = reference.apply_2d_rope(x, x, (1, seq))

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freq_w = inv_freq[head_dim // 4 : head_dim // 2]
    angles = torch.arange(seq, dtype=torch.float32).unsqueeze(-1) * freq_w.unsqueeze(0)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).reshape(1, 1, seq, head_dim // 2)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).reshape(1, 1, seq, head_dim // 2)
    x_w = x[..., head_dim // 2 :]
    rotated = torch.cat((-x_w[..., head_dim // 4 :], x_w[..., : head_dim // 4]), dim=-1)
    expected_w = x_w * cos + rotated * sin
    torch.testing.assert_close(x_rot[..., head_dim // 2 :], expected_w, rtol=1e-5, atol=1e-7)


def test_axes_are_independent():
    """同一个 h、不同 w 的位置，前 D/2 通道输出必须相同；W 轴同理。"""
    reference = _reference()
    grid_h, grid_w, head_dim = 3, 5, 16
    seq = grid_h * grid_w
    q = torch.ones((1, 1, seq, head_dim))
    q_rot, _ = reference.apply_2d_rope(q, q, (grid_h, grid_w))

    # 同一行内的两列：H 半区相同
    torch.testing.assert_close(q_rot[0, 0, 0, : head_dim // 2], q_rot[0, 0, 3, : head_dim // 2], rtol=0.0, atol=0.0)
    # 同一列内的两行：W 半区相同
    torch.testing.assert_close(q_rot[0, 0, 1, head_dim // 2 :], q_rot[0, 0, 11, head_dim // 2 :], rtol=0.0, atol=0.0)
    # 不同行同一列的 H 半区必须不同（真实旋转发生了）
    assert not torch.allclose(q_rot[0, 0, 0, : head_dim // 2], q_rot[0, 0, 5, : head_dim // 2])


def test_gqa_head_counts_are_independent():
    reference = _reference()
    seq, head_dim = 12, 16
    q = torch.randn((2, 8, seq, head_dim), generator=rng(51))
    k = torch.randn((2, 2, seq, head_dim), generator=rng(52))
    q_rot, k_rot = reference.apply_2d_rope(q, k, (3, 4))
    assert q_rot.shape == q.shape and k_rot.shape == k.shape
    # 每个 head 独立旋转：单 head 单独旋转的结果必须与整批中的对应 head 完全一致
    single_q, single_k = reference.apply_2d_rope(q[:, 5:6], k[:, 1:2], (3, 4))
    torch.testing.assert_close(single_q, q_rot[:, 5:6], rtol=0.0, atol=0.0)
    torch.testing.assert_close(single_k, k_rot[:, 1:2], rtol=0.0, atol=0.0)


def test_noncontiguous_input_matches_contiguous():
    reference = _reference()
    base = torch.randn((2, 10, 4, 16), generator=rng(61))
    noncontig = base.transpose(1, 2)
    assert not noncontig.is_contiguous()
    out_nc, out_nc_k = reference.apply_2d_rope(noncontig, noncontig, (2, 5))
    out_c, out_c_k = reference.apply_2d_rope(noncontig.contiguous(), noncontig.contiguous(), (2, 5))
    torch.testing.assert_close(out_nc, out_c, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_nc_k, out_c_k, rtol=0.0, atol=0.0)


def test_low_precision_output_dtype_is_preserved():
    reference = _reference()
    for dtype in (torch.float16, torch.bfloat16):
        q = torch.randn((1, 2, 10, 16), generator=rng(71)).to(dtype)
        k = torch.randn((1, 1, 10, 16), generator=rng(72)).to(dtype)
        q_rot, k_rot = reference.apply_2d_rope(q, k, (2, 5))
        assert q_rot.dtype == dtype and k_rot.dtype == dtype
        assert q_rot.shape == q.shape and k_rot.shape == k.shape


def test_gradients_flow_back_to_q_and_k():
    reference = _reference()
    q = torch.randn((2, 4, 6, 16), generator=rng(81), requires_grad=True)
    k = torch.randn((2, 2, 6, 16), generator=rng(82), requires_grad=True)
    q_rot, k_rot = reference.apply_2d_rope(q, k, (2, 3))
    (q_rot.square().sum() + k_rot.square().sum()).backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert q.grad.abs().sum() > 0 and k.grad.abs().sum() > 0


def test_invalid_grid_is_rejected():
    reference = _reference()
    q = torch.zeros((1, 1, 10, 16))
    with pytest.raises(ValueError):
        reference.apply_2d_rope(q, q, (3, 3))  # 9 != 10
    with pytest.raises(ValueError):
        reference.apply_2d_rope(torch.zeros((1, 1, 10, 10)), torch.zeros((1, 1, 10, 10)), (2, 5))


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
