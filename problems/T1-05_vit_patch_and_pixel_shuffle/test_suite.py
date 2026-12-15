"""T1-05 · 自动化测试套件：ViT 纯张量 Patchify + 2x2 Pixel Unshuffle。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 纯 reshape+permute 切 patch，展平顺序必须严格 row-major（channel 优先）
  2. H/W 非正方形：patch 网格必须按 (H//P, W//P) 正确切分，不得交换 H/W 轴
  3. 2x2 邻域按 row-major 合并成 4D 通道；scale_factor=1 时退化为 [B, N, D]
  4. 非连续（transpose 后）输入必须支持
  5. requires_grad：梯度可回传到 images 与 proj_weight

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的
独立性质测试（不依赖“候选 vs 参考”这种同构比较，而是手写循环逐元素核对）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-05"

#: 每个用例的 shape / dtype / 构造方式完全由 name 唯一决定。
_CASE_CFG = {
    # 正方形对齐形状：8x8 token 网格，s=2 -> 4x4 输出 token。
    "normal_aligned": dict(b=2, c=3, h=32, w=32, p=4, s=2, d=24, zero=False, noncontig=False),
    # 非正方形 + scale_factor=1：6x10 token 网格，patch 顺序必须按 H/W 正确切分。
    "prime_shape": dict(b=1, c=3, h=24, w=40, p=4, s=1, d=16, zero=False, noncontig=False),
    # 极小非正方形 token 网格（2x4）+ s=2：2x2 邻域 row-major 合并的确定性边界。
    "degenerate_scale2_rect": dict(b=1, c=1, h=8, w=16, p=4, s=2, d=12, zero=False, noncontig=False),
    # 全 0 图像：patch 与输出必须全 0，且不得出现 NaN。
    "degenerate_zero_input": dict(b=1, c=1, h=8, w=8, p=4, s=2, d=12, zero=True, noncontig=False),
    # transpose(2, 3) 得到的非连续 [B, C, H, W]，4x6 token 网格 + s=2。
    "noncontiguous_view": dict(b=2, c=2, h=16, w=24, p=4, s=2, d=12, zero=False, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=150101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=2,C=3,H=W=32,P=4,s=2 正方形对齐形状 + 反向梯度",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=150202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="H=24,W=40 非正方形 + scale_factor=1：patch 必须按 (H//P, W//P) 切分",
    ),
    CaseSpec(
        name="degenerate_scale2_rect",
        kind="degenerate",
        seed=150303,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="极小 2x4 token 网格 + s=2：2x2 邻域 row-major 合并",
    ),
    CaseSpec(
        name="degenerate_zero_input",
        kind="degenerate",
        seed=150304,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="全 0 图像输入：输出必须全 0 且无 NaN",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=150404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="transpose(2,3) 得到的非连续 [B,C,H,W] 输入 + 反向梯度",
    ),
]


def _build_images(cfg: dict, seed: int) -> torch.Tensor:
    """由配置唯一确定地构造 images（纯函数）。"""
    shape = (cfg["b"], cfg["c"], cfg["h"], cfg["w"])
    if cfg["zero"]:
        return torch.zeros(shape, dtype=torch.float32)
    if cfg["noncontig"]:
        # 先造 [B, C, W, H] 再 transpose(2, 3) —— 得到逻辑形状 [B, C, H, W] 的非连续视图。
        base = randn((cfg["b"], cfg["c"], cfg["w"], cfg["h"]), seed)
        images = base.transpose(2, 3)
        if not images.is_contiguous():
            return images
        return images.contiguous().transpose(2, 3)
    return randn(shape, seed)


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    images = _build_images(cfg, case.seed)
    proj_weight = randn((cfg["d"], cfg["c"] * cfg["p"] * cfg["p"]), case.seed + 1)
    if case.requires_grad:
        # 必须是叶子节点，否则 Gate 3 拿不到 .grad。
        images = images.detach().clone().requires_grad_(True)
        proj_weight = proj_weight.detach().clone().requires_grad_(True)
    return {
        "images": images,
        "patch_size": cfg["p"],
        "proj_weight": proj_weight,
        "scale_factor": cfg["s"],
        "d": cfg["d"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.patchify_and_downsample)


def forward(entry, inputs: dict):
    return entry.fn(
        inputs["images"],
        inputs["patch_size"],
        inputs["proj_weight"],
        scale_factor=inputs["scale_factor"],
    )


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    inputs = ctx["inputs"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 Tensor，实际 {type(out).__name__}"}
    b, c, h, w = inputs["images"].shape
    p = inputs["patch_size"]
    s = inputs["scale_factor"]
    d = inputs["d"]
    expected_shape = (b, (h // p) * (w // p) // (s * s), s * s * d)
    if tuple(out.shape) != expected_shape:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 shape {tuple(out.shape)} 与契约 {expected_shape} 不符（case={case.name}）",
        }
    if out.dtype != inputs["proj_weight"].dtype:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 dtype={out.dtype} 与 proj_weight.dtype={inputs['proj_weight'].dtype} 不一致",
        }
    if not torch.isfinite(out.float()).all():
        return {"ok": False, "stage": "numerical", "detail": f"输出包含 NaN/Inf（case={case.name}）"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests（手写循环核对，而不是简单复用参考实现）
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


def test_patchify_matches_manual_loops():
    """H=4,W=6（非正方形）+ s=1：patch 展平顺序必须严格 `(c, p_h, p_w)` row-major。"""
    reference = _reference()
    b, c, h, w, p = 1, 2, 4, 6, 2
    images = torch.randn((b, c, h, w), generator=rng(2024), dtype=torch.float32)
    grid_h, grid_w = h // p, w // p
    patch_dim = c * p * p
    # 投影取单位阵 -> 输出就是原始 patch 向量，便于逐元素核对。
    weight = torch.eye(patch_dim, dtype=torch.float32)
    out = reference.patchify_and_downsample(images, p, weight, scale_factor=1)
    assert out.shape == (b, grid_h * grid_w, patch_dim)

    expected = torch.zeros_like(out)
    for i in range(grid_h):
        for j in range(grid_w):
            patch = images[0, :, i * p : (i + 1) * p, j * p : (j + 1) * p]  # [C, P, P]
            expected[0, i * grid_w + j] = patch.reshape(-1)  # channel 为最高位 -> row-major
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)


def test_pixel_unshuffle_merge_is_row_major():
    """2x4 token 网格 + s=2：邻域合并顺序必须是 [(2i,2j),(2i,2j+1),(2i+1,2j),(2i+1,2j+1)]。"""
    reference = _reference()
    b, c, h, w, p, s = 1, 1, 4, 8, 2, 2
    images = torch.randn((b, c, h, w), generator=rng(31337), dtype=torch.float32)
    grid_h, grid_w = h // p, w // p  # 2 x 4
    patch_dim = c * p * p  # 4
    weight = torch.eye(patch_dim, dtype=torch.float32)
    out = reference.patchify_and_downsample(images, p, weight, scale_factor=s)
    merged_h, merged_w = grid_h // s, grid_w // s  # 1 x 2
    assert out.shape == (b, merged_h * merged_w, s * s * patch_dim)

    tokens = (
        images.reshape(b, c, grid_h, p, grid_w, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(b, grid_h * grid_w, patch_dim)
    )
    expected = torch.zeros((b, merged_h * merged_w, s * s * patch_dim), dtype=torch.float32)
    for bi in range(merged_h):
        for bj in range(merged_w):
            channels = torch.cat(
                [
                    tokens[0, (s * bi + a) * grid_w + (s * bj + bb)]
                    for a in range(s)
                    for bb in range(s)
                ]
            )
            expected[0, bi * merged_w + bj] = channels
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)


def test_scale_factor_one_returns_uncompressed_tokens():
    """s=1 必须退化为 [B, N, D]，不做任何 token 压缩。"""
    reference = _reference()
    images = torch.randn((2, 3, 16, 24), generator=rng(4242), dtype=torch.float32)
    weight = torch.randn((10, 3 * 4 * 4), generator=rng(4243), dtype=torch.float32)
    out = reference.patchify_and_downsample(images, 4, weight, scale_factor=1)
    assert tuple(out.shape) == (2, (16 // 4) * (24 // 4), 10)
    out_s2 = reference.patchify_and_downsample(images, 4, weight, scale_factor=2)
    assert tuple(out_s2.shape) == (2, (16 // 4) * (24 // 4) // 4, 4 * 10)
    # 总元素数守恒：pixel unshuffle 只重排，不增减信息。
    assert out.numel() == out_s2.numel()


def test_noncontiguous_input_matches_contiguous():
    reference = _reference()
    base = torch.randn((2, 2, 24, 16), generator=rng(777), dtype=torch.float32)
    images = base.transpose(2, 3)  # [B, C, H, W] = [2, 2, 16, 24]，非连续
    assert not images.is_contiguous()
    weight = torch.randn((12, 2 * 4 * 4), generator=rng(778), dtype=torch.float32)
    out_noncontig = reference.patchify_and_downsample(images, 4, weight, scale_factor=2)
    out_contig = reference.patchify_and_downsample(images.contiguous(), 4, weight, scale_factor=2)
    torch.testing.assert_close(out_noncontig, out_contig, rtol=1e-6, atol=1e-7)


def test_output_shape_and_dtype_contract():
    """输出 shape 必须由 (H, W, P, s, D) 唯一决定，dtype 必须跟随 proj_weight。"""
    reference = _reference()
    for dtype in (torch.float32, torch.bfloat16):
        images = torch.randn((2, 3, 16, 16), generator=rng(17)).to(dtype)
        weight = torch.randn((10, 3 * 4 * 4), generator=rng(18)).to(dtype)
        out = reference.patchify_and_downsample(images, 4, weight, scale_factor=2)
        assert tuple(out.shape) == (2, (16 // 4) * (16 // 4) // 4, 4 * 10)
        assert out.dtype == dtype, f"dtype contract violated: expected {dtype}, got {out.dtype}"


def test_gradients_flow_to_images_and_proj_weight():
    reference = _reference()
    images = torch.randn((1, 2, 8, 12), generator=rng(9), dtype=torch.float32, requires_grad=True)
    weight = torch.randn((6, 2 * 2 * 2), generator=rng(10), dtype=torch.float32, requires_grad=True)
    out = reference.patchify_and_downsample(images, 2, weight, scale_factor=2)
    assert out.requires_grad
    out.square().sum().backward()
    assert images.grad is not None and torch.isfinite(images.grad).all()
    assert images.grad.abs().sum().item() > 0.0, "梯度没有回传到 images"
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert weight.grad.abs().sum().item() > 0.0, "梯度没有回传到 proj_weight"


def test_zero_input_returns_zero():
    reference = _reference()
    images = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    weight = torch.randn((12, 1 * 4 * 4), generator=rng(21), dtype=torch.float32)
    out = reference.patchify_and_downsample(images, 4, weight, scale_factor=2)
    assert tuple(out.shape) == (1, 1, 4 * 12)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros_like(out))


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
