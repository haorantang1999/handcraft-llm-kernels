"""T1-06 · 自动化测试套件：Flamingo 式 tanh-Gated 多模态 Cross-Attention。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. alpha 初始化为 0 时，模块初始输出必须逐位恒等于 text_tokens（恒等残差）
  2. 文本序列与视觉 Token 数量不同（S_txt != S_vis），输出长度恒为 S_txt
  3. vision_mask 必须用 -inf 屏蔽无效 patch；全 mask 时退化为 text_tokens 且无 NaN
  4. 视觉分支不允许出现 causal mask（靠前的文本 token 也必须能看到全部视觉 patch）
  5. 非连续（transpose 后）输入必须支持
  6. requires_grad：梯度可回传到两路输入与全部参数（含门控 alpha）

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的
独立性质测试（不依赖“候选 vs 参考”这种同构比较）。
"""

from __future__ import annotations

import pytest
import torch

from engine.harness import CaseSpec, init_module, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-06"

#: 每个用例的 shape / alpha / mask 形态完全由 name 唯一决定。
#: alpha=None 表示保留 __init__ 的默认值（必须恰好为 0）。
_CASE_CFG = {
    "normal_aligned": dict(b=2, st=16, sv=24, d=32, heads=4, alpha=None, mask="none", noncontig=False),
    "prime_shape": dict(b=1, st=37, sv=13, d=48, heads=6, alpha=0.6, mask="partial", noncontig=False),
    "degenerate_all_masked": dict(b=2, st=5, sv=7, d=32, heads=4, alpha=-0.75, mask="all_false", noncontig=False),
    "degenerate_single_text_token": dict(b=1, st=1, sv=9, d=32, heads=4, alpha=0.4, mask="none", noncontig=False),
    "noncontiguous_view": dict(b=2, st=11, sv=9, d=32, heads=4, alpha=0.35, mask="none", noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=160101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="B=2,S_txt=16,S_vis=24,D=32：alpha=0 初始恒等残差（输出必须严格等于 text_tokens）",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=160202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="S_txt=37,S_vis=13 质数长度 + 部分 vision_mask + 非零 alpha + 反向梯度",
    ),
    CaseSpec(
        name="degenerate_all_masked",
        kind="degenerate",
        seed=160303,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="vision_mask 全 0：attention 贡献必须为 0、输出等于 text_tokens 且不得出现 NaN",
    ),
    CaseSpec(
        name="degenerate_single_text_token",
        kind="degenerate",
        seed=160304,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="S_txt=1 极端 decode 形状：输出长度必须恒为 S_txt",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=160404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="两路输入均为 transpose 得到的非连续张量 + 反向梯度",
    ),
]


def _build_partial_mask(cfg: dict) -> torch.Tensor:
    """确定性构造部分有效的 vision_mask（每行相同 pattern，且至少保留一个有效 patch）。"""
    length = torch.arange(cfg["sv"])
    row = (length + 1) % 3 != 0  # 每 3 个 patch 屏蔽掉第 3 个
    return row[None, :].expand(cfg["b"], cfg["sv"]).clone()


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    if cfg["noncontig"]:
        # 先造 [B, D, S] 再 transpose(1, 2)：逻辑形状 [B, S, D] 但内存非连续。
        text = randn((cfg["b"], cfg["d"], cfg["st"]), case.seed).transpose(1, 2)
        vision = randn((cfg["b"], cfg["d"], cfg["sv"]), case.seed + 1).transpose(1, 2)
    else:
        text = randn((cfg["b"], cfg["st"], cfg["d"]), case.seed)
        vision = randn((cfg["b"], cfg["sv"], cfg["d"]), case.seed + 1)

    if cfg["mask"] == "none":
        vision_mask = None
    elif cfg["mask"] == "partial":
        vision_mask = _build_partial_mask(cfg)
    else:  # "all_false"：用 0/1 浮点掩码覆盖“非 bool mask”的输入契约
        vision_mask = torch.zeros((cfg["b"], cfg["sv"]), dtype=torch.float32)

    if case.requires_grad:
        text = text.detach().clone().requires_grad_(True)
        vision = vision.detach().clone().requires_grad_(True)

    return {
        "text_tokens": text,
        "vision_tokens": vision,
        "vision_mask": vision_mask,
        "d": cfg["d"],
        "heads": cfg["heads"],
        "alpha": cfg["alpha"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    module = impl.GatedMultimodalCrossAttn(hidden_size=inputs["d"], num_heads=inputs["heads"])
    module = init_module(module, seed=inputs["seed"])
    alpha = inputs["alpha"]
    if alpha is not None:
        # 候选与参考拿到完全相同的门控值，梯度才可比。
        with torch.no_grad():
            module.alpha.fill_(float(alpha))
    return module


def forward(entry, inputs: dict):
    return entry(inputs["text_tokens"], inputs["vision_tokens"], inputs["vision_mask"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    text = ctx["inputs"]["text_tokens"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward 必须返回 Tensor，实际 {type(out).__name__}"}
    if tuple(out.shape) != tuple(text.shape):
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 shape {tuple(out.shape)} != text_tokens shape {tuple(text.shape)}",
        }
    if out.dtype != text.dtype:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"输出 dtype={out.dtype} 与 text_tokens.dtype={text.dtype} 不一致",
        }
    if not torch.isfinite(out.float()).all():
        return {"ok": False, "stage": "numerical", "detail": f"输出包含 NaN/Inf（case={case.name}）"}
    if case.name in ("normal_aligned", "degenerate_all_masked"):
        # 恒等残差的两个可验证场景：alpha=0（门控关断）与 vision 全 mask（贡献为 0）。
        if not torch.equal(out, text):
            return {
                "ok": False,
                "stage": "numerical",
                "detail": (
                    "alpha=0 或 vision_mask 全 0 时 cross-attn 贡献必须严格为 0，"
                    "输出必须逐位等于 text_tokens（恒等残差被破坏）"
                ),
            }
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    import sys

    return sys.modules[__name__]


def _build_module(alpha: float = 0.0, hidden: int = 32, heads: int = 4):
    reference = _reference()
    module = reference.GatedMultimodalCrossAttn(hidden_size=hidden, num_heads=heads)
    module = init_module(module, seed=606066)
    with torch.no_grad():
        module.alpha.fill_(float(alpha))
    return module


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_alpha_is_zero_initialised():
    reference = _reference()
    module = reference.GatedMultimodalCrossAttn(hidden_size=32, num_heads=4)
    assert module.alpha.numel() == 1
    assert float(module.alpha.detach().item()) == 0.0, "Flamingo 式门控 alpha 必须在 __init__ 中初始化为 0"


def test_alpha_zero_is_exact_identity():
    module = _build_module(alpha=0.0)
    text = torch.randn((2, 7, 32), generator=rng(11), dtype=torch.float32)
    vision = torch.randn((2, 9, 32), generator=rng(12), dtype=torch.float32)
    with torch.no_grad():
        out_no_mask = module(text, vision, None)
        mask = torch.ones((2, 9), dtype=torch.bool)
        mask[0, ::2] = False
        out_masked = module(text, vision, mask)
    assert torch.equal(out_no_mask, text), "alpha=0 时模块输出必须逐位等于 text_tokens"
    assert torch.equal(out_masked, text), "alpha=0 + 部分 mask 时输出仍必须逐位等于 text_tokens"


def test_all_masked_vision_falls_back_to_text():
    module = _build_module(alpha=0.9)
    text = torch.randn((2, 5, 32), generator=rng(21), dtype=torch.float32)
    vision = torch.randn((2, 7, 32), generator=rng(22), dtype=torch.float32)
    mask = torch.zeros((2, 7), dtype=torch.float32)
    with torch.no_grad():
        out = module(text, vision, mask)
    assert torch.isfinite(out).all(), "全 mask 时不得出现 NaN/Inf"
    assert torch.equal(out, text), "视觉 patch 全部无效时输出必须严格退化为 text_tokens"


def test_cross_attention_is_not_causal():
    """只保留最后一个视觉 patch 有效：第 0 个文本 token 也必须能看到它（无 causal mask）。"""
    module = _build_module(alpha=0.9)
    text = torch.randn((1, 6, 32), generator=rng(31), dtype=torch.float32)
    vision = torch.randn((1, 9, 32), generator=rng(32), dtype=torch.float32)
    mask = torch.zeros((1, 9), dtype=torch.bool)
    mask[0, -1] = True  # 只有最后一个 patch 有效（j=8 > i=0）
    with torch.no_grad():
        out = module(text, vision, mask)
    delta = (out - text).abs()
    assert delta[:, 0].max().item() > 1e-6, (
        "第 0 个文本 token 看不到最后一个视觉 patch —— cross-attention 被误加了 causal mask"
    )
    assert delta.max().item() > 1e-6


def test_masked_vision_positions_do_not_affect_output():
    """被 mask 掉的视觉 token 数值再怎么变，都不能影响输出（权重必须严格为 0）。"""
    module = _build_module(alpha=0.8)
    text = torch.randn((1, 4, 32), generator=rng(41), dtype=torch.float32)
    vision = torch.randn((1, 8, 32), generator=rng(42), dtype=torch.float32)
    mask = torch.ones((1, 8), dtype=torch.bool)
    mask[0, [1, 4, 6]] = False
    with torch.no_grad():
        out1 = module(text, vision, mask)
        polluted = vision.clone()
        polluted[0, [1, 4, 6]] = polluted[0, [1, 4, 6]] * 1000.0 + 1234.0
        out2 = module(text, polluted, mask)
    torch.testing.assert_close(out2, out1, rtol=1e-6, atol=1e-8)


def test_output_uses_text_length_and_dtype():
    module = _build_module(alpha=0.5)
    for st, sv in ((3, 17), (1, 9), (12, 12), (37, 13)):
        text = torch.randn((2, st, 32), generator=rng(100 + st), dtype=torch.float32)
        vision = torch.randn((2, sv, 32), generator=rng(200 + sv), dtype=torch.float32)
        with torch.no_grad():
            out = module(text, vision, None)
        assert tuple(out.shape) == (2, st, 32)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()


def test_gradients_flow_to_inputs_params_and_alpha():
    module = _build_module(alpha=0.5)
    text = torch.randn((2, 6, 32), generator=rng(51), dtype=torch.float32, requires_grad=True)
    vision = torch.randn((2, 9, 32), generator=rng(52), dtype=torch.float32, requires_grad=True)
    out = module(text, vision, None)
    assert out.requires_grad
    out.square().sum().backward()
    assert text.grad is not None and torch.isfinite(text.grad).all() and text.grad.abs().sum().item() > 0
    assert vision.grad is not None and torch.isfinite(vision.grad).all() and vision.grad.abs().sum().item() > 0
    assert module.alpha.grad is not None and torch.isfinite(module.alpha.grad).all()
    assert module.alpha.grad.abs().sum().item() > 0, "梯度没有回传到门控参数 alpha"
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient for {name}"


def test_noncontiguous_input_matches_contiguous():
    module = _build_module(alpha=0.4)
    text_base = torch.randn((2, 32, 7), generator=rng(61), dtype=torch.float32)
    vision_base = torch.randn((2, 32, 9), generator=rng(62), dtype=torch.float32)
    text = text_base.transpose(1, 2)
    vision = vision_base.transpose(1, 2)
    assert not text.is_contiguous() and not vision.is_contiguous()
    with torch.no_grad():
        out_noncontig = module(text, vision, None)
        out_contig = module(text.contiguous(), vision.contiguous(), None)
    torch.testing.assert_close(out_noncontig, out_contig, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
