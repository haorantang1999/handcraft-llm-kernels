"""T1-07 · 自动化测试套件：对称 CLIP InfoNCE（L2 归一化 + log 温度截断 + 双向 CE）。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 未归一化输入特征必须先 L2 归一化；全 0 向量不得产生 NaN
  2. logit_scale 是 log 空间参数，exp 后上限必须 clamp 到 100.0
  3. 图文双向交叉熵取平均（缺失任一方向都是错的）
  4. 特征整体缩放不改变 loss（归一化的直接推论）
  5. 非连续（transpose 后）输入必须支持
  6. requires_grad：loss 对两路特征与 logit_scale 都有有限梯度

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的
独立性质测试（归一化不变性、对称性、均匀相似度 = log B、温度 clamp 等）。
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-07"

_EPS = 1e-12

#: 每个用例的 shape / 特征构造方式 / 温度完全由 name 唯一决定。
#: mode:
#:   shared_normalized  - 图文共享同一组“已归一化”特征（对称相似度矩阵，normal 用例）
#:   shared_raw         - 图文共享同一组“未归一化”特征（对称相似度矩阵 + 需归一化）
#:   near_orthogonal    - 图文近正交（logits 量级 ~O(1)，用于让 clamp(100) 可观测）
#:   zero_text_row      - text 第 0 行是全 0 向量（验证 eps 防 NaN）
#:   distinct_raw       - 两路互不相同的未归一化特征（相似度矩阵不对称）
_CASE_CFG = {
    "normal_aligned": dict(b=4, d=16, mode="shared_normalized", logit_scale=math.log(2.0), noncontig=False),
    "prime_shape": dict(b=3, d=13, mode="shared_raw", logit_scale=0.0, noncontig=False),
    "degenerate_huge_scale": dict(b=3, d=8, mode="near_orthogonal", logit_scale=12.0, noncontig=False),
    "degenerate_zero_vectors": dict(b=3, d=8, mode="zero_text_row", logit_scale=math.log(15.0), noncontig=False),
    "noncontiguous_view": dict(b=2, d=16, mode="distinct_raw", logit_scale=math.log(25.0), noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=170101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="B=4,D=16 已归一化且图文共享特征（对称相似度）：归一化不得改变结果",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=170202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=3,D=13 质数尺寸 + 未归一化共享特征：必须先 L2 归一化再算内积 + 反向梯度",
    ),
    CaseSpec(
        name="degenerate_huge_scale",
        kind="degenerate",
        seed=170303,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="logit_scale=12（exp≈162754）必须被 clamp 到 100；图文近正交使 clamp 可观测",
    ),
    CaseSpec(
        name="degenerate_zero_vectors",
        kind="degenerate",
        seed=170304,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="text 含全 0 特征行：eps 防 0/0，loss 必须有限",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=170404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="transpose 得到的非连续 [B, D] 特征 + 反向梯度（含 logit_scale）",
    ),
]


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(_EPS)


def _build_embeds(cfg: dict, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """由配置唯一确定地构造 (image_embeds, text_embeds)。"""
    b, d, mode = cfg["b"], cfg["d"], cfg["mode"]
    if mode == "shared_normalized":
        base = _normalize(randn((b, d), seed))
        return base.clone(), base.clone()
    if mode == "shared_raw":
        base = randn((b, d), seed)
        return base.clone(), base.clone()
    if mode == "near_orthogonal":
        # 图像取前 B 个标准基向量；文本取第 2 组基向量 + 1% 噪声并归一化。
        # 两路几乎正交 -> 余弦相似度 ~1e-2 -> clamp(100) 后 logits 仍是 O(1)，
        # 而不 clamp 时 logits 会被放大 1600 倍直接饱和，数值差异巨大。
        image = torch.zeros((b, d), dtype=torch.float32)
        image[torch.arange(b), torch.arange(b)] = 1.0
        text = torch.zeros((b, d), dtype=torch.float32)
        text[torch.arange(b), b + torch.arange(b)] = 1.0
        noise = randn((b, d), seed + 1) * 0.01
        return image, _normalize(text + noise)
    if mode == "zero_text_row":
        image = _normalize(randn((b, d), seed))
        text = _normalize(randn((b, d), seed + 1))
        text[0] = 0.0
        return image, text
    if mode == "distinct_raw":
        image = randn((b, d), seed) * 2.0
        text = randn((b, d), seed + 1) * 3.0
        return image, text
    raise AssertionError(f"unknown mode {mode!r}")


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    if cfg["noncontig"]:
        # 先造 [D, B]（连续）再 transpose(0, 1) -> 逻辑形状 [B, D]、内存非连续。
        image = (randn((cfg["d"], cfg["b"]), case.seed) * 2.0).transpose(0, 1)
        text = (randn((cfg["d"], cfg["b"]), case.seed + 1) * 3.0).transpose(0, 1)
    else:
        image, text = _build_embeds(cfg, case.seed)

    logit_scale = torch.tensor(float(cfg["logit_scale"]), dtype=torch.float32)
    if case.requires_grad:
        # 三张量都必须是叶子节点，Gate 3 才能拿到 .grad。
        image = image.detach().clone().requires_grad_(True)
        text = text.detach().clone().requires_grad_(True)
        logit_scale = logit_scale.detach().clone().requires_grad_(True)
    return {
        "image_embeds": image,
        "text_embeds": text,
        "logit_scale": logit_scale,
        "b": cfg["b"],
        "d": cfg["d"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.clip_infonce_loss)


def forward(entry, inputs: dict):
    return entry.fn(inputs["image_embeds"], inputs["text_embeds"], inputs["logit_scale"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"loss 必须是 Tensor，实际 {type(out).__name__}"}
    if out.numel() != 1:
        return {"ok": False, "stage": "shape", "detail": f"loss 必须是标量，实际 shape={tuple(out.shape)}"}
    if out.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"loss dtype 必须是 float32，实际 {out.dtype}"}
    if not torch.isfinite(out).all():
        return {"ok": False, "stage": "numerical", "detail": f"loss 出现 NaN/Inf（case={case.name}）"}
    if float(out.item()) < -1e-6:
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"交叉熵 loss 必须非负，实际 {float(out.item()):.6g}（case={case.name}）",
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


def _manual_loss(image: torch.Tensor, text: torch.Tensor, scale: float) -> torch.Tensor:
    """独立手写实现：归一化 -> 固定 scale 的 logits -> 双向交叉熵平均。"""
    image_n = _normalize(image.to(torch.float32))
    text_n = _normalize(text.to(torch.float32))
    logits = scale * torch.matmul(image_n, text_n.transpose(-1, -2))

    def _ce(mat: torch.Tensor) -> torch.Tensor:
        return -(mat.diagonal() - torch.logsumexp(mat, dim=-1)).mean()

    return 0.5 * (_ce(logits) + _ce(logits.transpose(-1, -2)))


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_reference_matches_manual_symmetric_formula():
    reference = _reference()
    image = randn((4, 16), 1001) * 2.5
    text = randn((4, 16), 1002) * 0.4
    scale_log = torch.tensor(math.log(10.0))
    out = reference.clip_infonce_loss(image, text, scale_log)
    expected = _manual_loss(image, text, scale=10.0)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_normalization_makes_loss_scale_invariant():
    reference = _reference()
    image = randn((4, 16), 11) * 3.7
    text = randn((4, 16), 12) * 0.11
    scale_log = torch.tensor(math.log(10.0))
    loss = reference.clip_infonce_loss(image, text, scale_log)
    loss_rescaled = reference.clip_infonce_loss(image * 5.0, text / 7.0, scale_log)
    torch.testing.assert_close(loss_rescaled, loss, rtol=1e-6, atol=1e-7)
    # 该性质必须有区分度：不做归一化的“裸内积”版本会得到完全不同的 loss。
    raw_logits = scale_log.exp() * torch.matmul(image.to(torch.float32), text.to(torch.float32).t())
    raw_ce = 0.5 * (
        -(raw_logits.diagonal() - torch.logsumexp(raw_logits, dim=-1)).mean()
        + -(raw_logits.t().diagonal() - torch.logsumexp(raw_logits.t(), dim=-1)).mean()
    )
    assert abs(float(loss.item()) - float(raw_ce.item())) > 1e-3, "归一化步骤没有产生任何数值影响？"


def test_loss_is_symmetric_under_modality_swap():
    reference = _reference()
    image = randn((5, 12), 21) * 2.0
    text = randn((5, 12), 22) * 0.5
    scale_log = torch.tensor(math.log(20.0))
    left = reference.clip_infonce_loss(image, text, scale_log)
    right = reference.clip_infonce_loss(text, image, scale_log)
    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)


def test_uniform_similarity_gives_log_batch_size():
    """所有特征相同（或全 0）时 softmax 均匀 -> loss 必须精确等于 ln(B)。"""
    reference = _reference()
    batch, dim = 5, 8
    vector = _normalize(randn((1, dim), 31))
    image = vector.expand(batch, dim).contiguous()
    text = vector.expand(batch, dim).contiguous()
    scale_log = torch.tensor(math.log(3.0))
    torch.testing.assert_close(
        reference.clip_infonce_loss(image, text, scale_log),
        torch.tensor(math.log(batch), dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    # 全 0 特征：归一化分母被 eps clamp -> 内积 0 -> softmax 均匀 -> 同样是 ln(B)。
    zeros = torch.zeros((batch, dim), dtype=torch.float32)
    torch.testing.assert_close(
        reference.clip_infonce_loss(zeros, zeros, scale_log),
        torch.tensor(math.log(batch), dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_zero_vectors_do_not_produce_nan():
    reference = _reference()
    image = randn((3, 8), 41)
    text = randn((3, 8), 42)
    image[1] = 0.0
    text[2] = 0.0
    out = reference.clip_infonce_loss(image, text, torch.tensor(math.log(15.0)))
    assert torch.isfinite(out).all(), "含全 0 特征行时 loss 出现 NaN/Inf（eps 防护缺失）"


def test_logit_scale_is_clamped_to_100():
    reference = _reference()
    cfg = _CASE_CFG["degenerate_huge_scale"]
    image, text = _build_embeds(cfg, 170303)
    out = reference.clip_infonce_loss(image, text, torch.tensor(12.0))
    # exp(12) ≈ 162754.8 > 100，必须被裁到 100。
    expected_clamped = _manual_loss(image, text, scale=100.0)
    torch.testing.assert_close(out, expected_clamped, rtol=1e-5, atol=1e-6)
    # 与 log(100) 的输入（exp 恰好 100）结果一致。
    out_log100 = reference.clip_infonce_loss(image, text, torch.tensor(math.log(100.0)))
    torch.testing.assert_close(out, out_log100, rtol=1e-5, atol=1e-6)
    # 若漏掉 clamp，loss 会几乎塌缩到 0，差异必须可观测。
    unclamped = _manual_loss(image, text, scale=math.exp(12.0))
    assert abs(float(out.item()) - float(unclamped.item())) > 0.1, "clamp(100) 没有生效（loss 与未截断实现几乎一致）"


def test_gradients_flow_to_inputs_and_logit_scale():
    reference = _reference()
    image = torch.randn((4, 16), generator=rng(51), dtype=torch.float32, requires_grad=True)
    text = torch.randn((4, 16), generator=rng(52), dtype=torch.float32, requires_grad=True)
    scale_log = torch.tensor(math.log(10.0), requires_grad=True)
    loss = reference.clip_infonce_loss(image, text, scale_log)
    assert loss.requires_grad
    loss.backward()
    assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.abs().sum().item() > 0
    assert text.grad is not None and torch.isfinite(text.grad).all() and text.grad.abs().sum().item() > 0
    assert scale_log.grad is not None and torch.isfinite(scale_log.grad).all()
    assert scale_log.grad.abs().sum().item() > 0, "梯度没有回传到 logit_scale"


def test_noncontiguous_input_matches_contiguous():
    reference = _reference()
    image = torch.randn((16, 4), generator=rng(61), dtype=torch.float32).transpose(0, 1)
    text = torch.randn((16, 4), generator=rng(62), dtype=torch.float32).transpose(0, 1)
    assert not image.is_contiguous() and not text.is_contiguous()
    scale_log = torch.tensor(math.log(20.0))
    out_noncontig = reference.clip_infonce_loss(image, text, scale_log)
    out_contig = reference.clip_infonce_loss(image.contiguous(), text.contiguous(), scale_log)
    torch.testing.assert_close(out_noncontig, out_contig, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
