"""T2-04 · 自动化测试套件：GRPO 组内优势 / PPO clip / Schulman KL / 掩码边界。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 组内奖励全相同（std=0）时优势安全归零，不产生 NaN
  2. Schulman 一阶无偏非负 KL: exp(ref-cur) - (ref-cur) - 1
  3. 优势在组内归一化而不是跨 batch 混合归一化
  4. 变长 response 的 response_mask 逐 token 生效，padding 不污染结果
  5. ratio 超出 [1-eps, 1+eps] 时被正确 clip
  6. group_size = 1 时 std=0（unbiased std 会变 NaN），优势安全归零

CASE_SPECS 由四重门禁判题引擎消费（Gate 2/3）；pytest 函数是独立的性质测试。
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T2-04"

_CASE_CFG = {
    # rewards 是长度为 B = num_prompts*group_size 的完整展平奖励列表（行优先）。
    # 两个 prompt 的组内奖励分布完全一致：全局归一化恰好等价于组内归一化。
    "normal_group_matched": dict(
        prompts=2,
        group=4,
        seq=8,
        rewards=[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        lengths=None,
        noncontig=False,
        old_mode="noise",
    ),
    # 变长 response + padding 位置注入极端 logps，专门击穿漏 mask 的实现。
    "prime_variable_mask": dict(
        prompts=2,
        group=3,
        seq=13,
        rewards=[1.0, 0.0, 2.0, 1.0, 0.0, 2.0],
        lengths=[13, 9, 13, 7, 11, 5],
        noncontig=False,
        old_mode="noise",
    ),
    # 组内奖励全部相同：std == 0 -> advantage 必须置 0（旧采样比恒为 1）。
    "degenerate_all_equal_rewards": dict(
        prompts=2,
        group=4,
        seq=6,
        rewards=[1.0] * 8,
        lengths=None,
        noncontig=False,
        old_mode="same",
    ),
    # group_size = 1：组内 std 必为 0（unbiased 估计会给出 NaN）。
    "degenerate_group_size_one": dict(
        prompts=3,
        group=1,
        seq=5,
        rewards=[1.0, 0.5, 0.3],
        lengths=None,
        noncontig=False,
        old_mode="noise",
        # 每行给不同的旧策略偏移 -> ratio 差异显著（跨 batch 归一化的缺陷不再被抵消）。
        old_shift=[0.7, 0.0, -0.7],
    ),
    "noncontiguous_view": dict(
        prompts=2,
        group=2,
        seq=7,
        rewards=[1.0, 0.0, 1.0, 0.0],
        lengths=None,
        noncontig=True,
        old_mode="noise",
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_group_matched",
        kind="normal",
        seed=204_001,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="P=2,G=4,T=8 全 1 mask：组内归一化 + PPO clip + KL + 反向梯度",
    ),
    CaseSpec(
        name="prime_variable_mask",
        kind="prime",
        seed=204_002,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="T=13 变长 response + padding 注入极端 logps：response_mask 必须逐 token 生效",
    ),
    CaseSpec(
        name="degenerate_all_equal_rewards",
        kind="degenerate",
        seed=204_003,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="组内奖励全 1.0 -> std=0 -> advantage=0；loss 退化为 kl_beta*KL，不得 NaN",
    ),
    CaseSpec(
        name="degenerate_group_size_one",
        kind="degenerate",
        seed=204_004,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=False,
        note="G=1：组内 std=0（unbiased std=NaN），优势必须安全归零",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=204_005,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="logps/old/ref 均由 [T,B].transpose(0,1) 构造的非连续 [B,T] 张量",
    ),
]


def _build_tensors(cfg: dict, seed: int) -> dict:
    batch = cfg["prompts"] * cfg["group"]
    seq = cfg["seq"]

    if cfg["noncontig"]:
        base = randn((seq, batch), seed, scale=0.3)
        noise_old = randn((seq, batch), seed + 1, scale=0.05)
        noise_ref = randn((seq, batch), seed + 2, scale=0.1)
        logps = base.transpose(0, 1)
        old_logps = (base + noise_old).transpose(0, 1)
        ref_logps = (base + noise_ref).transpose(0, 1)
    else:
        logps = randn((batch, seq), seed, scale=0.3)
        noise_old = randn((batch, seq), seed + 1, scale=0.05)
        noise_ref = randn((batch, seq), seed + 2, scale=0.1)
        if cfg["old_mode"] == "same":
            # 完全相同的旧策略：ratio 必须精确等于 1。
            old_logps = logps.detach().clone()
            ref_logps = logps + 0.5
        elif cfg.get("old_shift") is not None:
            # old = logps - shift -> ratio = exp(shift)，逐行拉开重要性采样比。
            shift = torch.tensor(cfg["old_shift"], dtype=torch.float32).unsqueeze(1)
            old_logps = logps - shift
            ref_logps = logps + noise_ref
        else:
            old_logps = logps + noise_old
            ref_logps = logps + noise_ref

    lengths = cfg["lengths"]
    if lengths is None:
        response_mask = torch.ones((batch, seq), dtype=torch.float32)
    else:
        positions = torch.arange(seq).unsqueeze(0)
        response_mask = (positions < torch.tensor(lengths).unsqueeze(1)).to(torch.float32)
        # padding 位置塞入垃圾值：只要 mask 生效，它们就绝不该影响 loss。
        pad = response_mask < 0.5
        logps = torch.where(pad, torch.full_like(logps, -4.0), logps)
        old_logps = torch.where(pad, torch.zeros_like(old_logps), old_logps)
        ref_logps = torch.where(pad, torch.full_like(ref_logps, 4.0), ref_logps)

    rewards = torch.tensor(cfg["rewards"], dtype=torch.float32)
    assert rewards.numel() == batch, f"rewards must have B={batch} entries, got {rewards.numel()}"

    return {
        "logps": logps,
        "old_logps": old_logps,
        "ref_logps": ref_logps,
        "rewards": rewards,
        "response_mask": response_mask,
    }


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    inputs = _build_tensors(cfg, case.seed)
    if case.requires_grad:
        inputs["logps"] = inputs["logps"].detach().clone().requires_grad_(True)
    if cfg["noncontig"]:
        for key in ("logps", "old_logps", "ref_logps"):
            assert not inputs[key].is_contiguous(), f"{key} must be non-contiguous"
    inputs["group_size"] = cfg["group"]
    inputs["clip_eps"] = 0.2
    inputs["kl_beta"] = 0.04
    inputs["seed"] = case.seed
    return inputs


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.compute_grpo_loss)


def forward(entry, inputs: dict):
    return entry.fn(
        inputs["logps"],
        inputs["old_logps"],
        inputs["ref_logps"],
        inputs["rewards"],
        inputs["response_mask"],
        inputs["group_size"],
        inputs["clip_eps"],
        inputs["kl_beta"],
    )


def _kl_reference(inputs: dict) -> torch.Tensor:
    """用 float64 独立核算 mask 加权平均的 Schulman k1 KL。"""
    mask = inputs["response_mask"].detach().to(torch.float64)
    log_ref_ratio = inputs["ref_logps"].detach().to(torch.float64) - inputs["logps"].detach().to(torch.float64)
    kl = torch.expm1(log_ref_ratio) - log_ref_ratio
    return (kl * mask).sum() / mask.sum()


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"loss 必须是 Tensor，got {type(out).__name__}"}
    if tuple(out.shape) != ():
        return {"ok": False, "stage": "shape", "detail": f"loss 必须是 0-dim 标量，got shape {list(out.shape)}"}
    if out.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"loss dtype 必须是 float32，got {out.dtype}"}
    value = float(out.detach())
    if not math.isfinite(value):
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"loss 出现 NaN/Inf（case={case.name}）：组内 std=0 时必须把优势安全归零",
        }

    inputs = ctx["inputs"]
    if inputs["logps"].requires_grad and not out.requires_grad:
        return {"ok": False, "stage": "grad", "detail": "loss 与 logps 的计算图断开，无法反向传播"}

    # ---- 组内奖励全相同：advantage 必为 0，loss 必须精确等于 kl_beta*KL ----
    if case.name == "degenerate_all_equal_rewards":
        expected = float(inputs["kl_beta"]) * float(_kl_reference(inputs))
        if abs(value - expected) > 1e-6:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": (
                    f"组内奖励全相同时 advantage 必须为 0、loss 应等于 kl_beta*KL={expected:.6f}，"
                    f"got {value:.6f}"
                ),
            }

    # ---- 变长 mask：padding 位置换成任何垃圾值都不得改变 loss -------------
    if case.name == "prime_variable_mask":
        pad = inputs["response_mask"] < 0.5
        with torch.no_grad():
            probe = candidate.compute_grpo_loss(
                torch.where(pad, torch.full_like(inputs["logps"], 1.7), inputs["logps"]).detach(),
                torch.where(pad, torch.full_like(inputs["old_logps"], -2.5), inputs["old_logps"]).detach(),
                torch.where(pad, torch.full_like(inputs["ref_logps"], 3.3), inputs["ref_logps"]).detach(),
                inputs["rewards"],
                inputs["response_mask"],
                inputs["group_size"],
                inputs["clip_eps"],
                inputs["kl_beta"],
            )
        probe_value = float(probe)
        if not math.isfinite(probe_value) or abs(probe_value - value) > 1e-6:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": (
                    "padding 位置的 logps 变化改变了 loss：response_mask 未逐 token 参与 pg/KL 归约"
                    f"（base={value:.6f}, perturbed={probe_value:.6f}）"
                ),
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


def test_advantage_is_normalized_within_group():
    """给某个 prompt 的全部奖励加同一个常数不应改变 loss（组内归一化的核心性质）。"""
    reference = _reference()
    batch, seq, group = 6, 5, 3
    logps = torch.randn((batch, seq), generator=rng(1234)) * 0.05
    old = logps.clone()
    ref = logps + 0.1
    mask = torch.ones((batch, seq))
    rewards = torch.tensor([1.0, 0.0, 2.0, 0.4, 0.6, 0.2])
    # 组 0 全部 +10、组 1 全部 -3：组内相对大小不变 -> 优势不变。
    shifted = torch.tensor([11.0, 10.0, 12.0, -2.6, -2.4, -2.8])
    loss_a = reference.compute_grpo_loss(logps, old, ref, rewards, mask, group)
    loss_b = reference.compute_grpo_loss(logps, old, ref, shifted, mask, group)
    torch.testing.assert_close(loss_a, loss_b, rtol=1e-5, atol=1e-6)

    # 反例：如果错误地按"全部 6 个回答"混合归一化，这个平移会改变 loss。
    global_shifted = rewards + torch.tensor([10.0, 10.0, 10.0, -10.0, -10.0, -10.0])
    # 说明两个分布确实不同：组内均值发生平移但相对差保持。
    assert not torch.allclose(rewards, global_shifted)


def test_all_equal_rewards_give_zero_advantage_and_kl_only_loss():
    reference = _reference()
    batch, seq, group = 8, 6, 4
    logps = torch.randn((batch, seq), generator=rng(7)) * 0.2
    old = logps.clone()  # ratio == 1
    ref = logps + 0.5  # KL 每 token = expm1(0.5) - 0.5
    mask = torch.ones((batch, seq))
    rewards = torch.ones(batch)  # 组内 std == 0 -> advantage 必须为 0
    loss = reference.compute_grpo_loss(logps, old, ref, rewards, mask, group)
    assert torch.isfinite(loss), "all-equal rewards produced NaN/Inf"
    expected = 0.04 * (math.expm1(0.5) - 0.5)
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-5, atol=1e-7)


def test_response_mask_blocks_padding_pollution():
    reference = _reference()
    batch, seq, group = 4, 7, 2
    logps = torch.randn((batch, seq), generator=rng(11)) * 0.2
    old = logps.clone()
    ref = logps + 0.2
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss_clean = reference.compute_grpo_loss(logps, old, ref, rewards, mask, group)

    pad = mask < 0.5
    logps_dirty = torch.where(pad, torch.full_like(logps, 5.0), logps)
    old_dirty = torch.where(pad, torch.full_like(old, -3.0), old)
    ref_dirty = torch.where(pad, torch.full_like(ref, -5.0), ref)
    loss_dirty = reference.compute_grpo_loss(logps_dirty, old_dirty, ref_dirty, rewards, mask, group)
    # padding 位置的垃圾值必须被完全屏蔽掉（逐位相同）。
    torch.testing.assert_close(loss_clean, loss_dirty, rtol=0.0, atol=1e-7)

    # 全部 mask 为 0 时返回 0.0 而非 NaN。
    empty = reference.compute_grpo_loss(logps, old, ref, rewards, torch.zeros((batch, seq)), group)
    assert float(empty) == 0.0


def test_ppo_ratio_clipping():
    reference = _reference()
    batch, seq = 2, 4
    rewards = torch.tensor([1.0, 0.0])  # G=2 -> advantage = ±0.9998
    advantage = 0.5 / (0.5 + 1e-4)
    old = torch.zeros((batch, seq))

    # 上界：mask 只留 advantage>0 的那条回答，log_ratio=2 -> ratio=e^2 >> 1.2
    mask_pos = torch.zeros((batch, seq))
    mask_pos[0] = 1.0
    logps = torch.full((batch, seq), 2.0)
    loss = reference.compute_grpo_loss(logps, old, logps.clone(), rewards, mask_pos, 2, clip_eps=0.2)
    torch.testing.assert_close(loss, torch.tensor(-1.2 * advantage), rtol=1e-5, atol=1e-6)
    # 继续增大 ratio 不应再改变 loss（已被 clip 住）
    logps_far = torch.full((batch, seq), 4.0)
    loss_far = reference.compute_grpo_loss(logps_far, old, logps_far.clone(), rewards, mask_pos, 2, clip_eps=0.2)
    torch.testing.assert_close(loss_far, loss, rtol=1e-6, atol=1e-7)

    # 下界：mask 只留 advantage<0 的那条回答，log_ratio=-2 -> ratio=0.135 < 0.8
    mask_neg = torch.zeros((batch, seq))
    mask_neg[1] = 1.0
    logps_neg = torch.full((batch, seq), -2.0)
    loss_neg = reference.compute_grpo_loss(logps_neg, old, logps_neg.clone(), rewards, mask_neg, 2, clip_eps=0.2)
    torch.testing.assert_close(loss_neg, torch.tensor(0.8 * advantage), rtol=1e-5, atol=1e-6)


def test_schulman_kl_formula():
    reference = _reference()
    batch, seq, group = 4, 5, 2
    logps = torch.randn((batch, seq), generator=rng(31)) * 0.2
    old = logps.clone()
    ref = logps + 0.3
    rewards = torch.ones(batch)  # advantage = 0 -> 只留下 KL 项
    mask = torch.ones((batch, seq))
    loss = reference.compute_grpo_loss(logps, old, ref, rewards, mask, group)
    expected = 0.04 * (math.expm1(0.3) - 0.3)  # exp(0.3)-0.3-1 = expm1(0.3)-0.3
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-5, atol=1e-7)


def test_gradients_only_on_valid_tokens():
    reference = _reference()
    batch, seq, group = 4, 6, 2
    logps = (torch.randn((batch, seq), generator=rng(41)) * 0.2).requires_grad_(True)
    old = logps.detach().clone()
    ref = logps.detach() + 0.2
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    mask = torch.zeros((batch, seq))
    mask[:, :3] = 1.0
    loss = reference.compute_grpo_loss(logps, old, ref, rewards, mask, group)
    loss.backward()
    assert logps.grad is not None
    assert torch.isfinite(logps.grad).all()
    assert torch.count_nonzero(logps.grad[:, 3:]) == 0, "padding 位置不得有梯度"


def test_group_size_one_std_zero_is_safe():
    reference = _reference()
    batch, seq = 3, 5
    logps = torch.randn((batch, seq), generator=rng(51)) * 0.2
    old = logps + 0.05
    ref = logps + 0.2
    mask = torch.ones((batch, seq))
    rewards = torch.tensor([1.0, 0.5, 0.3])
    loss = reference.compute_grpo_loss(logps, old, ref, rewards, mask, 1)
    assert torch.isfinite(loss), "group_size=1 produced NaN (unbiased std trap)"
    # 组内只有 1 个样本 -> advantage 必须归零 -> loss 只剩 KL 项
    expected = 0.04 * float((torch.expm1(ref.double() - logps.double()) - (ref.double() - logps.double())).mean())
    torch.testing.assert_close(loss, torch.tensor(expected, dtype=torch.float32), rtol=1e-5, atol=1e-7)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
