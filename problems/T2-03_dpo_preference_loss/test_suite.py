"""T2-03 · 自动化测试套件：DPO 偏好 Loss 的符号方向 / 数值稳定 / 梯度隔离边界。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 极端负 margin 时 loss 必须有限（不能用 -log(sigmoid) 下溢成 Inf）
  2. ref_logps 不得携带梯度（参考模型是冻结锚点）
  3. 同时返回 loss / chosen_rewards / rejected_rewards
  4. 对数比方向是 policy - ref（写反会让模型朝劣化方向优化）
  5. policy == ref 时 loss 恰为 ln 2
  6. 非连续（slice 后）1-D 输入

CASE_SPECS 由四重门禁判题引擎消费（Gate 2/3）；pytest 函数是独立的性质测试。
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T2-03"

_CASE_CFG = {
    "normal_mixed_margin": dict(n=8, kind="random", noncontig=False),
    "prime_shape": dict(n=37, kind="random", noncontig=False),
    "degenerate_extreme_margin": dict(n=6, kind="extreme", noncontig=False),
    "degenerate_zero_margin": dict(n=5, kind="tie", noncontig=False),
    "noncontiguous_slice": dict(n=13, kind="random", noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_mixed_margin",
        kind="normal",
        seed=203_001,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="N=8 随机 margin（正负混合）：验证方向为 policy - ref 且反向梯度正确",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=203_002,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="N=37 质数 batch，随机 margin + 反向梯度",
    ),
    CaseSpec(
        name="degenerate_extreme_margin",
        kind="degenerate",
        seed=203_003,
        rtol=1e-5,
        atol=1e-4,
        requires_grad=False,
        note="beta*margin = ±200：-log(sigmoid) 会下溢成 Inf，-logsigmoid 必须给出有限值（≈200）",
    ),
    CaseSpec(
        name="degenerate_zero_margin",
        kind="degenerate",
        seed=203_004,
        rtol=1e-6,
        atol=1e-7,
        requires_grad=False,
        note="policy == ref：margin = 0，loss 必须精确等于 ln 2 ≈ 0.693147",
    ),
    CaseSpec(
        name="noncontiguous_slice",
        kind="noncontiguous",
        seed=203_005,
        rtol=1e-5,
        atol=1e-6,
        requires_grad=True,
        note="四个 logps 都是 base[::2] 切片得到的非连续 1-D 张量",
    ),
]


def _build_group(cfg: dict, seed: int) -> dict:
    """构造 (policy_chosen, policy_rejected, ref_chosen, ref_rejected) 四个张量。"""
    n = cfg["n"]
    mode = cfg["kind"]
    if mode == "tie":
        # policy == ref，chosen/rejected 的 margin 恒为 0 -> loss = ln 2
        policy_chosen = randn((n,), seed, scale=0.4) - 3.0
        policy_rejected = randn((n,), seed + 1, scale=0.4) - 3.5
        return {
            "policy_chosen_logps": policy_chosen,
            "policy_rejected_logps": policy_rejected,
            "ref_chosen_logps": policy_chosen.detach().clone(),
            "ref_rejected_logps": policy_rejected.detach().clone(),
        }
    if mode == "extreme":
        # 一半是极端负 margin（chosen 比 rejected 差 2000 nats），一半是极端正 margin。
        half = n // 2
        policy_chosen = torch.cat(
            [
                torch.full((half,), -2000.0),
                torch.full((n - half,), 0.0),
            ]
        )
        policy_rejected = torch.cat(
            [
                torch.full((half,), 0.0),
                torch.full((n - half,), -2000.0),
            ]
        )
        zeros = torch.zeros(n)
        return {
            "policy_chosen_logps": policy_chosen,
            "policy_rejected_logps": policy_rejected,
            "ref_chosen_logps": zeros.clone(),
            "ref_rejected_logps": zeros.clone(),
        }
    # 常规随机 margin：policy 与 ref 都有各自的序列对数概率
    policy_chosen = randn((n,), seed, scale=0.5) - 3.0
    policy_rejected = randn((n,), seed + 1, scale=0.5) - 3.2
    ref_chosen = randn((n,), seed + 2, scale=0.4) - 3.0
    ref_rejected = randn((n,), seed + 3, scale=0.4) - 3.2
    if cfg["noncontig"]:
        # 先做减法再切片，保证结果是 stride = 2 的非连续 1-D 张量。
        policy_chosen = (randn((2 * n,), seed, scale=0.5) - 3.0)[::2]
        policy_rejected = (randn((2 * n,), seed + 1, scale=0.5) - 3.2)[::2]
        ref_chosen = (randn((2 * n,), seed + 2, scale=0.4) - 3.0)[::2]
        ref_rejected = (randn((2 * n,), seed + 3, scale=0.4) - 3.2)[::2]
    return {
        "policy_chosen_logps": policy_chosen,
        "policy_rejected_logps": policy_rejected,
        "ref_chosen_logps": ref_chosen,
        "ref_rejected_logps": ref_rejected,
    }


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    inputs = _build_group(cfg, case.seed)
    if case.requires_grad:
        # 只有 policy 侧是叶子需要梯度；ref 侧保持 requires_grad=False（冻结锚点）。
        inputs["policy_chosen_logps"] = inputs["policy_chosen_logps"].detach()
        inputs["policy_chosen_logps"].requires_grad_(True)
        inputs["policy_rejected_logps"] = inputs["policy_rejected_logps"].detach()
        inputs["policy_rejected_logps"].requires_grad_(True)
    if cfg["noncontig"]:
        for key in ("policy_chosen_logps", "policy_rejected_logps", "ref_chosen_logps", "ref_rejected_logps"):
            assert not inputs[key].is_contiguous(), f"{key} must be non-contiguous"
    inputs["beta"] = 0.1
    inputs["seed"] = case.seed
    return inputs


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.compute_dpo_loss)


def forward(entry, inputs: dict):
    return entry.fn(
        inputs["policy_chosen_logps"],
        inputs["policy_rejected_logps"],
        inputs["ref_chosen_logps"],
        inputs["ref_rejected_logps"],
        inputs["beta"],
    )


def _log_ratio(inputs: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """用 float64 独立核算：chosen/rejected 对数比与 margin（policy - ref）。"""
    beta = float(inputs["beta"])
    chosen = inputs["policy_chosen_logps"].detach().to(torch.float64) - inputs["ref_chosen_logps"].detach().to(torch.float64)
    rejected = inputs["policy_rejected_logps"].detach().to(torch.float64) - inputs["ref_rejected_logps"].detach().to(torch.float64)
    return chosen, rejected, beta * (chosen - rejected)


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        return {
            "ok": False,
            "stage": "shape",
            "detail": f"必须返回 (loss, chosen_rewards, rejected_rewards) 三元组，got {type(out).__name__}",
        }
    loss, chosen_rewards, rejected_rewards = out
    if not isinstance(loss, torch.Tensor) or tuple(loss.shape) != ():
        return {"ok": False, "stage": "shape", "detail": "loss 必须是 0-dim 标量 Tensor"}
    if loss.dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"loss dtype 必须是 float32，got {loss.dtype}"}

    loss_value = float(loss.detach())
    if not math.isfinite(loss_value):
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"loss 出现 NaN/Inf（case={case.name}）：极端负 margin 下必须使用数值稳定的 logsigmoid",
        }

    inputs = ctx["inputs"]
    chosen_ratio, rejected_ratio, margins = _log_ratio(inputs)
    reward_dtype = chosen_rewards.dtype
    # ---- rewards 必须是 beta · (policy - ref) 且有限 -------------------
    expected_chosen = chosen_ratio * float(inputs["beta"])
    actual_chosen = chosen_rewards.detach().to(torch.float64)
    expected_rejected = rejected_ratio * float(inputs["beta"])
    actual_rejected = rejected_rewards.detach().to(torch.float64)
    if not torch.isfinite(actual_chosen).all() or not torch.isfinite(actual_rejected).all():
        return {"ok": False, "stage": "numerical", "detail": "rewards 含 NaN/Inf"}
    if reward_dtype != torch.float32:
        return {"ok": False, "stage": "shape", "detail": f"rewards dtype 必须是 float32，got {reward_dtype}"}
    for name, actual, expected in (
        ("chosen_rewards", actual_chosen, expected_chosen),
        ("rejected_rewards", actual_rejected, expected_rejected),
    ):
        diff = float((actual - expected).abs().max().item()) if actual.numel() else 0.0
        if diff > 1e-6:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": f"{name} 不等于 beta·(policy - ref)（符号/方向错误？）max_abs_diff={diff:.3e}",
            }

    # ---- 方向单调性：margin 全正 -> loss < ln2；全负 -> loss > ln2 ----
    log2 = math.log(2.0)
    if margins.numel():
        if bool((margins > 0).all()) and loss_value >= log2 + 1e-3:
            return {"ok": False, "stage": "numerical", "detail": f"margin 全正时 loss 必须 < ln2，got {loss_value}"}
        if bool((margins < 0).all()) and loss_value <= log2 - 1e-3:
            return {"ok": False, "stage": "numerical", "detail": f"margin 全负时 loss 必须 > ln2，got {loss_value}"}
        if bool((margins == 0).all()) and abs(loss_value - log2) > 1e-5:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": f"policy == ref（margin=0）时 loss 必须等于 ln2≈{log2:.6f}，got {loss_value}",
            }

    # ---- ref 侧不进入计算图；policy 侧必须保留梯度 --------------------
    policy_requires_grad = bool(inputs["policy_chosen_logps"].requires_grad)
    if policy_requires_grad and not loss.requires_grad:
        return {"ok": False, "stage": "grad", "detail": "loss 与 policy logps 的计算图断开，无法反向传播"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _stable_neg_logsigmoid(x: float) -> float:
    """-logsigmoid(x) = softplus(-x)，全实数域数值稳定的纯 Python 实现。"""
    z = -x
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_loss_and_rewards_match_manual_math():
    reference = _reference()
    policy_chosen = torch.tensor([-2.0, -1.0, -5.0, -3.3])
    policy_rejected = torch.tensor([-2.5, -0.5, -7.0, -4.0])
    ref_chosen = torch.tensor([-1.8, -1.2, -4.8, -3.0])
    ref_rejected = torch.tensor([-2.4, -0.4, -7.2, -4.2])
    beta = 0.1

    loss, chosen_rewards, rejected_rewards = reference.compute_dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta
    )

    manual = []
    for index in range(4):
        chosen_ratio = float(policy_chosen[index]) - float(ref_chosen[index])
        rejected_ratio = float(policy_rejected[index]) - float(ref_rejected[index])
        manual.append(_stable_neg_logsigmoid(beta * (chosen_ratio - rejected_ratio)))
        torch.testing.assert_close(
            chosen_rewards[index], torch.tensor(beta * chosen_ratio), rtol=1e-6, atol=1e-7
        )
        torch.testing.assert_close(
            rejected_rewards[index], torch.tensor(beta * rejected_ratio), rtol=1e-6, atol=1e-7
        )
    expected = sum(manual) / 4.0
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-6, atol=1e-7)


def test_zero_margin_loss_is_log_two():
    reference = _reference()
    zeros = torch.zeros(7)
    loss, chosen_rewards, rejected_rewards = reference.compute_dpo_loss(zeros, zeros, zeros, zeros, 0.1)
    torch.testing.assert_close(loss, torch.tensor(math.log(2.0)), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(chosen_rewards, torch.zeros(7))
    torch.testing.assert_close(rejected_rewards, torch.zeros(7))


def test_extreme_negative_margin_is_finite_and_linear():
    """beta*margin = -200 时 -logsigmoid 约等于 200；手写 -log(sigmoid) 会得到 Inf。"""
    reference = _reference()
    loss, chosen_rewards, rejected_rewards = reference.compute_dpo_loss(
        torch.tensor([-2000.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        0.1,
    )
    assert torch.isfinite(loss), "extreme negative margin produced non-finite loss"
    expected = _stable_neg_logsigmoid(0.1 * (-2000.0))
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=1e-6, atol=1e-4)
    assert abs(expected - 200.0) < 1e-6
    # 极端正 margin：loss -> 0（仍必须有限）
    loss_pos, _, _ = reference.compute_dpo_loss(
        torch.tensor([0.0]), torch.tensor([-2000.0]), torch.tensor([0.0]), torch.tensor([0.0]), 0.1
    )
    assert torch.isfinite(loss_pos)
    assert float(loss_pos) < 1e-6


def test_positive_margin_loss_below_log_two_and_reward_order():
    reference = _reference()
    policy_chosen = torch.tensor([0.0, -1.0, -2.0])
    policy_rejected = torch.tensor([-2.0, -3.0, -4.0])
    zeros = torch.zeros(3)
    loss, chosen_rewards, rejected_rewards = reference.compute_dpo_loss(
        policy_chosen, policy_rejected, zeros, zeros, 0.1
    )
    assert float(loss) < math.log(2.0), "chosen margin 更大时 loss 必须小于 ln2"
    assert bool((chosen_rewards > rejected_rewards).all()), "chosen_reward 必须大于 rejected_reward"


def test_ref_logps_do_not_receive_gradients():
    reference = _reference()
    policy_chosen = torch.tensor([-1.0, -2.0], requires_grad=True)
    policy_rejected = torch.tensor([-2.0, -3.0], requires_grad=True)
    ref_chosen = torch.tensor([-1.2, -2.1], requires_grad=True)
    ref_rejected = torch.tensor([-1.9, -2.8], requires_grad=True)

    loss, chosen_rewards, rejected_rewards = reference.compute_dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected, 0.1
    )
    (loss + chosen_rewards.sum() + rejected_rewards.sum()).backward()

    assert ref_chosen.grad is None, "ref_chosen_logps 必须 detach，不得接收梯度"
    assert ref_rejected.grad is None, "ref_rejected_logps 必须 detach，不得接收梯度"
    assert policy_chosen.grad is not None and torch.isfinite(policy_chosen.grad).all()
    assert policy_rejected.grad is not None and torch.isfinite(policy_rejected.grad).all()


def test_noncontiguous_slice_inputs_match_contiguous():
    reference = _reference()
    generator = rng(9090)
    policy_chosen = torch.randn((40,), generator=generator)[::2]
    policy_rejected = torch.randn((40,), generator=rng(9091))[::2]
    ref_chosen = torch.randn((40,), generator=rng(9092))[::2]
    ref_rejected = torch.randn((40,), generator=rng(9093))[::2]
    assert not policy_chosen.is_contiguous()

    out_noncontig = reference.compute_dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, 0.1)
    out_contig = reference.compute_dpo_loss(
        policy_chosen.contiguous(),
        policy_rejected.contiguous(),
        ref_chosen.contiguous(),
        ref_rejected.contiguous(),
        0.1,
    )
    for left, right in zip(out_noncontig, out_contig):
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)


def test_output_structure_is_strict():
    reference = _reference()
    out = reference.compute_dpo_loss(torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), 0.1)
    assert isinstance(out, tuple) and len(out) == 3
    loss, chosen_rewards, rejected_rewards = out
    assert tuple(loss.shape) == ()
    assert chosen_rewards.shape == (2,) and rejected_rewards.shape == (2,)
    assert loss.dtype == torch.float32


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
