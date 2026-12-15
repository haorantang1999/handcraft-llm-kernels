"""T3-04 · 自动化测试套件：投机采样无损接受/拒绝准则与残差重采样。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. K 个草稿全部被接受 -> 追加从 p_target[K] 采样的 bonus token（长度 K+1）
  2. 首次拒绝在位置 i -> 从残差分布 max(0, p_target - p_draft) 归一化后重采样并截断（长度 i+1）
  3. uniform_rands 边界：u=0 时 p_target>0 必接受；u=1 时（严格小于比较）必拒绝
  4. 残差分布的支撑集只能是 {j : p_target[j] > p_draft[j]}
  5. 非连续（transpose 得到）probs 必须支持
  6. requires_grad=False 语义：输出是 Python list[int]，同 seed generator 可复现

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数是给人看的
独立性质测试（断言精确期望输出，而不是简单的"候选 vs 参考"）。

确定性设计：所有"拒绝"位置都构造成残差分布恰好是 one-hot，
因此残差重采样的结果与浮点细节 / 张量内存布局无关，判题 100% 可复现。
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, randn, rng, run_case

PROBLEM_ID = "T3-04"

#: 拒绝行里草稿 token 的下标（接受概率 alpha = 0.795 / 0.80 = 0.99375）。
_REJECT_DRAFT_TOKEN = 1
#: 拒绝行里残差的 one-hot 支撑下标（= V - 1），即重采样必然得到的 token。
_REJECT_RESIDUAL_TOKEN = -1
#: 拒绝行对应的必然拒绝随机数（0.999 > alpha）。
_REJECT_UNIFORM_RAND = 0.999

_CASE_CFG = {
    "normal_mixed_path": dict(k=5, v=16, reject_at=(2,), force_rands=None, bonus=3, noncontig=False),
    "prime_all_accept_bonus": dict(k=7, v=13, reject_at=(), force_rands=0.0, bonus=11, noncontig=False),
    "degenerate_u_one_first_reject": dict(k=4, v=16, reject_at=(0,), force_rands=1.0, bonus=2, noncontig=False),
    "degenerate_u_zero_all_accept": dict(k=3, v=5, reject_at=(), force_rands=0.0, bonus=2, noncontig=False),
    "noncontiguous_probs": dict(k=4, v=16, reject_at=(1,), force_rands=None, bonus=6, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_mixed_path",
        kind="normal",
        seed=340101,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="K=5,V=16：前两个位置接受、第 3 个位置（i=2）首次拒绝 -> 残差重采样 + 截断，长度 3",
    ),
    CaseSpec(
        name="prime_all_accept_bonus",
        kind="prime",
        seed=340202,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="K=7,V=13（质数维度）全部接受 -> 必须追加 1 个 bonus token，长度 K+1=8",
    ),
    CaseSpec(
        name="degenerate_u_one_first_reject",
        kind="degenerate",
        seed=340303,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="uniform_rands 全为 1（严格小于比较的边界）-> 位置 0 必然拒绝，长度 1",
    ),
    CaseSpec(
        name="degenerate_u_zero_all_accept",
        kind="degenerate",
        seed=340304,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="uniform_rands 全为 0（u=0 边界）-> 全部接受并追加 bonus，长度 K+1=4",
    ),
    CaseSpec(
        name="noncontiguous_probs",
        kind="noncontiguous",
        seed=340404,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="transpose 得到的非连续 draft_probs/target_probs；位置 1 首次拒绝，长度 2",
    ),
]


# ---------------------------------------------------------------------------
# deterministic input builders
# ---------------------------------------------------------------------------
def _accept_row(vocab_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """构造一个"必然接受"的位置：target 行与 draft 行完全相同 -> alpha = 1，u=0.5 必接受。"""
    row = torch.softmax(randn((vocab_size,), seed), dim=-1)
    token = int(torch.argmax(row).item())
    return row, row.clone(), token, 0.5


def _rejection_row(vocab_size: int) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """构造一个"必然拒绝"的位置，且残差分布恰好是 one-hot(V-1)。

    除两个特例外两行逐元素完全相同 -> 残差 max(0, p_target - p_draft) 为 0；
    draft[1]=0.80 > target[1]=0.795 -> 该项残差被 clamp 成 0；
    target[V-1]=0.006 > draft[V-1]=0.001 -> 唯一正残差，归一化后为 one-hot(V-1)。
    接受概率 alpha = 0.795 / 0.80 = 0.99375 > 0.999? 否 -> u=0.999 必然拒绝。
    """
    if vocab_size < 4:
        raise ValueError("rejection row 需要 vocab_size >= 4")
    shared = (1.0 - 0.80 - 0.001) / float(vocab_size - 2)
    draft_row = torch.full((vocab_size,), shared, dtype=torch.float32)
    target_row = torch.full((vocab_size,), shared, dtype=torch.float32)
    draft_row[_REJECT_DRAFT_TOKEN] = 0.80
    draft_row[_REJECT_RESIDUAL_TOKEN] = 0.001
    target_row[_REJECT_DRAFT_TOKEN] = 0.795
    target_row[_REJECT_RESIDUAL_TOKEN] = 0.006
    return draft_row, target_row, _REJECT_DRAFT_TOKEN, _REJECT_UNIFORM_RAND


def _build_case_tensors(case: CaseSpec):
    """按 case 配置构造 (draft_probs, target_probs, draft_tokens, uniform_rands)。"""
    cfg = _CASE_CFG[case.name]
    k_steps, vocab_size = int(cfg["k"]), int(cfg["v"])
    reject_at = set(cfg["reject_at"])

    draft_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    tokens: list[int] = []
    rands: list[float] = []
    for step in range(k_steps):
        if step in reject_at:
            draft_row, target_row, token, uniform_rand = _rejection_row(vocab_size)
        else:
            draft_row, target_row, token, uniform_rand = _accept_row(vocab_size, case.seed + 101 * step + 7)
        draft_rows.append(draft_row)
        target_rows.append(target_row)
        tokens.append(token)
        rands.append(uniform_rand)

    # bonus 行：one-hot 到指定 token，保证 bonus 采样结果确定可复现。
    bonus_row = torch.zeros((vocab_size,), dtype=torch.float32)
    bonus_row[int(cfg["bonus"])] = 1.0
    target_rows.append(bonus_row)

    if cfg["force_rands"] is not None:
        rands = [float(cfg["force_rands"])] * k_steps

    draft_probs = torch.stack(draft_rows)  # [K, V]
    target_probs = torch.stack(target_rows)  # [K+1, V]
    draft_tokens = torch.tensor(tokens, dtype=torch.int64)
    uniform_rands = torch.tensor(rands, dtype=torch.float32)

    if cfg["noncontig"]:
        # [K, V] -> transpose 成 [V, K] -> contiguous -> 再 transpose 回 [K, V]：
        # 数值完全不变，但 strides 变成 (1, K)，是非连续视图。
        draft_probs = draft_probs.t().contiguous().t()
        target_probs = target_probs.t().contiguous().t()
        assert not draft_probs.is_contiguous(), "noncontiguous 用例必须传入非连续 draft_probs"
        assert not target_probs.is_contiguous(), "noncontiguous 用例必须传入非连续 target_probs"

    return draft_probs, target_probs, draft_tokens, uniform_rands


def make_inputs(case: CaseSpec) -> dict:
    draft_probs, target_probs, draft_tokens, uniform_rands = _build_case_tensors(case)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(case.seed + 12345)
    return {
        "draft_tokens": draft_tokens,
        "draft_probs": draft_probs,
        "target_probs": target_probs,
        "uniform_rands": uniform_rands,
        "generator": generator,
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(speculative_verify_step=impl.speculative_verify_step)


def forward(entry, inputs: dict):
    return entry.speculative_verify_step(
        inputs["draft_tokens"],
        inputs["draft_probs"],
        inputs["target_probs"],
        inputs["uniform_rands"],
        inputs["generator"],
    )


def _first_reject_index(inputs: dict) -> int | None:
    """独立（不依赖任何实现）地重算首次拒绝位置，返回 None 表示全部接受。"""
    draft_tokens = [int(token) for token in inputs["draft_tokens"].tolist()]
    draft_probs = inputs["draft_probs"].detach().to(torch.float32)
    target_probs = inputs["target_probs"].detach().to(torch.float32)
    uniform_rands = inputs["uniform_rands"].detach().to(torch.float32)
    for step in range(len(draft_tokens)):
        token = draft_tokens[step]
        p_draft_token = float(draft_probs[step, token])
        p_target_token = float(target_probs[step, token])
        accept_prob = 1.0 if p_draft_token <= 0.0 else min(1.0, p_target_token / p_draft_token)
        if float(uniform_rands[step]) < accept_prob:
            continue
        return step
    return None


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    """行为性断言：输出长度必须与接受/拒绝路径一致，被接受前缀必须逐 token 等于草稿。"""
    inputs = ctx["inputs"]
    out = ctx["out"]
    draft_tokens = [int(token) for token in inputs["draft_tokens"].tolist()]
    k_steps = len(draft_tokens)
    vocab_size = int(inputs["target_probs"].shape[1])

    if not isinstance(out, list):
        return {"ok": False, "stage": "shape", "detail": f"输出必须是 Python list[int]，收到 {type(out).__name__}"}
    if not all(isinstance(token, int) and not isinstance(token, bool) for token in out):
        return {"ok": False, "stage": "shape", "detail": "输出 list 的每个元素都必须是 Python int"}

    first_reject = _first_reject_index(inputs)
    expected_length = k_steps + 1 if first_reject is None else first_reject + 1
    if len(out) != expected_length:
        return {
            "ok": False,
            "stage": "shape",
            "detail": (
                f"输出长度 {len(out)} 与接受/拒绝路径不符：首次拒绝位置={first_reject}，"
                f"长度必须是 {expected_length}（全部接受 -> K+1={k_steps + 1}，拒绝在 i -> i+1）"
            ),
        }

    accepted_prefix = k_steps if first_reject is None else first_reject
    if out[:accepted_prefix] != draft_tokens[:accepted_prefix]:
        return {
            "ok": False,
            "stage": "numerical",
            "detail": f"被接受的草稿前缀必须原样输出：期望 {draft_tokens[:accepted_prefix]}，收到 {out[:accepted_prefix]}",
        }
    if any(token < 0 or token >= vocab_size for token in out):
        return {"ok": False, "stage": "numerical", "detail": f"输出 token 越界（词表大小 V={vocab_size}）：{out}"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _explicit_case(k_steps: int, vocab_size: int, reject_at: set[int], force_rands: float | None, bonus: int, seed: int = 2024):
    """测试辅助：直接拼装一组张量（不依赖 CASE_SPECS）。"""
    draft_rows, target_rows, tokens, rands = [], [], [], []
    for step in range(k_steps):
        if step in reject_at:
            draft_row, target_row, token, uniform_rand = _rejection_row(vocab_size)
        else:
            draft_row, target_row, token, uniform_rand = _accept_row(vocab_size, seed + 101 * step + 7)
        draft_rows.append(draft_row)
        target_rows.append(target_row)
        tokens.append(token)
        rands.append(uniform_rand)
    bonus_row = torch.zeros((vocab_size,), dtype=torch.float32)
    bonus_row[bonus] = 1.0
    target_rows.append(bonus_row)
    if force_rands is not None:
        rands = [float(force_rands)] * k_steps
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 12345)
    return (
        torch.tensor(tokens, dtype=torch.int64),
        torch.stack(draft_rows),
        torch.stack(target_rows),
        torch.tensor(rands, dtype=torch.float32),
        generator,
    )


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_all_accept_appends_bonus_token():
    """全部接受 -> 输出 K+1 个 token，前 K 个是草稿 token，最后一个来自 p_target[K]。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, generator = _explicit_case(
        k_steps=4, vocab_size=6, reject_at=set(), force_rands=0.0, bonus=4
    )
    out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
    assert len(out) == 5, f"全部接受时必须产出 K+1=5 个 token（含 bonus），收到 {len(out)}"
    assert out[:4] == [int(token) for token in draft_tokens.tolist()]
    assert out[4] == 4, f"bonus token 必须来自 target_probs[K] 的支撑（one-hot(4)），收到 {out[4]}"


def test_first_reject_resamples_from_residual_support():
    """位置 0 首次拒绝 -> 输出长度 1，且 token 必须落在残差支撑 {j: p_target > p_draft} 上。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, generator = _explicit_case(
        k_steps=3, vocab_size=8, reject_at={0}, force_rands=1.0, bonus=0
    )
    out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
    residual = torch.clamp(target_probs[0] - draft_probs[0], min=0.0)
    support = {int(index) for index in torch.nonzero(residual > 0).flatten().tolist()}
    assert support == {7}, f"构造的残差支撑应恰为 {{7}}，实际 {support}"
    assert out == [7], f"残差为 one-hot(7) 时重采样必须得到 [7]，收到 {out}"


def test_middle_reject_keeps_prefix_and_truncates():
    """位置 1 首次拒绝 -> 输出长度 2，第 0 个 token 必须原样保留草稿 token。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, generator = _explicit_case(
        k_steps=4, vocab_size=8, reject_at={1}, force_rands=None, bonus=0
    )
    out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
    assert len(out) == 2, f"首次拒绝在 i=1 时输出长度必须是 2，收到 {len(out)}"
    assert out == [int(draft_tokens[0].item()), 7], f"期望 [草稿前缀 token, 残差重采样 7]，收到 {out}"


def test_uniform_rand_one_always_rejects():
    """u_i = 1.0 且比较为严格小于 -> 位置 0 必然拒绝，即使 alpha 接近 1。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, generator = _explicit_case(
        k_steps=2, vocab_size=8, reject_at={0}, force_rands=1.0, bonus=0
    )
    accept_prob = float(target_probs[0, int(draft_tokens[0])]) / float(draft_probs[0, int(draft_tokens[0])])
    assert accept_prob < 1.0
    out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
    assert len(out) == 1, f"u=1 时必须在位置 0 拒绝，收到 {out}"


def test_uniform_rand_zero_accepts_positive_target():
    """u_i = 0 且 p_target[i, x_i] > 0 -> 必然接受该位置。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, generator = _explicit_case(
        k_steps=3, vocab_size=8, reject_at=set(), force_rands=0.0, bonus=5
    )
    out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
    assert out[:3] == [int(token) for token in draft_tokens.tolist()]
    assert len(out) == 4


def test_residual_sampling_never_lands_outside_support():
    """随机（非 one-hot）残差场景：重采样 token 必须落在 {p_target > p_draft} 支撑内。"""
    reference = _reference()
    for trial in range(8):
        generator = rng(7000 + trial)
        vocab_size = 12
        draft_probs = torch.softmax(randn((2, vocab_size), 500 + trial), dim=-1)
        target_probs = torch.softmax(randn((3, vocab_size), 900 + trial), dim=-1)
        # 选一个 p_target < p_draft 的草稿 token 强制拒绝
        step = 0
        ratios = target_probs[step] / draft_probs[step].clamp_min(1e-12)
        candidate_tokens = torch.nonzero(ratios < 0.9).flatten()
        if candidate_tokens.numel() == 0:
            continue
        draft_token = int(candidate_tokens[0].item())
        draft_tokens = torch.tensor([draft_token, int(draft_probs[1].argmax())], dtype=torch.int64)
        uniform_rands = torch.tensor([1.0, 1.0], dtype=torch.float32)
        support = {
            index
            for index in torch.nonzero(torch.clamp(target_probs[step] - draft_probs[step], min=0.0) > 0).flatten().tolist()
        }
        out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
        assert len(out) == 1
        assert out[0] in support, f"重采样 token {out[0]} 不在残差支撑 {sorted(support)} 内"


def test_noncontiguous_probs_matches_contiguous():
    """非连续 probs 与连续 probs 在相同 RNG 下必须给出完全相同的结果。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, generator = _explicit_case(
        k_steps=4, vocab_size=16, reject_at={1}, force_rands=None, bonus=6
    )
    noncontiguous_draft = draft_probs.t().contiguous().t()
    noncontiguous_target = target_probs.t().contiguous().t()
    assert not noncontiguous_draft.is_contiguous()
    assert not noncontiguous_target.is_contiguous()

    generator_a = torch.Generator(device="cpu")
    generator_a.manual_seed(555)
    generator_b = torch.Generator(device="cpu")
    generator_b.manual_seed(555)
    out_contiguous = reference.speculative_verify_step(
        draft_tokens, draft_probs, target_probs, uniform_rands, generator_a
    )
    out_noncontiguous = reference.speculative_verify_step(
        draft_tokens, noncontiguous_draft.clone().detach().requires_grad_(False),
        noncontiguous_target.clone().detach().requires_grad_(False), uniform_rands, generator_b
    )
    assert out_contiguous == out_noncontiguous
    assert isinstance(out_contiguous, list) and isinstance(out_noncontiguous, list)


def test_output_is_python_int_list_and_deterministic():
    """输出必须是 Python list[int]；同 seed generator 两次调用必须逐元素一致。"""
    reference = _reference()
    draft_tokens, draft_probs, target_probs, uniform_rands, _generator = _explicit_case(
        k_steps=5, vocab_size=10, reject_at={2}, force_rands=None, bonus=1
    )
    results = []
    for _ in range(2):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(31415)
        out = reference.speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator)
        assert isinstance(out, list)
        assert all(isinstance(token, int) and not isinstance(token, bool) for token in out)
        results.append(out)
    assert results[0] == results[1], "同 seed generator 下结果必须完全可复现"


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
