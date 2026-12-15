"""T0-02 · 自动化测试套件：手写最小堆实现流式 Top-K Token 筛选。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. k 大于词表长度（k > V 时返回全部元素并按同一规则排序）
  2. 存在相同 score 时按 token_id 升序保持确定性输出
  3. k=1 退化场景
  4. 乱序/交错 token_id 输入流（非顺序访问边界，见 noncontiguous 用例 note）

本组题目是纯 Python 算法题（无张量）：
  - ``prime`` 用例用质数词表长度 37 考察非 2 次幂规模；
  - ``noncontiguous`` 用例被设计成"乱序/交错访问序列"——token_ids 以打乱后的
    非单调顺序输入（模拟非顺序内存访问流），并在 note 中注明该边界含义。

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的
独立性质测试：用暴力选最大（不用任何内置排序 API）交叉验证流式堆，而不是简单地
"候选 vs 参考"。
"""

from __future__ import annotations

import pytest

from engine.harness import CaseSpec, load_sibling, randn, run_case

PROBLEM_ID = "T0-02"

_CASE_CFG: dict[str, dict] = {
    # 常规对齐：V=16 个互异分数，前 4 名恰好是流的前 4 个 token。
    "normal_aligned": dict(
        scores=[0.5, 1.0, 1.5, 2.0] + [round(0.45 - 0.05 * index, 2) for index in range(12)],
        token_ids=list(range(16)),
        k=4,
    ),
    # 质数词表长度 37（非 2 次幂），k=3。
    "prime_shape": dict(
        scores=[1.0, 2.0, 3.0] + [round(0.5 - 0.1 * index, 2) for index in range(34)],
        token_ids=list(range(37)),
        k=3,
    ),
    # 退化 1：k 大于词表长度（V=3, k=5），必须返回全部 3 个。
    "degenerate_k_gt_vocab": dict(
        scores=[1.0, 3.0, 2.0],
        token_ids=[0, 1, 2],
        k=5,
    ),
    # 退化 2：k=1，只保留全局最大分数对应的 token。
    "degenerate_k_one": dict(
        scores=[0.7, -0.3, 1.9, 0.1, -1.2, 2.4, 0.5],
        token_ids=[3, 0, 6, 2, 5, 1, 4],
        k=1,
    ),
    # 退化 3：右子节点更差的特定到达顺序 —— 专门击穿"只比较左子节点"的下沉实现。
    "degenerate_right_child_trap": dict(
        scores=[1.0, 3.0, 2.0, 2.5, 2.75],
        token_ids=[0, 1, 2, 3, 4],
        k=3,
    ),
    # 退化 4：全部 score 并列，输出必须按 token_id 升序确定性地取前 3。
    "degenerate_ties": dict(
        scores=[0.5, 0.5, 0.5, 0.5, 0.5],
        token_ids=[5, 3, 9, 1, 7],
        k=3,
    ),
    # 非连续语义：乱序/交错的 token_id 输入流（非顺序访问边界）。
    "noncontiguous_interleaved": dict(
        scores=[0.7, -0.3, 1.9, 0.1, -1.2, 2.4, 0.5, -0.8, 1.1],
        token_ids=[7, 2, 10, 4, 0, 9, 5, 1, 8],
        k=2,
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=20201,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="V=16, k=4 常规对齐：score 降序输出，前 4 名即流的前 4 个 token",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=20202,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="V=37（质数、非 2 次幂词表），k=3",
    ),
    CaseSpec(
        name="degenerate_k_gt_vocab",
        kind="degenerate",
        seed=20203,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="k=5 大于词表长度 V=3：必须返回全部 3 个并按同一规则排序",
    ),
    CaseSpec(
        name="degenerate_k_one",
        kind="degenerate",
        seed=20204,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="k=1 退化：只返回全局最大分数对应的单个 token",
    ),
    CaseSpec(
        name="degenerate_right_child_trap",
        kind="degenerate",
        seed=20205,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="k=3 且堆内右子节点更差：sift_down 必须同时比较左右子节点",
    ),
    CaseSpec(
        name="degenerate_ties",
        kind="degenerate",
        seed=20206,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="全部 score 并列：必须按 token_id 升序做确定性 tie-break",
    ),
    CaseSpec(
        name="noncontiguous_interleaved",
        kind="noncontiguous",
        seed=20207,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="非顺序（乱序/交错）token_id 输入流：k=2，token 到达顺序与 id 大小无关",
    ),
]


def make_inputs(case: CaseSpec) -> dict:
    """纯函数：由 case 唯一确定 scores / token_ids / k（全部为字面量，天然确定）。"""
    cfg = _CASE_CFG[case.name]
    return {
        "scores": list(cfg["scores"]),
        "token_ids": list(cfg["token_ids"]),
        "k": int(cfg["k"]),
        "seed": int(case.seed),
    }


def make_entry(impl, inputs: dict):
    """函数式题目：把候选模块的 streaming_topk 暴露成待测入口。"""
    return impl.streaming_topk


def forward(entry, inputs: dict):
    """执行流式 Top-K，返回值结构即契约：list[tuple[float, int]]。"""
    return entry(inputs["scores"], inputs["token_ids"], inputs["k"])


# ---------------------------------------------------------------------------
# pytest: independent property tests
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    import sys

    return sys.modules[__name__]


def _is_better(left: tuple[float, int], right: tuple[float, int]) -> bool:
    """严格优于：分数更高，或分数相同但 token_id 更小。"""
    if left[0] != right[0]:
        return left[0] > right[0]
    return left[1] < right[1]


def _bruteforce_topk(scores: list[float], tokens: list[int], k: int) -> list[tuple[float, int]]:
    """O(V·K) 暴力选择：每轮线性扫描剩余元素里的最优者（不使用任何内置排序 API）。"""
    remaining = [(float(score), int(token)) for score, token in zip(scores, tokens)]
    if k <= 0:
        return []
    k = min(k, len(remaining))
    picked: list[tuple[float, int]] = []
    for _ in range(k):
        best = 0
        for index in range(1, len(remaining)):
            if _is_better(remaining[index], remaining[best]):
                best = index
        picked.append(remaining.pop(best))
    return picked


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_streaming_matches_bruteforce_on_random_inputs():
    reference = _reference()
    for seed in (7, 11, 23, 37, 51):
        scores = randn((23,), seed, scale=3.0).tolist()
        tokens = [int(index * 7 % 23) for index in range(23)]
        for k in (1, 2, 3, 5, 9, 30):
            got = reference.streaming_topk(scores, tokens, k)
            expected = _bruteforce_topk(scores, tokens, k)
            assert got == expected, f"seed={seed} k={k}: {got} != {expected}"


def test_output_is_ordered_by_score_then_token_id():
    reference = _reference()
    scores = [0.3, 0.3, 2.0, -1.0, 0.3, 2.0, 0.0]
    tokens = [4, 1, 6, 0, 9, 2, 5]
    result = reference.streaming_topk(scores, tokens, 5)
    assert len(result) == 5
    for index in range(len(result) - 1):
        assert not _is_better(result[index + 1], result[index]), (
            f"输出第 {index} 项与第 {index + 1} 项顺序错误: {result}"
        )
    assert result[:3] == [(2.0, 2), (2.0, 6), (0.3, 1)]


def test_k_greater_than_vocab_returns_everything_sorted():
    reference = _reference()
    assert reference.streaming_topk([1.0, 3.0, 2.0], [0, 1, 2], 5) == [(3.0, 1), (2.0, 2), (1.0, 0)]
    assert reference.streaming_topk([1.0, 3.0, 2.0], [0, 1, 2], 3) == [(3.0, 1), (2.0, 2), (1.0, 0)]


def test_ties_break_by_ascending_token_id():
    reference = _reference()
    result = reference.streaming_topk([0.5, 0.5, 0.5, 0.5, 0.5], [5, 3, 9, 1, 7], 3)
    assert result == [(0.5, 1), (0.5, 3), (0.5, 5)]
    # k=1 且并列：必须选 token_id 最小的那一个
    assert reference.streaming_topk([0.5, 0.5, 0.5], [9, 1, 5], 1) == [(0.5, 1)]


def test_k_one_returns_argmax():
    reference = _reference()
    assert reference.streaming_topk([0.7, -0.3, 1.9, 0.1], [3, 0, 6, 2], 1) == [(1.9, 6)]
    assert reference.streaming_topk([0, 0, 0], [2, 7, 4], 1) == [(0.0, 2)]


def test_degenerate_k_and_empty_inputs():
    reference = _reference()
    assert reference.streaming_topk([], [], 3) == []
    assert reference.streaming_topk([1.0, 2.0], [0, 1], 0) == []
    assert reference.streaming_topk([1.0, 2.0], [0, 1], -5) == []


def test_length_mismatch_raises():
    reference = _reference()
    with pytest.raises(ValueError):
        reference.streaming_topk([1.0, 2.0], [0], 2)


def test_case_specs_cover_four_kinds():
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
