"""T0-04 · 自动化测试套件：自回归推理 Left-Padding 动态组批与 Position IDs 构造器。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. Batch 内包含长度为 1 和长度完全相等的序列
  2. 返回 input_ids / attention_mask，以及跳过左侧 pad 严格从 0 递增的 position_ids
  3. 空 batch 返回三个 [0, 0] 的 long 张量
  4. batch 内含长度为 0 的序列时整行为 pad（mask=0、position=0）
  5. 乱序 batch 顺序（非顺序访问边界，见 noncontiguous 用例 note）

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的独立
性质测试：直接断言左对齐后的精确张量内容（手算期望值），而不是"候选 vs 参考"。
"""

from __future__ import annotations

import pytest
import torch

from engine.harness import CaseSpec, load_sibling, run_case

PROBLEM_ID = "T0-04"

_CASE_CFG: dict[str, dict] = {
    # 常规对齐：batch 内所有序列等长 -> 没有任何 padding，左右填充结果相同。
    "normal_aligned": dict(
        sequences=[list(range(100, 108)), list(range(200, 208))],
        pad_token_id=0,
    ),
    # 质数长度 13（非 2 次幂），batch 内所有序列等长。
    "prime_shape": dict(
        sequences=[[1000 + index for index in range(13)] for _ in range(3)],
        pad_token_id=-1,
    ),
    # 退化 1：batch 同时包含长度 1 的序列与若干长度完全相等的序列。
    "degenerate_len1_and_equal": dict(
        sequences=[
            [7],
            [11, 12, 13, 14, 15, 16],
            [21, 22, 23, 24, 25, 26],
            [9],
        ],
        pad_token_id=0,
    ),
    # 退化 2：batch 只有一条序列 -> 没有 padding。
    "degenerate_single_sequence": dict(
        sequences=[[5, 6, 7, 8, 9]],
        pad_token_id=0,
    ),
    # 退化 3：空 batch。
    "degenerate_empty_batch": dict(
        sequences=[],
        pad_token_id=0,
    ),
    # 退化 4：含长度为 0 的序列，整行必须是 pad。
    "degenerate_zero_length_row": dict(
        sequences=[[], [31, 32], [41, 42, 43]],
        pad_token_id=99,
    ),
    # 非连续语义：乱序 batch 顺序（长度乱序交错），模拟非顺序 batch 访问边界。
    "noncontiguous_shuffled": dict(
        sequences=[
            [51, 52],
            [61, 62, 63, 64, 65, 66, 67],
            [71, 72, 73, 74, 75],
            [81],
            [91, 92, 93, 94, 95, 96],
        ],
        pad_token_id=0,
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=40401,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="B=2 全等长 8：无 padding，三个 [2,8] long 张量",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=40402,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="B=3，L=13（质数、非 2 次幂）全等长：无 padding",
    ),
    CaseSpec(
        name="degenerate_len1_and_equal",
        kind="degenerate",
        seed=40403,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="batch 含长度 1 与长度全等的序列：必须左填充、position_ids 逐行从 0 递增",
    ),
    CaseSpec(
        name="degenerate_single_sequence",
        kind="degenerate",
        seed=40404,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="单条序列：无 padding，mask 全 1、position 为 0..L-1",
    ),
    CaseSpec(
        name="degenerate_empty_batch",
        kind="degenerate",
        seed=40405,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="空 batch：返回三个 shape [0,0]、dtype long 的空张量",
    ),
    CaseSpec(
        name="degenerate_zero_length_row",
        kind="degenerate",
        seed=40406,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="batch 内含长度 0 的序列：整行 pad 值 / mask=0 / position=0",
    ),
    CaseSpec(
        name="noncontiguous_shuffled",
        kind="noncontiguous",
        seed=40407,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="非顺序（乱序长度交错）batch 顺序：5 条长度 2/7/5/1/6 的序列左对齐组批",
    ),
]


def make_inputs(case: CaseSpec) -> dict:
    """纯函数：由 case 唯一确定 sequences / pad_token_id（字面量，天然确定）。"""
    cfg = _CASE_CFG[case.name]
    return {
        "sequences": [list(sequence) for sequence in cfg["sequences"]],
        "pad_token_id": int(cfg["pad_token_id"]),
        "seed": int(case.seed),
    }


def make_entry(impl, inputs: dict):
    """函数式题目：把候选模块的 collate_for_generation 暴露成待测入口。"""
    return impl.collate_for_generation


def forward(entry, inputs: dict):
    """执行组批，返回值结构即契约：(input_ids, attention_mask, position_ids) 三元组。"""
    return entry(inputs["sequences"], inputs["pad_token_id"])


# ---------------------------------------------------------------------------
# pytest: independent property tests (hand-computed tensors)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    import sys

    return sys.modules[__name__]


def _run(sequences, pad_token_id):
    reference = _reference()
    return reference.collate_for_generation(sequences, pad_token_id)


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_left_padding_alignment_exact_values():
    input_ids, attention_mask, position_ids = _run([[1, 2, 3], [4]], 0)
    expected_ids = torch.tensor([[1, 2, 3], [0, 0, 4]], dtype=torch.long)
    expected_mask = torch.tensor([[1, 1, 1], [0, 0, 1]], dtype=torch.long)
    expected_pos = torch.tensor([[0, 1, 2], [0, 0, 0]], dtype=torch.long)
    assert torch.equal(input_ids, expected_ids), f"input_ids={input_ids}"
    assert torch.equal(attention_mask, expected_mask), f"attention_mask={attention_mask}"
    assert torch.equal(position_ids, expected_pos), f"position_ids={position_ids}"


def test_position_ids_restart_from_zero_per_row():
    _, _, position_ids = _run([[7, 8], [9], [5, 6, 7, 8]], -1)
    expected = torch.tensor(
        [
            [0, 0, 0, 1],  # len=2，左侧 2 个 pad，真实 token 位置 0,1
            [0, 0, 0, 0],  # len=1，左侧 3 个 pad，真实 token 位置 0
            [0, 1, 2, 3],  # len=4，无 pad
        ],
        dtype=torch.long,
    )
    assert torch.equal(position_ids, expected), f"position_ids={position_ids}"


def test_equal_length_batch_has_no_padding():
    sequences = [[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] for _ in range(3)]
    input_ids, attention_mask, position_ids = _run(sequences, 99)
    assert input_ids.shape == (3, 13)
    assert bool((input_ids == 99).sum() == 0), "等长 batch 不应出现 pad_token_id"
    assert torch.equal(attention_mask, torch.ones((3, 13), dtype=torch.long))
    assert torch.equal(position_ids[0], torch.arange(13, dtype=torch.long))


def test_single_sequence_has_no_padding():
    input_ids, attention_mask, position_ids = _run([[5, 6, 7, 8, 9]], 0)
    assert input_ids.shape == (1, 5)
    assert torch.equal(input_ids, torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long))
    assert torch.equal(attention_mask, torch.ones((1, 5), dtype=torch.long))
    assert torch.equal(position_ids, torch.arange(5, dtype=torch.long).unsqueeze(0))


def test_empty_batch_returns_empty_long_tensors():
    input_ids, attention_mask, position_ids = _run([], 0)
    for tensor in (input_ids, attention_mask, position_ids):
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (0, 0), f"shape={tensor.shape}"
        assert tensor.dtype == torch.long, f"dtype={tensor.dtype}"


def test_empty_sequence_rows_are_pure_padding():
    input_ids, attention_mask, position_ids = _run([[], [31, 32], [41, 42, 43]], 99)
    # 空序列所在行（row 0）整行 pad
    assert torch.equal(input_ids[0], torch.tensor([99, 99, 99], dtype=torch.long))
    assert torch.equal(attention_mask[0], torch.zeros(3, dtype=torch.long))
    assert torch.equal(position_ids[0], torch.zeros(3, dtype=torch.long))
    # 有内容的行：左填充 + position 从 0 递增
    assert torch.equal(input_ids[1], torch.tensor([99, 31, 32], dtype=torch.long))
    assert torch.equal(position_ids[1], torch.tensor([0, 0, 1], dtype=torch.long))
    # 最后一列对每个非空行都必须是真实 token（Left-Padding 的意义所在）
    assert int(attention_mask[:, -1].sum()) == 2


def test_dtype_and_shape_contract():
    for sequences, pad_id in (
        ([[1, 2, 3], [4]], 0),
        ([[9]], -5),
        ([[1, 2], [3, 4], [5, 6]], 0),
    ):
        input_ids, attention_mask, position_ids = _run(sequences, pad_id)
        batch_size = len(sequences)
        max_len = max(len(sequence) for sequence in sequences)
        for tensor in (input_ids, attention_mask, position_ids):
            assert tensor.dtype == torch.long, f"dtype={tensor.dtype}"
            assert tensor.shape == (batch_size, max_len), f"shape={tensor.shape}"


def test_case_specs_cover_four_kinds():
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))

