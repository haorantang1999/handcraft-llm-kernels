"""T0-03 · 自动化测试套件：Byte-Pair Encoding (BPE) 词表训练与编码循环。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 连续三个相同字符如 'aaa' 合并时不可重复重叠计数（重叠窗口每个计一次）
  2. 编码阶段必须严格按照 merge 优先级顺序而非贪心最长匹配
  3. num_merges=0 时退化为纯字符级编码
  4. num_merges 超过实际可合并 pair 数时提前收敛、不得报错
  5. 空文本返回 []；文本含未训练字符时抛 ValueError

本题是纯 Python 字符串算法（无张量）：
  - ``prime`` 用例用质数规模（26+11=37 个训练词、37 个待编码字符）考察非 2 次幂边界；
  - ``noncontiguous`` 用例被设计成"乱序/交错访问序列"——训练语料以 interleaved 的
    "ab"/"ba" 交替顺序给出，待编码文本也是交错模式，模拟非顺序数据流边界。

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的独立
性质测试：直接断言手算出的 token id（覆盖 merge 优先级与频次统计的正确性）。
"""

from __future__ import annotations

import pytest

from engine.harness import CaseSpec, load_sibling, run_case

PROBLEM_ID = "T0-03"

_CASE_CFG: dict[str, dict] = {
    # 常规对齐：两轮合并，文本只命中第一轮 merge，输出稳定为 [2, 2]。
    "normal_aligned": dict(
        corpus=["ab", "ab", "ba"],
        num_merges=2,
        text="abab",
    ),
    # 质数规模：37 个训练词、37 个待编码字符（非 2 次幂）。
    "prime_shape": dict(
        corpus=["ab"] * 26 + ["ba"] * 11,
        num_merges=2,
        text="ab" * 18 + "a",
    ),
    # 退化 1：num_merges 远大于实际可合并 pair 数（只有 1 个 pair）。
    "degenerate_merges_exceed": dict(
        corpus=["ab", "ab"],
        num_merges=9,
        text="ab",
    ),
    # 退化 2：编码必须按优先级（先 (b,c)->3，再 (a,bc)->4），不能单趟贪心。
    "degenerate_priority_order": dict(
        corpus=["abc", "abc", "bc"],
        num_merges=2,
        text="abc",
    ),
    # 退化 3：'aaa' 的重叠 pair 必须计 2 次，(a,a) 频次 2 与 (a,b)/(b,a) 并列时
    # 按 (left_id, right_id) 字典序取 (a,a)，否则整张 merge 表偏移。
    "degenerate_triple_run": dict(
        corpus=["aaa", "bab", "bab"],
        num_merges=3,
        text="aaab",
    ),
    # 退化 4：num_merges=0 -> 纯字符级编码。
    "degenerate_zero_merges": dict(
        corpus=["ab", "ab"],
        num_merges=0,
        text="aba",
    ),
    # 非连续语义：乱序/交错的训练语料顺序与待编码文本（非顺序数据流边界）。
    "noncontiguous_interleaved": dict(
        corpus=["ab", "ba"] * 8,
        num_merges=1,
        text="baabab",
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=30301,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="corpus=['ab','ab','ba']，2 轮合并，text='abab' -> [2,2]",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=30302,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="37 个训练词 / 37 个待编码字符（质数、非 2 次幂）",
    ),
    CaseSpec(
        name="degenerate_merges_exceed",
        kind="degenerate",
        seed=30303,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="num_merges=9 大于实际可合并 pair 数：必须提前收敛而不是死循环/报错",
    ),
    CaseSpec(
        name="degenerate_priority_order",
        kind="degenerate",
        seed=30304,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="编码必须严格按 merge 优先级逐轮应用：(b,c)->3 后 (a,3)->4，结果 [4]",
    ),
    CaseSpec(
        name="degenerate_triple_run",
        kind="degenerate",
        seed=30305,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="'aaa' 重叠 pair 计 2 次；并列频次按 (left_id, right_id) 字典序确定 merge 顺序",
    ),
    CaseSpec(
        name="degenerate_zero_merges",
        kind="degenerate",
        seed=30306,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="num_merges=0 退化为字符级编码：text='aba' -> [0,1,0]",
    ),
    CaseSpec(
        name="noncontiguous_interleaved",
        kind="noncontiguous",
        seed=30307,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="非顺序（交错 'ab'/'ba'）训练语料与文本：text='baabab' -> [1,0,2,2]",
    ),
]


def make_inputs(case: CaseSpec) -> dict:
    """纯函数：由 case 唯一确定 corpus / num_merges / text（字面量，天然确定）。"""
    cfg = _CASE_CFG[case.name]
    return {
        "corpus": list(cfg["corpus"]),
        "num_merges": int(cfg["num_merges"]),
        "text": str(cfg["text"]),
        "seed": int(case.seed),
    }


def make_entry(impl, inputs: dict):
    """函数式题目：把候选模块的 train_and_encode_bpe 暴露成待测入口。"""
    return impl.train_and_encode_bpe


def forward(entry, inputs: dict):
    """执行 BPE 训练 + 编码，返回值结构即契约：list[int]。"""
    return entry(inputs["corpus"], inputs["num_merges"], inputs["text"])


# ---------------------------------------------------------------------------
# pytest: independent property tests (hand-computed token ids)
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


def test_overlapping_pairs_are_counted_once_per_window():
    """'aaa' 的 (a,a) 必须计 2 次：与 (a,b)/(b,a) 的 2 次并列，靠字典序 (a,a) 胜出。"""
    reference = _reference()
    result = reference.train_and_encode_bpe(["aaa", "bab", "bab"], 1, "aaa")
    # 正确：(a,a)=2 -> 首轮 merge (a,a) -> [2, 0]
    assert result == [2, 0]


def test_three_char_run_full_merge_chain():
    """'aaaa' 的 (a,a) 计 3 次 -> 第一轮 (a,a)，第二轮 (aa,aa)，第三轮无 pair 可合并。"""
    reference = _reference()
    assert reference.train_and_encode_bpe(["aaaa"], 3, "aaaa") == [2]
    assert reference.train_and_encode_bpe(["aaaa"], 3, "aaaaa") == [2, 0]


def test_encoding_follows_merge_priority_not_greedy():
    """编码必须按优先级逐轮重放：(b,c)->3 之后 (a,bc)->4；单趟贪心只会得到 [0,3]。"""
    reference = _reference()
    assert reference.train_and_encode_bpe(["abc", "abc", "bc"], 2, "abc") == [4]
    assert reference.train_and_encode_bpe(["abc", "abc", "bc"], 2, "bc") == [3]


def test_zero_merges_is_char_level_encoding():
    reference = _reference()
    assert reference.train_and_encode_bpe(["ab", "ab"], 0, "aba") == [0, 1, 0]
    assert reference.train_and_encode_bpe([], 0, "") == []


def test_num_merges_beyond_available_pairs_converges():
    reference = _reference()
    # 只有 (a,b) 一个 pair：9 轮请求应提前收敛，text='abab' -> [2, 2]
    assert reference.train_and_encode_bpe(["ab", "ab"], 9, "abab") == [2, 2]


def test_duplicate_word_frequency_is_weighted():
    reference = _reference()
    # (a,b) 出现 3 次 > (b,a) 1 次 -> merge (a,b)->2
    assert reference.train_and_encode_bpe(["ab", "ab", "ab", "ba"], 1, "ab") == [2]
    # (b,a) 在 'ba' 中不会被合并
    assert reference.train_and_encode_bpe(["ab", "ab", "ab", "ba"], 1, "ba") == [1, 0]


def test_empty_text_and_unknown_character():
    reference = _reference()
    assert reference.train_and_encode_bpe(["ab"], 3, "") == []
    with pytest.raises(ValueError):
        reference.train_and_encode_bpe(["ab"], 3, "az")
    with pytest.raises(ValueError):
        reference.train_and_encode_bpe(["ab"], -1, "ab")


def test_case_specs_cover_four_kinds():
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
