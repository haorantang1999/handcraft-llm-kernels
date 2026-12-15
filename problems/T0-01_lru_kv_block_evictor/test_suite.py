"""T0-01 · 自动化测试套件：O(1) LRU Cache（Prefix KV Cache 块驱逐器）。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. capacity=1 连续覆写
  2. 重复 put 相同 key：更新值并移动到队头（热点块必须被保活）
  3. get 命中后刷新最近访问顺序；容量满时 put 返回被驱逐的旧 physical_block_id

本题是纯 Python 数据结构（无张量）：
  - ``prime`` 用例用质数容量 37 + 37 个块铺满 + 41 次写入，考察非 2 次幂容量下
    链表/哈希表在满载精确边界上的行为；
  - ``noncontiguous`` 用例被设计成"乱序 / 交错访问序列"（get 与 put 交错、
    跨越驱逐边界的回访），用来模拟非顺序访问的内存访问模式边界，并在 note 中注明。

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数则是给人看的
独立性质测试（手算期望值，而不是简单重复"候选 vs 参考"）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine.harness import CaseSpec, load_sibling, run_case

PROBLEM_ID = "T0-01"


def _prime_ops() -> list[tuple]:
    """质数容量用例：37 个块铺满 37 容量，回访 4 个块，再写 4 个块触发 4 次驱逐。"""
    ops: list[tuple] = [("put", key, 1000 + key) for key in range(37)]
    for key in (0, 11, 22, 33):  # 回访刷新 LRU 顺序
        ops.append(("get", key))
    for key in (37, 38, 39, 40):
        ops.append(("put", key, 1000 + key))
    return ops


_CASE_CFG: dict[str, dict] = {
    # 常规对齐：容量 4 的流式写入 + 命中刷新 + 两次自然驱逐，最后回访队头块。
    "normal_aligned": dict(
        capacity=4,
        ops=[
            ("put", 10, 1000),
            ("put", 11, 1001),
            ("get", 10),  # 命中：10 刷新为 MRU，11 变成 LRU
            ("put", 12, 1002),
            ("put", 13, 1003),
            ("put", 14, 1004),  # 满：驱逐 11 -> 返回 1001
            ("put", 15, 1005),  # 满：驱逐 10 -> 返回 1000
            ("get", 14),  # 命中：14 刷新为 MRU
            ("get", 15),  # 命中：15 刷新为 MRU
            ("put", 16, 1006),  # 满：驱逐 12 -> 返回 1003
        ],
    ),
    # 质数非 2 次幂容量。
    "prime_capacity": dict(capacity=37, ops=_prime_ops()),
    # 退化 1：capacity=1 连续覆写（每次 put 新 key 都必然驱逐唯一块）。
    "degenerate_capacity_one": dict(
        capacity=1,
        ops=[
            ("put", 1, 0),
            ("put", 1, 5),  # 更新已存在 key：capacity=1 时链表只有 1 个节点
            ("get", 1),  # 命中 -> 5
            ("put", 2, 1),  # 驱逐 1 -> 返回 5
            ("get", 2),  # 命中 -> 1
            ("put", 2, 2),  # 更新已存在 key -> None
            ("put", 3, 7),  # 驱逐 2 -> 返回 2
            ("get", 3),  # 命中 -> 7
        ],
    ),
    # 退化 2：重复 put 相同 key 更新值并移至队头 —— 下一次驱逐必须驱逐真正最旧的块。
    "degenerate_update_existing": dict(
        capacity=2,
        ops=[
            ("put", 7, 70),
            ("put", 8, 80),
            ("put", 7, 71),  # 更新 7：必须移到队头，8 变成 LRU
            ("put", 9, 90),  # 满：应驱逐 8 -> 返回 80（而不是 7 的 71）
            ("get", 9),  # 命中 -> 90
            ("get", 7),  # 命中 -> 71（7 仍被保活）
        ],
    ),
    # 非连续语义：乱序 / 交错的 get-put 访问序列（非顺序内存访问边界）。
    "noncontiguous_interleaved": dict(
        capacity=3,
        ops=[
            ("put", 1, 100),
            ("put", 2, 101),
            ("put", 3, 102),
            ("get", 1),  # 交错回访：1 刷新为 MRU
            ("put", 4, 103),  # 驱逐 2 -> 返回 101
            ("get", 2),  # 已驱逐 -> -1（乱序回访被驱逐块）
            ("get", 3),  # 命中 -> 102，3 刷新为 MRU
            ("put", 5, 104),  # 驱逐 1 -> 返回 100
            ("get", 5),  # 命中 -> 104
        ],
    ),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=10101,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="capacity=4 常规流式 put/get：命中刷新访问顺序、容量满驱逐返回旧 physical_block_id",
    ),
    CaseSpec(
        name="prime_capacity",
        kind="prime",
        seed=10102,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="capacity=37（质数）铺满 37 块后回访 4 块，再写 4 块精确触发 4 次驱逐",
    ),
    CaseSpec(
        name="degenerate_capacity_one",
        kind="degenerate",
        seed=10103,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="capacity=1 连续覆写：唯一块反复更新/驱逐的极端退化场景",
    ),
    CaseSpec(
        name="degenerate_update_existing",
        kind="degenerate",
        seed=10104,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="重复 put 相同 key 更新值并移至队头：热点块必须保活，驱逐真正最旧的块",
    ),
    CaseSpec(
        name="noncontiguous_interleaved",
        kind="noncontiguous",
        seed=10105,
        rtol=0.0,
        atol=0.0,
        requires_grad=False,
        note="非顺序（乱序/交错）get-put 访问序列：回访已被驱逐的块必须得到 -1",
    ),
]


def make_inputs(case: CaseSpec) -> dict:
    """纯函数：由 case 决定唯一且确定的操作序列（纯 Python，无随机数）。"""
    cfg = _CASE_CFG[case.name]
    return {
        "capacity": int(cfg["capacity"]),
        "ops": list(cfg["ops"]),
        "seed": int(case.seed),
    }


def make_entry(impl, inputs: dict):
    """把候选模块的 LRUKVCache 类包装成待测入口。"""
    return SimpleNamespace(cache_cls=impl.LRUKVCache)


def forward(entry, inputs: dict):
    """回放操作序列，分别收集 get / put 的返回值（结构即契约）。"""
    cache = entry.cache_cls(inputs["capacity"])
    get_results: list[int] = []
    put_results: list = []
    for op in inputs["ops"]:
        if op[0] == "put":
            put_results.append(cache.put(op[1], op[2]))
        else:
            get_results.append(cache.get(op[1]))
    return {"get_results": get_results, "put_results": put_results}


# ---------------------------------------------------------------------------
# pytest: independent property tests (hand-computed expectations)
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


def test_miss_returns_minus_one():
    cache = _reference().LRUKVCache(2)
    assert cache.get(12345) == -1
    cache.put(12345, 900)
    assert cache.get(12345) == 900
    assert cache.get(54321) == -1


def test_capacity_one_consecutive_overwrite():
    cache = _reference().LRUKVCache(1)
    assert cache.put(1, 0) is None
    assert cache.put(1, 5) is None  # 更新值
    assert cache.get(1) == 5
    assert cache.put(2, 1) == 5  # 驱逐 key=1，返回它的 physical_block_id
    assert cache.get(1) == -1  # 被驱逐后必须真正遗忘
    assert cache.get(2) == 1


def test_repeated_put_moves_block_to_head():
    cache = _reference().LRUKVCache(2)
    assert cache.put(7, 70) is None
    assert cache.put(8, 80) is None
    assert cache.put(7, 71) is None  # 更新并移到队头
    assert cache.put(9, 90) == 80  # 应驱逐最旧的 8；错误实现会驱逐 7 返回 71
    assert cache.get(7) == 71


def test_get_hit_refreshes_recency():
    cache = _reference().LRUKVCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1  # key=1 刷新为 MRU，key=2 变成 LRU
    assert cache.put(3, 3) == 2  # 驱逐 key=2
    assert cache.get(2) == -1
    assert cache.get(1) == 1
    assert cache.get(3) == 3


def test_evicted_key_is_forgotten_completely():
    cache = _reference().LRUKVCache(2)
    cache.put(1, 10)
    cache.put(2, 20)
    assert cache.put(3, 30) == 10  # 驱逐 key=1
    assert cache.get(1) == -1  # 被驱逐块必须真正遗忘
    assert cache.put(1, 11) == 20  # 重新写入合法：驱逐 key=2
    assert cache.get(2) == -1
    assert cache.get(1) == 11
    assert cache.get(3) == 30


def test_capacity_must_be_positive():
    reference = _reference()
    for bad in (0, -1, -37):
        with pytest.raises(ValueError):
            reference.LRUKVCache(bad)


def test_case_specs_cover_four_kinds():
    kinds = {case.kind for case in CASE_SPECS}
    assert kinds == {"normal", "prime", "degenerate", "noncontiguous"}


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
