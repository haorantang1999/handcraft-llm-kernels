"""T2-05 · 自动化测试套件：Temperature + Top-K + Top-P (Nucleus) 联合过滤采样器。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. temperature=0.0 退化为确定性贪心 argmax
  2. 首 token 概率已大于 top_p 时至少保留 argmax（整行不得全 -inf）
  3. 过滤后的概率必须 scatter 回原始词表索引（top_k=1 时必须返回 argmax 的真实 token_id）
  4. top_k >= V 等价于关闭 Top-K
  5. 非连续 logits 输入
  6. 同一个 generator 种子下候选/参考逐位一致（确定性）
  7. 输出必须是 int64 且 token_id ∈ [0, V)

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3）；pytest 函数则是给人看的独立性质
测试（不依赖“候选 vs 参考”这种同构比较）。采样本身是随机的，因此所有用例都把
``torch.Generator`` 放进 inputs：候选侧与参考侧各拿一个同种子 generator，只要概率
分布一致，multinomial 的抽样结果就必须逐位一致。
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from engine.harness import CaseSpec, compare_outputs, load_sibling, randn, rng, run_case

PROBLEM_ID = "T2-05"

#: 采样用的 generator 种子偏移；与 logits 的构造种子错开，避免随机流耦合。
_SAMPLE_SEED_OFFSET = 20260501

_CASE_CFG = {
    "normal_aligned": dict(batch=2, vocab=64, mode="random", temperature=1.0, top_k=0, top_p=1.0),
    "prime_shape": dict(batch=1, vocab=37, mode="peak_last", temperature=0.8, top_k=5, top_p=0.95),
    "degenerate_greedy": dict(batch=4, vocab=13, mode="random", temperature=0.0, top_k=3, top_p=0.9),
    "degenerate_top_p_first_token": dict(batch=3, vocab=17, mode="peak_mid", temperature=1.0, top_k=0, top_p=0.2),
    "degenerate_top_p_boundary": dict(batch=32, vocab=16, mode="two_horse", temperature=1.0, top_k=0, top_p=0.5),
    "degenerate_top_k_gt_vocab": dict(batch=2, vocab=11, mode="peak_last", temperature=0.7, top_k=100, top_p=1.0),
    "noncontiguous_view": dict(batch=3, vocab=19, mode="noncontig_peak_last", temperature=1.0, top_k=0, top_p=0.9),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_aligned",
        kind="normal",
        seed=205101,
        rtol=0.0,
        atol=0.0,
        note="B=2,V=64 默认参数（top_k=0/top_p=1.0 无过滤快速路径）+ 固定 generator 逐位比对",
    ),
    CaseSpec(
        name="prime_shape",
        kind="prime",
        seed=205202,
        rtol=0.0,
        atol=0.0,
        note="B=1,V=37 质数词表 + Top-K=5 & Top-P=0.95 过滤，峰值落在最后一个 token",
    ),
    CaseSpec(
        name="degenerate_greedy",
        kind="degenerate",
        seed=205303,
        rtol=0.0,
        atol=0.0,
        note="temperature=0.0 逐行贪心：必须等于 argmax 且不受 top_k/top_p 影响",
    ),
    CaseSpec(
        name="degenerate_top_p_first_token",
        kind="degenerate",
        seed=205304,
        rtol=0.0,
        atol=0.0,
        note="首 token 概率 > top_p：nucleus 至少保留 argmax，禁止整行 -inf / NaN",
    ),
    CaseSpec(
        name="degenerate_top_p_boundary",
        kind="degenerate",
        seed=205305,
        rtol=0.0,
        atol=0.0,
        note="p=(0.45,0.44,...)、top_p=0.5：第一个跨越阈值的 token 必须保留（右移掩码）",
    ),
    CaseSpec(
        name="degenerate_top_k_gt_vocab",
        kind="degenerate",
        seed=205306,
        rtol=0.0,
        atol=0.0,
        note="top_k=100 > V=11 等价于关闭 Top-K，峰值 token 必须被采到",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=205407,
        rtol=0.0,
        atol=0.0,
        note="transpose 得到的非连续 [B, V] logits + Top-P 过滤",
    ),
]


def _build_logits(cfg: dict, seed: int) -> torch.Tensor:
    """按用例模式构造确定性 logits；所有随机数都来自 ``rng(seed)``。"""
    batch = int(cfg["batch"])
    vocab = int(cfg["vocab"])
    mode = str(cfg["mode"])
    if mode == "two_horse":
        # 专门构造 nucleus 边界：p_max=0.45 <= top_p=0.5，第二个 token 0.44 让 cumsum 跨过阈值
        probs = torch.tensor([0.45, 0.44] + [0.03 / (vocab - 2)] * (vocab - 2), dtype=torch.float32)
        return torch.log(probs).unsqueeze(0).repeat(batch, 1)
    if mode == "noncontig_peak_last":
        base = randn((vocab, batch), seed, scale=0.5)
        base[-1, :] = 8.0
        logits = base.transpose(0, 1)
        assert not logits.is_contiguous(), "noncontiguous 用例必须传入非连续张量"
        return logits
    if mode == "peak_mid":
        logits = torch.zeros((batch, vocab), dtype=torch.float32)
        logits[:, vocab // 3] = 12.0
        return logits
    logits = randn((batch, vocab), seed, scale=1.0 if mode == "random" else 0.5)
    if mode == "peak_last":
        logits[:, -1] = 8.0
    return logits


def make_inputs(case: CaseSpec) -> dict:
    """必须是 ``case.seed`` 的纯函数：同一 case 两次调用得到逐位相同的张量。"""
    cfg = _CASE_CFG[case.name]
    return {
        "logits": _build_logits(cfg, case.seed),
        "temperature": float(cfg["temperature"]),
        "top_k": int(cfg["top_k"]),
        "top_p": float(cfg["top_p"]),
        "generator": rng(case.seed + _SAMPLE_SEED_OFFSET),
        "vocab": int(cfg["vocab"]),
    }


def make_entry(impl, inputs: dict):
    return SimpleNamespace(fn=impl.sample_next_token)


def forward(entry, inputs: dict):
    return entry.fn(
        inputs["logits"],
        temperature=inputs["temperature"],
        top_k=inputs["top_k"],
        top_p=inputs["top_p"],
        generator=inputs["generator"],
    )


def compare(impl_out, ref_out, case: CaseSpec) -> dict | None:
    """采样结果是离散 token_id：要求“精确整数 + 逐位一致”，任何 1 个 token 不同都算失败。"""
    result = compare_outputs(impl_out, ref_out, rtol=0.0, atol=0.0)
    if result.get("ok"):
        return result
    if (
        isinstance(impl_out, torch.Tensor)
        and isinstance(ref_out, torch.Tensor)
        and tuple(impl_out.shape) == tuple(ref_out.shape)
    ):
        bad = impl_out != ref_out
        count = int(bad.sum().item())
        first = int(bad.flatten().nonzero()[0].item()) if count else -1
        result["detail"] = (
            f"采样 token 不一致：{count}/{ref_out.numel()} 个位置与参考不同"
            f"（first_index={first}，要求同一 generator 种子下逐位一致）| "
            + str(result.get("detail", ""))
        )[:900]
        result["mismatches"] = [
            {"path": "out", "kind": "numerical", "detail": f"{count} 个 token_id 与参考不一致，首个位置 {first}"}
        ]
    return result


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    logits = ctx["inputs"]["logits"]
    batch, vocab = int(logits.shape[0]), int(logits.shape[1])
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"输出必须是 Tensor，实际 {type(out).__name__}"}
    if tuple(out.shape) != (batch,):
        return {"ok": False, "stage": "shape", "detail": f"输出 shape 必须为 [B]=[{batch}]，实际 {list(out.shape)}"}
    if out.dtype != torch.int64:
        return {"ok": False, "stage": "shape", "detail": f"输出 dtype 必须为 torch.int64，实际 {out.dtype}"}
    if bool((out < 0).any()) or bool((out >= vocab).any()):
        return {"ok": False, "stage": "numerical", "detail": f"token_id 越界，必须落在 [0, {vocab})"}
    if case.name == "degenerate_greedy":
        expected = torch.argmax(logits, dim=-1).to(torch.int64)
        if not torch.equal(out, expected):
            return {
                "ok": False,
                "stage": "numerical",
                "detail": "temperature=0.0 时必须逐行返回 argmax（确定性贪心）",
            }
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests (not candidate-vs-reference)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    return sys.modules[__name__]


def _case(name: str) -> CaseSpec:
    for case in CASE_SPECS:
        if case.name == name:
            return case
    raise KeyError(f"unknown case {name!r}")


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_temperature_zero_is_argmax():
    """T=0 必须在除法前短路为逐行 argmax，且忽略 top_k / top_p。"""
    reference = _reference()
    logits = randn((4, 23), 7, scale=2.0)
    tokens = reference.sample_next_token(logits, temperature=0.0, top_k=5, top_p=0.5, generator=rng(7))
    assert tokens.dtype == torch.int64
    assert torch.equal(tokens, torch.argmax(logits, dim=-1))


def test_top_k_one_returns_argmax_token_id():
    """top_k=1 时 nucleus 只剩 argmax：返回值必须是真实 token_id 而不是排名 0。"""
    reference = _reference()
    logits = randn((3, 17), 11, scale=1.0)
    logits[:, 4] = 6.0
    tokens = reference.sample_next_token(logits, temperature=1.0, top_k=1, top_p=1.0, generator=rng(11))
    assert torch.equal(tokens, torch.full((3,), 4, dtype=torch.int64))


def test_top_p_first_token_above_threshold_keeps_argmax():
    """p_max > top_p 时 nucleus 只剩 argmax，禁止整行 -inf 造成 NaN/报错。"""
    reference = _reference()
    logits = torch.zeros((2, 9), dtype=torch.float32)
    logits[:, 6] = 10.0
    for top_p in (0.1, 0.5, 0.9):
        tokens = reference.sample_next_token(logits, temperature=1.0, top_k=0, top_p=top_p, generator=rng(13))
        assert torch.equal(tokens, torch.full((2,), 6, dtype=torch.int64)), f"top_p={top_p}"


def test_top_p_boundary_token_is_kept():
    """第一个让累计概率跨过 top_p 的边界 token 必须保留（右移一位的掩码语义）。"""
    case = _case("degenerate_top_p_boundary")
    reference = _reference()
    inputs = make_inputs(case)
    tokens = reference.sample_next_token(
        inputs["logits"],
        inputs["temperature"],
        inputs["top_k"],
        inputs["top_p"],
        inputs["generator"],
    )
    assert set(tokens.tolist()) <= {0, 1}, f"nucleus 应只含 {0, 1}，实际 {sorted(set(tokens.tolist()))}"
    assert (tokens == 1).any(), "边界 token（0.44 质量）被误杀：nucleus 少了第一个跨越阈值的 token"


def test_top_k_larger_than_vocab_is_noop():
    """top_k >= V 时等价于关闭 Top-K，峰值 token 必须被采到。"""
    reference = _reference()
    logits = randn((2, 11), 21, scale=0.5)
    logits[:, -1] = 8.0
    tokens = reference.sample_next_token(logits, temperature=0.7, top_k=100, top_p=1.0, generator=rng(21))
    assert torch.equal(tokens, torch.full((2,), 10, dtype=torch.int64))


def test_scatter_maps_back_to_vocab_index():
    """峰值在词表尾部时，过滤后必须 scatter 回原索引：返回 15 而不是排序名次 0。"""
    reference = _reference()
    logits = torch.zeros((2, 16), dtype=torch.float32)
    logits[:, 15] = 12.0
    tokens = reference.sample_next_token(logits, temperature=1.0, top_k=0, top_p=0.5, generator=rng(23))
    assert torch.equal(tokens, torch.full((2,), 15, dtype=torch.int64))


def test_noncontiguous_matches_contiguous():
    reference = _reference()
    base = randn((16, 3), 31, scale=0.5)
    base[-1, :] = 8.0
    logits = base.transpose(0, 1)
    assert not logits.is_contiguous()
    out_nc = reference.sample_next_token(logits, 1.0, 3, 0.9, rng(31))
    out_c = reference.sample_next_token(logits.contiguous(), 1.0, 3, 0.9, rng(31))
    assert torch.equal(out_nc, out_c)


def test_same_generator_seed_is_reproducible():
    reference = _reference()
    logits = randn((5, 40), 41, scale=1.5)
    a = reference.sample_next_token(logits, 0.9, 10, 0.9, rng(41))
    b = reference.sample_next_token(logits, 0.9, 10, 0.9, rng(41))
    assert torch.equal(a, b)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
