"""T1-03 · 自动化测试套件：Causal GQA 的分组顺序 / S=1 / 掩码叠加 / 非连续 / 梯度。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. H_q=8, H_kv=2 的分组复制顺序必须与 repeat_interleave 一致（且能区分 tile repeat）
  2. 序列长度 S=1 的单步 Decode
  3. Causal Mask 与 Padding Mask 叠加
  4. 非连续（transpose 后）输入
  5. requires_grad=True 的反向传播

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数是给人看的
独立性质测试（不依赖"候选 vs 参考"这种同构比较）。
"""

from __future__ import annotations

import math

import pytest
import torch

from engine.harness import CaseSpec, init_module, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-03"

_CASE_CFG = {
    "normal_gqa_8x2": dict(batch=2, seq=16, d=64, hq=8, hkv=2, pad_lengths=None, noncontig=False),
    "prime_seq37_gqa_6x2": dict(batch=1, seq=37, d=48, hq=6, hkv=2, pad_lengths=None, noncontig=False),
    "degenerate_decode_s1": dict(batch=2, seq=1, d=32, hq=8, hkv=2, pad_lengths=None, noncontig=False),
    "degenerate_causal_padding": dict(batch=2, seq=7, d=32, hq=8, hkv=2, pad_lengths=[7, 4], noncontig=False),
    "degenerate_mha_no_grouping": dict(batch=2, seq=5, d=32, hq=4, hkv=4, pad_lengths=[5, 3], noncontig=False),
    "noncontiguous_view": dict(batch=2, seq=11, d=64, hq=8, hkv=2, pad_lengths=None, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_gqa_8x2",
        kind="normal",
        seed=130101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=2,S=16,D=64,Hq=8,Hkv=2：常规 GQA + causal mask + 反向梯度",
    ),
    CaseSpec(
        name="prime_seq37_gqa_6x2",
        kind="prime",
        seed=130202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="S=37（质数），Hq=6/Hkv=2（group=3）：非 2 次幂长度下的分组顺序",
    ),
    CaseSpec(
        name="degenerate_decode_s1",
        kind="degenerate",
        seed=130303,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="S=1 单步 Decode：causal mask 不能把唯一位置自己 mask 掉（否则 NaN）",
    ),
    CaseSpec(
        name="degenerate_causal_padding",
        kind="degenerate",
        seed=130304,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="right-padding 长度 [7,4]：causal mask 与 padding mask 叠加",
    ),
    CaseSpec(
        name="degenerate_mha_no_grouping",
        kind="degenerate",
        seed=130305,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="Hq=Hkv=4（纯 MHA，group=1）：分组复制退化为恒等，附带 padding mask",
    ),
    CaseSpec(
        name="noncontiguous_view",
        kind="noncontiguous",
        seed=130404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="transpose 得到的非连续 [B,S,D] 输入（transpose 后必须 .contiguous()）",
    ),
]


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    batch, seq, hidden = cfg["batch"], cfg["seq"], cfg["d"]
    if cfg["noncontig"]:
        x = randn((batch, hidden, seq), case.seed).transpose(1, 2)  # [B, S, D] 非连续
    else:
        x = randn((batch, seq, hidden), case.seed)
    if case.requires_grad:
        x = x.requires_grad_(True)

    attention_mask = None
    if cfg["pad_lengths"] is not None:
        lengths = torch.tensor(cfg["pad_lengths"], dtype=torch.long)
        attention_mask = torch.arange(seq, dtype=torch.long).unsqueeze(0) < lengths.unsqueeze(1)
        assert attention_mask.shape == (batch, seq)

    return {
        "x": x,
        "attention_mask": attention_mask,
        "d": hidden,
        "hq": cfg["hq"],
        "hkv": cfg["hkv"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    module = impl.CausalGQA(inputs["d"], inputs["hq"], inputs["hkv"])
    return init_module(module, seed=inputs["seed"])


def forward(entry, inputs: dict):
    return entry(inputs["x"], attention_mask=inputs["attention_mask"])


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, torch.Tensor):
        return {"ok": False, "stage": "shape", "detail": f"forward must return a Tensor, got {type(out).__name__}"}
    x = ctx["inputs"]["x"]
    if tuple(out.shape) != tuple(x.shape):
        return {"ok": False, "stage": "shape", "detail": f"output shape {list(out.shape)} != {list(x.shape)}"}
    if out.dtype != x.dtype:
        return {"ok": False, "stage": "shape", "detail": f"output dtype {out.dtype} != input dtype {x.dtype}"}
    if not torch.isfinite(out.float()).all():
        return {"ok": False, "stage": "numerical", "detail": f"输出包含 NaN/Inf（case={case.name}）"}
    if case.name == "normal_gqa_8x2":
        # 行为断言：attention_mask 全 True 必须等价于 mask=None（causal 之外无额外信息）。
        batch, seq = x.shape[0], x.shape[1]
        ones = torch.ones((batch, seq), dtype=torch.bool)
        out_ones = ctx["entry"](x, attention_mask=ones)
        if not torch.allclose(out_ones.float(), out.float(), rtol=1e-5, atol=1e-6):
            return {"ok": False, "stage": "numerical", "detail": "全 1 attention_mask 与 None 的输出不一致"}
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests (not candidate-vs-reference)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    import sys

    return sys.modules[__name__]


def _make_module(hidden: int = 32, hq: int = 4, hkv: int = 2, seed: int = 909) -> torch.nn.Module:
    reference = _reference()
    return init_module(reference.CausalGQA(hidden, hq, hkv), seed=seed)


def _manual_attention(module, x: torch.Tensor, kv_index_of_q_head, attention_mask=None) -> torch.Tensor:
    """逐 Q 头手算 GQA：kv_index_of_q_head(h) 给出该 Q 头读取的 KV 头下标。"""
    batch, seq, _ = x.shape
    hq, hkv, head_dim = module.num_q_heads, module.num_kv_heads, module.head_dim
    q = module.q_proj(x).reshape(batch, seq, hq, head_dim).transpose(1, 2)
    k = module.k_proj(x).reshape(batch, seq, hkv, head_dim).transpose(1, 2)
    v = module.v_proj(x).reshape(batch, seq, hkv, head_dim).transpose(1, 2)
    causal = torch.ones(seq, seq, dtype=torch.bool).tril()
    per_head = []
    for h in range(hq):
        kv = kv_index_of_q_head(h)
        scores = (q[:, h].float() @ k[:, kv].float().transpose(-1, -2)) / math.sqrt(head_dim)
        scores = scores.masked_fill(~causal, float("-inf"))
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask[:, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        per_head.append(probs @ v[:, kv])
    out = torch.stack(per_head, dim=1)  # [B, Hq, S, Dh]
    return module.o_proj(out.transpose(1, 2).contiguous().reshape(batch, seq, -1))


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_grouped_attention_matches_manual_loop():
    """H_q=4/H_kv=2 时，第 h 个 Q 头必须读第 h // group 个 KV 头。"""
    module = _make_module(32, 4, 2)
    x = torch.randn((2, 6, 32), generator=rng(11))
    with torch.no_grad():
        out = module(x)
        manual = _manual_attention(module, x, lambda h: h // 2)
    torch.testing.assert_close(out, manual, rtol=1e-6, atol=1e-7)


def test_tile_repeat_grouping_is_observably_wrong():
    """tile 重复（h % H_kv 配对）必须与正确分组产生可观测的不同输出。"""
    module = _make_module(32, 4, 2)
    x = torch.randn((2, 6, 32), generator=rng(12))
    with torch.no_grad():
        correct = module(x)
        tiled = _manual_attention(module, x, lambda h: h % 2)
    assert not torch.allclose(correct, tiled, rtol=1e-4, atol=1e-5), (
        "repeat_interleave 与 tile repeat 在本用例下输出一致，无法区分分组顺序"
    )


def test_causal_prefix_only_depends_on_past():
    module = _make_module(32, 4, 2)
    x = torch.randn((1, 8, 32), generator=rng(21))
    x_perturbed = x.clone()
    x_perturbed[:, 5:] += 3.0  # 只扰动第 5 个位置及之后
    with torch.no_grad():
        base = module(x)
        perturbed = module(x_perturbed)
    torch.testing.assert_close(base[:, :5], perturbed[:, :5], rtol=1e-6, atol=1e-7)
    assert not torch.allclose(base[:, 5:], perturbed[:, 5:])


def test_decode_single_token_matches_value_path():
    """S=1 时 softmax 只有一个元素，输出必须严格等于 o_proj(repeat_interleave(v))。"""
    module = _make_module(32, 4, 2)
    x = torch.randn((2, 1, 32), generator=rng(31))
    with torch.no_grad():
        out = module(x)
        batch = x.shape[0]
        head_dim, hq, hkv = module.head_dim, module.num_q_heads, module.num_kv_heads
        v = module.v_proj(x).reshape(batch, hkv, 1, head_dim)
        v_rep = v.repeat_interleave(hq // hkv, dim=1).transpose(1, 2).contiguous().reshape(batch, 1, -1)
        expected = module.o_proj(v_rep)
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-7)


def test_padding_mask_hides_padding_keys():
    """right-padding：有效前缀的输出必须与"只喂有效 token"的结果完全一致。"""
    module = _make_module(32, 4, 2)
    x = torch.randn((1, 7, 32), generator=rng(41))
    mask = torch.arange(7).unsqueeze(0) < torch.tensor([[4]])
    with torch.no_grad():
        out_padded = module(x, attention_mask=mask)
        out_trimmed = module(x[:, :4])
    torch.testing.assert_close(out_padded[:, :4], out_trimmed, rtol=1e-6, atol=1e-7)
    assert torch.isfinite(out_padded).all()


def test_bool_and_float_mask_agree():
    module = _make_module(32, 4, 2)
    x = torch.randn((2, 5, 32), generator=rng(51))
    bool_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    float_mask = bool_mask.to(torch.float32)
    with torch.no_grad():
        out_bool = module(x, attention_mask=bool_mask)
        out_float = module(x, attention_mask=float_mask)
    torch.testing.assert_close(out_bool, out_float, rtol=1e-6, atol=1e-7)


def test_noncontiguous_input_matches_contiguous():
    module = _make_module(32, 4, 2)
    x_nc = torch.randn((2, 32, 7), generator=rng(62)).transpose(1, 2)
    assert not x_nc.is_contiguous()
    with torch.no_grad():
        out_nc = module(x_nc)
        out_c = module(x_nc.contiguous())
    torch.testing.assert_close(out_nc, out_c, rtol=0.0, atol=0.0)


def test_gradients_reach_input_and_all_parameters():
    module = _make_module(32, 4, 2)
    x = torch.randn((2, 6, 32), generator=rng(71), requires_grad=True)
    loss = (module(x) ** 2).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient for {name}"


def test_softmax_rows_are_normalized():
    """causal + padding 叠加后，每个 query 行仍必须是合法概率分布（无 NaN / 全 -inf）。"""
    module = _make_module(32, 4, 2)
    x = torch.randn((2, 9, 32), generator=rng(81))
    mask = torch.arange(9).unsqueeze(0) < torch.tensor([[9], [5]])
    with torch.no_grad():
        out = module(x, attention_mask=mask)
    assert torch.isfinite(out).all()
    # 第 0 个位置只能看自己：输出必须等于 o_proj 对位置 0 的 value 投影（分组复制后）
    batch = x.shape[0]
    head_dim, hq, hkv = module.head_dim, module.num_q_heads, module.num_kv_heads
    v0 = module.v_proj(x[:, :1]).reshape(batch, hkv, 1, head_dim)
    v0_rep = v0.repeat_interleave(hq // hkv, dim=1).transpose(1, 2).contiguous().reshape(batch, 1, -1)
    torch.testing.assert_close(out[:, :1], module.o_proj(v0_rep), rtol=1e-6, atol=1e-7)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
