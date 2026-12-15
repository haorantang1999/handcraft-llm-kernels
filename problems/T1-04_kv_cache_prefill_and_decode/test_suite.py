"""T1-04 · 自动化测试套件：Prefill / 增量 Decode / Chunked Prefill 的 KV Cache 正确性。

覆盖 meta.yaml 声明的全部 edge_cases：
  1. 一次性 S=16 全序列 vs 先 Prefill 11 再连续 5 步 Decode，输出 1e-5 内逐位对齐
  2. Chunked Prefill（past_len>0 且 cur_len>1）的矩形右对齐 causal mask
  3. S=1 单步 Decode
  4. 外部传入的 past_k 不得被再次旋转（cache 前缀不变）
  5. 非连续输入
  6. requires_grad=True 的反向传播

``CASE_SPECS`` 由四重门禁判题引擎消费（Gate 2/3），pytest 函数是给人看的
独立性质测试（不依赖"候选 vs 参考"这种同构比较）。
"""

from __future__ import annotations

import pytest
import torch

from engine.harness import CaseSpec, init_module, load_sibling, randn, rng, run_case

PROBLEM_ID = "T1-04"

_CASE_CFG = {
    "normal_full_prefill": dict(batch=2, d=64, hq=4, hkv=2, head_dim=16, chunks=(16,), past_len=0, noncontig=False),
    "prime_chunked_prefill": dict(batch=1, d=48, hq=4, hkv=2, head_dim=12, chunks=(11, 5), past_len=0, noncontig=False),
    "degenerate_incremental_decode": dict(
        batch=2, d=64, hq=4, hkv=2, head_dim=16, chunks=(11, 1, 1, 1, 1, 1), past_len=0, noncontig=False
    ),
    "degenerate_external_cache": dict(batch=2, d=64, hq=4, hkv=2, head_dim=16, chunks=(3,), past_len=7, noncontig=False),
    "noncontiguous_streaming": dict(batch=2, d=64, hq=4, hkv=2, head_dim=16, chunks=(6, 5, 5), past_len=0, noncontig=True),
}

CASE_SPECS = [
    CaseSpec(
        name="normal_full_prefill",
        kind="normal",
        seed=140101,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=True,
        note="B=2,S=16 一次性 Prefill：RoPE/因果掩码/GQA 基准 + 反向梯度",
    ),
    CaseSpec(
        name="prime_chunked_prefill",
        kind="prime",
        seed=140202,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="Chunked Prefill 11+5：past_len=11 且 cur_len=5，mask 必须矩形右对齐",
    ),
    CaseSpec(
        name="degenerate_incremental_decode",
        kind="degenerate",
        seed=140303,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="Prefill 11 + 连续 5 步 S=1 Decode：等价于一次性 S=16 全序列",
    ),
    CaseSpec(
        name="degenerate_external_cache",
        kind="degenerate",
        seed=140304,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="外部传入已旋转的 past_k（past_len=7）：禁止对 past_k 再次施加 RoPE",
    ),
    CaseSpec(
        name="noncontiguous_streaming",
        kind="noncontiguous",
        seed=140404,
        rtol=1e-4,
        atol=1e-5,
        requires_grad=False,
        note="非连续 [B,S,D] 输入 + 6/5/5 三段流式 Prefill",
    ),
]


class _RotaryEmbedding(torch.nn.Module):
    """标准 1D RoPE：rope_fn(t, position_offset) 对 [B, H, T, head_dim] 旋转。"""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, t: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        batch, heads, seq, head_dim = t.shape
        if head_dim != self.head_dim:
            raise ValueError(f"rope head_dim {head_dim} != {self.head_dim}")
        pos = torch.arange(int(position_offset), int(position_offset) + seq, dtype=torch.float32, device=t.device)
        angles = pos.unsqueeze(-1) * self.inv_freq.unsqueeze(0)          # [T, Dh/2]
        cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1)  # [T, Dh]
        sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1)
        cos = cos.unsqueeze(0).unsqueeze(0).to(t.dtype)
        sin = sin.unsqueeze(0).unsqueeze(0).to(t.dtype)
        half = head_dim // 2
        rotated = torch.cat((-t[..., half:], t[..., :half]), dim=-1)
        return t * cos + rotated * sin


class _KVEntry(torch.nn.Module):
    """把 4 个投影层 + rope_fn 打包成 nn.Module，便于 init_module 确定性初始化。"""

    def __init__(self, fn, d: int, hq: int, hkv: int, head_dim: int) -> None:
        super().__init__()
        self.fn = fn
        self.head_dim = int(head_dim)
        self.q_proj = torch.nn.Linear(d, hq * head_dim, bias=False)
        self.k_proj = torch.nn.Linear(d, hkv * head_dim, bias=False)
        self.v_proj = torch.nn.Linear(d, hkv * head_dim, bias=False)
        self.o_proj = torch.nn.Linear(hq * head_dim, d, bias=False)
        self.rope_fn = _RotaryEmbedding(head_dim)

    def invoke(self, x: torch.Tensor, past_kv):
        return self.fn(self.q_proj, self.k_proj, self.v_proj, self.o_proj, x, past_kv, self.rope_fn)


def make_inputs(case: CaseSpec) -> dict:
    cfg = _CASE_CFG[case.name]
    seq = int(sum(cfg["chunks"]))
    batch, hidden = cfg["batch"], cfg["d"]
    if cfg["noncontig"]:
        x = randn((batch, hidden, seq), case.seed).transpose(1, 2)  # [B, S, D] 非连续
    else:
        x = randn((batch, seq, hidden), case.seed)
    if case.requires_grad:
        x = x.requires_grad_(True)

    past_kv = None
    if cfg["past_len"] > 0:
        past_k = randn((batch, cfg["hkv"], cfg["past_len"], cfg["head_dim"]), case.seed + 11)
        past_v = randn((batch, cfg["hkv"], cfg["past_len"], cfg["head_dim"]), case.seed + 12)
        past_kv = (past_k, past_v)

    return {
        "x": x,
        "chunks": tuple(cfg["chunks"]),
        "past_kv": past_kv,
        "d": hidden,
        "hq": cfg["hq"],
        "hkv": cfg["hkv"],
        "head_dim": cfg["head_dim"],
        "seed": case.seed,
    }


def make_entry(impl, inputs: dict):
    entry = _KVEntry(impl.forward_with_kv_cache, inputs["d"], inputs["hq"], inputs["hkv"], inputs["head_dim"])
    return init_module(entry, seed=inputs["seed"])


def forward(entry, inputs: dict):
    x = inputs["x"]
    past = inputs["past_kv"]
    offset = 0
    pieces = []
    caches = None
    for length in inputs["chunks"]:
        out, caches = entry.invoke(x[:, offset : offset + length], past)
        pieces.append(out)
        past = caches
        offset += length
    streamed = torch.cat(pieces, dim=1)
    full, _full_cache = entry.invoke(x, None)
    return {
        "full": full,
        "streamed": streamed,
        "k_cache": caches[0],
        "v_cache": caches[1],
    }


def post_check(candidate, reference, case: CaseSpec, ctx: dict) -> dict | None:
    out = ctx["out"]
    if not isinstance(out, dict) or set(out) != {"full", "streamed", "k_cache", "v_cache"}:
        return {"ok": False, "stage": "shape", "detail": f"forward must return dict(full/streamed/k_cache/v_cache), got {out!r:.120}"}
    x = ctx["inputs"]["x"]
    batch, seq, hidden = x.shape
    past_kv = ctx["inputs"]["past_kv"]
    past_len = 0 if past_kv is None else int(past_kv[0].shape[-2])
    for name, want_shape in (
        ("full", (batch, seq, hidden)),
        ("streamed", (batch, seq, hidden)),
        ("k_cache", (batch, ctx["inputs"]["hkv"], past_len + seq, ctx["inputs"]["head_dim"])),
        ("v_cache", (batch, ctx["inputs"]["hkv"], past_len + seq, ctx["inputs"]["head_dim"])),
    ):
        value = out[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != want_shape:
            return {"ok": False, "stage": "shape", "detail": f"{name} shape mismatch: want {want_shape}"}
        if not torch.isfinite(value.float()).all():
            return {"ok": False, "stage": "numerical", "detail": f"{name} contains NaN/Inf"}
        if value.dtype != x.dtype:
            return {"ok": False, "stage": "shape", "detail": f"{name} dtype {value.dtype} != input dtype {x.dtype}"}

    if past_kv is not None:
        # 外部 cache 的前缀必须被原样保留：历史 K 绝不能被再次旋转。
        if not torch.equal(out["k_cache"][..., :past_len, :], past_kv[0]):
            return {"ok": False, "stage": "numerical", "detail": "past_k 被再次施加了 RoPE（cache 前缀被修改）"}
        if not torch.equal(out["v_cache"][..., :past_len, :], past_kv[1]):
            return {"ok": False, "stage": "numerical", "detail": "past_v 被修改"}
    else:
        # 一次性全序列 Prefill 与分块流式结果必须逐位等价（题目核心契约）。
        diff = (out["full"].float() - out["streamed"].float()).abs().max().item()
        if diff > 1e-5:
            return {
                "ok": False,
                "stage": "numerical",
                "detail": f"全序列 Prefill 与分块流式输出不等价：max_abs_diff={diff:.3e} > 1e-5（case={case.name}）",
            }
    return None


# ---------------------------------------------------------------------------
# pytest: independent property tests (not candidate-vs-reference)
# ---------------------------------------------------------------------------
def _reference():
    return load_sibling(__file__, "reference")


def _suite():
    import sys

    return sys.modules[__name__]


def _ref_entry(d: int = 64, hq: int = 4, hkv: int = 2, head_dim: int = 16, seed: int = 707) -> _KVEntry:
    reference = _reference()
    entry = _KVEntry(reference.forward_with_kv_cache, d, hq, hkv, head_dim)
    return init_module(entry, seed=seed)


def _run_chunks(entry, x: torch.Tensor, chunks) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    offset = 0
    pieces = []
    caches = None
    for length in chunks:
        out, caches = entry.invoke(x[:, offset : offset + length], caches)
        pieces.append(out)
        offset += length
    return torch.cat(pieces, dim=1), caches


def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, _suite(), case)
        assert outcome["ok"], f"reference failed case {case.name}: {outcome['detail']}"


def test_full_prefill_equals_incremental_decode():
    """核心边界：一次性 S=16 vs 先 11 再 5 步 S=1 必须逐位等价（1e-5）。"""
    entry = _ref_entry()
    x = torch.randn((1, 16, 64), generator=rng(31))
    with torch.no_grad():
        full, (k_full, _v_full) = entry.invoke(x, None)
        streamed, (k_stream, _v_stream) = _run_chunks(entry, x, (11, 1, 1, 1, 1, 1))
    torch.testing.assert_close(streamed, full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_stream, k_full, rtol=1e-5, atol=1e-5)


def test_chunked_prefill_equals_full_prefill():
    """Chunked Prefill 11+5：第二段 cur_len=5 且 past_len=11，mask 必须矩形右对齐。"""
    entry = _ref_entry()
    x = torch.randn((2, 16, 64), generator=rng(41))
    with torch.no_grad():
        full, _ = entry.invoke(x, None)
        chunked, caches = _run_chunks(entry, x, (11, 5))
    torch.testing.assert_close(chunked, full, rtol=1e-5, atol=1e-5)
    assert caches[0].shape == (2, 2, 16, 16)


def test_cache_prefix_is_immutable_across_steps():
    """每步 Decode 只能在 cache 末尾追加，历史 K 的旋转结果必须逐位不变。"""
    entry = _ref_entry()
    x = torch.randn((1, 12, 64), generator=rng(51))
    with torch.no_grad():
        _, (k1, v1) = entry.invoke(x[:, :11], None)
        _, (k2, v2) = entry.invoke(x[:, 11:12], (k1, v1))
    assert k2.shape[-2] == 12
    torch.testing.assert_close(k2[..., :11, :], k1, rtol=0.0, atol=0.0)
    torch.testing.assert_close(v2[..., :11, :], v1, rtol=0.0, atol=0.0)


def test_external_cache_is_not_rotated_again():
    entry = _ref_entry()
    past_k = torch.randn((2, 2, 7, 16), generator=rng(61))
    past_v = torch.randn((2, 2, 7, 16), generator=rng(62))
    x = torch.randn((2, 3, 64), generator=rng(63))
    with torch.no_grad():
        out, (k_cache, v_cache) = entry.invoke(x, (past_k, past_v))
    assert out.shape == (2, 3, 64)
    torch.testing.assert_close(k_cache[..., :7, :], past_k, rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_cache[..., :7, :], past_v, rtol=0.0, atol=0.0)


def test_decode_alignment_when_only_partial_cache_seen():
    """Decode 的 query 只能看到自己之前的 key：变动未来 token 不影响当前输出。"""
    entry = _ref_entry()
    x = torch.randn((1, 13, 64), generator=rng(71))
    x2 = x.clone()
    x2[:, 11:] += 5.0  # 只改最后两个 token
    with torch.no_grad():
        out1, _ = _run_chunks(entry, x, (11, 1, 1))
        out2, _ = _run_chunks(entry, x2, (11, 1, 1))
    # 第 0..10 个 token 的因果可见范围不含被扰动的第 11/12 个 token，必须逐位不变。
    torch.testing.assert_close(out1[:, :11], out2[:, :11], rtol=0.0, atol=0.0)
    assert not torch.allclose(out1[:, 11:], out2[:, 11:])


def test_noncontiguous_input_matches_contiguous():
    entry = _ref_entry()
    x_nc = torch.randn((2, 64, 9), generator=rng(81)).transpose(1, 2)
    assert not x_nc.is_contiguous()
    with torch.no_grad():
        out_nc, cache_nc = entry.invoke(x_nc, None)
        out_c, cache_c = entry.invoke(x_nc.contiguous(), None)
    torch.testing.assert_close(out_nc, out_c, rtol=0.0, atol=0.0)
    torch.testing.assert_close(cache_nc[0], cache_c[0], rtol=0.0, atol=0.0)


def test_gradients_flow_through_prefill():
    entry = _ref_entry()
    x = torch.randn((2, 6, 64), generator=rng(91), requires_grad=True)
    out, caches = entry.invoke(x, None)
    loss = out.square().sum() + caches[0].square().sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    for name, parameter in entry.named_parameters():
        assert parameter.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient for {name}"


def test_cache_shape_grows_with_steps():
    entry = _ref_entry()
    x = torch.randn((2, 16, 64), generator=rng(101))
    with torch.no_grad():
        out, caches = _run_chunks(entry, x, (11, 1, 1, 1, 1, 1))
    assert out.shape == (2, 16, 64)
    assert caches[0].shape == (2, 2, 16, 16) and caches[1].shape == (2, 2, 16, 16)


if __name__ == "__main__":  # pragma: no cover - manual smoke
    raise SystemExit(pytest.main([__file__, "-q"]))
