"""T1-04 · 静默 Bug 变体 2：Chunked Prefill 的 causal mask 用方阵贴在 key 维最左边。

RoPE 位置偏移、KV Cache 拼接、GQA、softmax 全部正确，唯一的缺陷是 causal mask
的构造：先做一个 ``[cur_len, cur_len]`` 的下三角方阵，然后直接覆盖到
``[cur_len, past_len + cur_len]`` 打分矩阵的**最左侧** cur_len 列上。

- ``past_len == 0``（一次性 Prefill）：最左侧 cur_len 列就是全部 key，方阵恰好正确；
- ``cur_len == 1``（逐 Token Decode）：1x1 方阵没有上三角，等于全 1，也恰好正确；
- ``past_len > 0 且 cur_len > 1``（Chunked Prefill）：方阵被"左对齐"了，
  正确的做法是**右对齐**到 key 维末尾（第 i 行允许 key <= past_len + i）。
  于是新 token 看不到一部分历史 key、却能偷看同 chunk 里未来 token 的 key。

根因：mask 没有按右对齐构造（[T, T] 方阵直接贴左侧），而不是
[T, past_len + T] 的三角阵。
"""

from __future__ import annotations

from typing import Optional

import torch


def _out_features(proj) -> int:
    value = getattr(proj, "out_features", None)
    if value is not None:
        return int(value)
    return int(proj.weight.shape[0])


def _in_features(proj) -> int:
    value = getattr(proj, "in_features", None)
    if value is not None:
        return int(value)
    return int(proj.weight.shape[1])


def _split_heads(t: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    batch, seq, _ = t.shape
    return t.reshape(batch, seq, num_heads, head_dim).transpose(1, 2).contiguous()


def forward_with_kv_cache(
    q_proj,
    k_proj,
    v_proj,
    o_proj,
    x: torch.Tensor,
    past_kv: Optional[tuple[torch.Tensor, torch.Tensor]],
    rope_fn,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    if not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")
    if x.dim() != 3:
        raise ValueError(f"x must be [B, T, D], got {tuple(x.shape)}")

    head_dim = int(getattr(rope_fn, "head_dim"))
    batch, cur_len, hidden = x.shape
    q_dim = _out_features(q_proj)
    kv_dim = _out_features(k_proj)
    num_q_heads = q_dim // head_dim
    num_kv_heads = kv_dim // head_dim
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"H_q={num_q_heads} must be divisible by H_kv={num_kv_heads}")
    if _in_features(q_proj) != hidden or _in_features(k_proj) != hidden:
        raise ValueError(f"projection input dim must equal x.shape[-1]={hidden}")
    if _in_features(o_proj) != q_dim or _out_features(o_proj) != hidden:
        raise ValueError("o_proj must map [B, T, H_q*head_dim] -> [B, T, D]")

    q = _split_heads(q_proj(x), num_q_heads, head_dim)
    k_new = _split_heads(k_proj(x), num_kv_heads, head_dim)
    v_new = _split_heads(v_proj(x), num_kv_heads, head_dim)

    past_len = 0 if past_kv is None else int(past_kv[0].shape[-2])
    k_new = rope_fn(k_new, past_len)
    if past_kv is None:
        k_all, v_all = k_new, v_new
    else:
        past_k, past_v = past_kv
        k_all = torch.cat([past_k, k_new], dim=2)
        v_all = torch.cat([past_v, v_new], dim=2)

    total_len = int(k_all.shape[2])
    group = num_q_heads // num_kv_heads
    k_rep = k_all.repeat_interleave(group, dim=1)
    v_rep = v_all.repeat_interleave(group, dim=1)

    scores = (q.to(torch.float32) @ k_rep.to(torch.float32).transpose(-1, -2)) * (head_dim ** -0.5)
    # BUG: [cur_len, cur_len] 的方阵直接贴在 key 维最左侧，而不是右对齐。
    square = torch.ones(cur_len, cur_len, dtype=torch.bool, device=x.device).tril()
    causal = torch.ones(cur_len, total_len, dtype=torch.bool, device=x.device)
    causal[:, :cur_len] = square
    scores = scores.masked_fill(~causal, float("-inf"))

    probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
    out = probs @ v_rep
    out = out.transpose(1, 2).contiguous().reshape(batch, cur_len, hidden)
    return o_proj(out), (k_all, v_all)
