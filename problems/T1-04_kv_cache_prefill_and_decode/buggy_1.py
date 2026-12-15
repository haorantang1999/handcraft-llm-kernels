"""T1-04 · 静默 Bug 变体 1：对已旋转的历史 K 又重复施加了一次 RoPE。

代码可以正常 import、可以无异常跑完前向，形状/dtype/mask 全部合法；
**一次性跑完整序列（past_kv=None）时结果与参考实现逐位一致** —— 因为那时
cache 里只有本次的新 K，整段旋转一次恰好是对的。只有进入增量 Decode /
Chunked Prefill（past_kv 非空）时才会静默出错：

根因：cache 中存的是**已经旋转过**的 K，但代码在拼接后对整个
``cat([past_k, k_new])`` 又从位置 0 重新施加了一次 rope_fn。
于是历史 token 的 K 被旋转了两次（相位变成 2 倍），而新 token 因为
拼接后处于 past_len 之后，位置反而恰好正确 —— 错误只藏在历史里，
不报错、不崩，只是每个缓存步骤后输出越来越偏。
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

    # BUG: 先把 cache 拼好，再对"整段"从位置 0 施加 RoPE。
    # past_k 里存的 K 已经旋转过，这里等于把历史 K 又转了一次。
    if past_kv is None:
        k_all = rope_fn(k_new, 0)
        v_all = v_new
    else:
        past_k, past_v = past_kv
        k_all = rope_fn(torch.cat([past_k, k_new], dim=2), 0)
        v_all = torch.cat([past_v, v_new], dim=2)

    total_len = int(k_all.shape[2])
    group = num_q_heads // num_kv_heads
    k_rep = k_all.repeat_interleave(group, dim=1)
    v_rep = v_all.repeat_interleave(group, dim=1)

    scores = (q.to(torch.float32) @ k_rep.to(torch.float32).transpose(-1, -2)) * (head_dim ** -0.5)
    causal = torch.ones(cur_len, total_len, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
    scores = scores.masked_fill(~causal, float("-inf"))

    probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
    out = probs @ v_rep
    out = out.transpose(1, 2).contiguous().reshape(batch, cur_len, hidden)
    return o_proj(out), (k_all, v_all)
