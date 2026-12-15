"""T1-04 · 官方参考实现：Prefill + 增量 Decode 的 KV Cache 自回归注意力。

工业级设计要点
--------------
1. **投影只算新 token**：x 是本次调用的新 token，q/k/v 都只从 x 计算，
   历史 K/V 直接来自 cache，绝不重算、绝不重新施加 RoPE。
2. **RoPE 只作用在新 K 上**，且绝对位置从 ``past_len`` 开始：
   ``k_new = rope_fn(k_new, past_len)``。cache 中存的是已旋转的 K，
   因此拼接后的 past_k 不允许再进一次 rope_fn —— 否则历史 token 会被
   二次旋转，位置信息彻底错乱（这是增量 Decode 最经典的静默 Bug）。
3. **causal mask 是矩形右对齐下三角**：本次第 i 个 query 的绝对位置是
   past_len + i，只能看 key 的绝对位置 0..past_len+i，即
   ``torch.ones(T, past_len + T).tril(diagonal=past_len)``。
   past_len=0（Prefill）时退化为标准下三角；T=1（Decode）时退化为全 1。
4. **GQA**：第 h 个 Q 头使用第 h // group 个 KV 头（repeat_interleave 语义）。
5. 注意力分数在 float32 中计算、softmax 也在 float32 中做，最后 cast 回
   输入 dtype 与 V 相乘；transpose 之后一律 ``.contiguous()`` 再 reshape。
6. 支持非连续 x（只用 reshape / cat / 索引，不依赖 view 的形状可推性）。
"""

from __future__ import annotations

from typing import Optional

import torch


def _out_features(proj) -> int:
    """nn.Linear 的输出维度（兼容只暴露 weight 的自定义投影）。"""
    value = getattr(proj, "out_features", None)
    if value is not None:
        return int(value)
    weight = getattr(proj, "weight", None)
    if weight is None:
        raise TypeError(f"projection {type(proj).__name__} has neither out_features nor weight")
    return int(weight.shape[0])


def _in_features(proj) -> int:
    value = getattr(proj, "in_features", None)
    if value is not None:
        return int(value)
    weight = getattr(proj, "weight", None)
    if weight is None:
        raise TypeError(f"projection {type(proj).__name__} has neither in_features nor weight")
    return int(weight.shape[1])


def _split_heads(t: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """[B, T, H*Dh] -> [B, H, T, Dh]；transpose 之后强制 contiguous。"""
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

    head_dim = getattr(rope_fn, "head_dim", None)
    if head_dim is None:
        raise AttributeError("rope_fn must expose a .head_dim attribute")
    head_dim = int(head_dim)
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"rope_fn.head_dim must be a positive even number, got {head_dim}")

    batch, cur_len, hidden = x.shape
    q_dim = _out_features(q_proj)
    kv_dim = _out_features(k_proj)
    if q_dim % head_dim != 0 or kv_dim % head_dim != 0:
        raise ValueError(f"q_dim={q_dim} / kv_dim={kv_dim} must be multiples of head_dim={head_dim}")
    num_q_heads = q_dim // head_dim
    num_kv_heads = kv_dim // head_dim
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"H_q={num_q_heads} must be divisible by H_kv={num_kv_heads}")
    if _in_features(q_proj) != hidden or _in_features(k_proj) != hidden:
        raise ValueError(f"projection input dim must equal x.shape[-1]={hidden}")
    if _out_features(v_proj) != kv_dim:
        raise ValueError("v_proj output dim must equal k_proj output dim")
    if _in_features(o_proj) != q_dim or _out_features(o_proj) != hidden:
        raise ValueError("o_proj must map [B, T, H_q*head_dim] -> [B, T, D]")

    # ---- 1. 只对本批新 token 做投影 --------------------------------------
    q = _split_heads(q_proj(x), num_q_heads, head_dim)        # [B, Hq, T, Dh]
    k_new = _split_heads(k_proj(x), num_kv_heads, head_dim)   # [B, Hkv, T, Dh]
    v_new = _split_heads(v_proj(x), num_kv_heads, head_dim)   # [B, Hkv, T, Dh]

    past_len = 0 if past_kv is None else int(past_kv[0].shape[-2])

    # ---- 2. RoPE 只作用在新 K 上，绝对位置从 past_len 开始 -----------------
    # past_k 里的 K 已经旋转过，禁止再次旋转；这里只旋转 k_new。
    k_new = rope_fn(k_new, past_len)

    # ---- 3. 拼接 KV Cache -------------------------------------------------
    if past_kv is None:
        k_all, v_all = k_new, v_new
    else:
        past_k, past_v = past_kv
        if tuple(past_k.shape) != tuple(past_v.shape):
            raise ValueError(f"past_k shape {tuple(past_k.shape)} != past_v shape {tuple(past_v.shape)}")
        if int(past_k.shape[1]) != num_kv_heads or int(past_k.shape[-1]) != head_dim:
            raise ValueError(
                f"past_kv must be [B, H_kv={num_kv_heads}, past_len, head_dim={head_dim}], "
                f"got {tuple(past_k.shape)}"
            )
        k_all = torch.cat([past_k, k_new], dim=2)
        v_all = torch.cat([past_v, v_new], dim=2)

    total_len = int(k_all.shape[2])
    group = num_q_heads // num_kv_heads

    # ---- 4. GQA 头扩展 + 矩形右对齐 causal mask ---------------------------
    k_rep = k_all.repeat_interleave(group, dim=1)             # [B, Hq, total, Dh]
    v_rep = v_all.repeat_interleave(group, dim=1)

    scores = (q.to(torch.float32) @ k_rep.to(torch.float32).transpose(-1, -2)) * (head_dim ** -0.5)
    # 第 i 个 query 的绝对位置 = past_len + i，可见 key 的绝对位置 <= past_len + i。
    causal = torch.ones(cur_len, total_len, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
    scores = scores.masked_fill(~causal, float("-inf"))

    probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
    out = probs @ v_rep                                       # [B, Hq, T, Dh]
    out = out.transpose(1, 2).contiguous().reshape(batch, cur_len, hidden)
    out = o_proj(out)
    return out, (k_all, v_all)
