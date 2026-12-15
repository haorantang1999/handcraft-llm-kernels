"""T1-03 · 静默 Bug 变体 1：KV 头扩展用了 repeat(tile) 而不是 repeat_interleave。

代码可以正常 import、可以无异常跑完前向，形状/dtype/掩码全部合法；H_q == H_kv
（纯 MHA、group=1）时甚至与参考实现逐位一致。但只要 group > 1，Q 头与 KV 组
的配对顺序就错了。

根因：``k.repeat(1, group, 1, 1)`` 在 head 维上做的是**平铺**：
    group=4 时 Q 头的 KV 配对 = [kv0, kv1, kv0, kv1, kv0, kv1, kv0, kv1]
而 GQA 语义要求**连续分组**（第 h 个 Q 头用第 h // group 个 KV 头）：
    repeat_interleave 的配对 = [kv0, kv0, kv0, kv0, kv1, kv1, kv1, kv1]
两种写法形状完全一样，在 H_q == H_kv 时退化为同一个结果 —— 因此它只在
真正的 GQA 配置下静默出错。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def _valid_token_mask(
    attention_mask: Optional[torch.Tensor], batch: int, seq: int, device: torch.device
) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    if not torch.is_tensor(attention_mask):
        raise TypeError("attention_mask must be a torch.Tensor or None")
    if attention_mask.dim() != 2 or tuple(attention_mask.shape) != (batch, seq):
        raise ValueError(f"attention_mask must be [B, S]={(batch, seq)}, got {tuple(attention_mask.shape)}")
    if attention_mask.dtype == torch.bool:
        valid = attention_mask
    else:
        valid = attention_mask != 0
    return valid.to(device=device)


class CausalGQA(nn.Module):
    def __init__(self, hidden_size: int, num_q_heads: int, num_kv_heads: int, bias: bool = False) -> None:
        super().__init__()
        hidden_size = int(hidden_size)
        num_q_heads = int(num_q_heads)
        num_kv_heads = int(num_kv_heads)
        if hidden_size <= 0 or num_q_heads <= 0 or num_kv_heads <= 0:
            raise ValueError("hidden_size / num_q_heads / num_kv_heads must be positive")
        if hidden_size % num_q_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_q_heads={num_q_heads}")
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(f"num_q_heads={num_q_heads} must be divisible by num_kv_heads={num_kv_heads}")

        self.hidden_size = hidden_size
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_q_heads
        self.num_groups = num_q_heads // num_kv_heads
        self.scale = self.head_dim ** -0.5

        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, kv_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, kv_dim, bias=bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    def _split_heads(self, t: torch.Tensor, batch: int, seq: int, num_heads: int) -> torch.Tensor:
        return t.reshape(batch, seq, num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"x must be [B, S, D], got {tuple(x.shape)}")
        batch, seq, hidden = x.shape
        if hidden != self.hidden_size:
            raise ValueError(f"x last dim {hidden} != hidden_size {self.hidden_size}")

        q = self._split_heads(self.q_proj(x), batch, seq, self.num_q_heads)
        k = self._split_heads(self.k_proj(x), batch, seq, self.num_kv_heads)
        v = self._split_heads(self.v_proj(x), batch, seq, self.num_kv_heads)

        # BUG: repeat(tile) 而不是 repeat_interleave —— Q 头与 KV 组按 h % H_kv 配对。
        k = k.repeat(1, self.num_groups, 1, 1)
        v = v.repeat(1, self.num_groups, 1, 1)

        scores = (q.to(torch.float32) @ k.to(torch.float32).transpose(-1, -2)) * self.scale

        causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))

        valid = _valid_token_mask(attention_mask, batch, seq, x.device)
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))

        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = probs @ v
        out = out.transpose(1, 2).contiguous().reshape(batch, seq, hidden)
        return self.o_proj(out)
