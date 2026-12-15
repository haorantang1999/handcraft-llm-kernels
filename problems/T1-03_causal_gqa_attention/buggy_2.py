"""T1-03 · 静默 Bug 变体 2：注意力分数漏除 sqrt(head_dim)。

分头、GQA 分组顺序（repeat_interleave）、causal/padding mask、softmax 顺序
全部正确，唯一的缺陷是 scores 没有乘 1 / sqrt(head_dim)。代码不会报错，
形状/dtype 完全合法；S=1 单步 Decode 时 softmax 只有一个元素（恒为 1），
输出与参考实现逐位一致 —— 只有在 S > 1 时，温度错误才让注意力分布变尖锐/平坦
并静默给出偏差。

根因：``scale = head_dim ** -0.5`` 忘记乘到 scores 上（等价于缩放因子写成 1）。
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

        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)

        # BUG: 漏乘 1 / sqrt(head_dim)，softmax 温度被悄悄改掉。
        scores = q.to(torch.float32) @ k.to(torch.float32).transpose(-1, -2)

        causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))

        valid = _valid_token_mask(attention_mask, batch, seq, x.device)
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))

        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = probs @ v
        out = out.transpose(1, 2).contiguous().reshape(batch, seq, hidden)
        return self.o_proj(out)
