"""T1-03 · 官方参考实现：带 Causal Mask 与 Padding Mask 的 Grouped-Query Attention。

工业级设计要点
--------------
1. GQA 的 KV 头扩展必须与 Q 头的**分组顺序**严格对齐：第 h 个 Q 头使用
   第 h // group 个 KV 头（group = H_q / H_kv），对应 ``repeat_interleave``；
   若误用 ``repeat``（tile）会变成 h % H_kv 的配对，语义完全不同。
2. causal mask 必须在 softmax 之前用 -inf 施加；softmax 之后再乘 0 会留下
   被 mask 位置的概率质量，导致输出整体偏小且梯度错误。
3. padding mask 叠加在 causal mask 之上（同一个 -inf 填充），保证 padding
   token 作为 key 时不会被任何 query 看到。
4. 注意力分数在 float32 中计算，softmax 也在 float32 中做，最后 cast 回
   输入 dtype 再与 V 相乘（与 FlashAttention 的 FP32 累加语义对齐）。
5. transpose 之后一律 ``.contiguous()`` 再 reshape，避免 stride 不匹配的
   视图在反向传播或后续算子中崩溃。
6. 参数命名与 starter.py 完全一致，判题引擎用同一套确定性初始化驱动
   reference / buggy 变体，保证前向与梯度逐位可比。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def _valid_token_mask(
    attention_mask: Optional[torch.Tensor], batch: int, seq: int, device: torch.device
) -> Optional[torch.Tensor]:
    """把 [B, S] 的 mask 统一收敛成 bool 的"有效 token"掩码（True = 有效）。"""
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
    """``y = o_proj( softmax(mask(q k^T / sqrt(d_head))) @ v )``，KV 头分组共享。"""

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
        """[B, S, H*Dh] -> [B, H, S, Dh]；transpose 后强制 contiguous。"""
        return t.reshape(batch, seq, num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"x must be [B, S, D], got {tuple(x.shape)}")
        batch, seq, hidden = x.shape
        if hidden != self.hidden_size:
            raise ValueError(f"x last dim {hidden} != hidden_size {self.hidden_size}")

        q = self._split_heads(self.q_proj(x), batch, seq, self.num_q_heads)     # [B, Hq, S, Dh]
        k = self._split_heads(self.k_proj(x), batch, seq, self.num_kv_heads)    # [B, Hkv, S, Dh]
        v = self._split_heads(self.v_proj(x), batch, seq, self.num_kv_heads)    # [B, Hkv, S, Dh]

        # GQA：第 h 个 Q 头 <-> 第 h // group 个 KV 头（连续分组，必须 repeat_interleave）
        k = k.repeat_interleave(self.num_groups, dim=1)                         # [B, Hq, S, Dh]
        v = v.repeat_interleave(self.num_groups, dim=1)

        scores = (q.to(torch.float32) @ k.to(torch.float32).transpose(-1, -2)) * self.scale

        # causal mask：上三角（不含对角线）填 -inf，softmax 之前施加
        causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))

        # padding mask：被 padding 的 key 列对所有 query 都不可见
        valid = _valid_token_mask(attention_mask, batch, seq, x.device)
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))

        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = probs @ v                                                         # [B, Hq, S, Dh]
        out = out.transpose(1, 2).contiguous().reshape(batch, seq, hidden)
        return self.o_proj(out)
