"""T1-06 · 静默 Bug 变体 2：Q、K、V 来源错配（K/V 两路投影矩阵用反）。

注意：manifest 里该静默 Bug 的原始描述是“误用 vision_tokens 做 Query”。如果按
字面实现，attention 输出序列长度会变成 S_vis，随后 ``text_tokens + update`` 在
S_txt != S_vis 时立刻抛 shape 不匹配的 RuntimeError —— 那是 crash，不是静默 Bug，
违反本项目的静默 Bug 铁律。因此这里取同一根因族里**唯一能静默**的形态：

    正确: q = q_proj(ln_text(text));  k = k_proj(ln_vision(vision));  v = v_proj(ln_vision(vision))
    本文件: q = q_proj(ln_text(text));  k = v_proj(ln_vision(vision));  v = k_proj(ln_vision(vision))

即 K 与 V 两路投影矩阵用反（三路 Q/K/V 的来源 / 投影配置错配）。四个投影形状
完全相同（都是 D→D），所以 shape / dtype / 有限性全部合法、输出长度仍是 S_txt、
梯度照常回传；但 attention 的 logits 是用“value 投影”算的、加权和又乘到了
“key 投影”上，两路语义错配。alpha=0 初始恒等时完全静默，只有门控打开后
（或梯度反传）才会暴露。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GatedMultimodalCrossAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__()
        hidden_size = int(hidden_size)
        num_heads = int(num_heads)
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError("hidden_size / num_heads 必须为正整数")
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} 必须能被 num_heads={num_heads} 整除")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.ln_text = nn.LayerNorm(hidden_size)
        self.ln_vision = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        text_tokens: torch.Tensor,
        vision_tokens: torch.Tensor,
        vision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, text_len, hidden = text_tokens.shape
        vision_len = vision_tokens.shape[1]
        dtype = text_tokens.dtype
        heads, head_dim = self.num_heads, self.head_dim

        vision_normed = self.ln_vision(vision_tokens)
        query = self.q_proj(self.ln_text(text_tokens)).view(batch, text_len, heads, head_dim).transpose(1, 2)
        # BUG: K/V 两路投影矩阵用反了（三种 Q/K/V 来源配置错配）。
        key = self.v_proj(vision_normed).view(batch, vision_len, heads, head_dim).transpose(1, 2)
        value = self.k_proj(vision_normed).view(batch, vision_len, heads, head_dim).transpose(1, 2)

        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
        scores32 = scores.to(torch.float32)
        if vision_mask is not None:
            valid = vision_mask.to(torch.bool)[:, None, None, :]
            scores32 = scores32.masked_fill(~valid, float("-inf"))

        weights = torch.softmax(scores32, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).to(dtype)

        context = torch.matmul(weights, value).transpose(1, 2).reshape(batch, text_len, hidden)
        update = self.out_proj(context)
        gate = torch.tanh(self.alpha.to(torch.float32)).to(dtype)
        return text_tokens + gate * update
