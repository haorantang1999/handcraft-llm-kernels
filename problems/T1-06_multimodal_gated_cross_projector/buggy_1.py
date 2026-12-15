"""T1-06 · 静默 Bug 变体 1：Cross-Attention 误加语言模型的下三角 Causal Mask。

代码可以正常 import、可以跑完前向，输出 shape / dtype / 有限性全部合法，门控
alpha=0 时初始输出也逐位等于 text_tokens。缺陷在 attention score 上多叠加了一层
语言模型专属的下三角 mask：

    causal = torch.tril(torch.ones(S_txt, S_vis, dtype=torch.bool))
    scores = scores.masked_fill(~causal, float("-inf"))

对 ``[S_txt, S_vis]`` 的 cross-attention 而言这是完全错误的：图像 patch 之间没有
时间先后顺序，第 i 个文本 token 只能看到前 i 个视觉 patch —— 靠前的文本 token
（i 较小）几乎看不到图像，靠后的 token 反而能看到大半张图。因为 mask 只做
``-inf`` 填充、形状完全合法，所以不报错、不告警、梯度也照常回传，常规
alpha=0 初始化下甚至完全看不出来。

根因：把语言模型自注意力的 causal mask 错误地套用到了文本 Query × 视觉 Key 的
cross-attention score 矩阵上。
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

        query = self.q_proj(self.ln_text(text_tokens)).view(batch, text_len, heads, head_dim).transpose(1, 2)
        key = self.k_proj(self.ln_vision(vision_tokens)).view(batch, vision_len, heads, head_dim).transpose(1, 2)
        value = self.v_proj(self.ln_vision(vision_tokens)).view(batch, vision_len, heads, head_dim).transpose(1, 2)

        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
        scores32 = scores.to(torch.float32)

        # BUG: 对 [S_txt, S_vis] 的 cross-attn score 误加下三角 causal mask。
        #      图像 patch 没有先后顺序，靠前的文本 token 因此只能看到极少数 patch。
        causal = torch.tril(torch.ones(text_len, vision_len, dtype=torch.bool, device=scores.device))
        scores32 = scores32.masked_fill(~causal, float("-inf"))

        if vision_mask is not None:
            valid = vision_mask.to(torch.bool)[:, None, None, :]
            scores32 = scores32.masked_fill(~valid, float("-inf"))

        weights = torch.softmax(scores32, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).to(dtype)

        context = torch.matmul(weights, value).transpose(1, 2).reshape(batch, text_len, hidden)
        update = self.out_proj(context)
        gate = torch.tanh(self.alpha.to(torch.float32)).to(dtype)
        return text_tokens + gate * update
