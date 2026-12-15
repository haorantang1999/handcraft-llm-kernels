"""T1-06 · 官方参考实现：Flamingo 式 tanh-Gated 多模态 Cross-Attention 投影层。

工业级设计要点
--------------
1. **Q 来自文本、K/V 来自视觉**：文本 token 作为 Query 去 Retrieval 整张图像的
   视觉 patch，输出序列长度严格等于 ``S_txt``，因此可以直接与文本做残差相加。
2. **视觉分支绝对不能有 causal mask**：cross-attention 的 score 矩阵是
   ``[S_txt, S_vis]``，图像 patch 之间没有“时间先后”概念。若错误地套用语言模型的
   下三角 causal mask，第 i 个文本 token 就只能看到前 i 个视觉 patch（i 从 0 开始），
   靠前位置的文本将丢失大半图像信息 —— 这是 VLM 里最经典的一类静默 bug。
3. **可学习门控 ``tanh(alpha)`` 且 ``alpha`` 初始化为 0**：初态 ``tanh(0)=0``，整个
   cross-attn 分支被严格关断，模块输出逐位等于 ``text_tokens``（恒等残差）。
   对冻结的预训练 LLM 插入新层时，这是训练稳定性的生命线 —— 不会在 step 0
   用随机初始化的大激活把 LLM 的表示打崩。
4. **数值稳定**：attention softmax 在 float32 中计算（低精度输入时避免 exp 上溢），
   再 cast 回输入 dtype 参与后续 matmul；``vision_mask`` 用 ``-inf`` 做 masked_fill。
5. **全 mask 边界**：若某个样本的所有视觉 patch 都被 mask 掉，整行 softmax 是
   NaN；此时把 NaN 权重显式置 0，让该样本的 cross-attn 贡献严格为 0 ——
   输出退化为 ``text_tokens``，而不是把 NaN 传播进 LLM。

维度契约
--------
    text_tokens   [B, S_txt, D]
    vision_tokens [B, S_vis, D]
    vision_mask   Optional [B, S_vis]（bool 或 0/1，1/True 表示该 patch 有效）
    输出          [B, S_txt, D]，dtype 与 text_tokens 严格一致
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GatedMultimodalCrossAttn(nn.Module):
    """Flamingo 式门控 cross-attention：文本 Query 检索视觉 Key/Value + tanh 门控残差。"""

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

        # 两路 LayerNorm：文本流与视觉流各一套，避免不同模态的统计量互相污染。
        self.ln_text = nn.LayerNorm(hidden_size)
        self.ln_vision = nn.LayerNorm(hidden_size)

        # 四组无 bias 投影：门控为 0 时保证 cross-attn 分支输出严格为 0（恒等残差），
        # 若 out_proj 带 bias，即使注意力权重全 0 也会给文本注入偏置，破坏恒等性。
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Flamingo 的核心初始化：alpha = 0 -> tanh(0) = 0 -> 初始模块严格退化为恒等映射。
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        text_tokens: torch.Tensor,
        vision_tokens: torch.Tensor,
        vision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if text_tokens.dim() != 3 or vision_tokens.dim() != 3:
            raise ValueError("text_tokens / vision_tokens 必须是 [B, S, D] 三维张量")
        batch, text_len, hidden = text_tokens.shape
        vis_batch, vision_len, vis_hidden = vision_tokens.shape
        if vis_batch != batch or vis_hidden != hidden or hidden != self.hidden_size:
            raise ValueError(
                f"维度不匹配：text={tuple(text_tokens.shape)}, vision={tuple(vision_tokens.shape)}, "
                f"hidden_size={self.hidden_size}"
            )

        dtype = text_tokens.dtype
        heads, head_dim = self.num_heads, self.head_dim

        # ---- Q / K / V：Q 来自文本，K、V 来自视觉（cross-attention） ----
        query = self.q_proj(self.ln_text(text_tokens)).view(batch, text_len, heads, head_dim).transpose(1, 2)
        key = self.k_proj(self.ln_vision(vision_tokens)).view(batch, vision_len, heads, head_dim).transpose(1, 2)
        value = self.v_proj(self.ln_vision(vision_tokens)).view(batch, vision_len, heads, head_dim).transpose(1, 2)

        # ---- 缩放点积注意力：[B, H, S_txt, S_vis]，视觉分支不施加任何 causal mask ----
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
        scores32 = scores.to(torch.float32)  # softmax 统计量在 float32 中计算
        if vision_mask is not None:
            if tuple(vision_mask.shape) != (batch, vision_len):
                raise ValueError(
                    f"vision_mask 必须是 [B, S_vis]={ (batch, vision_len) }，实际 {tuple(vision_mask.shape)}"
                )
            valid = vision_mask.to(torch.bool)[:, None, None, :]
            scores32 = scores32.masked_fill(~valid, float("-inf"))

        weights = torch.softmax(scores32, dim=-1)
        # 全 mask 样本的整行 -inf 会得到 NaN，显式置 0 -> 该样本完全忽略视觉输入。
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).to(dtype)

        context = torch.matmul(weights, value)  # [B, H, S_txt, head_dim]
        context = context.transpose(1, 2).reshape(batch, text_len, hidden)
        update = self.out_proj(context)

        # ---- tanh 门控残差：alpha 初始为 0 时 update 被严格门控成 0 ----
        gate = torch.tanh(self.alpha.to(torch.float32)).to(dtype)
        return text_tokens + gate * update
