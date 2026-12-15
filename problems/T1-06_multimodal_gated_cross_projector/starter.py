"""T1-06 · 多模态对齐 MLP Projector 与 Flamingo 式 tanh-Gated Cross-Attention —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 text_tokens:   [B, S_txt, D]
    输入 vision_tokens: [B, S_vis, D]
    输入 vision_mask:   Optional [B, S_vis]（bool 或 0/1 浮点；1/True 表示该视觉 patch 有效）
    输出:               [B, S_txt, D]，dtype 必须与 text_tokens 严格一致

    内部语义:
        1) Q 必须来自文本流、K/V 必须来自视觉流（cross-attention）；
           注意力 score 矩阵形状是 [B, H, S_txt, S_vis]，**视觉分支只受 vision_mask 约束，
           不允许出现任何下三角 causal mask**（图像 patch 没有先后顺序）。
        2) out = softmax(Q·Kᵀ / sqrt(d_head)) · V，经 out_proj 得到 update [B, S_txt, D]。
        3) 可学习门控参数名为 alpha（nn.Parameter，形状 [1]，**初始化为 0**），
           y = text_tokens + tanh(alpha) · update。
           因此 alpha=0 时模块初始输出必须逐位等于 text_tokens（恒等残差）。
        4) vision_mask 中无效 patch 必须在 softmax 前用 -inf 屏蔽；
           若某个样本的视觉 patch 全部被 mask，则该样本 cross-attn 贡献严格为 0，
           最终输出退化为 text_tokens（不得产生 NaN）。

要求
----
1. 禁止使用 F.scaled_dot_product_attention / nn.MultiheadAttention，必须手写
   QKᵀ 缩放、mask、softmax、加权求和。
2. 文本序列长度与视觉 token 数量可以不等（S_txt != S_vis），输出长度恒为 S_txt。
3. 必须支持非连续（transpose 后）输入张量。
4. 必须可反向传播：输出对 text_tokens、vision_tokens、所有参数（含 alpha）都有有限梯度。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedMultimodalCrossAttn(nn.Module):
    """Flamingo 式门控 cross-attention 层（输出维度 = 输入维度，带恒等残差）。"""

    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__()
        raise NotImplementedError("T1-06: 请手写 GatedMultimodalCrossAttn.__init__")

    def forward(
        self,
        text_tokens: torch.Tensor,
        vision_tokens: torch.Tensor,
        vision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """text_tokens: [B, S_txt, D], vision_tokens: [B, S_vis, D] -> [B, S_txt, D]。"""
        raise NotImplementedError("T1-06: 请手写 GatedMultimodalCrossAttn.forward")
