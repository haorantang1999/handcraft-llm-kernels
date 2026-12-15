"""T1-07 · 带可学习温度系数截断的对称 CLIP InfoNCE 对比学习 Loss —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 image_embeds: [B, D]（一个 batch 的 B 个图像特征）
    输入 text_embeds:  [B, D]（一一对应的 B 个文本特征；同一 batch 内第 i 对是正样本）
    输入 logit_scale:  0 维 tensor（或 [1]），是 **log 空间**的可学习温度参数
    输出:              0 维 float32 标量

    内部语义（必须逐位对齐）:
        1) 先对 image_embeds 与 text_embeds 沿最后一维做 L2 归一化，
           分母必须 clamp 一个极小 eps（如 1e-12），保证全 0 向量不会产生 NaN。
        2) scale = exp(logit_scale).clamp(max=100.0)：温度参数是 log 空间存储的，
           前向必须 exp；exp 后必须把上限截断到 100.0。
        3) logits = scale * (image_normed @ text_normedᵀ)，形状 [B, B]，
           对角线元素是正样本对。
        4) 计算双向交叉熵并取平均：
               loss = 0.5 * (CE(logits, 对角线) + CE(logitsᵀ, 对角线))
           即 Image-to-Text 与 Text-to-Image 两个方向必须都算，不能只算单向。

要求
----
1. 交叉熵必须数值稳定（手写 log_softmax / logsumexp 或使用 F.log_softmax，
   但禁止调用现成的对比学习 / CLIP loss 库）。
2. 未归一化的输入特征必须被归一化后再算内积；全 0 向量输入不得产生 NaN/Inf。
3. 必须支持非连续（transpose 后）输入张量。
4. 必须可反向传播：loss 对两路特征与 logit_scale 都要有有限梯度。
"""

from __future__ import annotations

import torch


def clip_infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """对称 CLIP InfoNCE：``0.5 * (CE(img->txt) + CE(txt->img))``。"""
    raise NotImplementedError("T1-07: 请手写 clip_infonce_loss")
