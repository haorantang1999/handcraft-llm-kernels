"""T1-07 · 静默 Bug 变体 2：只计算 Image-to-Text 单向交叉熵。

归一化、eps、温度 exp + clamp 全部正确，唯一缺陷是最终 loss 只返回了
Image-to-Text 方向的交叉熵，漏掉了 Text-to-Image 转置方向的对称项：

    return -log_probs.diagonal().mean()            # 单向
    # 正确: 0.5 * (CE(logits) + CE(logitsᵀ))

为什么它是静默的？当相似度矩阵 logits 恰好**对称**时（例如两路 encoder 输出共享
同一组特征、或图文特征同源），``CE(logits)`` 与 ``CE(logitsᵀ)`` 严格相等，
单向项与双向均值在数学上完全相同 —— 前向逐位一致、梯度也一致，测试完全过。
只有当两路特征不同、相似度矩阵不对称时，缺失反向项才会让 loss 数值错误：
模型只被鼓励“图像去匹配文本”，缺少“文本去匹配图像”的对称约束，检索召回率
在推理时明显塌陷，但训练 loss 曲线看不出任何异常。

根因：漏算 Text-to-Image 转置方向的交叉熵，破坏 CLIP 的对称 InfoNCE 定义。
"""

from __future__ import annotations

import torch

_UNNORM_EPS = 1e-12
_MAX_LOGIT_SCALE = 100.0


def _l2_normalize(features: torch.Tensor) -> torch.Tensor:
    features32 = features.to(torch.float32)
    inv_norm = features32.norm(p=2, dim=-1, keepdim=True).clamp_min(_UNNORM_EPS)
    return features32 / inv_norm


def clip_infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    if image_embeds.dim() != 2 or text_embeds.dim() != 2:
        raise ValueError("image_embeds / text_embeds 必须是 [B, D] 二维张量")
    if tuple(image_embeds.shape) != tuple(text_embeds.shape):
        raise ValueError(
            f"两路特征必须形状一致：image={tuple(image_embeds.shape)} vs text={tuple(text_embeds.shape)}"
        )

    image_normed = _l2_normalize(image_embeds)
    text_normed = _l2_normalize(text_embeds)

    scale = logit_scale.to(torch.float32).exp().clamp(max=_MAX_LOGIT_SCALE)
    logits = scale * torch.matmul(image_normed, text_normed.transpose(-1, -2))

    # BUG: 只算了 Image-to-Text 方向，漏掉 Text-to-Image 的转置方向对称项。
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -log_probs.diagonal(dim1=-2, dim2=-1).mean()
