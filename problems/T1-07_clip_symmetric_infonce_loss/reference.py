"""T1-07 · 官方参考实现：带可学习温度截断的对称 CLIP InfoNCE 对比学习 Loss。

工业级设计要点
--------------
1. **L2 归一化 + eps 保护**：两路特征先除以各自的 L2 模长，分母 ``clamp_min(1e-12)``
   避免全 0 向量出现 0/0 = NaN。归一化后内积 ∈ [-1, 1]，logits 的量级只由温度
   决定，不会随特征模长暴涨把 softmax 推到饱和区（梯度消失）。
2. **log 空间温度参数**：CLIP 的可学习温度以 log 形式存储
   （``logit_scale = log(1/τ)``），前向 ``exp`` 后再 ``clamp(max=100.0)``。
   上限 100 对应 τ ≥ 0.01：训练早期若温度被拉到极低，softmax 会退化成 argmax、
   梯度消失，clamp 是 CLIP 官方实现的标准保护。
3. **对称双向交叉熵**：Image-to-Text 与 Text-to-Image 各算一次再取平均，
   两个模态在损失中地位完全对称（这正是 "symmetric" InfoNCE）。
4. **数值稳定**：log-softmax 手写为 ``logits - logsumexp(logits)``，统计量在
   float32 中计算；输出 0 维 float32 标量。

维度契约
--------
    image_embeds [B, D]，text_embeds [B, D]（同 batch 内第 i 对互为正样本）
    logit_scale  0 维 tensor（或 [1]），log 空间可学习温度
    输出         0 维 float32 标量
"""

from __future__ import annotations

import torch

#: 防零向量 0/0 的归一化 eps。
_UNNORM_EPS = 1e-12
#: CLIP 官方实现的温度上限（exp(logit_scale) 的 max clamp）。
_MAX_LOGIT_SCALE = 100.0


def _l2_normalize(features: torch.Tensor) -> torch.Tensor:
    """在 float32 中做 L2 归一化；零向量的分母被 clamp 到 eps，结果为 0 而非 NaN。"""
    features32 = features.to(torch.float32)
    inv_norm = features32.norm(p=2, dim=-1, keepdim=True).clamp_min(_UNNORM_EPS)
    return features32 / inv_norm


def _cross_entropy_rows(logits: torch.Tensor) -> torch.Tensor:
    """手写数值稳定的行向交叉熵（正样本固定在主对角线上）。"""
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -log_probs.diagonal(dim1=-2, dim2=-1).mean()


def clip_infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """对称 CLIP InfoNCE：``0.5 * (CE(img->txt) + CE(txt->img))``。"""
    if image_embeds.dim() != 2 or text_embeds.dim() != 2:
        raise ValueError("image_embeds / text_embeds 必须是 [B, D] 二维张量")
    if tuple(image_embeds.shape) != tuple(text_embeds.shape):
        raise ValueError(
            f"两路特征必须形状一致：image={tuple(image_embeds.shape)} vs text={tuple(text_embeds.shape)}"
        )

    # ---- 1) 两路特征 L2 归一化（eps 防零向量 NaN） ----
    image_normed = _l2_normalize(image_embeds)
    text_normed = _l2_normalize(text_embeds)

    # ---- 2) log 空间温度 -> exp -> clamp(max=100) ----
    scale = logit_scale.to(torch.float32).exp().clamp(max=_MAX_LOGIT_SCALE)

    # ---- 3) 归一化后的点积即余弦相似度，logits ∈ [-scale, scale] ----
    logits = scale * torch.matmul(image_normed, text_normed.transpose(-1, -2))  # [B, B]

    # ---- 4) 对称双向交叉熵取平均 ----
    loss_image_to_text = _cross_entropy_rows(logits)
    loss_text_to_image = _cross_entropy_rows(logits.transpose(-1, -2))
    return 0.5 * (loss_image_to_text + loss_text_to_image)
