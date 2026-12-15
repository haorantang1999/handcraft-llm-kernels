"""T1-07 · 静默 Bug 变体 1：忘记对两路特征做 L2 归一化。

代码可以正常 import、可以跑完前向并 back 出有限梯度，dtype / shape 契约全部正确；
唯一缺陷是直接把原始特征拿去做点积：

    logits = scale * (image_embeds @ text_embedsᵀ)     # 缺少 L2 Normalize

后果：
1) logits 的量级 = 温度 × 特征模长乘积。当特征模长是 10 时 logits 会被放大 100 倍，
   softmax 直接饱和成 one-hot，交叉熵趋近 0、**梯度消失** —— 训练完全不动，
   但 loss 曲线看起来“非常完美”（一路降到 0），是 CLIP 预训练里最隐蔽的坑之一。
2) 该缺陷只在**输入特征未归一化**时暴露。若上游 encoder 的输出恰好已被归一化
   （或本题的常规用例直接喂入单位模长特征），前向结果与参考实现完全一致，
   连梯度都几乎一样 —— 完全静默。

根因：缺少 ``x / x.norm(dim=-1, keepdim=True)`` 的 L2 归一化，特征模长直接参与内积。
"""

from __future__ import annotations

import torch

_UNNORM_EPS = 1e-12
_MAX_LOGIT_SCALE = 100.0


def _cross_entropy_rows(logits: torch.Tensor) -> torch.Tensor:
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -log_probs.diagonal(dim1=-2, dim2=-1).mean()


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

    # BUG: 缺了 L2 归一化这一步，特征模长直接进入了内积。
    image_normed = image_embeds.to(torch.float32)
    text_normed = text_embeds.to(torch.float32)

    scale = logit_scale.to(torch.float32).exp().clamp(max=_MAX_LOGIT_SCALE)
    logits = scale * torch.matmul(image_normed, text_normed.transpose(-1, -2))

    loss_image_to_text = _cross_entropy_rows(logits)
    loss_text_to_image = _cross_entropy_rows(logits.transpose(-1, -2))
    return 0.5 * (loss_image_to_text + loss_text_to_image)
