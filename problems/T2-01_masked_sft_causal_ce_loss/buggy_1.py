"""T2-01 · 静默 Bug 变体 1：分母用了总 Token 数而不是有效 Token 数。

前向可以正常跑完、不报错、也不产生 NaN；在没有 ignore 位置的常规全监督 batch 上，
结果与参考实现逐位一致（因为此时 N_valid 恰好等于 B*(S-1)）。
但真实 SFT 数据里 prompt / padding / 图像 patch 的 labels 都是 -100，
此时 loss 被系统性缩小 N_valid / (B*(S-1)) 倍 —— 等于把有效学习率按 prompt 占比
隐式稀释，且不同长度样本被重新加权，训练曲线看起来"更漂亮"（loss 更低）却训不出东西。

根因：token_loss.sum() 之后除以了 logits.shape[0] * (logits.shape[1] - 1)。
"""

from __future__ import annotations

import torch


def causal_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels.ne(ignore_index)

    shift_logits = logits[:, :-1, :].to(torch.float32)
    row_max = shift_logits.max(dim=-1, keepdim=True).values
    logsumexp = torch.log(torch.exp(shift_logits - row_max).sum(dim=-1)) + row_max.squeeze(-1)

    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    target_logits = torch.gather(shift_logits, -1, safe_labels.unsqueeze(-1)).squeeze(-1)

    token_loss = logsumexp - target_logits
    token_loss = torch.where(valid_mask, token_loss, torch.zeros_like(token_loss))

    # BUG: 分母把被 mask 掉的位置也算了进去（应为 float(valid_mask.sum())）。
    total_positions = logits.shape[0] * (logits.shape[1] - 1)
    return token_loss.sum() / float(total_positions)
