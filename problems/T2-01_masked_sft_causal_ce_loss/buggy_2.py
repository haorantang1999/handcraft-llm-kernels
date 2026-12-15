"""T2-01 · 静默 Bug 变体 2：忘记做 shift 错位（标签泄露事故）。

logits 和 labels 都按完整 [B, S] 使用，于是位置 t 的 logits 直接拟合位置 t 自己的
label —— 模型只要"抄当前输入"就能把 loss 压到接近 0，next-token 预测能力完全没被训练。
形状、dtype、有限性、梯度全部合法，所以静态检查与常规 smoke 都发现不了；
只有与"错位基准"做对数比较时才会暴露。

根因：shift_logits = logits / shift_labels = labels（漏掉了 :-1 与 1:）。
"""

from __future__ import annotations

import torch


def causal_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    # BUG: 没有错位 —— 位置 t 的 logits 预测位置 t 自己的 label。
    shift_logits = logits.to(torch.float32)
    shift_labels = labels
    valid_mask = shift_labels.ne(ignore_index)
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return logits.sum() * 0.0

    row_max = shift_logits.max(dim=-1, keepdim=True).values
    logsumexp = torch.log(torch.exp(shift_logits - row_max).sum(dim=-1)) + row_max.squeeze(-1)

    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    target_logits = torch.gather(shift_logits, -1, safe_labels.unsqueeze(-1)).squeeze(-1)

    token_loss = logsumexp - target_logits
    token_loss = torch.where(valid_mask, token_loss, torch.zeros_like(token_loss))
    return token_loss.sum() / float(valid_count)
