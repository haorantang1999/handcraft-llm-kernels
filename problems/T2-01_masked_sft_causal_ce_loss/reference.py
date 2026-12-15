"""T2-01 · 官方参考实现：Shift-Logits SFT 交叉熵（手写数值稳定 LogSumExp）。

设计要点（工业级）：
1. 先错位再算 loss：logits[:, :-1, :] 预测 labels[:, 1:]，
   序列首 token 不承担监督目标，杜绝"位置 t 预测自身"的标签泄露。
2. 手写 log-sum-exp：先减行最大值再 exp，指数参数恒 <= 0；
   全程在 float32 中归约，最后返回 float32 标量（混合精度训练标准做法）。
3. 目标 logit 用 gather 取出（O(1) 额外内存），而不是与 one-hot 相乘（O(V)）。
4. 分母是有效 token 数（labels != ignore_index 的个数），
   全部被 ignore 时返回"与计算图相连的 0.0"，避免 0/0 产生 NaN 且保持梯度语义。
5. 只使用逐元素 / 归约算子，天然支持非连续输入，不依赖 .contiguous()。
"""

from __future__ import annotations

import torch


def causal_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """-mean_masked( log p( labels[b, t] | logits[b, t-1] ) ) 的数值稳定实现。"""
    if logits.dim() != 3:
        raise ValueError(f"logits must be [B, S, V], got shape {tuple(logits.shape)}")
    if labels.shape != logits.shape[:2]:
        raise ValueError(
            f"labels must be [B, S] = {tuple(logits.shape[:2])}, got {tuple(labels.shape)}"
        )

    # ---- 1) shift 错位：位置 t-1 的 logits 预测位置 t 的 label ----------
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels.ne(ignore_index)
    valid_count = int(valid_mask.sum().item())

    # 全部 token 被 ignore：保留计算图返回 0.0（不产生 0/0）。
    if valid_count == 0:
        return logits.sum() * 0.0

    # ---- 2) 数值稳定 logsumexp（float32 归约） -------------------------
    shift_logits = logits[:, :-1, :].to(torch.float32)  # [B, S-1, V]
    row_max = shift_logits.max(dim=-1, keepdim=True).values            # [B, S-1, 1]
    # 指数参数恒 <= 0：既不会上溢，也保证 sum(exp) 落在 [1, V]。
    logsumexp = torch.log(torch.exp(shift_logits - row_max).sum(dim=-1)) + row_max.squeeze(-1)

    # ignore_index 不能直接拿去 gather，先用 0 占位，最后靠 mask 归零。
    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    target_logits = torch.gather(shift_logits, -1, safe_labels.unsqueeze(-1)).squeeze(-1)

    # token_loss = LSE - logit(target) = -log p(target) >= 0
    token_loss = logsumexp - target_logits
    token_loss = torch.where(valid_mask, token_loss, torch.zeros_like(token_loss))

    # ---- 3) 用"有效 token 数"作分母 -----------------------------------
    return token_loss.sum() / float(valid_count)
