"""T2-04 · 静默 Bug 变体 2：逐 token 归约时漏掉 response_mask，padding 的伪 KL 污染梯度。

pg_loss / kl_loss 直接对 [B, T] 全部 token 做 .mean()，虽然 response_mask 已经算出来
却没有参与逐 token 归约。当 batch 内所有 response 等长（mask 全 1）时结果与基准一致；
但真实 GRPO rollout 的 response 长度参差不齐，padding 位置上的 logps 是垃圾值，
其 KL 项 exp(ref-cur)-(ref-cur)-1 会被计入 loss，稀释真实 token 权重并污染梯度。

根因：pg / kl 使用了 .mean()（分母 B*T），而不是 (x * mask).sum() / mask.sum()。
"""

from __future__ import annotations

import torch


def compute_grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    rewards: torch.Tensor,
    response_mask: torch.Tensor,
    group_size: int,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    batch_size, _seq_len = logps.shape
    group_size = int(group_size)

    current = logps.to(torch.float32)
    old = old_logps.detach().to(torch.float32)
    reference = ref_logps.detach().to(torch.float32)
    mask = response_mask.detach().to(torch.float32)

    num_prompts = batch_size // group_size
    reward_group = rewards.detach().to(torch.float32).reshape(num_prompts, group_size)
    group_mean = reward_group.mean(dim=1, keepdim=True)
    group_std = reward_group.std(dim=1, keepdim=True, unbiased=False)
    advantage = (reward_group - group_mean) / (group_std + 1e-4)
    advantage = torch.where(group_std > 1e-6, advantage, torch.zeros_like(advantage))
    advantage = advantage.reshape(batch_size, 1)

    log_ratio = current - old
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
    surrogate_unclipped = ratio * advantage
    surrogate_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    surrogate = torch.minimum(surrogate_unclipped, surrogate_clipped)

    token_count = mask.sum()
    if float(token_count.item()) <= 0.0:
        return current.sum() * 0.0

    # BUG: 没有用 mask 加权 —— padding 位置也被计入，分母变成 B*T。
    pg_loss = -surrogate.mean()

    log_ref_ratio = torch.clamp(reference - current, min=-20.0, max=20.0)
    kl_per_token = torch.expm1(log_ref_ratio) - log_ref_ratio
    kl_loss = kl_per_token.mean()

    return pg_loss + float(kl_beta) * kl_loss
